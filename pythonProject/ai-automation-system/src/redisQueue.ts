/**
 * Job queue.
 *
 * The queue carries job ids only. The database is the source of truth for the
 * work itself, and `PgJobStore.claimJob` decides who owns a job — so a duplicated
 * or replayed queue entry cannot cause the same job to be processed twice, and a
 * lost queue entry is recoverable by the stalled-job sweep. That separation is
 * what makes the Redis-versus-memory choice an availability decision rather than a
 * correctness one.
 */

import type { RedisClientType } from "redis";

const QUEUE_KEY = "automation:jobs";

export interface JobQueue {
  enqueue(jobId: string): Promise<void>;
  /**
   * Wait up to `timeoutSeconds` for a job id, returning null on timeout.
   *
   * One method, not the previous pair of `waitForItem()` then `dequeue()`. That
   * pair lost jobs: `waitForItem` issued a blocking `BLPOP`, which *removes* an
   * element, and then discarded the value it received — so every wait consumed a
   * job and threw it away before `dequeue` popped a different one. It survived
   * only because the worker never called it.
   */
  take(timeoutSeconds: number): Promise<string | null>;
  depth(): Promise<number>;
  close(): Promise<void>;
}

// ── Redis ─────────────────────────────────────────────────────────────────

export class RedisJobQueue implements JobQueue {
  private client: RedisClientType | null = null;
  /** In-flight connection, shared by every caller that arrives during it. */
  private connecting: Promise<RedisClientType> | null = null;
  /**
   * A second connection, used only for blocking reads.
   *
   * `BLPOP` occupies its connection for the whole timeout, so issuing one on the
   * shared client would stall every concurrent `enqueue` behind it — the HTTP
   * handler would block on the worker's idle wait.
   */
  private blockingClient: RedisClientType | null = null;
  private blockingConnecting: Promise<RedisClientType> | null = null;

  constructor(private readonly url = process.env.REDIS_URL ?? "redis://localhost:6379") {}

  /**
   * Connect at most once per client.
   *
   * The previous implementation checked `if (!client)` and then awaited
   * `connect()`, so every caller arriving before the first connection completed
   * started its own. A cold start under load opened one Redis connection per
   * concurrent request and leaked all but the last, each holding a socket and a
   * reconnect timer for the life of the process.
   */
  private connect(which: "shared" | "blocking"): Promise<RedisClientType> {
    const existing = which === "shared" ? this.client : this.blockingClient;
    if (existing) return Promise.resolve(existing);

    const inFlight = which === "shared" ? this.connecting : this.blockingConnecting;
    if (inFlight) return inFlight;

    const attempt = (async (): Promise<RedisClientType> => {
      const { createClient } = await import("redis");
      const client = createClient({ url: this.url }) as RedisClientType;
      client.on("error", (error: Error) => {
        console.error(`[queue] Redis error: ${error.message}`);
      });
      try {
        await client.connect();
      } catch (error) {
        try {
          client.destroy();
        } catch {
          // Never connected; nothing to release.
        }
        throw error;
      }
      if (which === "shared") this.client = client;
      else this.blockingClient = client;
      return client;
    })().finally(() => {
      if (which === "shared") this.connecting = null;
      else this.blockingConnecting = null;
    });

    if (which === "shared") this.connecting = attempt;
    else this.blockingConnecting = attempt;
    return attempt;
  }

  async enqueue(jobId: string): Promise<void> {
    const client = await this.connect("shared");
    await client.rPush(QUEUE_KEY, jobId);
  }

  async take(timeoutSeconds: number): Promise<string | null> {
    const client = await this.connect("blocking");
    // BLPOP rather than a poll: the previous worker slept 500ms between LPOPs,
    // which added up to a quarter-second of latency per job for no reason and
    // issued two commands per second per worker while idle.
    const popped = await client.blPop(QUEUE_KEY, timeoutSeconds);
    return popped?.element ?? null;
  }

  async depth(): Promise<number> {
    const client = await this.connect("shared");
    return client.lLen(QUEUE_KEY);
  }

  async close(): Promise<void> {
    // `quit` drains in-flight commands; `destroy` would drop them.
    await Promise.allSettled([this.client?.quit(), this.blockingClient?.quit()]);
    this.client = null;
    this.blockingClient = null;
  }
}

// ── In-process fallback ───────────────────────────────────────────────────

/**
 * Used when no Redis is configured.
 *
 * Reported honestly by `/status` as `in-memory`, because its durability guarantees
 * are different: a restart loses whatever had been enqueued but not claimed. Those
 * jobs are not lost permanently — they are still `pending` rows in Postgres, and
 * the stalled-job sweep re-enqueues them — but they wait for the sweep rather than
 * being picked up immediately.
 */
export class InMemoryJobQueue implements JobQueue {
  private readonly items: string[] = [];
  private waiters: ((value: string | null) => void)[] = [];

  enqueue(jobId: string): Promise<void> {
    const waiter = this.waiters.shift();
    if (waiter) waiter(jobId);
    else this.items.push(jobId);
    return Promise.resolve();
  }

  take(timeoutSeconds: number): Promise<string | null> {
    const immediate = this.items.shift();
    if (immediate !== undefined) return Promise.resolve(immediate);

    return new Promise<string | null>((resolve) => {
      const waiter = (value: string | null): void => {
        clearTimeout(timer);
        this.waiters = this.waiters.filter((entry) => entry !== waiter);
        resolve(value);
      };
      // `unref` so an idle waiter cannot hold the event loop open and delay
      // shutdown by the full timeout.
      const timer = setTimeout(() => waiter(null), timeoutSeconds * 1000);
      timer.unref();
      this.waiters.push(waiter);
    });
  }

  depth(): Promise<number> {
    return Promise.resolve(this.items.length);
  }

  close(): Promise<void> {
    // Release anything waiting so a shutdown does not hang on an idle worker.
    for (const waiter of this.waiters.splice(0)) waiter(null);
    return Promise.resolve();
  }
}

/**
 * Choose a queue from the environment.
 *
 * Returns the kind chosen as well as the queue, because `/status` has to report
 * which one is actually in use. The previous version hardcoded `queue: "Redis"` in
 * its status payload, and its fallback was unreachable anyway: it wrapped
 * `new RedisJobQueue()` in a try/catch, but that constructor did no I/O, so the
 * catch could never fire. The service always claimed Redis and, without one, threw
 * on every enqueue.
 */
export function createQueue(env: NodeJS.ProcessEnv = process.env): {
  queue: JobQueue;
  kind: "redis" | "in-memory";
} {
  const url = env.REDIS_URL?.trim();
  if (url) return { queue: new RedisJobQueue(url), kind: "redis" };
  console.warn(
    "[queue] REDIS_URL is not set — using an in-process queue. Enqueued work does not " +
      "survive a restart; pending rows are recovered by the stalled-job sweep instead.",
  );
  return { queue: new InMemoryJobQueue(), kind: "in-memory" };
}
