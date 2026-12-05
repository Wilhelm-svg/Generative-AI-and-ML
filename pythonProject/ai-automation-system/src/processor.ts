/**
 * The worker loop.
 *
 * Pulls a job id off the queue, claims the row atomically, runs the pipeline and
 * records the outcome. Four things the previous implementation got wrong are fixed
 * here, and each one is worth naming because they are all invisible until load or
 * a failure exposes them.
 *
 * 1. The timeout leaked a timer per job. `Promise.race([work, timeout])` never
 *    cleared the losing side, so every completed job left a live 30-second
 *    `setTimeout` behind. At any real throughput that is thousands of pending
 *    timers, and the pipeline it was racing kept running after the race resolved —
 *    still holding its HTTP connection and still going to charge for its tokens.
 *
 * 2. Queue selection was duck-typed: `if ("blPop" in queue || typeof queue.dequeue
 *    === "function")`. Both queue classes had `dequeue`, so the Redis branch always
 *    won and the in-memory queue was driven through the wrong code path, polling
 *    every 500ms instead of blocking.
 *
 * 3. A failed job was terminal. There was no retry and no attempt counter, so a
 *    transient provider 503 permanently destroyed work that would have succeeded.
 *
 * 4. `stop()` set a flag and returned. Shutdown did not wait for the job in
 *    flight, so a deploy abandoned a job mid-pipeline with its row left in
 *    `processing` and nothing to recover it.
 */

import { withObservability } from "../../shared/observability.js";
import { GroqApiError } from "./groq.js";
import { MAX_ATTEMPTS, type PgJobStore } from "./pgJobStore.js";
import { runPipeline, type PipelineDeps } from "./extractors.js";
import type { JobQueue } from "./redisQueue.js";

const PROJECT = "ai-automation-system";

export interface ProcessorOptions {
  /** Ceiling on one job's pipeline run. */
  jobTimeoutMs?: number;
  /** How long a blocking queue read waits before looping. */
  queueWaitSeconds?: number;
  /** A job stuck in `processing` for longer than this is re-queued. */
  stalledAfterMs?: number;
  /** How often the stalled-job sweep runs. */
  sweepIntervalMs?: number;
  /** Source of jitter for retry backoff, injectable so tests are deterministic. */
  random?: () => number;
}

const DEFAULTS: Required<ProcessorOptions> = {
  jobTimeoutMs: 60_000,
  queueWaitSeconds: 5,
  stalledAfterMs: 120_000,
  sweepIntervalMs: 60_000,
  random: Math.random,
};

/**
 * Whether a failure is worth another attempt.
 *
 * A 401 or a 404 from the provider is a configuration problem — a bad key, or the
 * retired model this service was pinned to — and will fail identically three times
 * over. Retrying it wastes the attempt budget and delays the honest `failed`
 * status that tells an operator to go and look.
 */
export function isRetryableFailure(error: unknown): boolean {
  if (error instanceof GroqApiError) {
    return error.status === 429 || error.status >= 500;
  }
  if (error instanceof Error && error.message === "job timeout") return true;
  // An unrecognised error is retried once or twice rather than assumed permanent;
  // `attempts` bounds it either way.
  return true;
}

/** First retry waits about this long; each further attempt doubles it. */
const BACKOFF_BASE_MS = 5_000;
/** Ceiling on any retry delay, including a provider's `Retry-After`. */
const BACKOFF_CAP_MS = 5 * 60_000;

/**
 * How long to wait before retrying a job that has just failed `attempt` times.
 *
 * A provider's `Retry-After` is honoured as given (up to the cap), because it is
 * the one number that knows when the rate-limit window ends. Otherwise the delay
 * is exponential with "equal jitter": half fixed, half random, so a burst of jobs
 * that failed together does not retry together. `random` is injected so the
 * result can be asserted.
 */
export function retryDelayMs(
  attempt: number,
  error: unknown,
  random: () => number = Math.random,
): number {
  if (error instanceof GroqApiError && error.retryAfterMs !== undefined) {
    return Math.min(error.retryAfterMs, BACKOFF_CAP_MS);
  }
  const ceiling = Math.min(BACKOFF_CAP_MS, BACKOFF_BASE_MS * 2 ** Math.max(0, attempt - 1));
  return Math.round(ceiling / 2 + (random() * ceiling) / 2);
}

export class Processor {
  private running = false;
  /** Retries waiting out their backoff before being put back on the queue. */
  private readonly retryTimers = new Set<NodeJS.Timeout>();
  /** Resolves when the loop has exited, so shutdown can wait for it. */
  private loopFinished: Promise<void> = Promise.resolve();
  private sweepTimer: NodeJS.Timeout | null = null;
  private readonly options: Required<ProcessorOptions>;

  constructor(
    private readonly store: PgJobStore,
    private readonly queue: JobQueue,
    private readonly deps: PipelineDeps,
    options: ProcessorOptions = {},
  ) {
    this.options = { ...DEFAULTS, ...options };
    // A zero or negative wait turns the loop into a busy spin: `take` returns
    // immediately, `continue` runs, and the worker burns a core allocating
    // promises until the process dies. A configuration mistake should degrade
    // throughput, not take the container out, so the wait has a floor.
    this.options.queueWaitSeconds = Math.max(0.05, this.options.queueWaitSeconds);
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.loopFinished = this.loop();

    // Re-queue jobs abandoned by a worker that died, and pending rows whose queue
    // entry was lost. Without this the durable store is durable in name only: the
    // row says `processing` forever and nothing looks at it again.
    this.sweepTimer = setInterval(() => {
      void this.sweep();
    }, this.options.sweepIntervalMs);
    this.sweepTimer.unref();
  }

  /** Stop accepting work and wait for the job in flight to finish. */
  async stop(): Promise<void> {
    this.running = false;
    if (this.sweepTimer) clearInterval(this.sweepTimer);
    this.sweepTimer = null;
    // Pending retries are dropped, not flushed: their `run_after` is in the row, so
    // the sweep re-queues them once due, in this process or the next one.
    for (const timer of this.retryTimers) clearTimeout(timer);
    this.retryTimers.clear();
    // Releases a blocking queue read so the loop can notice `running === false`
    // rather than sitting out its full wait.
    await this.queue.close().catch(() => undefined);
    await this.loopFinished;
  }

  async sweep(): Promise<number> {
    try {
      const recovered = await this.store.recoverStalledJobs(this.options.stalledAfterMs);
      for (const job of recovered) {
        console.warn(
          `[processor] recovered stalled job ${job.job_id} (attempt ${job.attempts}/${MAX_ATTEMPTS})`,
        );
        await this.queue.enqueue(job.job_id);
      }
      return recovered.length;
    } catch (error) {
      console.error(`[processor] stalled-job sweep failed: ${(error as Error).message}`);
      return 0;
    }
  }

  /**
   * Put a retry back on the queue once its backoff has elapsed.
   *
   * The delay is persisted as `run_after` (see `failJob`), which is the source of
   * truth: `claimJob` refuses the job until then, and the sweep skips it until
   * then. This timer is only the prompt path. It is in-process on purpose, because
   * the queue has no delayed-delivery primitive and adding one (a Redis sorted set)
   * is more machinery than a delay that is at worst late. If the process restarts
   * the timer is lost, and the sweep re-queues the job after `run_after` plus
   * `stalledAfterMs`: slower, never dropped.
   */
  private requeueAfter(jobId: string, delayMs: number): void {
    const timer = setTimeout(() => {
      this.retryTimers.delete(timer);
      this.queue.enqueue(jobId).catch((error: unknown) => {
        console.error(
          `[processor] could not re-queue job ${jobId}; the sweep will: ${(error as Error).message}`,
        );
      });
    }, delayMs);
    timer.unref();
    this.retryTimers.add(timer);
  }

  private async loop(): Promise<void> {
    while (this.running) {
      try {
        const jobId = await this.queue.take(this.options.queueWaitSeconds);
        if (jobId === null) continue;
        await this.processJob(jobId);
      } catch (error) {
        // A queue or database outage must not kill the worker; it backs off and
        // retries, because the alternative is a container that is up but doing
        // nothing and looks healthy.
        console.error(`[processor] loop error: ${(error as Error).message}`);
        await sleep(1_000);
      }
    }
  }

  /**
   * Claim and run one job.
   *
   * Exposed for tests, and safe to call concurrently: the claim is atomic, so a
   * job already taken by another worker returns undefined here and is skipped
   * rather than run twice.
   */
  async processJob(jobId: string): Promise<void> {
    const job = await this.store.claimJob(jobId);
    if (!job) return;

    // One controller per attempt. Aborting it on timeout is what actually stops the
    // model call; rejecting the race alone left it running and billed.
    const controller = new AbortController();

    try {
      const output = await withObservability(
        {
          project: PROJECT,
          endpoint: `worker:${job.pipeline_type}`,
          userId: job.user_id,
        },
        () =>
          withTimeout(
            runPipeline(
              job.pipeline_type,
              { input_text: job.input_text, input_json: job.input_json },
              this.deps,
              { userId: job.user_id, signal: controller.signal },
            ),
            this.options.jobTimeoutMs,
            () => controller.abort(),
          ),
      );
      const completed = await this.store.completeJob(jobId, output);
      if (!completed) {
        console.warn(`[processor] job ${jobId} was taken over; result discarded`);
      }
    } catch (caught) {
      // An aborted attempt surfaces as whatever the cancelled call threw (an
      // AbortError, a "fetch failed"). It is a timeout, and is recorded as one.
      const error = controller.signal.aborted ? new Error("job timeout") : caught;
      const reason = error instanceof Error ? error.message : "unknown processing error";
      const retryable = isRetryableFailure(error) && job.attempts < MAX_ATTEMPTS;
      const delayMs = retryable ? retryDelayMs(job.attempts, error, this.options.random) : 0;
      const failed = await this.store.failJob(jobId, reason, {
        retryable,
        ...(retryable ? { retryAfterMs: delayMs } : {}),
      });
      if (!failed) {
        // Another worker owns the job now; re-queuing it here would be a duplicate.
        console.warn(`[processor] job ${jobId} was taken over; failure discarded: ${reason}`);
        return;
      }

      if (retryable) {
        console.warn(
          `[processor] job ${jobId} failed (attempt ${job.attempts}/${MAX_ATTEMPTS}), retry in ${delayMs}ms: ${reason}`,
        );
        this.requeueAfter(jobId, delayMs);
      } else {
        console.error(`[processor] job ${jobId} failed permanently: ${reason}`);
      }
    }
  }
}

/**
 * Reject after `ms`, clearing the timer whichever side settles first.
 *
 * The clearing is the entire point, and is what the previous `Promise.race` with
 * an uncleared `setTimeout` omitted. `onTimeout` runs just before the rejection,
 * which is where the caller aborts the work so it stops rather than being ignored.
 */
export async function withTimeout<T>(
  work: Promise<T>,
  ms: number,
  onTimeout?: () => void,
): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          onTimeout?.();
          reject(new Error("job timeout"));
        }, ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));
