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
  /** The per-attempt controllers of jobs being run now, so shutdown can abort them. */
  private readonly inFlight = new Map<string, AbortController>();
  /** Set once `stop()` has begun, for a job claimed after it aborted the others. */
  private stopping = false;
  /** Woken each time `inFlight` empties, so shutdown can wait for the abort to be recorded. */
  private idleWaiters: (() => void)[] = [];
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
    this.stopping = false;
    this.loopFinished = this.loop();

    // Re-queue jobs abandoned by a worker that died, and pending rows whose queue
    // entry was lost. Without this the durable store is durable in name only: the
    // row says `processing` forever and nothing looks at it again.
    this.sweepTimer = setInterval(() => {
      void this.sweep();
    }, this.options.sweepIntervalMs);
    this.sweepTimer.unref();
  }

  /**
   * Stop claiming work, abort the jobs in flight and hand them back to the queue.
   *
   * This used to wait for the job in flight to finish. A job can run for
   * `jobTimeoutMs` (60s) and the process is given far less than that, so the
   * process was killed mid-job and the row sat in `processing` until the sweep
   * found it after `stalledAfterMs`. Each in-flight attempt is aborted through its
   * own controller instead, and `processJob` records it as a retryable failure and
   * re-enqueues it at once, so the next process (or a sibling worker) picks it up
   * in seconds. The side effects are keyed on the job, so the re-run does not
   * repeat an email or a ticket that already went out.
   *
   * Bounded by `graceMs`: a job whose pipeline ignores its signal is left for the
   * sweep rather than holding the process past its stop period. Shutdown costs the
   * aborted attempt, so a job on its last attempt is parked as failed, the same
   * outcome as the sweep gives a worker lost during a final attempt.
   */
  async stop(graceMs = 10_000): Promise<void> {
    this.running = false;
    this.stopping = true;
    if (this.sweepTimer) clearInterval(this.sweepTimer);
    this.sweepTimer = null;
    // Pending retries are dropped, not flushed: their `run_after` is in the row, so
    // the sweep re-queues them once due, in this process or the next one.
    for (const timer of this.retryTimers) clearTimeout(timer);
    this.retryTimers.clear();

    const deadline = Date.now() + graceMs;
    const remaining = (): number => Math.max(0, deadline - Date.now());
    for (const controller of this.inFlight.values()) controller.abort(SHUTDOWN);
    // Waits for each aborted attempt to write its failure and re-enqueue, which has
    // to happen before the queue is closed.
    await this.untilIdle(remaining());
    if (this.inFlight.size > 0) {
      console.warn(
        `[processor] ${this.inFlight.size} job(s) still running after ${graceMs}ms; ` +
          `left for the stalled-job sweep`,
      );
    }
    // Releases a blocking queue read so the loop can notice `running === false`
    // rather than sitting out its full wait.
    await this.queue.close().catch(() => undefined);
    await Promise.race([this.loopFinished, sleep(remaining(), true)]);
  }

  /** Resolve when no job is in flight, or after `ms`, whichever comes first. */
  private untilIdle(ms: number): Promise<void> {
    if (this.inFlight.size === 0) return Promise.resolve();
    return new Promise<void>((resolve) => {
      const timer = setTimeout(done, ms);
      timer.unref();
      function done(): void {
        clearTimeout(timer);
        resolve();
      }
      this.idleWaiters.push(done);
    });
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
        if (!this.running) {
          // Taken off the queue in the instant before `stop()`: hand it back
          // unclaimed rather than start work that would be aborted at once. The row
          // is still `pending`, so the sweep covers a failed hand-back.
          await this.queue.enqueue(jobId).catch(() => undefined);
          break;
        }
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
    this.inFlight.set(jobId, controller);
    // Claimed in the instant between `stop()` aborting what it could see and this
    // line: abort it now rather than let it run out its timeout.
    if (this.stopping) controller.abort(SHUTDOWN);

    try {
      const output = await withObservability(
        {
          project: PROJECT,
          endpoint: `worker:${job.pipeline_type}`,
          userId: job.user_id,
        },
        () =>
          withTimeout(
            // Raced against the abort so a pipeline that ignores its signal still
            // lets shutdown record the failure instead of waiting on it.
            Promise.race([
              runPipeline(
                job.pipeline_type,
                { input_text: job.input_text, input_json: job.input_json },
                this.deps,
                { userId: job.user_id, signal: controller.signal, jobId },
              ),
              rejectOnAbort(controller.signal),
            ]),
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
      // AbortError, a "fetch failed"). It is a timeout, and is recorded as one,
      // unless `stop()` aborted it, which is recorded as a shutdown.
      const shutdown = controller.signal.aborted && controller.signal.reason === SHUTDOWN;
      const error = shutdown
        ? SHUTDOWN
        : controller.signal.aborted
          ? new Error("job timeout")
          : caught;
      const reason = error instanceof Error ? error.message : "unknown processing error";
      const retryable = isRetryableFailure(error) && job.attempts < MAX_ATTEMPTS;
      // A shutdown retry is due now: the point is for the next process to take it.
      const delayMs =
        retryable && !shutdown ? retryDelayMs(job.attempts, error, this.options.random) : 0;
      const failed = await this.store.failJob(jobId, reason, {
        retryable,
        ...(retryable ? { retryAfterMs: delayMs } : {}),
      });
      if (!failed) {
        // Another worker owns the job now; re-queuing it here would be a duplicate.
        console.warn(`[processor] job ${jobId} was taken over; failure discarded: ${reason}`);
        return;
      }

      if (retryable && shutdown) {
        console.warn(`[processor] job ${jobId} aborted for shutdown; re-queued for another worker`);
        await this.queue.enqueue(jobId).catch((enqueueError: unknown) => {
          console.error(
            `[processor] could not re-queue job ${jobId}; the sweep will: ${(enqueueError as Error).message}`,
          );
        });
      } else if (retryable) {
        console.warn(
          `[processor] job ${jobId} failed (attempt ${job.attempts}/${MAX_ATTEMPTS}), retry in ${delayMs}ms: ${reason}`,
        );
        this.requeueAfter(jobId, delayMs);
      } else {
        console.error(`[processor] job ${jobId} failed permanently: ${reason}`);
      }
    } finally {
      this.inFlight.delete(jobId);
      if (this.inFlight.size === 0) {
        for (const wake of this.idleWaiters.splice(0)) wake();
      }
    }
  }
}

/** A promise that only ever rejects, with the signal's reason, when it aborts. */
function rejectOnAbort(signal: AbortSignal): Promise<never> {
  return new Promise<never>((_, reject) => {
    // `reason` is `unknown`; `stop()` aborts with an Error and a timeout with a
    // DOMException, which is one, but the type does not say so.
    const fail = (): void =>
      reject(signal.reason instanceof Error ? signal.reason : new Error("aborted"));
    if (signal.aborted) fail();
    else signal.addEventListener("abort", fail, { once: true });
  });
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

const sleep = (ms: number, unref = false): Promise<void> =>
  new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    if (unref) timer.unref();
  });

/** Why an attempt was aborted by `stop()`, as opposed to timing out. */
const SHUTDOWN = new Error("worker shutdown");
