import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../shared/observability.js", () => ({
  withObservability: (
    _metrics: unknown,
    fn: (context: { setUsage: () => void }) => Promise<unknown>,
  ) => fn({ setUsage: () => undefined }),
  logRequest: async () => undefined,
  computeCost: () => 0,
}));

const { Processor, isRetryableFailure, retryDelayMs, withTimeout } = await import("./processor.js");
const { InMemoryJobQueue } = await import("./redisQueue.js");
const { GroqApiError } = await import("./groq.js");
import type { PgJobStore } from "./pgJobStore.js";
import type { ExtractFn } from "./groq.js";
import type { Job } from "./types.js";

/**
 * The worker.
 *
 * Four defects are pinned down here, all of them invisible until load or a failure
 * exposes them: a timer leaked per job, a queue selected by duck-typing, a failed
 * job that could never be retried, and a `stop()` that abandoned work in flight.
 */

const job = (overrides: Partial<Job> = {}): Job => ({
  job_id: "job-1",
  user_id: "alice",
  pipeline_type: "invoice_extraction",
  status: "processing",
  attempts: 1,
  created_at: "2026-01-01T00:00:00.000Z",
  input_text: "Vendor: Acme Corp\nTotal: $100\nDate: 2024-03-15",
  ...overrides,
});

const claimJob = vi.fn();
const completeJob = vi.fn();
const failJob = vi.fn();
const recoverStalledJobs = vi.fn();

const store = {
  claimJob: (...args: unknown[]) => claimJob(...args),
  completeJob: (...args: unknown[]) => completeJob(...args),
  failJob: (...args: unknown[]) => failJob(...args),
  recoverStalledJobs: (...args: unknown[]) => recoverStalledJobs(...args),
} as unknown as PgJobStore;

const goodExtract: ExtractFn = () =>
  Promise.resolve({
    data: {
      vendor: "Acme Corp",
      amount: 100,
      currency: "USD",
      date: "2024-03-15",
      line_items: [],
    },
    tokensIn: 50,
    tokensOut: 20,
    model: "openai/gpt-oss-120b",
  });

beforeEach(() => {
  for (const mock of [claimJob, completeJob, failJob, recoverStalledJobs]) mock.mockReset();
  claimJob.mockResolvedValue(job());
  completeJob.mockResolvedValue(job({ status: "completed" }));
  failJob.mockResolvedValue(job({ status: "failed" }));
  recoverStalledJobs.mockResolvedValue([]);
});

afterEach(() => vi.restoreAllMocks());

describe("processJob", () => {
  it("claims, runs and completes a job", async () => {
    const queue = new InMemoryJobQueue();
    const processor = new Processor(store, queue, { extract: goodExtract });

    await processor.processJob("job-1");

    expect(claimJob).toHaveBeenCalledWith("job-1");
    expect(completeJob).toHaveBeenCalledTimes(1);
    const [, output] = completeJob.mock.calls[0] as [string, { pipeline_type: string }];
    expect(output.pipeline_type).toBe("invoice_extraction");
    expect(failJob).not.toHaveBeenCalled();
  });

  it("does nothing when the job was already claimed by another worker", async () => {
    // The claim is atomic in SQL (`FOR UPDATE SKIP LOCKED`), so a duplicate queue
    // entry or a second worker returns nothing here. The previous design read then
    // wrote in two statements, which meant two workers could run the same job and
    // bill the model twice for it.
    claimJob.mockResolvedValue(undefined);
    const processor = new Processor(store, new InMemoryJobQueue(), { extract: goodExtract });

    await processor.processJob("job-1");

    expect(completeJob).not.toHaveBeenCalled();
    expect(failJob).not.toHaveBeenCalled();
  });

  it("does not re-queue a failure when the claim was taken over", async () => {
    // `failJob` returns undefined once another worker owns the job; re-queuing
    // from here would add a duplicate entry for work that is already running.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    failJob.mockResolvedValue(undefined);
    const queue = new InMemoryJobQueue();
    const enqueue = vi.spyOn(queue, "enqueue");
    const failing: ExtractFn = () => Promise.reject(new GroqApiError(503, "upstream down"));

    const processor = new Processor(store, queue, { extract: failing });
    await processor.processJob("job-1");

    expect(enqueue).not.toHaveBeenCalled();
    expect(warn).toHaveBeenCalled();
  });

  it("re-queues a retryable failure after its backoff, and counts the attempt", async () => {
    vi.useFakeTimers();
    try {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const queue = new InMemoryJobQueue();
      const enqueue = vi.spyOn(queue, "enqueue");
      const failing: ExtractFn = () => Promise.reject(new GroqApiError(503, "upstream down"));

      // random() = 0 gives the floor of the jitter range: half of the 5s base.
      const processor = new Processor(store, queue, { extract: failing }, { random: () => 0 });
      await processor.processJob("job-1");

      expect(failJob).toHaveBeenCalledWith("job-1", expect.stringContaining("upstream down"), {
        retryable: true,
        retryAfterMs: 2_500,
      });
      // Not immediately: the old behaviour re-queued here and burned the budget.
      expect(enqueue).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(2_499);
      expect(enqueue).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      expect(enqueue).toHaveBeenCalledWith("job-1");
      expect(warn).toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("drops pending retry timers on stop, leaving the sweep to recover them", async () => {
    vi.useFakeTimers();
    try {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const queue = new InMemoryJobQueue();
      const enqueue = vi.spyOn(queue, "enqueue");
      const processor = new Processor(store, queue, {
        extract: () => Promise.reject(new GroqApiError(503, "upstream down")),
      });
      await processor.processJob("job-1");
      await processor.stop();

      await vi.advanceTimersByTimeAsync(600_000);
      expect(enqueue).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not retry a configuration failure", async () => {
    // A 404 is the retired model this service shipped pointing at, and a 401 is a
    // bad key. Both fail identically three times over; retrying them delays the
    // only useful signal, which is that an operator has to change something.
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const queue = new InMemoryJobQueue();
    const enqueue = vi.spyOn(queue, "enqueue");

    for (const status of [401, 404]) {
      failJob.mockClear();
      enqueue.mockClear();
      const processor = new Processor(store, queue, {
        extract: () => Promise.reject(new GroqApiError(status, `boom ${status}`)),
      });
      await processor.processJob("job-1");

      expect(failJob, String(status)).toHaveBeenCalledWith("job-1", expect.any(String), {
        retryable: false,
      });
      expect(enqueue, String(status)).not.toHaveBeenCalled();
    }
    expect(error).toHaveBeenCalled();
  });

  it("stops retrying once the attempt budget is spent", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    claimJob.mockResolvedValue(job({ attempts: 3 }));
    const queue = new InMemoryJobQueue();
    const enqueue = vi.spyOn(queue, "enqueue");

    const processor = new Processor(store, queue, {
      extract: () => Promise.reject(new GroqApiError(503, "still down")),
    });
    await processor.processJob("job-1");

    expect(failJob).toHaveBeenCalledWith("job-1", expect.any(String), { retryable: false });
    expect(enqueue).not.toHaveBeenCalled();
    expect(error).toHaveBeenCalled();
  });

  it("fails the job on timeout rather than hanging the worker", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const processor = new Processor(
      store,
      new InMemoryJobQueue(),
      { extract: () => new Promise(() => undefined) },
      { jobTimeoutMs: 20 },
    );

    await processor.processJob("job-1");

    expect(failJob).toHaveBeenCalledWith("job-1", "job timeout", {
      retryable: true,
      retryAfterMs: expect.any(Number),
    });
    expect(warn).toHaveBeenCalled();
  });

  it("aborts the signal handed to the pipeline when the attempt times out", async () => {
    // Rejecting the race did not stop the model call, which kept running and
    // billing while the retry started a second one for the same document.
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    let seen: AbortSignal | undefined;
    const extract: ExtractFn = (_prompt, _input, options) => {
      seen = options?.signal;
      return new Promise((_, reject) => {
        // A real fetch rejects with an AbortError when its signal fires.
        options?.signal?.addEventListener("abort", () =>
          reject(new DOMException("aborted", "AbortError")),
        );
      });
    };
    const processor = new Processor(
      store,
      new InMemoryJobQueue(),
      { extract },
      { jobTimeoutMs: 20 },
    );

    await processor.processJob("job-1");

    expect(seen).toBeDefined();
    expect(seen?.aborted).toBe(true);
    // Recorded as a timed-out, retryable failure; never completed.
    expect(failJob).toHaveBeenCalledWith(
      "job-1",
      "job timeout",
      expect.objectContaining({
        retryable: true,
      }),
    );
    expect(completeJob).not.toHaveBeenCalled();
  });

  it("records an aborted attempt as a timeout even if the call rejects first", async () => {
    // Whatever the cancelled call throws, `AbortError` or `fetch failed`, the
    // attempt was aborted by the worker and is reported as the timeout it was.
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const extract: ExtractFn = (_prompt, _input, options) =>
      new Promise((_, reject) => {
        options?.signal?.addEventListener("abort", () => reject(new TypeError("fetch failed")));
      });
    const processor = new Processor(
      store,
      new InMemoryJobQueue(),
      { extract },
      { jobTimeoutMs: 20 },
    );

    await processor.processJob("job-1");

    expect(failJob).toHaveBeenCalledWith("job-1", "job timeout", expect.anything());
    expect(completeJob).not.toHaveBeenCalled();
  });

  it("does not abort the signal when the attempt succeeds", async () => {
    let seen: AbortSignal | undefined;
    const extract: ExtractFn = (prompt, input, options) => {
      seen = options?.signal;
      return goodExtract(prompt, input, options);
    };
    const processor = new Processor(store, new InMemoryJobQueue(), { extract });

    await processor.processJob("job-1");

    expect(seen?.aborted).toBe(false);
    expect(completeJob).toHaveBeenCalledTimes(1);
  });

  it("passes a 429's Retry-After to the store as the retry delay", async () => {
    vi.useFakeTimers();
    try {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const processor = new Processor(store, new InMemoryJobQueue(), {
        extract: () => Promise.reject(new GroqApiError(429, "slow down", 17_000)),
      });

      await processor.processJob("job-1");

      expect(failJob).toHaveBeenCalledWith("job-1", expect.any(String), {
        retryable: true,
        retryAfterMs: 17_000,
      });
      await processor.stop();
    } finally {
      vi.useRealTimers();
    }
  });

  it("records a non-Error rejection without crashing", async () => {
    // A thrown string has no `.message`, and reading one off it yields undefined —
    // which would be stored as the job's error and tell an operator nothing.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const processor = new Processor(store, new InMemoryJobQueue(), {
      extract: () => Promise.reject("a bare string"),
    });

    await processor.processJob("job-1");

    expect(failJob).toHaveBeenCalledWith("job-1", "unknown processing error", expect.anything());
    expect(warn).toHaveBeenCalled();
  });
});

/**
 * The timer is asserted with vitest's fake timers and `getTimerCount()` rather
 * than by spying on `clearTimeout`. Replacing that global breaks vitest's own
 * scheduling and aborts the worker process — which is worth recording, because the
 * obvious way to write this test does not merely fail, it crashes the run.
 */
describe("withTimeout leaves no timer behind", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("clears the timer when the work resolves first", async () => {
    // The defect this replaces: `Promise.race([work, timeout])` never cleared the
    // losing timer, so every completed job left a live 30-second setTimeout behind.
    // At any real throughput that is thousands of pending timers.
    await expect(withTimeout(Promise.resolve("done"), 5_000)).resolves.toBe("done");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("clears the timer when the work rejects first", async () => {
    await expect(withTimeout(Promise.reject(new Error("boom")), 5_000)).rejects.toThrow("boom");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("clears the timer when the timeout wins", async () => {
    const pending = withTimeout(new Promise<never>(() => undefined), 1_000);
    // The assertion is attached before the clock advances. Advancing first leaves
    // the rejection momentarily unhandled, which vitest reports as an unhandled
    // rejection and — with the forks pool — aborts the worker outright.
    const settled = expect(pending).rejects.toThrow("job timeout");

    await vi.advanceTimersByTimeAsync(1_001);
    await settled;

    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("retryDelayMs", () => {
  const unavailable = new GroqApiError(503, "down");

  it("grows with the attempt number", () => {
    // random() = 0 is the bottom of the jitter range, so the growth is exact.
    const delays = [1, 2, 3, 4].map((attempt) => retryDelayMs(attempt, unavailable, () => 0));
    expect(delays).toEqual([2_500, 5_000, 10_000, 20_000]);
  });

  it("includes jitter, within half to all of the exponential ceiling", () => {
    expect(retryDelayMs(2, unavailable, () => 0)).toBe(5_000);
    expect(retryDelayMs(2, unavailable, () => 0.5)).toBe(7_500);
    expect(retryDelayMs(2, unavailable, () => 1)).toBe(10_000);
  });

  it("never exceeds the cap, however many attempts", () => {
    expect(retryDelayMs(50, unavailable, () => 1)).toBe(300_000);
    expect(retryDelayMs(1_000, unavailable, () => 1)).toBe(300_000);
  });

  it("uses a Retry-After from a 429 instead of its own backoff", () => {
    const limited = new GroqApiError(429, "rate limited", 42_000);
    expect(retryDelayMs(1, limited, () => 0)).toBe(42_000);
    expect(retryDelayMs(3, limited, () => 1)).toBe(42_000);
  });

  it("caps an excessive Retry-After", () => {
    expect(retryDelayMs(1, new GroqApiError(429, "later", 3_600_000))).toBe(300_000);
  });

  it("falls back to backoff for a 429 without Retry-After", () => {
    expect(retryDelayMs(1, new GroqApiError(429, "rate limited"), () => 0)).toBe(2_500);
  });
});

describe("isRetryableFailure", () => {
  it("retries transient upstream conditions and a timeout", () => {
    expect(isRetryableFailure(new GroqApiError(429, "rate limited"))).toBe(true);
    expect(isRetryableFailure(new GroqApiError(500, "boom"))).toBe(true);
    expect(isRetryableFailure(new GroqApiError(503, "down"))).toBe(true);
    expect(isRetryableFailure(new Error("job timeout"))).toBe(true);
  });

  it("does not retry a configuration problem", () => {
    expect(isRetryableFailure(new GroqApiError(401, "bad key"))).toBe(false);
    expect(isRetryableFailure(new GroqApiError(404, "model retired"))).toBe(false);
    expect(isRetryableFailure(new GroqApiError(400, "bad request"))).toBe(false);
  });
});

describe("stalled-job recovery", () => {
  it("re-queues jobs abandoned by a dead worker", async () => {
    // Without this the durable store is durable in name only: a worker killed
    // mid-job leaves the row saying `processing` forever and nothing looks at it.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    recoverStalledJobs.mockResolvedValue([job({ job_id: "job-a" }), job({ job_id: "job-b" })]);

    const queue = new InMemoryJobQueue();
    const enqueue = vi.spyOn(queue, "enqueue");
    const processor = new Processor(store, queue, { extract: goodExtract });

    expect(await processor.sweep()).toBe(2);
    expect(enqueue).toHaveBeenCalledWith("job-a");
    expect(enqueue).toHaveBeenCalledWith("job-b");
    expect(warn).toHaveBeenCalledTimes(2);
  });

  it("survives a database outage during the sweep", async () => {
    // The sweep runs on a timer. An exception here would reach an empty
    // `setInterval` callback and become an unhandled rejection, taking the process
    // down because a periodic maintenance query failed.
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    recoverStalledJobs.mockRejectedValue(new Error("connection refused"));

    const processor = new Processor(store, new InMemoryJobQueue(), { extract: goodExtract });

    expect(await processor.sweep()).toBe(0);
    expect(error).toHaveBeenCalled();
  });
});

describe("lifecycle", () => {
  /**
   * `stop()` first set a flag and returned, so a deploy abandoned a job mid-
   * pipeline. It then waited for the job to finish, which for a 60s job outlives
   * any stop period, so the process was killed and the row sat in `processing`
   * until the sweep. It now aborts the attempt and hands the job back.
   */
  const parkedExtract =
    (onStart: () => void): ExtractFn =>
    (_prompt, _text, options) =>
      new Promise((_, reject) => {
        onStart();
        options?.signal?.addEventListener("abort", () => reject(options.signal?.reason), {
          once: true,
        });
      });

  it("aborts the job in flight on stop and re-queues it as a retryable failure", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const queue = new InMemoryJobQueue();
    let started = false;
    const processor = new Processor(store, queue, {
      extract: parkedExtract(() => {
        started = true;
      }),
    });

    processor.start();
    await queue.enqueue("job-1");
    await vi.waitFor(() => expect(started).toBe(true));

    const begun = Date.now();
    await processor.stop();

    // Seconds, not the 60s job timeout.
    expect(Date.now() - begun).toBeLessThan(2_000);
    expect(completeJob).not.toHaveBeenCalled();
    expect(failJob).toHaveBeenCalledTimes(1);
    expect(failJob).toHaveBeenCalledWith("job-1", "worker shutdown", {
      retryable: true,
      retryAfterMs: 0,
    });
    // Handed back for the next process, not left for the sweep.
    expect(await queue.depth()).toBe(1);
  });

  it("records a shutdown even when the pipeline ignores its abort signal", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const queue = new InMemoryJobQueue();
    let started = false;
    const processor = new Processor(store, queue, {
      extract: () => {
        started = true;
        return new Promise(() => undefined);
      },
    });

    processor.start();
    await queue.enqueue("job-1");
    await vi.waitFor(() => expect(started).toBe(true));
    await processor.stop();

    expect(failJob).toHaveBeenCalledWith(
      "job-1",
      "worker shutdown",
      expect.objectContaining({ retryable: true }),
    );
  });

  it("does not claim another job once stop has begun", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const queue = new InMemoryJobQueue();
    let started = false;
    const processor = new Processor(store, queue, {
      extract: parkedExtract(() => {
        started = true;
      }),
    });

    processor.start();
    await queue.enqueue("job-1");
    await vi.waitFor(() => expect(started).toBe(true));
    await queue.enqueue("job-2");
    await processor.stop();

    expect(claimJob).toHaveBeenCalledTimes(1);
    expect(claimJob).toHaveBeenCalledWith("job-1");
  });

  it("is bounded by the grace period when the failure cannot be recorded", async () => {
    // A database outage during shutdown must not hold the process past its stop
    // period: the job is then left for the sweep, as before.
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    failJob.mockImplementation(() => new Promise(() => undefined));
    const queue = new InMemoryJobQueue();
    let started = false;
    const processor = new Processor(store, queue, {
      extract: parkedExtract(() => {
        started = true;
      }),
    });

    processor.start();
    await queue.enqueue("job-1");
    await vi.waitFor(() => expect(started).toBe(true));

    const begun = Date.now();
    await processor.stop(150);

    expect(Date.now() - begun).toBeLessThan(1_500);
  });

  it("parks a job aborted on its final attempt rather than re-queuing it", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    claimJob.mockResolvedValue(job({ attempts: 3 }));
    const queue = new InMemoryJobQueue();
    let started = false;
    const processor = new Processor(store, queue, {
      extract: parkedExtract(() => {
        started = true;
      }),
    });

    processor.start();
    await queue.enqueue("job-1");
    await vi.waitFor(() => expect(started).toBe(true));
    await processor.stop();

    expect(failJob).toHaveBeenCalledWith("job-1", "worker shutdown", { retryable: false });
    expect(await queue.depth()).toBe(0);
  });

  it("passes the job id to the pipeline so side effects can be keyed on it", async () => {
    // Observed through the email pipeline's idempotency key.
    let seen: string | undefined;
    claimJob.mockResolvedValue(job({ job_id: "job-77", pipeline_type: "email_classification" }));
    const sendEmail = vi.fn((request: { idempotencyKey?: string }) => {
      seen = request.idempotencyKey;
      return Promise.resolve({ sent: true });
    });
    const withEmail = new Processor(store, new InMemoryJobQueue(), {
      extract: () =>
        Promise.resolve({
          data: {
            category: "complaint",
            intent: "request",
            sender: "a@b.example",
            summary: "s",
          },
          tokensIn: 1,
          tokensOut: 1,
          model: "m",
        }),
      sendEmail,
    });

    await withEmail.processJob("job-77");

    expect(seen).toBe("email-reply/job-77/email_classification");
  });

  it("is idempotent to start and stop", async () => {
    const processor = new Processor(store, new InMemoryJobQueue(), { extract: goodExtract });
    processor.start();
    processor.start();
    await processor.stop();
    await processor.stop();
  });

  it("keeps running after a queue error instead of dying silently", async () => {
    // A worker that exits its loop on the first queue blip is a container that is
    // up, reporting healthy, and doing nothing.
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    let calls = 0;
    const queue = new InMemoryJobQueue();
    vi.spyOn(queue, "take").mockImplementation(async () => {
      calls++;
      if (calls === 1) throw new Error("queue unavailable");
      // A real queue blocks for its wait; resolving instantly would spin the loop.
      await new Promise((resolve) => setTimeout(resolve, 30));
      return null;
    });

    const processor = new Processor(store, queue, { extract: goodExtract });
    processor.start();
    await new Promise((resolve) => setTimeout(resolve, 1_200));
    await processor.stop();

    expect(calls).toBeGreaterThan(1);
    expect(error).toHaveBeenCalledWith(expect.stringContaining("queue unavailable"));
  });

  it("never asks the queue for a zero wait", async () => {
    /**
     * `queueWaitSeconds: 0` makes the loop spin: `take` returns immediately,
     * `continue` runs, and the worker allocates promises as fast as the CPU
     * allows. Writing this test the obvious way — mocking `take` to resolve null —
     * exhausted a 4GB heap and aborted the worker, which is a neat demonstration
     * of the bug but a useless test, because the mock removes the only thing
     * providing the delay.
     *
     * What the processor actually controls is the wait it *asks* for, so that is
     * what is asserted, against the real queue.
     */
    const queue = new InMemoryJobQueue();
    const take = vi.spyOn(queue, "take");

    const processor = new Processor(
      store,
      queue,
      { extract: goodExtract },
      { queueWaitSeconds: 0 },
    );
    processor.start();
    await new Promise((resolve) => setTimeout(resolve, 150));
    await processor.stop();

    expect(take).toHaveBeenCalled();
    for (const [requestedWait] of take.mock.calls) {
      expect(requestedWait).toBeGreaterThanOrEqual(0.05);
    }
  });
});

describe("in-memory queue", () => {
  it("hands a waiting consumer the next job without polling", async () => {
    const queue = new InMemoryJobQueue();
    const taken = queue.take(5);
    await queue.enqueue("job-9");
    expect(await taken).toBe("job-9");
  });

  it("returns a queued job immediately", async () => {
    const queue = new InMemoryJobQueue();
    await queue.enqueue("job-1");
    await queue.enqueue("job-2");
    expect(await queue.take(5)).toBe("job-1");
    expect(await queue.take(5)).toBe("job-2");
    expect(await queue.depth()).toBe(0);
  });

  it("returns null on timeout rather than hanging", async () => {
    const queue = new InMemoryJobQueue();
    expect(await queue.take(0)).toBeNull();
  });

  it("releases waiters on close so shutdown does not hang", async () => {
    const queue = new InMemoryJobQueue();
    const taken = queue.take(30);
    await queue.close();
    expect(await taken).toBeNull();
  });
});
