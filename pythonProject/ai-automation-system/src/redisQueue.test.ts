import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/**
 * The Redis queue, against a fake client.
 *
 * Three defects are pinned here. The connection was created per caller rather than
 * once, so a cold start under load opened one Redis connection per concurrent
 * request and leaked all but the last. `waitForItem()` issued a blocking `BLPOP` —
 * which *removes* an element — and then discarded the value, so every wait consumed
 * a job and threw it away. And blocking reads shared the client with writes, which
 * means an idle worker's `BLPOP` would stall every concurrent `enqueue` behind it.
 */

interface FakeClient {
  url: string;
  connected: boolean;
  destroyed: boolean;
  quit: ReturnType<typeof vi.fn>;
  destroy: ReturnType<typeof vi.fn>;
  connect: ReturnType<typeof vi.fn>;
  rPush: ReturnType<typeof vi.fn>;
  blPop: ReturnType<typeof vi.fn>;
  lLen: ReturnType<typeof vi.fn>;
  on: ReturnType<typeof vi.fn>;
}

const created: FakeClient[] = [];
/** Resolves the next `connect()`; set per test to control timing. */
let connectBehaviour: () => Promise<void> = () => Promise.resolve();

const createClient = vi.fn(({ url }: { url: string }) => {
  const client: FakeClient = {
    url,
    connected: false,
    destroyed: false,
    quit: vi.fn(() => Promise.resolve()),
    destroy: vi.fn(() => {
      client.destroyed = true;
    }),
    connect: vi.fn(async () => {
      await connectBehaviour();
      client.connected = true;
    }),
    rPush: vi.fn(() => Promise.resolve(1)),
    blPop: vi.fn(() => Promise.resolve(null)),
    lLen: vi.fn(() => Promise.resolve(0)),
    on: vi.fn(),
  };
  created.push(client);
  return client;
});

vi.mock("redis", () => ({ createClient: (options: { url: string }) => createClient(options) }));

const { createQueue, InMemoryJobQueue, RedisJobQueue } = await import("./redisQueue.js");

beforeEach(() => {
  created.length = 0;
  createClient.mockClear();
  connectBehaviour = () => Promise.resolve();
});

afterEach(() => {
  delete process.env.REDIS_URL;
});

describe("connection handling", () => {
  it("connects once no matter how many callers arrive together", async () => {
    // The defect: `if (!client) { … await connect() }` means every caller that
    // arrives before the first connection completes starts its own, and all but the
    // last are leaked — never assigned, never closed, each holding a socket and a
    // reconnect timer for the life of the process.
    // The gate is built before the queue exists. Creating it inside
    // `connectBehaviour` would leave `release` undefined until the first
    // `connect()` actually runs — which is after a dynamic `import("redis")`, so
    // releasing it synchronously here would call the placeholder and hang.
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    connectBehaviour = () => gate;

    const queue = new RedisJobQueue("redis://test:6379");
    const writes = [queue.enqueue("a"), queue.enqueue("b"), queue.enqueue("c")];

    // Let all three callers reach the connection path before it completes; that
    // overlap is the condition the fix exists for.
    await new Promise((resolve) => setTimeout(resolve, 10));
    release();
    await Promise.all(writes);

    // One client for the three concurrent writes, not three.
    expect(created).toHaveLength(1);
    expect(createClient).toHaveBeenCalledTimes(1);
  });

  it("uses a separate connection for blocking reads", async () => {
    // BLPOP occupies its connection for the whole timeout. Sharing one client would
    // mean an idle worker's five-second wait blocks every inbound submission.
    const queue = new RedisJobQueue("redis://test:6379");

    await queue.enqueue("a");
    await queue.take(1);

    expect(created).toHaveLength(2);
  });

  it("releases a client whose connection failed", async () => {
    // Otherwise a Redis outage accumulates one dead client per retried request.
    connectBehaviour = () => Promise.reject(new Error("ECONNREFUSED"));
    const queue = new RedisJobQueue("redis://test:6379");

    await expect(queue.enqueue("a")).rejects.toThrow("ECONNREFUSED");
    expect(created).toHaveLength(1);
    expect(created[0].destroy).toHaveBeenCalled();
  });

  it("retries the connection on the next call after a failure", async () => {
    connectBehaviour = () => Promise.reject(new Error("ECONNREFUSED"));
    const queue = new RedisJobQueue("redis://test:6379");
    await expect(queue.enqueue("a")).rejects.toThrow();

    // A failed attempt must not poison the queue permanently: a limiter or queue
    // that never reconnects turns a transient outage into a permanent one.
    connectBehaviour = () => Promise.resolve();
    await expect(queue.enqueue("b")).resolves.toBeUndefined();
    expect(created[1].rPush).toHaveBeenCalledWith("automation:jobs", "b");
  });

  it("registers an error handler so a dropped connection cannot crash the process", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    await queue.enqueue("a");
    expect(created[0].on).toHaveBeenCalledWith("error", expect.any(Function));
  });
});

describe("queue operations", () => {
  it("pushes to the tail and reads from the head", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    await queue.enqueue("job-1");

    expect(created[0].rPush).toHaveBeenCalledWith("automation:jobs", "job-1");
  });

  it("returns the element that BLPOP removed, rather than discarding it", async () => {
    // The old pair of `waitForItem()` then `dequeue()` popped twice: the wait
    // consumed a job and threw the value away. One method, one pop.
    const queue = new RedisJobQueue("redis://test:6379");
    await queue.take(1);
    created[0].blPop.mockResolvedValue({ key: "automation:jobs", element: "job-7" });

    expect(await queue.take(5)).toBe("job-7");
    expect(created[0].blPop).toHaveBeenLastCalledWith("automation:jobs", 5);
  });

  it("returns null when the blocking read times out", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    expect(await queue.take(1)).toBeNull();
  });

  it("reports depth from the list length", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    await queue.enqueue("a");
    created[0].lLen.mockResolvedValue(4);

    expect(await queue.depth()).toBe(4);
  });

  it("quits rather than destroys on close, so in-flight commands drain", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    await queue.enqueue("a");
    await queue.take(1);

    await queue.close();

    for (const client of created) expect(client.quit).toHaveBeenCalled();
  });

  it("tolerates close before anything connected", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    await expect(queue.close()).resolves.toBeUndefined();
  });

  it("reconnects after close", async () => {
    const queue = new RedisJobQueue("redis://test:6379");
    await queue.enqueue("a");
    await queue.close();
    await queue.enqueue("b");

    expect(created).toHaveLength(2);
  });
});

describe("createQueue", () => {
  it("chooses Redis when a URL is configured, and reports the kind", async () => {
    const { queue, kind } = createQueue({ REDIS_URL: "redis://configured:6379" });

    expect(kind).toBe("redis");
    expect(queue).toBeInstanceOf(RedisJobQueue);
    await queue.enqueue("a");
    expect(created[0].url).toBe("redis://configured:6379");
  });

  it("falls back to memory and says so, rather than claiming Redis", async () => {
    // The previous wiring wrapped `new RedisJobQueue()` in a try/catch, but that
    // constructor did no I/O — so the catch could never fire. The service always
    // reported Redis and, without one, threw on every enqueue.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      const { queue, kind } = createQueue({});

      expect(kind).toBe("in-memory");
      expect(queue).toBeInstanceOf(InMemoryJobQueue);
      expect(warn).toHaveBeenCalledWith(expect.stringContaining("in-process queue"));
      expect(createClient).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
    }
  });

  it("treats a blank REDIS_URL as unset", async () => {
    // docker compose passes through "" for variables absent from .env.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      expect(createQueue({ REDIS_URL: "   " }).kind).toBe("in-memory");
    } finally {
      warn.mockRestore();
    }
  });
});
