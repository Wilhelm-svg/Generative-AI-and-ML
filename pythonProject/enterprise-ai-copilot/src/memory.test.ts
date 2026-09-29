import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * A recording stand-in for the pool, so the SQL that PostgresKVStore emits can be
 * asserted without a database. The behaviour against a real server — in
 * particular that concurrent appends do not lose entries — is covered by the
 * integration suite.
 */
const queries: { sql: string; values: unknown[] }[] = [];
let responses: Record<string, unknown>[][] = [];

const client = {
  query: (sql: string, values?: unknown[]) => {
    queries.push({ sql, values: values ?? [] });
    return Promise.resolve({ rows: responses.shift() ?? [] });
  },
};

vi.mock("../../shared/db.js", () => ({
  getDbAsync: () => Promise.resolve(client),
  transaction: (fn: (c: typeof client) => Promise<unknown>) => fn(client),
}));

// Values come from a dynamic import so the mock above is in place first; the
// type is imported separately because a destructured binding is not a type.
import type { MemoryStore as MemoryStoreType } from "./memory.js";

const { createKVStore, InMemoryKVStore, MAX_INTERACTIONS, MemoryStore, PostgresKVStore } =
  await import("./memory.js");

beforeEach(() => {
  queries.length = 0;
  responses = [];
});

const newStore = (): MemoryStoreType => new MemoryStore(new InMemoryKVStore());

describe("MemoryStore", () => {
  it("round-trips a memory record and reports absence as null", async () => {
    const store = newStore();
    expect(await store.getMemory("nobody")).toBeNull();

    await store.setMemory("alice", {
      userId: "alice",
      role: "admin",
      preferences: { theme: "dark" },
      recentInteractions: ["hello"],
    });

    expect(await store.getMemory("alice")).toEqual({
      userId: "alice",
      role: "admin",
      preferences: { theme: "dark" },
      recentInteractions: ["hello"],
    });
  });

  it("retains only the most recent interactions, oldest first", async () => {
    const store = newStore();
    for (let i = 0; i < MAX_INTERACTIONS + 5; i++) {
      await store.appendInteraction("alice", `question ${i}`);
    }

    const memory = await store.getMemory("alice");
    expect(memory?.recentInteractions).toHaveLength(MAX_INTERACTIONS);
    // The window slides: the earliest questions are gone, the latest is last.
    expect(memory?.recentInteractions[0]).toBe("question 5");
    expect(memory?.recentInteractions.at(-1)).toBe(`question ${MAX_INTERACTIONS + 4}`);
  });

  it("isolates users and clears a single user completely", async () => {
    const store = newStore();
    await store.appendInteraction("alice", "alice question");
    await store.appendInteraction("bob", "bob question");

    await store.clearMemory("alice");

    expect(await store.getMemory("alice")).toBeNull();
    // Clearing one user must not disturb another's record.
    expect((await store.getMemory("bob"))?.recentInteractions).toEqual(["bob question"]);
  });

  it("treats a corrupt record as absent instead of throwing", async () => {
    const kv = new InMemoryKVStore();
    await kv.set("alice", "profile", "{ this is not json");

    const store = new MemoryStore(kv);
    expect(await store.getMemory("alice")).toBeNull();

    // And the next append recovers rather than propagating the corruption.
    await store.appendInteraction("alice", "fresh start");
    expect((await store.getMemory("alice"))?.recentInteractions).toEqual(["fresh start"]);
  });

  it("loses no interaction when turns from one user overlap", async () => {
    // get-then-set is a lost-update race: both turns read the same list and the
    // second write discards the first one's entry. The loss is silent, which is
    // what makes it worth a dedicated test.
    const store = newStore();
    const summaries = Array.from({ length: MAX_INTERACTIONS }, (_, i) => `turn ${i}`);

    await Promise.all(summaries.map((summary) => store.appendInteraction("alice", summary)));

    const recorded = (await store.getMemory("alice"))?.recentInteractions ?? [];
    expect(recorded).toHaveLength(summaries.length);
    expect([...recorded].sort()).toEqual([...summaries].sort());
  });

  it("keeps the window bounded even under concurrent appends", async () => {
    const store = newStore();
    const total = MAX_INTERACTIONS * 3;

    await Promise.all(
      Array.from({ length: total }, (_, i) => store.appendInteraction("alice", `turn ${i}`)),
    );

    expect((await store.getMemory("alice"))?.recentInteractions).toHaveLength(MAX_INTERACTIONS);
  });

  it("does not let one failed mutation wedge later updates for the same key", async () => {
    const kv = new InMemoryKVStore();

    await expect(
      kv.update("alice", "profile", () => {
        throw new Error("mutation failed");
      }),
    ).rejects.toThrow(/mutation failed/);

    // The per-key chain has to survive a rejection, or memory stops recording.
    await kv.update("alice", "profile", () => "recovered");
    expect(await kv.get("alice", "profile")).toBe("recovered");
  });

  it("expires a record with a TTL and reports it as absent", async () => {
    const kv = new InMemoryKVStore();
    await kv.set("alice", "profile", "value", -1);
    expect(await kv.get("alice", "profile")).toBeNull();

    // An expired record must look absent to a mutation too, not be appended to.
    await kv.update("alice", "profile", (current) => {
      expect(current).toBeNull();
      return "rebuilt";
    });
    expect(await kv.get("alice", "profile")).toBe("rebuilt");
  });
});

describe("PostgresKVStore", () => {
  const store = new PostgresKVStore();

  it("treats an expired row as absent when reading", async () => {
    responses = [[]];
    expect(await store.get("alice", "profile")).toBeNull();

    // The TTL must be enforced in the query, not left to the caller to check.
    expect(queries[0].sql).toMatch(/expires_at IS NULL OR expires_at > NOW\(\)/);
    expect(queries[0].values).toEqual(["alice", "profile"]);
  });

  it("returns the stored value when the row is live", async () => {
    responses = [[{ value: '{"userId":"alice"}' }]];
    expect(await store.get("alice", "profile")).toBe('{"userId":"alice"}');
  });

  it("upserts on write so a second save does not fail on the primary key", async () => {
    await store.set("alice", "profile", "value");

    expect(queries[0].sql).toMatch(/INSERT INTO user_memory_kv/);
    expect(queries[0].sql).toMatch(/ON CONFLICT \(user_id, key\) DO UPDATE/);
  });

  it("scopes deletion to one user and key", async () => {
    await store.delete("alice", "profile");

    expect(queries[0].sql).toMatch(/DELETE FROM user_memory_kv/);
    expect(queries[0].sql).toMatch(/WHERE user_id = \$1 AND key = \$2/);
    expect(queries[0].values).toEqual(["alice", "profile"]);
  });

  it("takes a transaction-scoped advisory lock before reading, then upserts", async () => {
    responses = [[], [{ value: "previous" }], []];

    const seen: (string | null)[] = [];
    await store.update("alice", "profile", (current) => {
      seen.push(current);
      return "next";
    });

    const [lock, read, write] = queries;
    // SELECT ... FOR UPDATE cannot lock a row that does not exist yet, which is
    // exactly the first-interaction case, so an advisory lock is used instead.
    expect(lock.sql).toMatch(/pg_advisory_xact_lock/);
    // A NUL separator would be rejected by Postgres as invalid UTF-8.
    expect(String(lock.values[1])).not.toContain("\u0000");
    expect(String(lock.values[1])).toContain("alice");

    expect(read.sql).toMatch(/SELECT value FROM user_memory_kv/);
    expect(seen).toEqual(["previous"]);

    expect(write.sql).toMatch(/ON CONFLICT \(user_id, key\) DO UPDATE/);
    expect(write.values).toEqual(["alice", "profile", "next"]);
  });

  it("presents an absent row to the mutation as null", async () => {
    responses = [[], [], []];

    await store.update("bob", "profile", (current) => {
      expect(current).toBeNull();
      return "created";
    });

    expect(queries[2].values).toEqual(["bob", "profile", "created"]);
  });
});

describe("createKVStore backend selection", () => {
  it("uses Postgres when a database is configured", () => {
    expect(
      createKVStore({ DATABASE_URL: "postgresql://ai:secret@localhost:5432/ai_platform" }),
    ).toBeInstanceOf(PostgresKVStore);
  });

  it("falls back to the in-process store and warns that memory is not durable", () => {
    // Silently using a volatile store is the problem: memory appears to work in
    // development and then evaporates on every deploy, which looks like a bug in
    // the memory logic rather than a missing environment variable.
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      expect(createKVStore({})).toBeInstanceOf(InMemoryKVStore);
      expect(consoleWarn).toHaveBeenCalledTimes(1);
      expect(consoleWarn.mock.calls[0][0]).toMatch(/lost on restart/);
    } finally {
      consoleWarn.mockRestore();
    }
  });

  it("treats an empty DATABASE_URL as unset", () => {
    // docker compose passes through "" for a variable missing from .env; an empty
    // connection string would otherwise send every query to a pool that cannot
    // connect, turning a config gap into a runtime outage.
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      expect(createKVStore({ DATABASE_URL: "" })).toBeInstanceOf(InMemoryKVStore);
    } finally {
      consoleWarn.mockRestore();
    }
  });

  it("reads process.env when no environment is passed", () => {
    // The production call site passes no argument, so the default parameter is
    // the path that actually runs in the container.
    const original = process.env.DATABASE_URL;
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      process.env.DATABASE_URL = "postgresql://ai:secret@localhost:5432/ai_platform";
      expect(createKVStore()).toBeInstanceOf(PostgresKVStore);

      delete process.env.DATABASE_URL;
      expect(createKVStore()).toBeInstanceOf(InMemoryKVStore);
    } finally {
      consoleWarn.mockRestore();
      if (original === undefined) delete process.env.DATABASE_URL;
      else process.env.DATABASE_URL = original;
    }
  });
});
