/**
 * Per-user conversational memory.
 *
 * Backed by the `user_memory_kv` table in production and by an in-process map
 * when no DATABASE_URL is configured. The store is keyed by (user_id, key) so
 * that a user's records are addressable and deletable as a unit — which is what
 * makes an erasure request tractable.
 */

import type { Role } from "../../shared/security.js";
import type { UserMemory } from "./types.js";

/** Interactions retained per user. */
export const MAX_INTERACTIONS = 10;

const MEMORY_KEY = "profile";

/**
 * Namespace for this service's advisory locks. Postgres advisory locks share one
 * global space per cluster, so a namespace keeps them from colliding with
 * another service that happens to hash a key to the same value.
 */
const ADVISORY_LOCK_NAMESPACE = 0x2716;

export interface KVStore {
  get(userId: string, key: string): Promise<string | null>;
  set(userId: string, key: string, value: string, ttlSeconds?: number): Promise<void>;
  delete(userId: string, key: string): Promise<void>;
  /**
   * Atomically read a key, transform it, and write the result back.
   *
   * This exists because `get` then `set` is a lost-update race: two concurrent
   * turns from the same user both read the same interaction list and the second
   * write discards the first one's entry. Memory silently loses turns, which is
   * close to impossible to diagnose from the outside. Implementations must make
   * the read and the write atomic with respect to each other.
   */
  update(userId: string, key: string, mutate: (current: string | null) => string): Promise<void>;
}

// ── In-memory store (tests, and local runs without a database) ────────────

export class InMemoryKVStore implements KVStore {
  private readonly entries = new Map<string, { value: string; expiresAt: number | null }>();
  /** Tail of the in-flight `update` chain, per composite key. */
  private readonly locks = new Map<string, Promise<void>>();

  private static compositeKey(userId: string, key: string): string {
    return `${userId}\u0000${key}`;
  }

  // These three are synchronous Map operations behind the async KVStore
  // interface. `Promise.resolve` rather than `async` keeps it visible that no
  // I/O happens here — only the Postgres implementation actually awaits.
  get(userId: string, key: string): Promise<string | null> {
    const entry = this.entries.get(InMemoryKVStore.compositeKey(userId, key));
    if (!entry) return Promise.resolve(null);
    if (entry.expiresAt !== null && entry.expiresAt <= Date.now()) {
      this.entries.delete(InMemoryKVStore.compositeKey(userId, key));
      return Promise.resolve(null);
    }
    return Promise.resolve(entry.value);
  }

  set(userId: string, key: string, value: string, ttlSeconds?: number): Promise<void> {
    this.entries.set(InMemoryKVStore.compositeKey(userId, key), {
      value,
      expiresAt: ttlSeconds === undefined ? null : Date.now() + ttlSeconds * 1000,
    });
    return Promise.resolve();
  }

  delete(userId: string, key: string): Promise<void> {
    this.entries.delete(InMemoryKVStore.compositeKey(userId, key));
    return Promise.resolve();
  }

  /**
   * Serialised through a per-key promise chain.
   *
   * JavaScript is single-threaded, but the `await` inside a read-modify-write
   * still yields, so two overlapping callers can interleave and one update is
   * lost. Chaining makes each operation run to completion before the next
   * starts.
   */
  async update(
    userId: string,
    key: string,
    mutate: (current: string | null) => string,
  ): Promise<void> {
    const composite = InMemoryKVStore.compositeKey(userId, key);
    const previous = this.locks.get(composite) ?? Promise.resolve();

    const run = previous.then(async () => {
      const current = await this.get(userId, key);
      await this.set(userId, key, mutate(current));
    });

    // The chain must survive a failed mutation, otherwise one rejection wedges
    // every later update for this key.
    const tail = run.catch(() => undefined);
    this.locks.set(composite, tail);

    try {
      await run;
    } finally {
      // Only the last writer clears the entry, so the map does not grow without
      // bound while a queue is still draining.
      if (this.locks.get(composite) === tail) this.locks.delete(composite);
    }
  }
}

// ── PostgreSQL store ──────────────────────────────────────────────────────

export class PostgresKVStore implements KVStore {
  async get(userId: string, key: string): Promise<string | null> {
    const { getDbAsync } = await import("../../shared/db.js");
    const db = await getDbAsync();
    const result = await db.query(
      `SELECT value FROM user_memory_kv
       WHERE user_id = $1 AND key = $2 AND (expires_at IS NULL OR expires_at > NOW())`,
      [userId, key],
    );
    const [row] = result.rows as { value: string }[];
    return row ? row.value : null;
  }

  async set(userId: string, key: string, value: string, ttlSeconds?: number): Promise<void> {
    const { getDbAsync } = await import("../../shared/db.js");
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO user_memory_kv (user_id, key, value, expires_at, updated_at)
       VALUES ($1, $2, $3, CASE WHEN $4::int IS NULL THEN NULL ELSE NOW() + ($4::int * INTERVAL '1 second') END, NOW())
       ON CONFLICT (user_id, key) DO UPDATE
         SET value = EXCLUDED.value,
             expires_at = EXCLUDED.expires_at,
             updated_at = NOW()`,
      [userId, key, value, ttlSeconds ?? null],
    );
  }

  async delete(userId: string, key: string): Promise<void> {
    const { getDbAsync } = await import("../../shared/db.js");
    const db = await getDbAsync();
    await db.query(`DELETE FROM user_memory_kv WHERE user_id = $1 AND key = $2`, [userId, key]);
  }

  /**
   * Read-modify-write serialised by a transaction-scoped advisory lock.
   *
   * `SELECT ... FOR UPDATE` is the usual tool, but it can only lock a row that
   * already exists, and the first interaction for a user is exactly the case
   * where it does not. An advisory lock keyed on (user_id, key) covers the
   * create and the update path identically, is held cluster-wide so it works
   * across replicas, and is released automatically on commit or rollback.
   *
   * Hash collisions between distinct keys are possible and harmless: two
   * unrelated keys would serialise against each other, costing a little
   * concurrency but never correctness.
   */
  async update(
    userId: string,
    key: string,
    mutate: (current: string | null) => string,
  ): Promise<void> {
    const { transaction } = await import("../../shared/db.js");
    await transaction(async (client) => {
      await client.query(`SELECT pg_advisory_xact_lock($1, hashtext($2))`, [
        ADVISORY_LOCK_NAMESPACE,
        // Unit Separator rather than NUL: Postgres rejects 0x00 in a text value.
        `${userId}\u001f${key}`,
      ]);

      const existing = await client.query(
        `SELECT value FROM user_memory_kv
         WHERE user_id = $1 AND key = $2 AND (expires_at IS NULL OR expires_at > NOW())`,
        [userId, key],
      );
      const row = existing.rows[0] as { value: string } | undefined;

      await client.query(
        `INSERT INTO user_memory_kv (user_id, key, value, expires_at, updated_at)
         VALUES ($1, $2, $3, NULL, NOW())
         ON CONFLICT (user_id, key) DO UPDATE
           SET value = EXCLUDED.value,
               expires_at = NULL,
               updated_at = NOW()`,
        [userId, key, mutate(row ? row.value : null)],
      );
    });
  }
}

/** Pick a backend from the environment. */
export function createKVStore(env: NodeJS.ProcessEnv = process.env): KVStore {
  if (env.DATABASE_URL) return new PostgresKVStore();
  console.warn(
    "[memory] DATABASE_URL is not set — using an in-process store; memory is lost on restart.",
  );
  return new InMemoryKVStore();
}

// ── Memory store ──────────────────────────────────────────────────────────

export class MemoryStore {
  constructor(private readonly kv: KVStore) {}

  async getMemory(userId: string): Promise<UserMemory | null> {
    // A corrupt record must not take the request down; it is treated as absent.
    return MemoryStore.parse(await this.kv.get(userId, MEMORY_KEY), userId);
  }

  async setMemory(userId: string, memory: UserMemory): Promise<void> {
    await this.kv.set(userId, MEMORY_KEY, JSON.stringify(memory));
  }

  async clearMemory(userId: string): Promise<void> {
    await this.kv.delete(userId, MEMORY_KEY);
  }

  /**
   * Append an interaction summary, retaining only the most recent
   * `maxInteractions`. Creates the record if the user has no memory yet.
   *
   * Goes through the store's atomic `update` rather than get-then-set, so two
   * concurrent turns from the same user cannot overwrite each other's entry.
   */
  async appendInteraction(
    userId: string,
    summary: string,
    role: Role = "user",
    maxInteractions = MAX_INTERACTIONS,
  ): Promise<void> {
    await this.kv.update(userId, MEMORY_KEY, (raw) => {
      const existing = MemoryStore.parse(raw, userId);
      const memory: UserMemory = existing ?? {
        userId,
        role,
        preferences: {},
        recentInteractions: [],
      };

      const interactions = [...memory.recentInteractions, summary].slice(-maxInteractions);
      return JSON.stringify({ ...memory, recentInteractions: interactions });
    });
  }

  /** Decode a stored record, treating a corrupt one as absent. */
  private static parse(raw: string | null, userId: string): UserMemory | null {
    if (raw === null) return null;
    try {
      return JSON.parse(raw) as UserMemory;
    } catch {
      console.warn(`[memory] Discarding unparsable memory record for user ${userId}`);
      return null;
    }
  }
}
