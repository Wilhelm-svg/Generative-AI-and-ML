/**
 * Per-user conversational memory.
 *
 * Backed by the `user_memory_kv` table in production and by an in-process map
 * when no DATABASE_URL is configured. The store is keyed by (user_id, key) so
 * that a user's records are addressable and deletable as a unit — which is what
 * makes an erasure request tractable.
 */

import type { UserMemory } from "./types.js";

/** Interactions retained per user. */
export const MAX_INTERACTIONS = 10;

const MEMORY_KEY = "profile";

export interface KVStore {
  get(userId: string, key: string): Promise<string | null>;
  set(userId: string, key: string, value: string, ttlSeconds?: number): Promise<void>;
  delete(userId: string, key: string): Promise<void>;
}

// ── In-memory store (tests, and local runs without a database) ────────────

export class InMemoryKVStore implements KVStore {
  private readonly entries = new Map<string, { value: string; expiresAt: number | null }>();

  private static compositeKey(userId: string, key: string): string {
    return `${userId}\u0000${key}`;
  }

  async get(userId: string, key: string): Promise<string | null> {
    const entry = this.entries.get(InMemoryKVStore.compositeKey(userId, key));
    if (!entry) return null;
    if (entry.expiresAt !== null && entry.expiresAt <= Date.now()) {
      this.entries.delete(InMemoryKVStore.compositeKey(userId, key));
      return null;
    }
    return entry.value;
  }

  async set(userId: string, key: string, value: string, ttlSeconds?: number): Promise<void> {
    this.entries.set(InMemoryKVStore.compositeKey(userId, key), {
      value,
      expiresAt: ttlSeconds === undefined ? null : Date.now() + ttlSeconds * 1000,
    });
  }

  async delete(userId: string, key: string): Promise<void> {
    this.entries.delete(InMemoryKVStore.compositeKey(userId, key));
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
    const row = result.rows[0];
    return row ? (row.value as string) : null;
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
    const raw = await this.kv.get(userId, MEMORY_KEY);
    if (raw === null) return null;
    try {
      return JSON.parse(raw) as UserMemory;
    } catch {
      // A corrupt record should not take the request down; treat it as absent.
      console.warn(`[memory] Discarding unparsable memory record for user ${userId}`);
      return null;
    }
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
   */
  async appendInteraction(
    userId: string,
    summary: string,
    role = "user",
    maxInteractions = MAX_INTERACTIONS,
  ): Promise<void> {
    const existing = await this.getMemory(userId);
    const memory: UserMemory = existing ?? {
      userId,
      role,
      preferences: {},
      recentInteractions: [],
    };

    const interactions = [...memory.recentInteractions, summary].slice(-maxInteractions);
    await this.setMemory(userId, { ...memory, recentInteractions: interactions });
  }
}
