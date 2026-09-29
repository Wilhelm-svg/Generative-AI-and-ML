/**
 * Shared PostgreSQL connection pool (pgvector-enabled)
 */

import pg from "pg";

const { Pool } = pg;

let pool: pg.Pool | null = null;

/**
 * Row shape returned by every query in this codebase.
 *
 * `pg` types rows as `any`, which silently disables type checking at the point
 * where untrusted external data enters the process — the worst possible place
 * to lose it. Callers get `unknown` fields and must convert explicitly.
 */
export type Row = Record<string, unknown>;

function createPool(): pg.Pool {
  const url = process.env.DATABASE_URL;
  if (!url) throw new Error("DATABASE_URL environment variable not set");

  const p = new Pool({
    connectionString: url,
    max: 10,
    idleTimeoutMillis: 60_000,
    connectionTimeoutMillis: 10_000,
    // Keep connections alive to avoid "connection terminated unexpectedly"
    keepAlive: true,
    keepAliveInitialDelayMillis: 10_000,
    /**
     * Server-side ceilings on how long a single statement may run.
     *
     * Without these, one pathological query holds its pool connection for as
     * long as Postgres is willing to work on it. With `max: 10`, ten such
     * queries exhaust the pool and every subsequent request fails to acquire a
     * connection — an outage caused by slowness rather than by an error, which
     * is considerably harder to read from the outside. The vector and keyword
     * legs of retrieval are the realistic candidates, since both scan an index
     * whose size grows with the corpus.
     *
     * `statement_timeout` bounds execution; `idle_in_transaction_session_timeout`
     * bounds a transaction left open by a client that stopped making progress,
     * which would otherwise hold its locks indefinitely.
     */
    statement_timeout: Number(process.env.PG_STATEMENT_TIMEOUT_MS ?? 15_000),
    idle_in_transaction_session_timeout: 30_000,
  });
  p.on("error", (err: Error) => {
    console.error("[db] Pool error (will reconnect):", err.message);
  });
  return p;
}

export function getDb(): pg.Pool {
  if (!pool) {
    throw new Error("Database not initialized. Call initDb() first.");
  }
  return pool;
}

/**
 * Returns a Promise rather than being `async` because pool creation is
 * synchronous, but the call signature stays awaitable so callers do not need to
 * know that — and so the pool could later become genuinely asynchronous without
 * a breaking change.
 */
export function getDbAsync(): Promise<pg.Pool> {
  pool ??= createPool();
  return Promise.resolve(pool);
}

export async function initDb(): Promise<void> {
  if (!pool) {
    pool = createPool();
    // Test the connection on startup
    try {
      await pool.query("SELECT 1");
      console.log("[db] PostgreSQL connected successfully");
    } catch (e) {
      console.warn("[db] Initial connection test failed:", (e as Error).message);
      // Don't throw — pool will retry on next query
    }
  }
}

export async function closeDb(): Promise<void> {
  if (pool) {
    await pool.end();
    pool = null;
  }
}

/**
 * Execute a function within a database transaction.
 * If the function succeeds, the transaction is committed.
 * If the function throws, the transaction is rolled back.
 */
export async function transaction<T>(
  fn: (client: {
    query: (text: string, values?: unknown[]) => Promise<{ rows: Record<string, unknown>[] }>;
  }) => Promise<T>,
): Promise<T> {
  const db = await getDbAsync();
  const client = await db.connect();

  try {
    await client.query("BEGIN");
    const result = await fn(client);
    await client.query("COMMIT");
    client.release();
    return result;
  } catch (error) {
    /**
     * Two things have to happen here that the obvious version gets wrong.
     *
     * First, ROLLBACK is itself a query against a connection that may be exactly
     * what just failed, so it can throw. Awaiting it unguarded replaces the
     * original error — the one that says what actually went wrong — with a
     * rollback error, and the real cause never reaches the caller.
     *
     * Second, a connection whose ROLLBACK failed may still be inside an aborted
     * transaction. Releasing it normally returns it to the pool, where the next
     * request picks it up and every statement fails with "current transaction is
     * aborted" until the connection happens to be recycled. Passing the error to
     * `release` tells pg to destroy the connection instead of reusing it, which
     * trades one reconnect for not poisoning the pool.
     */
    let rollbackFailed = false;
    try {
      await client.query("ROLLBACK");
    } catch (rollbackError) {
      rollbackFailed = true;
      console.error(
        "[db] ROLLBACK failed; discarding the connection rather than returning it to the pool:",
        (rollbackError as Error).message,
      );
    }
    client.release(rollbackFailed ? (error as Error) : undefined);
    throw error;
  }
}
