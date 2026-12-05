/**
 * PostgreSQL-backed job store.
 *
 * Every statement here is written against `infra/postgres/init.sql` and verified
 * by the integration suite, because the previous version was not. It inserted
 * into `pipeline_type`, `input_text` and `input_json`, and updated `error` and
 * `updated_at` — none of which exist. The real columns are `pipeline`, `payload`,
 * `error_msg`, `started_at` and `completed_at`, and `job_id` is a `TEXT NOT NULL`
 * with no default, so the insert could not have supplied it either. Every
 * database operation in this service failed, `/jobs` answered 500, and the whole
 * unit suite passed regardless because it mocked the pool.
 *
 * Two behaviours are worth reading the SQL for:
 *
 *   - `claimNextJob` moves a job to `processing` with a single atomic statement
 *     using `FOR UPDATE SKIP LOCKED`. The queue hands out a job id, but the id is
 *     only a hint; the database decides who owns the work. That is what makes it
 *     safe to run more than one worker, and it is what recovers a job whose
 *     worker died between dequeue and completion.
 *   - `attempts` is incremented on claim rather than on failure, so a job that
 *     crashes a worker mid-run still counts its attempt and cannot be retried
 *     forever.
 */

import { getDbAsync, type Row } from "../../shared/db.js";
import type { Job, JobStatus, PipelineType, StructuredOutput } from "./types.js";

/** Attempts before a job is parked as permanently failed. */
export const MAX_ATTEMPTS = 3;

/** Columns selected everywhere, named explicitly rather than with `*`. */
const COLUMNS = `job_id, user_id, pipeline, payload, status, result, error_msg,
                 attempts, created_at, started_at, completed_at`;

export interface CreateJobInput {
  userId: string;
  pipeline: PipelineType;
  inputText?: string;
  inputJson?: unknown;
}

export class PgJobStore {
  async createJob(input: CreateJobInput): Promise<Job> {
    const db = await getDbAsync();
    // The payload column is a single jsonb document rather than two nullable
    // columns, which is what the schema actually provides and means a future
    // pipeline can carry a different input shape without a migration.
    const payload = {
      ...(input.inputText === undefined ? {} : { input_text: input.inputText }),
      ...(input.inputJson === undefined ? {} : { input_json: input.inputJson }),
    };

    const result = await db.query(
      `INSERT INTO jobs (job_id, user_id, pipeline, payload, status)
       VALUES (gen_random_uuid()::text, $1, $2, $3::jsonb, 'pending')
       RETURNING ${COLUMNS}`,
      [input.userId, input.pipeline, JSON.stringify(payload)],
    );
    return mapRow(result.rows[0] as Row);
  }

  /**
   * Fetch a job, optionally constrained to one owner.
   *
   * `userId` is not optional by accident: the HTTP layer always passes it, and a
   * caller that omitted it would silently read across tenants. Only the worker,
   * which has no caller identity, reads without it.
   */
  async getJob(jobId: string, userId?: string): Promise<Job | undefined> {
    const db = await getDbAsync();
    const result =
      userId === undefined
        ? await db.query(`SELECT ${COLUMNS} FROM jobs WHERE job_id = $1`, [jobId])
        : await db.query(`SELECT ${COLUMNS} FROM jobs WHERE job_id = $1 AND user_id = $2`, [
            jobId,
            userId,
          ]);
    return result.rows[0] ? mapRow(result.rows[0] as Row) : undefined;
  }

  /**
   * Atomically take ownership of a pending job and mark it processing.
   *
   * `SKIP LOCKED` is the point: two workers racing for the same row do not block
   * each other, the second simply gets nothing and moves on. Without it, a second
   * worker either waits on the row lock or — as the previous design did, by
   * reading then writing in two statements — processes the same job twice and
   * bills the model twice for it.
   */
  async claimJob(jobId: string): Promise<Job | undefined> {
    const db = await getDbAsync();
    /**
     * `status = 'pending'` only — not `IN ('pending', 'processing')`.
     *
     * Allowing a claim on a job already `processing` defeats the guarantee this
     * method exists to provide: `SKIP LOCKED` only skips rows another transaction
     * holds *at that instant*, so once the first claim commits, a second claim
     * finds a `processing` row, matches it, and runs the same job again — billing
     * the model twice. The integration suite caught exactly that.
     *
     * A job genuinely abandoned by a dead worker is not re-claimed here. It is
     * returned to `pending` by `recoverStalledJobs`, which is deliberately the
     * single path back into the queue, because it is the only one that can tell
     * "still running" from "the worker is gone".
     */
    const result = await db.query(
      `UPDATE jobs SET status = 'processing',
                       attempts = attempts + 1,
                       started_at = NOW(),
                       run_after = NULL
       WHERE job_id = (
         SELECT job_id FROM jobs
         WHERE job_id = $1 AND status = 'pending'
           AND (run_after IS NULL OR run_after <= NOW())
         FOR UPDATE SKIP LOCKED
       )
       RETURNING ${COLUMNS}`,
      [jobId],
    );
    return result.rows[0] ? mapRow(result.rows[0] as Row) : undefined;
  }

  /**
   * Record a successful result and stamp completion.
   *
   * Only a `processing` job is updated. A worker whose claim was taken over by the
   * stalled-job sweep would otherwise overwrite the new owner's result; it gets
   * `undefined` back instead, the same as a job that does not exist.
   */
  async completeJob(jobId: string, result: StructuredOutput): Promise<Job | undefined> {
    const db = await getDbAsync();
    const updated = await db.query(
      `UPDATE jobs SET status = 'completed',
                       result = $2::jsonb,
                       error_msg = NULL,
                       completed_at = NOW()
       WHERE job_id = $1 AND status = 'processing'
       RETURNING ${COLUMNS}`,
      [jobId, JSON.stringify(result)],
    );
    return updated.rows[0] ? mapRow(updated.rows[0] as Row) : undefined;
  }

  /**
   * Record a failure.
   *
   * `retryable` decides whether the job goes back to `pending` for another worker
   * or is parked as `failed`. The previous implementation had no concept of this:
   * a job that failed once was terminal, so a transient provider 503 destroyed
   * work that would have succeeded a second later.
   *
   * `error_msg` is assigned, not COALESCEd. The old statement used
   * `COALESCE($4, error)`, which meant a message could be set but never cleared —
   * so a job that failed and later succeeded on retry kept its stale error text.
   *
   * `retryAfterMs` is the backoff before the retry may be claimed. It is stored as
   * `run_after`, which `claimJob` and the sweep both respect, so the delay survives
   * a restart. A job that is parked as failed has no `run_after`.
   *
   * As with `completeJob`, only a `processing` job is updated; `undefined` means
   * this worker no longer owns the job.
   */
  async failJob(
    jobId: string,
    reason: string,
    options: { retryable: boolean; retryAfterMs?: number },
  ): Promise<Job | undefined> {
    const db = await getDbAsync();
    const status: JobStatus = options.retryable ? "pending" : "failed";
    // Bounded to a day so a hostile or buggy `Retry-After` cannot overflow `::int`
    // or park a job indefinitely.
    const delayMs = Math.min(Math.max(0, Math.floor(options.retryAfterMs ?? 0)), 86_400_000);
    const updated = await db.query(
      `UPDATE jobs SET status = CASE WHEN attempts >= $3 THEN 'failed' ELSE $2 END,
                       error_msg = $4,
                       completed_at = CASE WHEN attempts >= $3 OR $2 = 'failed'
                                           THEN NOW() ELSE NULL END,
                       run_after = CASE WHEN attempts < $3 AND $2 = 'pending'
                                        THEN NOW() + ($5::int * INTERVAL '1 millisecond')
                                        ELSE NULL END
       WHERE job_id = $1 AND status = 'processing'
       RETURNING ${COLUMNS}`,
      [jobId, status, MAX_ATTEMPTS, reason.slice(0, 2000), delayMs],
    );
    return updated.rows[0] ? mapRow(updated.rows[0] as Row) : undefined;
  }

  /** A caller's own jobs, most recent first. */
  async listJobs(userId: string, limit = 20): Promise<Job[]> {
    const db = await getDbAsync();
    const result = await db.query(
      `SELECT ${COLUMNS} FROM jobs WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2`,
      [userId, bounded(limit)],
    );
    return (result.rows as Row[]).map(mapRow);
  }

  /** Every recent job, for the admin telemetry endpoint. */
  async listAllJobs(limit = 50): Promise<Job[]> {
    const db = await getDbAsync();
    const result = await db.query(`SELECT ${COLUMNS} FROM jobs ORDER BY created_at DESC LIMIT $1`, [
      bounded(limit),
    ]);
    return (result.rows as Row[]).map(mapRow);
  }

  /**
   * Jobs left in `processing` by a worker that died, and pending work that was
   * enqueued but whose queue entry was lost — a Redis flush, or an in-memory
   * queue that did not survive a restart.
   *
   * Without this the database is the durable store in name only: the row says
   * `processing` forever and nothing ever looks at it again.
   */
  async recoverStalledJobs(olderThanMs: number): Promise<Job[]> {
    const db = await getDbAsync();
    const threshold = Math.max(1000, Math.floor(olderThanMs));

    // A worker that died during its final attempt has `attempts = MAX_ATTEMPTS`,
    // so the requeue below can never match it. Left alone it stays `processing`
    // forever; it is parked as failed instead.
    await db.query(
      `UPDATE jobs SET status = 'failed',
                       error_msg = 'worker lost during final attempt',
                       completed_at = NOW()
       WHERE status = 'processing'
         AND attempts >= $2
         AND started_at < NOW() - ($1::int * INTERVAL '1 millisecond')`,
      [threshold, MAX_ATTEMPTS],
    );

    // Pending rows whose queue entry was lost. Read before the requeue below so
    // a row it has just returned to `pending` is not reported twice. The row is
    // not changed: `claimJob` is idempotent, so a duplicate queue entry is safe.
    // `created_at` stands in for a job that has never been claimed. A retry still
    // waiting out its backoff is not lost, so it is skipped until `run_after`
    // passes, and staleness is then measured from `run_after`, not from the
    // failed attempt's `started_at`.
    const lost = await db.query(
      `SELECT ${COLUMNS} FROM jobs
       WHERE status = 'pending'
         AND (run_after IS NULL OR run_after <= NOW())
         AND COALESCE(run_after, started_at, created_at)
             < NOW() - ($1::int * INTERVAL '1 millisecond')`,
      [threshold],
    );

    const result = await db.query(
      `UPDATE jobs SET status = 'pending'
       WHERE status = 'processing'
         AND attempts < $2
         AND started_at < NOW() - ($1::int * INTERVAL '1 millisecond')
       RETURNING ${COLUMNS}`,
      [threshold, MAX_ATTEMPTS],
    );
    return [...(lost.rows as Row[]), ...(result.rows as Row[])].map(mapRow);
  }

  /** Counts by status, for /status. */
  async countByStatus(): Promise<Record<JobStatus, number>> {
    const db = await getDbAsync();
    const result = await db.query(
      `SELECT status, COUNT(*)::int AS count FROM jobs GROUP BY status`,
    );
    const counts: Record<JobStatus, number> = {
      pending: 0,
      processing: 0,
      completed: 0,
      failed: 0,
    };
    for (const row of result.rows as Row[]) {
      const status = String(row.status) as JobStatus;
      if (status in counts) counts[status] = Number(row.count);
    }
    return counts;
  }
}

/** Keep a caller-supplied limit inside sane bounds. */
function bounded(limit: number): number {
  return Number.isInteger(limit) && limit > 0 ? Math.min(limit, 200) : 20;
}

/**
 * Map a row to a `Job`.
 *
 * `created_at` is read through a helper rather than cast straight to `Date`. The
 * previous version did `row.created_at as Date` and called `.toISOString()` on
 * it, which throws if the driver hands back a string — which it does depending on
 * the column type and parser configuration.
 */
function mapRow(row: Row): Job {
  const payload = (row.payload ?? {}) as { input_text?: string; input_json?: unknown };
  return {
    job_id: String(row.job_id),
    user_id: String(row.user_id),
    pipeline_type: row.pipeline as PipelineType,
    status: row.status as JobStatus,
    attempts: Number(row.attempts ?? 0),
    created_at: asIsoString(row.created_at),
    started_at: row.started_at == null ? undefined : asIsoString(row.started_at),
    completed_at: row.completed_at == null ? undefined : asIsoString(row.completed_at),
    input_text: payload.input_text,
    input_json: payload.input_json,
    result: (row.result ?? undefined) as StructuredOutput | undefined,
    error: (row.error_msg ?? undefined) as string | undefined,
  };
}

function asIsoString(value: unknown): string {
  if (value instanceof Date) return value.toISOString();
  // A string from the driver is already a timestamp; re-parse so the shape is
  // uniform rather than sometimes ISO and sometimes Postgres' own format.
  const parsed = new Date(String(value));
  return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toISOString();
}
