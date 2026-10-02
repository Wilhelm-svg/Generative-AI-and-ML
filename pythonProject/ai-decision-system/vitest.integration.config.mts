/**
 * Integration tests: the only layer that can catch SQL which does not match the
 * shipped schema.
 *
 * Separate from the unit config because these need a live PostgreSQL with
 * `infra/postgres/init.sql` applied, and because mixing them in would make
 * `npm test` depend on a database — at which point developers stop running it.
 *
 *   docker compose up -d postgres        # from pythonProject/
 *   DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
 *     npm run test:integration --workspace=ai-decision-system
 *
 * This service needed them more than any of its siblings: every statement in
 * `pgStore.ts` named columns that do not exist, and the file that called itself
 * `integration.test.ts` constructed an in-memory store and never opened a
 * connection.
 */
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    globals: false,
    environment: "node",
    include: ["src/**/*.integration.test.ts"],
    // One database, shared state: parallel files would interleave writes and
    // make the aggregate assertions flap.
    fileParallelism: false,
    // A cold pool plus schema round-trips is slower than an in-process stub.
    testTimeout: 30_000,
    hookTimeout: 30_000,
  },
  resolve: {
    extensions: [".ts", ".js"],
  },
});
