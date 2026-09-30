import { defineConfig } from "vitest/config";

/**
 * Integration suite. Kept separate from `npm test` so the unit suite stays
 * dependency-free and fast, while these run against a real Postgres instance.
 *
 * This service needs the separation more than its siblings do: every one of its
 * database statements was wrong against the shipped schema — inserting into
 * `pipeline_type`, `input_text` and `input_json` on a table whose columns are
 * `pipeline`, `payload`, `error_msg` — and the entire unit suite passed anyway,
 * because it mocked the database. Only a test that runs the real SQL against
 * infra/postgres/init.sql can catch that.
 */
export default defineConfig({
  test: {
    environment: "node",
    include: ["tests/integration/**/*.test.ts"],
    // Shared database state, so no parallel files.
    fileParallelism: false,
    testTimeout: 30_000,
    hookTimeout: 30_000,
  },
});
