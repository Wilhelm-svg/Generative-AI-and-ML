import { defineConfig } from "vitest/config";

/**
 * Integration suite. Kept separate from `npm test` so the unit suite stays
 * dependency-free and fast, while these run against a real Postgres instance
 * (locally and in CI).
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
