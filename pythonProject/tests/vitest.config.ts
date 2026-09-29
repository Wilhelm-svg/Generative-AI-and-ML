import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["*.test.ts"],
    // These tests drive live services over HTTP, including two real model
    // calls. Sequential, with a generous timeout: running them concurrently
    // would have them competing for the same per-user rate-limit bucket.
    fileParallelism: false,
    testTimeout: 30_000,
    hookTimeout: 30_000,
  },
});
