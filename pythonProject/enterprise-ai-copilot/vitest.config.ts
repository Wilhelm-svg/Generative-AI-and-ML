import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
    env: {
      // The service refuses to start without a signing secret, so the suite
      // supplies a fixed test key rather than exercising a bypass mode.
      JWT_SECRET: "test-secret-do-not-use-outside-tests",
      // Keep record-writing tools inside the throwaway test directory.
      COPILOT_RECORD_FILE: "test-output/records.json",
    },
  },
});
