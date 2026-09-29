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
    coverage: {
      provider: "v8",
      reporter: ["text", "html", "lcov"],
      reportsDirectory: "coverage",
      include: ["src/**/*.ts"],
      exclude: [
        "src/**/*.test.ts",
        // Pure type declarations: nothing to execute.
        "src/types.ts",
        // The entrypoint calls main() on import, so importing it in a test would
        // start a server and exit the process. Its wiring is exercised by the
        // integration suite and by running the container instead.
        "src/index.ts",
      ],
      /**
       * Thresholds are set just under the measured numbers rather than at a
       * round aspirational figure. A threshold above what the suite achieves
       * fails the build for everyone until someone lowers it, and a threshold
       * far below it never fires — either way it stops being a signal. Raise
       * these as coverage improves.
       */
      thresholds: {
        statements: 93,
        branches: 89,
        functions: 98,
        lines: 93,
      },
    },
  },
});
