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
      /**
       * Pin the Prompt Guard classifier off.
       *
       * It enables itself whenever GROQ_API_KEY is present — correct for a
       * running service, a trap for a test suite, because CI exports that key as
       * a secret. Without this line every `securityCheck` in the suite would make
       * a live HTTP call: slow, non-deterministic, billable, and behaving
       * differently in CI than locally, which is the fastest way to make a test
       * suite untrustworthy. The layer's logic is covered by injecting a scorer;
       * its real accuracy is measured by `npm run injection-eval` in shared/.
       */
      PROMPT_GUARD_ENABLED: "false",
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
       * Thresholds are set just under the measured numbers rather than at a round
       * aspirational figure. A threshold above what the suite achieves fails the
       * build for everyone until someone lowers it, and one far below it never
       * fires — either way it stops being a signal.
       *
       * Measured on vitest 5 with 228 tests: 98.7 statements / 92.5 branches /
       * 97.5 functions / 99.6 lines.
       *
       * Not comparable to the pre-vitest-5 figures (94.3 / 90.2 / 99.1 / 94.3).
       * vitest 4 switched V8 coverage to AST-aware remapping, which counts
       * branches and functions differently — notably it now sees function
       * expressions the old mapping folded into their parent.
       *
       * What is left uncovered is deliberate, not a backlog. The remaining lines
       * are `server.ts:167` (the `request.on("error")` handler, which exists so an
       * aborted upload rejects the read promise instead of leaving it pending
       * forever — modern Node emits "aborted" rather than "error" for a client
       * disconnect, so reaching it needs a fault injected into the stream itself),
       * `server.ts:460` (ingest blocked by the rate limiter, which the limiter's
       * own tests cover directly), and `vectordb.ts:153` plus a handful of `??`
       * fallbacks that are unreachable given their callers' validation. Adding
       * tests that reach those would mean asserting against mocks of Node
       * internals, which tests the mock rather than the service.
       */
      /**
       * Branches sits at 91 against a measured 92.1 rather than at 92. Two
       * consecutive runs of an unchanged suite reported 92.51 and 92.10, because
       * V8's AST-aware remapping attributes some branches differently depending
       * on which worker loaded a module first. A gate with 0.1 of headroom fails
       * intermittently, and an intermittently red build teaches everyone to
       * ignore it — which costs more than the 1.1 points buy.
       */
      thresholds: {
        statements: 98,
        branches: 91,
        functions: 97,
        lines: 99,
      },
    },
  },
});
