import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
    env: {
      // The service refuses to start without a signing secret, so the suite
      // supplies a fixed test key rather than exercising a bypass mode.
      JWT_SECRET: "test-secret-do-not-use-outside-tests",
      /**
       * Pin the Prompt Guard classifier off.
       *
       * It enables itself whenever GROQ_API_KEY is present — correct for a
       * running service, a trap for a test suite, because CI exports that key as
       * a secret. Without this line every `securityCheck` in the suite would make
       * a live HTTP call: slow, non-deterministic, billable, and behaving
       * differently in CI than locally, which is the fastest way to make a test
       * suite untrustworthy. Its real accuracy is measured by
       * `npm run injection-eval` in shared/.
       */
      PROMPT_GUARD_ENABLED: "false",
      // Extraction must never reach a live model from a unit test. The suite
      // injects a fake completion function instead.
      GROQ_API_KEY: "",
      // No auto-reply and no outbound routing from unit tests.
      RESEND_API_KEY: "",
      TICKET_WEBHOOK_URL: "",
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
        // The entrypoint starts a server and a worker loop on import, so
        // importing it in a test would bind a port and poll a queue. Its wiring
        // is covered by the smoke script against the real container.
        "src/index.ts",
      ],
      /**
       * Set just under the measured numbers rather than at a round aspirational
       * figure. A threshold above what the suite achieves fails the build for
       * everyone until someone lowers it; one far below never fires.
       *
       * Measured on vitest 5 with 165 tests: 97.2 statements / 86.6 branches /
       * 94.7 functions / 98.1 lines.
       *
       * Each floor sits roughly a point below its measurement. That margin is the
       * point: a gate set flush against the current number fails the moment anyone
       * adds a guard clause with an unreachable else, and a build that goes red for
       * bookkeeping reasons is a build people learn to override.
       *
       * Branches is deliberately the loosest of the four. V8's AST-aware remapping
       * attributes some branches differently depending on which worker loaded a
       * module first — two runs of an unchanged suite can disagree by half a point,
       * and a gate with no headroom fails intermittently, which teaches everyone to
       * ignore a red build.
       *
       * What is left uncovered is deliberate rather than a backlog:
       *
       * - `server.ts` — the `request.on("error")` handler, which exists so an
       *   aborted upload rejects its read promise rather than leaving it pending
       *   forever. Modern Node emits "aborted" rather than "error" for a client
       *   disconnect, so reaching it means injecting a fault into the stream.
       * - `pgJobStore.ts` — the unowned `listAllJobs`/`recoverStalledJobs` variants
       *   already covered by the integration suite against the real schema, which
       *   is the test that actually matters for SQL.
       * - `groq.ts` and `extractors.ts` — a handful of `??` fallbacks unreachable
       *   given their callers' validation.
       *
       * Tests that reached those would assert against mocks of Node internals,
       * which tests the mock rather than the service.
       */
      thresholds: {
        statements: 96,
        branches: 85,
        functions: 93,
        lines: 97,
      },
    },
  },
});
