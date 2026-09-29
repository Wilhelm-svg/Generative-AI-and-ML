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
       * suite untrustworthy. The layer's logic is covered by injecting a scorer;
       * its real accuracy is measured by `npm run injection-eval` in shared/.
       */
      PROMPT_GUARD_ENABLED: "false",
      /**
       * Pin the search provider to its keyless default for the same reason.
       *
       * `search.ts` picks Tavily whenever TAVILY_API_KEY is truthy, and CI
       * exports it as a secret. The test named "falls back to DuckDuckGo with no
       * key" asserts the keyless path, so in CI it would have depended on test
       * ordering: the suite clears the variable in `afterEach`, so whether that
       * test saw a key at all depended on whether a Tavily test happened to run
       * before it. An empty value is falsy, which makes the keyless path the
       * deterministic default everywhere.
       */
      TAVILY_API_KEY: "",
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
        // The entrypoint starts a server on import, so importing it in a test
        // would bind a port and exit the process. Its wiring is covered by the
        // smoke test against the real container instead.
        "src/index.ts",
      ],
      /**
       * Set just under the measured numbers rather than at a round aspirational
       * figure. A threshold above what the suite achieves fails the build for
       * everyone until someone lowers it; one far below never fires.
       *
       * Measured on vitest 5 with 179 tests: 98.1 statements / 94.6 branches /
       * 98.0 functions / 99.2 lines.
       *
       * Not comparable to the pre-vitest-5 figures (97.9 / 89.3 / 100 / 97.9).
       * vitest 4 switched V8 coverage to AST-aware remapping, which counts
       * branches and functions differently — notably it now sees function
       * expressions the old mapping folded into their parent.
       *
       * What is left uncovered is deliberate, not a backlog:
       *
       * - `server.ts:152` — the `request.on("error")` handler. It exists so an
       *   aborted upload rejects the read promise rather than leaving it pending
       *   forever. Modern Node emits "aborted" rather than "error" for a client
       *   disconnect, so reaching it means injecting a fault into the stream.
       * - `calculator.ts:83` — the non-number result guard, unreachable while the
       *   expression alphabet excludes letters. Rather than contrive an input,
       *   tools.test.ts fuzzes the permitted alphabet and asserts no input can
       *   ever return a non-number, so the branch is *verified* unreachable.
       * - `httpApi.ts:332` — the already-connected socket path, which only occurs
       *   on a pooled keep-alive connection.
       *
       * Tests that reach those would assert against mocks of Node internals,
       * which tests the mock rather than the service.
       */
      thresholds: {
        statements: 98,
        branches: 94,
        functions: 97,
        lines: 99,
      },
    },
  },
});
