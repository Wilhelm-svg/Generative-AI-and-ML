import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["*.test.ts"],
    env: {
      /**
       * Pin the classifier off for unit tests.
       *
       * `isPromptGuardEnabled()` turns the Prompt Guard layer on whenever
       * GROQ_API_KEY is present, which is the right default for a running
       * service and a trap for a test suite: CI exports GROQ_API_KEY as a
       * secret, so without this every `securityCheck` in the suite would make a
       * live HTTP call. The suite would be slow, non-deterministic, dependent on
       * a third party's availability, billable, and — worst — it would behave
       * differently in CI than on a developer's machine, which is the failure
       * mode that erodes trust in a test suite fastest.
       *
       * The classifier's own behaviour is covered by injecting a scorer, and its
       * real accuracy is measured separately by `npm run injection-eval`.
       */
      PROMPT_GUARD_ENABLED: "false",
    },
  },
});
