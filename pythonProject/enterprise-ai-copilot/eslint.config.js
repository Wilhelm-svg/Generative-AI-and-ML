import js from "@eslint/js";
import tseslint from "typescript-eslint";

export default tseslint.config(
  // `coverage/` holds generated report assets, `scripts/` is plain Node tooling,
  // and the root `*.js` config files are not part of any tsconfig project.
  { ignores: ["dist/**", "node_modules/**", "coverage/**", "scripts/**", "*.js"] },
  js.configs.recommended,
  ...tseslint.configs.recommendedTypeChecked,
  {
    languageOptions: {
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
    rules: {
      // Unused variables are a bug signal, but an underscore prefix is the
      // conventional way to say "deliberately ignored".
      "@typescript-eslint/no-unused-vars": [
        "error",
        { argsIgnorePattern: "^_", varsIgnorePattern: "^_" },
      ],
      // Floating promises are how background work silently disappears.
      "@typescript-eslint/no-floating-promises": "error",
      "@typescript-eslint/no-misused-promises": "error",
      "@typescript-eslint/explicit-function-return-type": [
        "warn",
        { allowExpressions: true, allowTypedFunctionExpressions: true },
      ],
      eqeqeq: ["error", "always", { null: "ignore" }],
      "no-console": "off", // structured stdout logging is the intended transport
    },
  },
  {
    files: ["src/**/*.test.ts", "tests/**/*.ts", "vitest.config.ts", "vitest.integration.config.ts"],
    languageOptions: {
      parserOptions: {
        // Test files are excluded from tsconfig.json (they must not be emitted
        // by the build), so the project service cannot resolve them. Point the
        // parser at the config that does include them.
        projectService: false,
        project: ["./tsconfig.test.json"],
        tsconfigRootDir: import.meta.dirname,
      },
    },
    /**
     * These rules earn their place in `src/` and are noise in test doubles.
     *
     * A fake embedder is `async () => vector` with nothing to await; a mocked
     * module returns `any` by construction; asserting a rejection with a bare
     * string is how the "non-Error rejection" path gets covered at all.
     * Silencing them per line would bury the tests in pragmas without making
     * anything safer.
     */
    rules: {
      "@typescript-eslint/no-non-null-assertion": "off",
      "@typescript-eslint/no-unsafe-member-access": "off",
      "@typescript-eslint/no-unsafe-assignment": "off",
      "@typescript-eslint/no-unsafe-argument": "off",
      "@typescript-eslint/no-unsafe-return": "off",
      "@typescript-eslint/no-unsafe-call": "off",
      "@typescript-eslint/no-unnecessary-type-assertion": "off",
      "@typescript-eslint/no-base-to-string": "off",
      "@typescript-eslint/require-await": "off",
      // Deliberate: exercises how the orchestrator handles a non-Error rejection.
      "@typescript-eslint/prefer-promise-reject-errors": "off",
    },
  },
);
