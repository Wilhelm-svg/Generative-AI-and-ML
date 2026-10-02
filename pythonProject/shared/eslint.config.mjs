import js from "@eslint/js";
import tseslint from "typescript-eslint";

/**
 * ESLint configuration for the shared library.
 *
 * This file did not exist. `package.json` has declared `"lint": "eslint ."`
 * since the workspace was created, and `.github/workflows/ci.yml` runs
 * `npm run lint --workspace=shared` as the first step of its `test-shared`
 * job — but ESLint 9 resolves a flat config from the working directory
 * upwards, there was none here and none at `pythonProject/`, so the command
 * exited 2 with "couldn't find an eslint.config file" on every run. The
 * `test-shared` job was therefore red for the entire life of the workflow,
 * and the four services' own configs made that easy to miss: each of them
 * has one, so `npm run lint --workspace=<service>` worked everywhere a
 * developer was likely to look.
 *
 * It matters more here than it would in a service. This directory is where
 * the rate limiter, the RBAC table, the injection screen and the request
 * ledger live, so it is the one package whose defects are inherited by all
 * five. `no-floating-promises` in particular is the rule that catches a
 * limiter check or a ledger write whose promise was dropped — a failure that
 * is invisible at runtime because the request still answers 200.
 *
 * The rules mirror the services' configs deliberately. A shared library held
 * to a looser standard than its callers is the wrong way round.
 */
export default tseslint.config(
  // `dist/` is build output, `scripts/` is plain Node tooling outside any
  // tsconfig project, `fixtures/` is data, and this file is itself not part of
  // the project it configures.
  { ignores: ["dist/**", "node_modules/**", "scripts/**", "fixtures/**", "*.js", "*.mjs"] },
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
      "@typescript-eslint/no-unused-vars": [
        "error",
        { argsIgnorePattern: "^_", varsIgnorePattern: "^_" },
      ],
      // The reason this config exists at all: a dropped promise in here is a
      // rate-limit check that never ran or a security event that was never
      // recorded, and the request succeeds either way.
      "@typescript-eslint/no-floating-promises": "error",
      "@typescript-eslint/no-misused-promises": "error",
      eqeqeq: ["error", "always", { null: "ignore" }],
      "no-console": "off", // structured stdout logging is the intended transport
    },
  },
  {
    files: ["*.test.ts", "vitest.config.ts"],
    rules: {
      "@typescript-eslint/no-non-null-assertion": "off",
      "@typescript-eslint/no-unsafe-member-access": "off",
      "@typescript-eslint/no-unsafe-assignment": "off",
      "@typescript-eslint/no-unsafe-argument": "off",
      "@typescript-eslint/no-unsafe-return": "off",
      "@typescript-eslint/no-unsafe-call": "off",
      "@typescript-eslint/require-await": "off",
    },
  },
);
