import js from "@eslint/js";
import tseslint from "typescript-eslint";

export default tseslint.config(
  // `coverage/` holds generated report assets, `scripts/` is plain Node tooling,
  // `dist/` is build output, and the root config files are not part of any
  // tsconfig project. `src/engine.ts` is excluded because it is *generated* by
  // train_model.py — see the note below.
  //
  // This file is `.mjs`, not `.js`. The service manifest declares
  // `"type": "commonjs"` — it has to, because the compiled output is CommonJS
  // and the container resolves the module system from the nearest package.json
  // — which made ESLint load this config as CommonJS and die on the `import`
  // below with "Cannot use import statement outside a module". The explicit
  // extension states the module system per file instead of inheriting it.
  { ignores: ["dist/**", "node_modules/**", "coverage/**", "scripts/**", "*.js", "*.mjs"] },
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
      // A dropped promise here means a prediction that was never stored or a
      // ledger row that was never written, with no error anywhere.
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
    /**
     * `src/engine.ts` is generated output.
     *
     * train_model.py writes it with `open(ENGINE_TS_PATH, "w")`, so anything
     * the linter would have a developer change here is overwritten by the next
     * training run. The formatting rules are relaxed rather than the file being
     * ignored outright, because it is still type-checked and still compiled —
     * a generated file that does not compile is a broken build, and that part
     * must stay enforced.
     */
    files: ["src/engine.ts"],
    rules: {
      "@typescript-eslint/explicit-function-return-type": "off",
    },
  },
  {
    /**
     * The in-memory store implements an async interface with nothing to await.
     *
     * `PredictionStore` returns promises because the Postgres implementation
     * must, and both implementations have to satisfy one interface — that
     * shared contract is the point, and it is what caught the two stores having
     * already drifted apart. Rewriting these as `Promise.resolve(...)` to
     * satisfy the rule would make the file harder to read in exchange for
     * nothing.
     */
    files: ["src/store.ts"],
    rules: {
      "@typescript-eslint/require-await": "off",
    },
  },
  {
    files: ["src/**/*.test.ts", "vitest.config.mts", "vitest.integration.config.mts"],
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
     * These rules earn their place in `src/` and are noise in test doubles. A
     * stub returns `any` by construction, and asserting a non-Error rejection
     * is how that path gets covered at all.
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
    },
  },
);
