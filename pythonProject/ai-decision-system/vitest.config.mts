// `.mts`, not `.ts`. This service compiles to CommonJS (`"module": "CommonJS"` in
// tsconfig.json) and so cannot declare `"type": "module"` in its package.json, which
// means a `.ts` config is loaded as CommonJS and vitest 5 warns that the ESM syntax
// here will stop working. The explicit `.mts` extension resolves it without changing
// how the service itself is built.
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    globals: false,
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
  resolve: {
    // Allow TypeScript files to be imported with .js extension (Node ESM style)
    extensions: [".ts", ".js"],
  },
});
