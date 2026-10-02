/**
 * Entry point.
 *
 * ── TWO FIXES HERE ──────────────────────────────────────────────────────────
 *
 * 1. The database initialisation failure was swallowed:
 *
 *      await initDb().catch(e => console.warn('[db] Init failed (no DB?):', e));
 *
 *    So a process that could not reach Postgres printed a warning and then
 *    served traffic. Combined with the store selection — which picks the
 *    Postgres store whenever `DATABASE_URL` is set — that meant the service
 *    came up "successfully" and then answered 500 on every `/predict`. A
 *    dependency this service cannot work without should stop it starting, where
 *    an orchestrator will notice, rather than surface one request at a time.
 *
 * 2. Required variables are checked with their values trimmed. `DATABASE_URL=`
 *    in a compose file sets the variable to the empty string rather than
 *    leaving it absent, and a bare presence check treats that as configured.
 *    The multimodal service was taken down by the same mistake in reverse, so
 *    it is worth being explicit about here.
 */

import { createServer } from "./server.js";
import { initDb } from "../../shared/db.js";
import { MODEL_VERSION } from "./engine.js";

const PORT = Number(process.env.PORT ?? 4000);

/** Variables the service cannot run without, blank treated as absent. */
function missingEnv(): string[] {
  return ["DATABASE_URL"].filter((name) => (process.env[name] ?? "").trim().length === 0);
}

async function main(): Promise<void> {
  const missing = missingEnv();
  if (missing.length > 0) {
    console.error(
      `[ai-decision-system] FATAL: missing required environment variables: ${missing.join(", ")}. ` +
        `Set them and restart.`,
    );
    process.exit(1);
  }

  // Not caught. If the schema cannot be reached the service cannot do its job,
  // and failing to start is the loud version of that.
  await initDb();

  const server = createServer();
  server.listen(PORT, () => {
    console.log(`[ai-decision-system] listening on http://localhost:${PORT}`);
    console.log(`[ai-decision-system] model ${MODEL_VERSION}`);
  });

  // Close the listener on a termination signal so in-flight requests finish and
  // the port is released, instead of the container being killed mid-write.
  for (const signal of ["SIGTERM", "SIGINT"] as const) {
    process.on(signal, () => {
      console.log(`[ai-decision-system] ${signal} received, shutting down`);
      server.close(() => process.exit(0));
    });
  }
}

main().catch((error: unknown) => {
  console.error("[ai-decision-system] FATAL:", error);
  process.exit(1);
});
