/**
 * Service entrypoint: validate configuration, wire dependencies, serve, shut down
 * cleanly.
 *
 * Everything is constructed here and injected, so no module reaches for a global.
 * The previous version read `GROQ_API_KEY` and `RESEND_API_KEY` at module load time
 * inside `extractors.ts` and `email.ts`, which made configuration depend on import
 * order and the pipelines impossible to exercise without the real environment.
 */

import { closeDb, initDb } from "../../shared/db.js";
import { createExtractor, DEFAULT_MODEL } from "./groq.js";
import { PgJobStore } from "./pgJobStore.js";
import { Processor } from "./processor.js";
import { createQueue } from "./redisQueue.js";
import { createAutomationServer } from "./server.js";
import { webhookSecretProblem } from "./webhook.js";

const PROJECT = "ai-automation-system";
const PORT = Number(process.env.PORT ?? 4001);
/**
 * Whole-shutdown budget. It was 15s, which is longer than Docker's default
 * `stop_grace_period` of 10s, so the compose stack's SIGKILL always arrived first
 * and this timer never fired. 8s fits inside that default. Aborting the in-flight
 * attempts takes a database write each, so the drain needs a fraction of it, and
 * the rest is left for closing the server and the pool.
 */
const SHUTDOWN_GRACE_MS = 8_000;
const DRAIN_BUDGET_MS = SHUTDOWN_GRACE_MS - 2_000;

/**
 * Configuration without which the service cannot do its job at all. It exits
 * rather than starting up and failing every request, which is far harder to
 * diagnose from the outside.
 */
const REQUIRED_ENV = ["GROQ_API_KEY", "DATABASE_URL"] as const;

function loadConfig(): { groqApiKey: string } {
  const missing = REQUIRED_ENV.filter((name) => !process.env[name]);
  if (missing.length > 0) {
    console.error(
      `[${PROJECT}] Missing required environment variables: ${missing.join(", ")}. See .env.example.`,
    );
    process.exit(1);
  }

  if (!process.env.JWT_SECRET) {
    console.warn(
      `[${PROJECT}] JWT_SECRET is not set — an ephemeral signing key will be used, so issued ` +
        `tokens will not survive a restart and replicas will not accept each other's. ` +
        `Generate one with:\n` +
        `  node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"`,
    );
  }
  if (!process.env.RESEND_API_KEY || !process.env.EMAIL_RECIPIENT) {
    console.warn(
      `[${PROJECT}] RESEND_API_KEY or EMAIL_RECIPIENT is not set — the email pipeline will ` +
        `classify messages but send no auto-reply.`,
    );
  }
  if (!process.env.TICKET_WEBHOOK_URL) {
    console.warn(
      `[${PROJECT}] TICKET_WEBHOOK_URL is not set — tickets are categorised but not routed.`,
    );
  } else {
    // Unsigned webhooks are refused, not sent, so this is an error and not a hint:
    // every ticket would be categorised and none routed.
    const problem = webhookSecretProblem(process.env.WEBHOOK_SECRET);
    if (problem) {
      console.error(
        `[${PROJECT}] TICKET_WEBHOOK_URL is set but ${problem} — the routing webhook will be ` +
          `refused, not sent unsigned. Generate a secret with:\n` +
          `  node -e "console.log('whsec_' + require('crypto').randomBytes(32).toString('base64'))"`,
      );
    }
  }

  return { groqApiKey: process.env.GROQ_API_KEY as string };
}

async function main(): Promise<void> {
  const { groqApiKey } = loadConfig();

  await initDb();

  const store = new PgJobStore();
  const { queue, kind } = createQueue();
  const extract = createExtractor(groqApiKey);

  const processor = new Processor(store, queue, { extract });
  const server = createAutomationServer({ store, queue, queueKind: kind, model: DEFAULT_MODEL });

  // Started after initDb, so the worker cannot poll a pool that does not exist.
  processor.start();

  // Anything enqueued before this process existed, or abandoned by a previous one,
  // is recovered on boot rather than waiting for the first sweep interval.
  const recovered = await processor.sweep();
  if (recovered > 0) console.info(`[${PROJECT}] re-queued ${recovered} stalled job(s) on startup`);

  server.listen(PORT, () => {
    console.info(`[${PROJECT}] listening on port ${PORT}`);
    console.info(`[${PROJECT}] extraction model: ${DEFAULT_MODEL}`);
    console.info(`[${PROJECT}] queue: ${kind}`);
  });

  /**
   * Stop accepting connections, abort the jobs in flight and hand them back to the
   * queue, then release the pool. A job can run for 60s and the process is not given
   * that long, so waiting for it just meant being killed mid-job with the row left in
   * `processing` until the sweep found it.
   */
  let shuttingDown = false;
  const shutdown = (signal: string): void => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.info(`[${PROJECT}] ${signal} received, shutting down`);

    const force = setTimeout(() => {
      console.error(`[${PROJECT}] shutdown timed out after ${SHUTDOWN_GRACE_MS}ms, exiting`);
      process.exit(1);
    }, SHUTDOWN_GRACE_MS);
    force.unref();

    // Stops accepting connections. The worker is stopped alongside rather than after
    // it: the server only closes once every keep-alive connection ends, and the
    // in-flight jobs must be aborted now, not when that happens.
    const serverClosed = new Promise<void>((resolve) => server.close(() => resolve()));
    server.closeIdleConnections();

    void (async () => {
      try {
        await processor.stop(DRAIN_BUDGET_MS);
        await serverClosed;
      } finally {
        await closeDb().catch(() => undefined);
        process.exit(0);
      }
    })();
  };

  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));
}

main().catch((error: unknown) => {
  console.error(`[${PROJECT}] Failed to start:`, error);
  process.exit(1);
});
