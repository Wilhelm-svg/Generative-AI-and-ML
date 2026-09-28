/**
 * Service entrypoint: validate configuration, wire dependencies, serve, shut down cleanly.
 */

import { closeDb, initDb } from "../../shared/db.js";
import { evaluateRAG, saveEvalResult } from "../../shared/evaluation.js";
import { CircuitOpenError, modelForTier, resolvePrompt } from "../../shared/llmops.js";
import { createEmbedder } from "./embeddings.js";
import { HttpError } from "./errors.js";
import { DEFAULT_MODEL, GroqApiError, groqChat } from "./groq.js";
import { createKVStore, MemoryStore } from "./memory.js";
import { createCopilotServer, type ServerDeps } from "./server.js";

const PROJECT = "enterprise-ai-copilot";
const PORT = Number(process.env.PORT ?? 4002);

const DEFAULT_SYSTEM_PROMPT =
  "You are an enterprise AI assistant. Answer the question using only the provided " +
  "document excerpts and cite them by number. If the excerpts do not contain the " +
  "answer, say so plainly rather than guessing.";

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
      `[${PROJECT}] JWT_SECRET is not set — an ephemeral signing key will be used, so ` +
        `issued tokens will not survive a restart. Generate one with:\n` +
        `  node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"`,
    );
  }
  if (!process.env.RESEND_API_KEY) {
    console.warn(`[${PROJECT}] RESEND_API_KEY is not set — the send_email tool will refuse calls.`);
  }
  if (!process.env.EMBEDDINGS_BASE_URL) {
    console.warn(
      `[${PROJECT}] EMBEDDINGS_BASE_URL is not set — using the local lexical embedder. ` +
        `Retrieval will match on wording rather than meaning; configure an ` +
        `OpenAI-compatible embeddings endpoint for semantic search.`,
    );
  }

  return { groqApiKey: process.env.GROQ_API_KEY as string };
}

async function main(): Promise<void> {
  const { groqApiKey } = loadConfig();

  await initDb();

  const embedder = createEmbedder();
  const model = DEFAULT_MODEL;

  // The prompt actually in use is versioned in Postgres, so a change is
  // recorded rather than only living in this file.
  const prompt = await resolvePrompt(PROJECT, "rag-system", DEFAULT_SYSTEM_PROMPT, model);

  const evaluationModel = modelForTier("fast");

  /**
   * Translate model-provider failures into honest HTTP statuses.
   *
   * A generic 500 hides whether the caller should retry, back off, or whether
   * an operator needs to fix a credential — so each case gets its own status
   * and code.
   */
  const generate: ServerDeps["generate"] = async (systemPrompt, userPrompt) => {
    try {
      return await groqChat(systemPrompt, userPrompt, groqApiKey, { model });
    } catch (error) {
      if (error instanceof CircuitOpenError) {
        throw new HttpError(
          503,
          "llm_circuit_open",
          `Language model temporarily unavailable; retry in ~${error.retryInSeconds}s`,
        );
      }
      if (error instanceof GroqApiError) {
        if (error.status === 401 || error.status === 403) {
          // A rejected key is an operator problem, not a client one.
          console.error(`[${PROJECT}] Groq rejected the API key: ${error.message}`);
          throw new HttpError(500, "llm_misconfigured", "Language model credentials are not valid");
        }
        if (error.status === 429) {
          throw new HttpError(
            429,
            "llm_rate_limited",
            "Language model rate limit reached; retry shortly",
          );
        }
        throw new HttpError(
          503,
          "llm_unavailable",
          `Language model request failed: ${error.message}`,
        );
      }
      throw error;
    }
  };

  const deps: ServerDeps = {
    memoryStore: new MemoryStore(createKVStore()),
    embedder,
    model,
    systemPrompt: prompt.content,
    generate,
    evaluateResponse: ({ question, answer, contexts }) => {
      // Detached on purpose: quality scoring costs a second model call and must
      // not sit in the user's latency path.
      void (async () => {
        try {
          const result = await evaluateRAG(question, answer, contexts.join("\n\n"), groqApiKey);
          await saveEvalResult(PROJECT, "rag", question, answer, result);
        } catch (error) {
          console.error("[eval] Background evaluation failed:", (error as Error).message);
        }
      })();
    },
  };

  const server = createCopilotServer(deps);

  server.listen(PORT, () => {
    console.info(`[${PROJECT}] listening on port ${PORT}`);
    console.info(`[${PROJECT}] generation model: ${model}`);
    console.info(`[${PROJECT}] evaluation model: ${evaluationModel}`);
    console.info(`[${PROJECT}] embeddings: ${embedder.name} (${embedder.dimensions}d)`);
    console.info(`[${PROJECT}] prompt: rag-system v${prompt.version}`);
  });

  const shutdown = (signal: string): void => {
    console.info(`[${PROJECT}] ${signal} received, shutting down`);
    server.close(() => {
      void closeDb().finally(() => process.exit(0));
    });
    // Do not wait forever for in-flight connections to drain.
    setTimeout(() => process.exit(1), 10_000).unref();
  };

  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));
}

main().catch((error: unknown) => {
  console.error(`[${PROJECT}] Failed to start:`, error);
  process.exit(1);
});
