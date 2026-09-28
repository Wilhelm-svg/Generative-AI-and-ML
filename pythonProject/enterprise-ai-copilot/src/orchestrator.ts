/**
 * Chat orchestration: memory → routing → (tool | RAG) → memory update.
 *
 * Retrieval failures are not swallowed. Returning "nothing found" when the
 * database is unreachable makes an outage look like an empty corpus, which is
 * the single most misleading thing this service could do; a genuine failure
 * surfaces as 503 instead.
 */

import type { ObservabilityContext } from "../../shared/observability.js";
import type { TokenPayload } from "./auth.js";
import type { Embedder } from "./embeddings.js";
import { HttpError } from "./errors.js";
import type { MemoryStore } from "./memory.js";
import { executeToolCall, type UserPermissions } from "./tools.js";
import { DEFAULT_TOP_K, hybridRetrieve } from "./vectordb.js";
import type { ChatRequest, ChatResponse, Citation, RetrievedChunk, ToolName } from "./types.js";

/** Returned when retrieval finds nothing, instead of inventing an answer. */
export const NO_CONTEXT_ANSWER =
  "I don't have any indexed documents that cover that. Ingest the relevant document and ask again.";

export interface GenerationResult {
  content: string;
  tokensIn: number;
  tokensOut: number;
  model: string;
}

export interface OrchestratorDeps {
  memoryStore: MemoryStore;
  embedder: Embedder;
  /** Injected so the orchestrator can be tested without a live model. */
  generate(systemPrompt: string, userPrompt: string): Promise<GenerationResult>;
  systemPrompt: string;
  topK?: number;
}

/**
 * Identities a caller may read documents as: themselves, their role, and the
 * shared bucket. Ingestion writes these same values into `permissions`.
 */
export function principalsFor(token: TokenPayload): string[] {
  return [token.userId, token.role, "default"];
}

// ── Tool routing ──────────────────────────────────────────────────────────

type ToolIntent = { tool: ToolName; params: Record<string, unknown> } | null;

const EMAIL_IN_TEXT = /\b([^\s@]+@[^\s@]+\.[a-z]{2,})\b/i;

/**
 * Keyword routing to a tool.
 *
 * Deliberately conservative: an email request without a parseable recipient
 * falls through to RAG rather than failing, and the caller's phrasing is never
 * treated as a tool call unless an explicit trigger is present.
 */
export function detectToolIntent(message: string): ToolIntent {
  const lower = message.toLowerCase();

  const wantsEmail =
    lower.includes("send email") || lower.includes("email to") || lower.includes("send an email");
  if (wantsEmail) {
    const recipient = message.match(EMAIL_IN_TEXT)?.[1];
    if (!recipient) return null;

    const subject = message.match(/(?:about|subject:|re:)\s+([^,.\n]+)/i)?.[1]?.trim();
    return {
      tool: "send_email",
      params: {
        to: recipient,
        subject: subject ?? "Message from AI Copilot",
        body: `${message}\n\n— Sent via the Enterprise AI Copilot`,
      },
    };
  }

  const wantsRecord =
    lower.includes("write record") ||
    lower.includes("save to database") ||
    lower.includes("store this");
  if (wantsRecord) {
    return { tool: "write_db_record", params: { content: message } };
  }

  return null;
}

// ── Prompt assembly ───────────────────────────────────────────────────────

function buildPrompt(message: string, chunks: RetrievedChunk[], memoryContext: string): string {
  const context = chunks
    .map((chunk, index) => `[${index + 1}] (${chunk.documentName}) ${chunk.text}`)
    .join("\n\n");

  return [
    memoryContext ? `Context about this user:\n${memoryContext}` : "",
    `Numbered document excerpts:\n${context}`,
    `Question: ${message}`,
    "Answer using only the excerpts above and cite them by their numbers.",
  ]
    .filter(Boolean)
    .join("\n\n");
}

// ── Orchestration ─────────────────────────────────────────────────────────

export async function handleChat(
  request: ChatRequest,
  deps: OrchestratorDeps,
  token: TokenPayload,
  observability?: ObservabilityContext,
): Promise<ChatResponse> {
  const permissions: UserPermissions = {
    userId: token.userId,
    allowedTools: token.allowedTools,
  };

  const memory = await deps.memoryStore.getMemory(token.userId);
  const memoryContext = memory
    ? `Role: ${memory.role}. Recent questions: ${memory.recentInteractions.slice(-5).join("; ")}`
    : "";

  const response = await route(request, deps, token, permissions, memoryContext, observability);

  // Record the turn after answering, so a generation failure is not remembered
  // as though it had been handled.
  await deps.memoryStore.appendInteraction(token.userId, request.message, token.role);

  return response;
}

async function route(
  request: ChatRequest,
  deps: OrchestratorDeps,
  token: TokenPayload,
  permissions: UserPermissions,
  memoryContext: string,
  observability?: ObservabilityContext,
): Promise<ChatResponse> {
  const intent = detectToolIntent(request.message);

  if (intent) {
    const toolResult = await executeToolCall(
      { tool: intent.tool, params: intent.params, userId: token.userId },
      permissions,
    );
    return { answer: toolResult.message, citations: [], toolResult };
  }

  let chunks: RetrievedChunk[];
  try {
    chunks = await hybridRetrieve(
      request.message,
      principalsFor(token),
      deps.embedder,
      deps.topK ?? DEFAULT_TOP_K,
    );
  } catch (error) {
    throw new HttpError(
      503,
      "retrieval_unavailable",
      `Document retrieval failed: ${(error as Error).message}`,
    );
  }

  if (chunks.length === 0) {
    return { answer: NO_CONTEXT_ANSWER, citations: [], contexts: [] };
  }

  const generation = await deps.generate(
    deps.systemPrompt,
    buildPrompt(request.message, chunks, memoryContext),
  );

  // Usage is reported to the wrapping observability span rather than logged
  // separately, so request_logs holds exactly one row per request.
  observability?.setUsage({
    tokensIn: generation.tokensIn,
    tokensOut: generation.tokensOut,
    model: generation.model,
  });

  const citations: Citation[] = chunks.map((chunk) => ({
    documentName: chunk.documentName,
    chunkId: chunk.id,
    chunkIndex: chunk.chunkIndex,
  }));

  return {
    answer: generation.content,
    citations,
    contexts: chunks.map((chunk) => chunk.text),
  };
}
