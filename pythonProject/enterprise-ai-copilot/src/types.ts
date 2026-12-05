import type { Role } from "../../shared/security.js";

// ─── Chat ─────────────────────────────────────────────────────────────────

export interface ChatRequest {
  message: string;
}

export interface Citation {
  documentName: string;
  chunkId: string;
  chunkIndex: number;
}

/** One retrieved chunk, as shown to an admin so retrieval can be scored directly. */
export interface RetrievedRef {
  /** `null` only if the retrieval layer did not supply a document id. */
  documentId: string | null;
  documentName: string;
  chunkId: string;
  chunkIndex: number;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  toolResult?: ToolResult;
  /**
   * True when the service declined because retrieval found nothing (the
   * NO_CONTEXT_ANSWER path). Absent for tool calls. An answer that cites nothing
   * is not a refusal: the model still wrote it, from excerpts it was shown.
   */
  refused?: boolean;
  /** Evidence the answer is judged against; used by the asynchronous evaluation pass. */
  contexts?: string[];
  /** Every chunk retrieved, in rank order. Only ever returned to an admin. */
  retrieved?: RetrievedRef[];
}

// ─── Ingestion and retrieval ──────────────────────────────────────────────

export interface IngestRequest {
  fileBuffer: Buffer;
  /** Determines the parser; must end in .pdf, .txt or .md. */
  fileName: string;
  /** Identities permitted to retrieve this document (user IDs, roles, "default"). */
  permissions: string[];
}

export interface DocumentChunk {
  id: string;
  documentName: string;
  chunkIndex: number;
  text: string;
  permissions: string[];
}

export interface RetrievedChunk extends DocumentChunk {
  /** Parent document, so retrieval can be scored per document rather than per name. */
  documentId?: string;
  /** Reciprocal Rank Fusion score; higher is more relevant. */
  score: number;
}

// ─── Tools ────────────────────────────────────────────────────────────────

export const TOOL_NAMES = ["send_email", "write_db_record"] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

export interface ToolCall {
  tool: ToolName;
  params: Record<string, unknown>;
  userId: string;
}

export interface ToolResult {
  tool: ToolName;
  success: boolean;
  message: string;
  /** Stable machine-readable reason for a failure; the message carries no provider detail. */
  code?: string;
}

// ─── Memory ───────────────────────────────────────────────────────────────

export interface UserMemory {
  userId: string;
  role: Role;
  preferences: Record<string, string>;
  /** Most recent interaction summaries, oldest first. */
  recentInteractions: string[];
}
