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

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  toolResult?: ToolResult;
  /** Retrieved context, used by the asynchronous evaluation pass. */
  contexts?: string[];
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
}

// ─── Memory ───────────────────────────────────────────────────────────────

export interface UserMemory {
  userId: string;
  role: Role | string;
  preferences: Record<string, string>;
  /** Most recent interaction summaries, oldest first. */
  recentInteractions: string[];
}
