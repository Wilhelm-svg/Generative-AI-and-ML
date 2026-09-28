/**
 * pgvector-backed document store and hybrid retrieval.
 *
 * Retrieval runs two independent legs concurrently and fuses them:
 *
 *   - vector leg: cosine distance over 768-dimension embeddings (`<=>`, HNSW index)
 *   - keyword leg: Postgres full-text search ranked by `ts_rank` (GIN index)
 *
 * The legs are merged with Reciprocal Rank Fusion, which combines them by rank
 * position and therefore needs no score calibration between two completely
 * different scales. Semantic queries ("expense policy") are served by the
 * vector leg; exact terms ("the 5th of each month") by the keyword leg.
 *
 * Every query is constrained by document permissions using the array-overlap
 * operator, so the permissions GIN index can be used.
 */

import { getDbAsync, transaction } from "../../shared/db.js";
import { chunkText, type ChunkOptions } from "./chunking.js";
import { EMBEDDING_DIMENSIONS, type Embedder } from "./embeddings.js";
import { reciprocalRankFusion, type RankedItem } from "./ranking.js";
import { HttpError } from "./errors.js";
import type { IngestRequest, RetrievedChunk } from "./types.js";

/** Chunks inserted per statement, keeping the bound-parameter count sane. */
const INSERT_BATCH_SIZE = 100;

/** Candidates pulled from each leg before fusion, as a multiple of topK. */
const CANDIDATE_MULTIPLIER = 2;

export const DEFAULT_TOP_K = 5;

function toVectorLiteral(embedding: number[]): string {
  return `[${embedding.join(",")}]`;
}

// ── Ingestion ─────────────────────────────────────────────────────────────

async function extractText(request: IngestRequest): Promise<string> {
  const extension = request.fileName.split(".").pop()?.toLowerCase();

  if (extension === "txt" || extension === "md") {
    return request.fileBuffer.toString("utf-8");
  }

  if (extension === "pdf") {
    const pdfParse = (await import("pdf-parse")).default;
    try {
      const parsed = await pdfParse(request.fileBuffer);
      return parsed.text;
    } catch (error) {
      throw new HttpError(
        422,
        "unparsable_document",
        `Failed to parse PDF "${request.fileName}": ${(error as Error).message}`,
      );
    }
  }

  throw new HttpError(
    415,
    "unsupported_media_type",
    `Unsupported file type "${extension ?? "unknown"}". Supported types: pdf, txt, md.`,
  );
}

export interface IngestResult {
  documentId: string;
  documentName: string;
  chunksCreated: number;
  embeddingProvider: string;
}

/**
 * Parse, chunk, embed and store a document.
 *
 * The document row and all of its chunks are written in one transaction, so a
 * failure part-way through cannot leave a document indexed with only some of
 * its content — which would silently return incomplete answers.
 */
export async function ingestDocument(
  request: IngestRequest,
  embedder: Embedder,
  options?: ChunkOptions,
): Promise<IngestResult> {
  const text = await extractText(request);
  if (text.trim().length === 0) {
    throw new HttpError(
      422,
      "empty_document",
      `Document "${request.fileName}" contains no extractable text.`,
    );
  }

  const chunks = chunkText(text, options);
  if (chunks.length === 0) {
    throw new HttpError(
      422,
      "empty_document",
      `Document "${request.fileName}" produced no chunks.`,
    );
  }

  const embeddings = await embedder.embedAll(chunks);
  if (embeddings.length !== chunks.length) {
    throw new Error(
      `Embedding provider returned ${embeddings.length} vectors for ${chunks.length} chunks`,
    );
  }
  for (const embedding of embeddings) {
    if (embedding.length !== EMBEDDING_DIMENSIONS) {
      throw new Error(
        `Embedding provider returned ${embedding.length} dimensions, expected ${EMBEDDING_DIMENSIONS}`,
      );
    }
  }

  const documentId = await transaction(async (client) => {
    const documentResult = await client.query(
      `INSERT INTO documents (name, content, permissions) VALUES ($1, $2, $3) RETURNING id`,
      [request.fileName, text, request.permissions],
    );
    const id = documentResult.rows[0].id as string;

    for (let offset = 0; offset < chunks.length; offset += INSERT_BATCH_SIZE) {
      const batch = chunks.slice(offset, offset + INSERT_BATCH_SIZE);
      const values: unknown[] = [];
      const placeholders = batch.map((chunk, index) => {
        const base = index * 6;
        values.push(
          id,
          request.fileName,
          offset + index,
          chunk,
          toVectorLiteral(embeddings[offset + index]),
          request.permissions,
        );
        return `($${base + 1}, $${base + 2}, $${base + 3}, $${base + 4}, $${base + 5}::vector, $${base + 6})`;
      });

      await client.query(
        `INSERT INTO document_chunks
           (document_id, doc_name, chunk_index, chunk_text, embedding, permissions)
         VALUES ${placeholders.join(", ")}`,
        values,
      );
    }

    return id;
  });

  return {
    documentId,
    documentName: request.fileName,
    chunksCreated: chunks.length,
    embeddingProvider: embedder.name,
  };
}

// ── Hybrid retrieval ──────────────────────────────────────────────────────

interface ChunkRow {
  id: string;
  doc_name: string;
  chunk_index: number;
  chunk_text: string;
  permissions: string[];
}

/**
 * Retrieve the `topK` most relevant chunks visible to `principals`.
 *
 * `principals` is the set of identities the caller may read as — typically
 * their user ID, their role, and the shared "default" bucket.
 */
export async function hybridRetrieve(
  query: string,
  principals: string[],
  embedder: Embedder,
  topK: number = DEFAULT_TOP_K,
): Promise<RetrievedChunk[]> {
  if (query.trim().length === 0 || principals.length === 0) return [];

  const db = await getDbAsync();
  const candidateLimit = topK * CANDIDATE_MULTIPLIER;
  const queryEmbedding = await embedder.embed(query);

  // Both legs are independent; run them concurrently.
  const [vectorResult, keywordResult] = await Promise.all([
    // The distance ceiling is what allows the service to return nothing. An
    // unbounded nearest-neighbour search always yields its top-k however
    // irrelevant they are, which turns "I don't know" into a confident answer
    // built from unrelated context.
    db.query(
      `SELECT id, doc_name, chunk_index, chunk_text, permissions
       FROM document_chunks
       WHERE permissions && $2::text[]
         AND (embedding <=> $1::vector) < $4
       ORDER BY embedding <=> $1::vector
       LIMIT $3`,
      [toVectorLiteral(queryEmbedding), principals, candidateLimit, embedder.maxCosineDistance],
    ),
    db.query(
      `SELECT id, doc_name, chunk_index, chunk_text, permissions
       FROM document_chunks
       WHERE permissions && $2::text[]
         AND to_tsvector('english', chunk_text) @@ plainto_tsquery('english', $1)
       ORDER BY ts_rank(to_tsvector('english', chunk_text), plainto_tsquery('english', $1)) DESC
       LIMIT $3`,
      [query, principals, candidateLimit],
    ),
  ]);

  const rows = new Map<string, ChunkRow>();
  const toRanking = (result: { rows: Record<string, unknown>[] }): RankedItem[] =>
    result.rows.map((row, index) => {
      const chunk = row as unknown as ChunkRow;
      rows.set(chunk.id, chunk);
      // RRF uses position only, so the placeholder score is never read.
      return { id: chunk.id, score: index };
    });

  const fused = reciprocalRankFusion([toRanking(vectorResult), toRanking(keywordResult)]);

  return fused.slice(0, topK).flatMap((item) => {
    const row = rows.get(item.id);
    if (!row) return [];
    return [
      {
        id: row.id,
        documentName: row.doc_name,
        chunkIndex: row.chunk_index,
        text: row.chunk_text,
        permissions: row.permissions,
        score: item.score,
      },
    ];
  });
}

/** Corpus size, surfaced by /status so an empty index is obvious. */
export async function countChunks(): Promise<{ documents: number; chunks: number }> {
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT
       (SELECT COUNT(*)::int FROM documents)       AS documents,
       (SELECT COUNT(*)::int FROM document_chunks) AS chunks`,
  );
  return {
    documents: Number(result.rows[0].documents),
    chunks: Number(result.rows[0].chunks),
  };
}
