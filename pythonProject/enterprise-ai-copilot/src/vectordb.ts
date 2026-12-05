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
import { detectPromptInjection } from "../../shared/security.js";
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

/**
 * Most pages a PDF may have. The 2 MiB body limit bounds the compressed upload,
 * not the decoded document, and pdf.js parses on the main thread: a small file
 * with thousands of pages would otherwise stall the event loop, and /health with
 * it. Over the cap is rejected outright. Truncating would index a fragment of the
 * document and answer from it as if it were the whole.
 */
const MAX_PDF_PAGES = 500;

/** Most characters extracted from one PDF, for the same reason as the page cap. */
const MAX_PDF_TEXT_CHARS = 2_000_000;

/**
 * Wall-clock budget for extracting one PDF. Checked between pages, so it bounds
 * the loop but cannot interrupt a single page that is slow to parse.
 */
const PDF_EXTRACTION_TIMEOUT_MS = 20_000;

/** Every PDF begins with these five bytes. */
const PDF_MAGIC = Buffer.from("%PDF-", "latin1");

/** Slice size for the injection scan, below the shared detector's input cap. */
const INJECTION_SCAN_WINDOW = 8_000;

function toVectorLiteral(embedding: number[]): string {
  return `[${embedding.join(",")}]`;
}

// ── PDF text extraction ───────────────────────────────────────────────────

/**
 * Filesystem location of pdf.js's bundled standard font metrics.
 *
 * Resolved from the package rather than hardcoded, so it keeps working whether
 * the dependency is hoisted to a root `node_modules` or nested under this
 * service's own. pdf.js expects a directory URL with a trailing slash.
 */
function standardFontDataUrl(): string {
  const entry = import.meta.resolve("pdfjs-dist/legacy/build/pdf.mjs");
  return new URL("../../standard_fonts/", entry).href;
}

/**
 * Extract text from a PDF using Mozilla's `pdfjs-dist`.
 *
 * This deliberately does not use `pdf-parse`, which is the obvious choice and the
 * wrong one. `pdf-parse@1.1.4` was last published years ago, vendors a pdf.js
 * build from 2018 inside its own `lib/` directory, and depends on
 * `node-ensure@0.0.0` — a package at version zero that has never been updated. A
 * PDF is an untrusted, attacker-controllable binary being handed to a parser, so
 * that parser is the single most security-relevant dependency in this service.
 * Running an unmaintained fork of it, four major versions behind upstream, is not
 * a trade worth making to save a few lines. `pdfjs-dist` is the same engine, from
 * the people who write it, still receiving fixes.
 *
 * The `legacy` build is the one intended for Node rather than for a browser
 * bundler. Fonts and images are explicitly not fetched: this only needs the text
 * layer, and a parser that resolves external resources is a parser that can be
 * pointed at a URL by the document it is parsing.
 */
async function extractPdfText(fileBuffer: Buffer): Promise<string> {
  const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs");
  const deadline = Date.now() + PDF_EXTRACTION_TIMEOUT_MS;

  const loadingTask = pdfjs.getDocument({
    // A copy, because pdf.js transfers ownership of the buffer it is given and
    // the caller still needs these bytes for the injection scan afterwards.
    data: new Uint8Array(fileBuffer),
    // Resolved from the installed package rather than left unset. Unset, pdf.js
    // logs "Ensure that the `standardFontDataUrl` API parameter is provided" for
    // every document that references a standard font — a warning per upload,
    // which trains operators to ignore this service's logs.
    standardFontDataUrl: standardFontDataUrl(),
    // No network, no filesystem beyond the font directory above, no system font
    // enumeration, and no eval: the input is an untrusted binary.
    useSystemFonts: false,
    disableFontFace: true,
    isEvalSupported: false,
  });

  try {
    const document = await loadingTask.promise;

    if (document.numPages > MAX_PDF_PAGES) {
      throw new HttpError(
        413,
        "payload_too_large",
        `PDF has ${document.numPages} pages; the limit is ${MAX_PDF_PAGES}. Split it and upload the parts.`,
      );
    }

    const pages: string[] = [];
    let totalChars = 0;
    for (let pageNumber = 1; pageNumber <= document.numPages; pageNumber++) {
      if (Date.now() > deadline) {
        throw new HttpError(
          422,
          "unparsable_document",
          `PDF extraction exceeded ${PDF_EXTRACTION_TIMEOUT_MS} ms at page ${pageNumber} of ${document.numPages}.`,
        );
      }
      const page = await document.getPage(pageNumber);
      const content = await page.getTextContent();
      // `items` carries positioned runs, not lines. Joining on a space and
      // letting the chunker re-segment is deliberate: reconstructing layout
      // from coordinates is guesswork, and guessing wrong splits sentences in
      // the middle, which is what produces unreadable citations.
      const pageText = content.items
        .map((item) => ("str" in item ? item.str : ""))
        .join(" ")
        .replace(/\s+/g, " ")
        .trim();
      page.cleanup();

      totalChars += pageText.length;
      if (totalChars > MAX_PDF_TEXT_CHARS) {
        throw new HttpError(
          413,
          "payload_too_large",
          `PDF text exceeds ${MAX_PDF_TEXT_CHARS} characters (reached at page ${pageNumber}).`,
        );
      }
      pages.push(pageText);
    }
    return pages.filter((page) => page.length > 0).join("\n\n");
  } finally {
    // Destroys the document and the worker on every exit path, including a
    // failed load, a cap rejection and a timeout. Destroying only the document
    // would leave a pending loading task behind. Without this a long-running
    // process leaks one worker per uploaded document.
    await loadingTask.destroy();
  }
}
// ── Ingestion ─────────────────────────────────────────────────────────────

async function extractText(request: IngestRequest): Promise<string> {
  const extension = request.fileName.split(".").pop()?.toLowerCase();

  if (extension === "txt" || extension === "md") {
    return request.fileBuffer.toString("utf-8");
  }

  if (extension === "pdf") {
    // Check the magic bytes before handing the buffer to the parser. The common
    // mistake is to send a PDF through a JSON string field, which mangles every
    // byte above 0x7F; the result is not a PDF and the resulting parser error is
    // unintelligible. A explicit check turns that into an actionable message.
    if (!request.fileBuffer.subarray(0, 5).equals(PDF_MAGIC)) {
      throw new HttpError(
        422,
        "unparsable_document",
        `"${request.fileName}" does not start with the %PDF- signature. ` +
          `Send PDFs as a raw application/pdf body or as base64 in 'fileBase64' — ` +
          `a PDF placed in the JSON 'text' field is corrupted by UTF-8 encoding.`,
      );
    }

    try {
      return await extractPdfText(request.fileBuffer);
    } catch (error) {
      // A cap or deadline rejection already carries the right status and code.
      if (error instanceof HttpError) throw error;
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
  /** Non-fatal observations about the document, surfaced to the uploader. */
  warnings: string[];
}

/**
 * Flag documents that contain prompt-injection phrasing.
 *
 * Retrieved excerpts are fed to the model as context, so a document is an
 * injection vector in its own right — the attacker uploads the payload once and
 * every later question carries it. This is *indirect* prompt injection, and the
 * inbound scan on `/chat` does nothing about it because the hostile text never
 * appears in the user's message.
 *
 * Ingestion is deliberately not blocked. A legitimate corpus contains documents
 * that quote these phrases — a security policy describing prompt injection is
 * the obvious example — and refusing them would be both wrong and infuriating.
 * The mitigation that actually holds is at prompt-assembly time, where excerpts
 * are presented as quoted data rather than instructions. This flag exists so the
 * upload is visible rather than silent.
 */
function documentWarnings(text: string): string[] {
  const warnings: string[] = [];
  // Scanned in slices: the shared detector caps the input length it will look at,
  // and a long document would otherwise be rejected wholesale instead of scanned.
  for (let offset = 0; offset < text.length; offset += INJECTION_SCAN_WINDOW) {
    const verdict = detectPromptInjection(text.slice(offset, offset + INJECTION_SCAN_WINDOW));
    if (!verdict.safe) {
      warnings.push(
        "This document contains instruction-like phrasing typical of prompt injection. " +
          "It was indexed, but review it before sharing it with other principals.",
      );
      break;
    }
  }
  return warnings;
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

  const embeddings = await embedder.embedAll(chunks, "document");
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
    warnings: documentWarnings(text),
  };
}

// ── Hybrid retrieval ──────────────────────────────────────────────────────

interface ChunkRow {
  id: string;
  document_id: string;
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
  const queryEmbedding = await embedder.embed(query, "query");

  // Both legs are independent; run them concurrently.
  const [vectorResult, keywordResult] = await Promise.all([
    // The distance ceiling is what allows the service to return nothing. An
    // unbounded nearest-neighbour search always yields its top-k however
    // irrelevant they are, which turns "I don't know" into a confident answer
    // built from unrelated context.
    //
    // The permissions filter runs after the HNSW scan, which on its own yields
    // about hnsw.ef_search (40) candidates. A caller who can see a small share of
    // the corpus would get none of them back, and that empty result is
    // indistinguishable from a real refusal. Iterative scans (pgvector >= 0.8.0)
    // keep scanning the index until LIMIT rows pass the filter or
    // hnsw.max_scan_tuples (20,000 by default) is reached. relaxed_order is used
    // because it has better recall; the materialized CTE and `distance + 0` put
    // the rows back in exact order, which RRF depends on. The distance ceiling
    // sits outside the CTE, as the pgvector README advises for distance filters.
    // SET LOCAL needs a transaction, and transaction() pins one client for it, so
    // the setting cannot leak onto a pooled connection.
    transaction(async (client) => {
      await client.query("SET LOCAL hnsw.iterative_scan = relaxed_order");
      return client.query(
        `WITH nearest AS MATERIALIZED (
           SELECT id, document_id, doc_name, chunk_index, chunk_text, permissions,
                  embedding <=> $1::vector AS distance
           FROM document_chunks
           WHERE permissions && $2::text[]
           ORDER BY distance
           LIMIT $3
         )
         SELECT id, document_id, doc_name, chunk_index, chunk_text, permissions
         FROM nearest
         WHERE distance < $4
         ORDER BY distance + 0`,
        [toVectorLiteral(queryEmbedding), principals, candidateLimit, embedder.maxCosineDistance],
      );
    }),
    // `plainto_tsquery` ANDs every term, so one word absent from a chunk
    // discards it entirely — "when do I need a receipt?" fails to match a chunk
    // about receipts purely because it lacks "need". Rewriting the parsed query
    // from & to | gives any-term matching, and `ts_rank` plus the RRF fusion
    // below restore precision by ranking rather than by exclusion.
    db.query(
      `WITH q AS (
         SELECT replace(plainto_tsquery('english', $1)::text, '&', '|')::tsquery AS query
       )
       SELECT id, document_id, doc_name, chunk_index, chunk_text, permissions
       FROM document_chunks, q
       WHERE permissions && $2::text[]
         AND q.query IS NOT NULL
         AND to_tsvector('english', chunk_text) @@ q.query
       ORDER BY ts_rank(to_tsvector('english', chunk_text), q.query) DESC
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
        documentId: row.document_id,
        documentName: row.doc_name,
        chunkIndex: row.chunk_index,
        text: row.chunk_text,
        permissions: row.permissions,
        score: item.score,
      },
    ];
  });
}

/** Matches the UUID form used by `documents.id`, so a malformed id is a 400 rather than a 500. */
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export interface DeleteResult {
  documentId: string;
  documentName: string;
  chunksDeleted: number;
}

/**
 * Delete a document and its chunks.
 *
 * Scoped by `principals` for the same reason retrieval is: an authorisation
 * check that only covers reads lets a caller destroy a document they were never
 * allowed to see. A document outside the caller's principals is reported as
 * absent rather than forbidden, so the endpoint cannot be used to probe for
 * which document ids exist.
 *
 * `document_chunks` cascades from `documents`, so one delete removes both.
 */
export async function deleteDocument(
  documentId: string,
  principals: string[],
): Promise<DeleteResult | null> {
  if (!UUID_PATTERN.test(documentId)) {
    throw new HttpError(400, "invalid_field", `'${documentId}' is not a valid document id`);
  }
  if (principals.length === 0) return null;

  return transaction(async (client) => {
    const owned = await client.query(
      `SELECT name FROM documents WHERE id = $1 AND permissions && $2::text[]`,
      [documentId, principals],
    );
    const row = owned.rows[0] as { name: string } | undefined;
    if (!row) return null;

    // Counted before the delete, because the cascade leaves nothing to count.
    const chunks = await client.query(
      `SELECT COUNT(*)::int AS total FROM document_chunks WHERE document_id = $1`,
      [documentId],
    );
    await client.query(`DELETE FROM documents WHERE id = $1`, [documentId]);

    return {
      documentId,
      documentName: row.name,
      chunksDeleted: Number((chunks.rows[0] as { total: number }).total),
    };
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
  const [counts] = result.rows as { documents: number; chunks: number }[];
  return {
    documents: Number(counts.documents),
    chunks: Number(counts.chunks),
  };
}
