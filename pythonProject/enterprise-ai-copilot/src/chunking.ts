/**
 * Document chunking.
 *
 * Three strategies, defaulting to 512-character windows with 64 characters of
 * overlap. Two invariants hold for every strategy:
 *
 *   1. no input text is discarded — a chunker that drops content silently
 *      corrupts the corpus and the loss is invisible at query time;
 *   2. no chunk exceeds `chunkSize`, so embedding calls stay within bounds.
 *
 * `chunkSize` is measured in characters rather than tokens. For English prose
 * this over-estimates token count by roughly 4x, which is the safe direction.
 */

export type ChunkStrategy = "fixed" | "sentence" | "paragraph";

export interface ChunkOptions {
  strategy?: ChunkStrategy;
  chunkSize?: number;
  overlap?: number;
}

export const DEFAULT_CHUNK_SIZE = 512;
export const DEFAULT_OVERLAP = 64;

export const CHUNK_STRATEGIES: readonly ChunkStrategy[] = ["fixed", "sentence", "paragraph"];

export function isChunkStrategy(value: unknown): value is ChunkStrategy {
  return typeof value === "string" && (CHUNK_STRATEGIES as readonly string[]).includes(value);
}

/**
 * Fixed-width sliding window.
 *
 * Each chunk is a literal substring of the input, and consecutive chunks share
 * exactly `overlap` characters, so a fact straddling a boundary still appears
 * whole in one of them.
 */
function chunkFixed(text: string, chunkSize: number, overlap: number): string[] {
  const chunks: string[] = [];
  const step = chunkSize - overlap;

  for (let start = 0; start < text.length; start += step) {
    chunks.push(text.slice(start, start + chunkSize));
    if (start + chunkSize >= text.length) break;
  }
  return chunks;
}

/**
 * Split into sentences, then greedily pack them up to `chunkSize`.
 *
 * Overlap is applied by repeating whole trailing sentences from the previous
 * chunk rather than slicing mid-word, which keeps every chunk readable — and
 * readable chunks produce better citations.
 */
function chunkSentence(text: string, chunkSize: number, overlap: number): string[] {
  const sentences = splitSentences(text);
  const chunks: string[] = [];
  let current: string[] = [];
  let currentLength = 0;

  const flush = (): void => {
    if (current.length === 0) return;
    chunks.push(current.join(" ").trim());

    if (overlap <= 0) {
      current = [];
      currentLength = 0;
      return;
    }

    // Carry back the trailing sentences that fit within the overlap budget.
    const carried: string[] = [];
    let carriedLength = 0;
    for (let i = current.length - 1; i >= 0; i--) {
      const candidate = current[i];
      if (carriedLength + candidate.length > overlap) break;
      carried.unshift(candidate);
      carriedLength += candidate.length + 1;
    }
    current = carried;
    currentLength = carriedLength;
  };

  for (const sentence of sentences) {
    // A single sentence longer than the window must still be emitted in full.
    if (sentence.length > chunkSize) {
      flush();
      if (current.length > 0) {
        chunks.push(current.join(" ").trim());
        current = [];
        currentLength = 0;
      }
      chunks.push(...chunkFixed(sentence, chunkSize, overlap));
      continue;
    }

    if (currentLength + sentence.length > chunkSize && current.length > 0) {
      flush();
    }
    current.push(sentence);
    currentLength += sentence.length + 1;
  }

  if (current.length > 0) chunks.push(current.join(" ").trim());

  return dedupeAdjacent(chunks.filter((chunk) => chunk.length > 0));
}

/**
 * Group whole paragraphs up to `chunkSize`. Paragraphs longer than the window
 * fall back to fixed-width splitting. Short paragraphs are kept — the previous
 * implementation dropped anything under 50 characters, which quietly deleted
 * headings, list items and table rows from the index.
 */
function chunkParagraph(text: string, chunkSize: number, overlap: number): string[] {
  const paragraphs = text
    .split(/\r?\n\s*\r?\n+/)
    .map((paragraph) => paragraph.trim())
    .filter((paragraph) => paragraph.length > 0);

  const chunks: string[] = [];
  let current: string[] = [];
  let currentLength = 0;

  const flush = (): void => {
    if (current.length === 0) return;
    chunks.push(current.join("\n\n"));
    current = [];
    currentLength = 0;
  };

  for (const paragraph of paragraphs) {
    if (paragraph.length > chunkSize) {
      flush();
      chunks.push(...chunkFixed(paragraph, chunkSize, overlap));
      continue;
    }
    // +2 accounts for the blank line used to rejoin paragraphs.
    if (currentLength + paragraph.length + 2 > chunkSize && current.length > 0) {
      flush();
    }
    current.push(paragraph);
    currentLength += paragraph.length + 2;
  }
  flush();

  return chunks.filter((chunk) => chunk.length > 0);
}

function splitSentences(text: string): string[] {
  const matches = text.match(/[^.!?]+[.!?]+(?:\s|$)|[^.!?]+$/g);
  if (!matches) return text.trim().length > 0 ? [text.trim()] : [];
  return matches.map((sentence) => sentence.trim()).filter((sentence) => sentence.length > 0);
}

/** Guard against an overlap budget large enough to re-emit an identical chunk. */
function dedupeAdjacent(chunks: string[]): string[] {
  return chunks.filter((chunk, index) => index === 0 || chunk !== chunks[index - 1]);
}

/**
 * Split `text` into chunks using the requested strategy.
 * Returns an empty array for empty input; throws on invalid options.
 */
export function chunkText(text: string, options: ChunkOptions = {}): string[] {
  const { strategy = "fixed", chunkSize = DEFAULT_CHUNK_SIZE, overlap = DEFAULT_OVERLAP } = options;

  if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
    throw new Error(`chunkSize must be a positive integer, received ${chunkSize}`);
  }
  if (!Number.isInteger(overlap) || overlap < 0) {
    throw new Error(`overlap must be a non-negative integer, received ${overlap}`);
  }
  if (overlap >= chunkSize) {
    throw new Error(`overlap (${overlap}) must be smaller than chunkSize (${chunkSize})`);
  }
  if (!isChunkStrategy(strategy)) {
    throw new Error(`Unknown chunk strategy '${String(strategy)}'`);
  }

  if (text.length === 0) return [];

  switch (strategy) {
    case "sentence":
      return chunkSentence(text, chunkSize, overlap);
    case "paragraph":
      return chunkParagraph(text, chunkSize, overlap);
    case "fixed":
      return chunkFixed(text, chunkSize, overlap);
  }
}
