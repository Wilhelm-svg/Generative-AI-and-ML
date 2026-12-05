/**
 * Embedding providers for the RAG pipeline.
 *
 * The vector column is `vector(768)`, so every provider here must return
 * exactly 768 dimensions; a mismatch is treated as a configuration error
 * rather than being silently padded or truncated.
 *
 * Two providers are available:
 *
 *   1. `remote` — any OpenAI-compatible `/embeddings` endpoint, configured with
 *      EMBEDDINGS_BASE_URL (+ optional EMBEDDINGS_API_KEY / EMBEDDINGS_MODEL).
 *      This covers Nomic, Ollama, LM Studio, OpenAI and vLLM, all of which
 *      serve 768-dimension models such as nomic-embed-text-v1.5.
 *
 *   2. `local-lexical` — a dependency-free fallback used when no endpoint is
 *      configured. It is a feature-hashing bag-of-ngrams projection, not a
 *      neural sentence encoder: it captures lexical overlap and keeps the
 *      service and its tests fully runnable offline and deterministically, but
 *      it does not capture paraphrase similarity. Configure a remote provider
 *      for genuine semantic retrieval.
 *
 * Note that the keyword (BM25) leg of hybrid retrieval does not depend on the
 * embedding provider, so retrieval quality degrades gracefully rather than
 * collapsing when the fallback is in use.
 */

import { withRetry } from "../../shared/llmops.js";

export const EMBEDDING_DIMENSIONS = 768;

const REQUEST_TIMEOUT_MS = 15_000;
const MAX_BATCH_SIZE = 32;

export interface Embedder {
  /** Identifier recorded in logs and returned by /status. */
  readonly name: string;
  /**
   * Whether this provider does semantic encoding, declared rather than inferred.
   *
   * Every retrieval figure this service publishes depends on which provider was
   * live, because the fallback matches on shared characters while the evaluation
   * queries are deliberately paraphrased. The harness therefore has to know the
   * regime — and it used to work that out by regex-matching the provider *name*
   * for "lexical", which makes the correctness of a published metric depend on a
   * string that exists for logging.
   *
   * A new provider named something innocuous would have been scored as semantic
   * and gated as semantic without anyone choosing that. The property is set at
   * the point where the provider is constructed, so adding one forces the
   * question to be answered.
   */
  readonly semantic: boolean;
  readonly dimensions: number;
  /**
   * Cosine-distance ceiling for a chunk to count as relevant.
   *
   * Without a ceiling the vector search always returns its nearest neighbours,
   * however far away they are, and the service can never answer "I don't know".
   * The usable value depends on the provider, so each one declares its own.
   */
  readonly maxCosineDistance: number;
  /** `intent` defaults to "document". Queries must say so; see `EmbedIntent`. */
  embed(text: string, intent?: EmbedIntent): Promise<number[]>;
  embedAll(texts: string[], intent?: EmbedIntent): Promise<number[][]>;
}

/**
 * What the text is for. Asymmetric retrieval models embed a passage to be found
 * and a question looking for it differently, and a prefix tells the model which.
 */
export type EmbedIntent = "document" | "query";

export type EmbedFn = (text: string) => Promise<number[]>;

/** Task prefixes for one family of models. */
export interface TaskPrefixes {
  document: string;
  query: string;
}

/**
 * nomic-embed-text requires them: "the text prompt must include a task
 * instruction prefix", with `search_document: ` for the documents of a RAG index
 * and `search_query: ` for the user's questions
 * (https://huggingface.co/nomic-ai/nomic-embed-text-v1.5). Omitting them does not
 * fail; it quietly embeds into a worse region of the space.
 */
export const NOMIC_PREFIXES: TaskPrefixes = {
  document: "search_document: ",
  query: "search_query: ",
};

const NO_PREFIXES: TaskPrefixes = { document: "", query: "" };

/**
 * Pick the prefixes for a model.
 *
 * `EMBEDDINGS_TASK_PREFIXES` is `auto` (default: nomic models get the nomic
 * prefixes, everything else none), `nomic`, or `none`. A switch rather than free
 * text because the trailing space in a prefix does not survive being passed
 * through env files and compose.
 */
export function resolveTaskPrefixes(model: string, env: NodeJS.ProcessEnv): TaskPrefixes {
  const mode = env.EMBEDDINGS_TASK_PREFIXES?.trim().toLowerCase() || "auto";
  if (mode === "nomic") return NOMIC_PREFIXES;
  if (mode === "none") return NO_PREFIXES;
  if (mode === "auto") return /nomic-embed-text/i.test(model) ? NOMIC_PREFIXES : NO_PREFIXES;
  throw new Error(`EMBEDDINGS_TASK_PREFIXES must be auto, nomic or none; received '${mode}'`);
}

// ── Local deterministic fallback ───────────────────────────────────────────

/** FNV-1a, seeded. Fast, dependency-free and stable across processes. */
function hash32(input: string, seed: number): number {
  let hash = 0x811c9dc5 ^ seed;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
}

/**
 * Build the feature set for a piece of text: word unigrams and bigrams for
 * phrase sensitivity, plus character trigrams so that morphological variants
 * ("invoice" / "invoices") and typos still overlap.
 */
function features(text: string): string[] {
  const tokens = tokenize(text);
  const result: string[] = [];

  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    result.push(`w:${token}`);
    if (i + 1 < tokens.length) result.push(`b:${token} ${tokens[i + 1]}`);

    const padded = `^${token}$`;
    for (let j = 0; j + 3 <= padded.length; j++) {
      result.push(`c:${padded.slice(j, j + 3)}`);
    }
  }
  return result;
}

/**
 * Signed feature hashing into a fixed-width vector, then L2 normalisation so
 * that cosine distance in pgvector behaves sensibly regardless of text length.
 */
export function localEmbedding(text: string, dimensions = EMBEDDING_DIMENSIONS): number[] {
  const vector = new Array<number>(dimensions).fill(0);

  for (const feature of features(text)) {
    const bucket = hash32(feature, 0) % dimensions;
    // A second, independent hash picks the sign. This keeps collisions from
    // systematically inflating buckets the way an all-positive scheme does.
    const sign = hash32(feature, 0x9e3779b9) % 2 === 0 ? 1 : -1;
    vector[bucket] += sign;
  }

  let norm = 0;
  for (const value of vector) norm += value * value;
  norm = Math.sqrt(norm);
  if (norm === 0) return vector;
  return vector.map((value) => value / norm);
}

/**
 * Lexical overlap produces higher distances than a neural encoder for the same
 * semantic match, so the ceiling is looser here. Measured against a policy
 * corpus, on-topic queries scored 0.52–0.71 and off-topic ones 0.76–0.94, so
 * 0.75 sits in the gap.
 */
const LOCAL_MAX_COSINE_DISTANCE = 0.75;

/** README's stated operating point for genuine semantic embeddings. */
const SEMANTIC_MAX_COSINE_DISTANCE = 0.3;

function resolveMaxDistance(env: NodeJS.ProcessEnv, fallback: number): number {
  const configured = Number(env.RETRIEVAL_MAX_DISTANCE);
  return Number.isFinite(configured) && configured > 0 ? configured : fallback;
}

function createLocalEmbedder(maxCosineDistance: number): Embedder {
  return {
    name: "local-lexical",
    // Feature-hashing bag-of-ngrams. It captures lexical overlap, which is not
    // meaning: it scores "Python" against "Pythagoras" highly and against
    // "Guido van Rossum" at chance.
    semantic: false,
    dimensions: EMBEDDING_DIMENSIONS,
    maxCosineDistance,
    // Synchronous work behind an async interface: `Promise.resolve` rather than
    // `async` keeps it honest that there is nothing to await here.
    embed(text) {
      return Promise.resolve(localEmbedding(text));
    },
    embedAll(texts) {
      return Promise.resolve(texts.map((text) => localEmbedding(text)));
    },
  };
}

// ── Remote OpenAI-compatible provider ─────────────────────────────────────

interface EmbeddingsResponse {
  data?: { embedding: number[] }[];
}

/**
 * The provider answered, but the answer is unusable — wrong vector width, or a
 * different number of vectors than inputs.
 *
 * Distinguished from a transport failure because it is deterministic: it means
 * the configuration is wrong, not that the network hiccuped.
 */
export class EmbeddingContractError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "EmbeddingContractError";
  }
}

function createRemoteEmbedder(
  baseUrl: string,
  model: string,
  maxCosineDistance: number,
  prefixes: TaskPrefixes,
  apiKey?: string,
): Embedder {
  const endpoint = `${baseUrl.replace(/\/+$/, "")}/embeddings`;

  async function request(input: string[]): Promise<number[][]> {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: JSON.stringify({ model, input }),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      const error = new Error(
        `Embeddings request failed (${response.status}): ${detail.slice(0, 200)}`,
      ) as Error & { status: number };
      error.status = response.status;
      throw error;
    }

    const payload = (await response.json()) as EmbeddingsResponse;
    const vectors = payload.data?.map((entry) => entry.embedding);
    if (!vectors || vectors.length !== input.length) {
      throw new EmbeddingContractError(
        `Embeddings provider returned ${vectors?.length ?? 0} vectors for ${input.length} inputs`,
      );
    }
    for (const vector of vectors) {
      if (!Array.isArray(vector) || vector.length !== EMBEDDING_DIMENSIONS) {
        throw new EmbeddingContractError(
          `Model '${model}' returned ${vector?.length ?? 0}-dimension vectors, ` +
            `but the document_chunks.embedding column is vector(${EMBEDDING_DIMENSIONS}). ` +
            `Choose a ${EMBEDDING_DIMENSIONS}-dimension model or migrate the column.`,
        );
      }
    }
    return vectors;
  }

  const retryable = (error: unknown): boolean => {
    // A response that arrived but does not meet the contract is a configuration
    // error: the wrong model is pointed at a vector(768) column, and the next two
    // attempts will fail identically. Retrying it triples the provider bill,
    // adds seconds of backoff to a request that cannot succeed, and buries the
    // diagnostic message behind a second read of an already-consumed body.
    if (error instanceof EmbeddingContractError) return false;

    const status = (error as { status?: number }).status;
    // Retry transient conditions only: rate limits, upstream faults, network.
    return status === undefined || status === 429 || status >= 500;
  };

  return {
    name: `remote:${model}`,
    // A configured endpoint is taken to be a real encoder. This is the one
    // assumption left in the flag: the service cannot inspect what is behind
    // someone's URL, so pointing EMBEDDINGS_BASE_URL at something that is not a
    // sentence encoder would be reported as semantic. /status publishes both the
    // name and this flag so a reader can judge, which is the most the service
    // can honestly do.
    semantic: true,
    dimensions: EMBEDDING_DIMENSIONS,
    maxCosineDistance,
    async embed(text, intent = "document") {
      const [vector] = await withRetry(() => request([`${prefixes[intent]}${text}`]), {
        label: "embeddings",
        shouldRetry: retryable,
      });
      return vector;
    },
    async embedAll(texts, intent = "document") {
      const results: number[][] = [];
      for (let i = 0; i < texts.length; i += MAX_BATCH_SIZE) {
        const batch = texts
          .slice(i, i + MAX_BATCH_SIZE)
          .map((text) => `${prefixes[intent]}${text}`);
        const vectors = await withRetry(() => request(batch), {
          label: "embeddings",
          shouldRetry: retryable,
        });
        results.push(...vectors);
      }
      return results;
    },
  };
}

// ── Factory ───────────────────────────────────────────────────────────────

/** Choose a provider from the environment. */
export function createEmbedder(env: NodeJS.ProcessEnv = process.env): Embedder {
  const baseUrl = env.EMBEDDINGS_BASE_URL;
  if (baseUrl) {
    // `||` not `??`: compose passes an unset variable through as "", and a blank
    // model name would be sent to the provider and would also defeat the
    // model-based choice of task prefixes below.
    const model = env.EMBEDDINGS_MODEL?.trim() || "nomic-embed-text-v1.5";
    return createRemoteEmbedder(
      baseUrl,
      model,
      resolveMaxDistance(env, SEMANTIC_MAX_COSINE_DISTANCE),
      resolveTaskPrefixes(model, env),
      env.EMBEDDINGS_API_KEY,
    );
  }
  return createLocalEmbedder(resolveMaxDistance(env, LOCAL_MAX_COSINE_DISTANCE));
}
