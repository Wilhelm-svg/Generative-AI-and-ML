import { afterEach, describe, expect, it, vi } from "vitest";
import { createEmbedder, EMBEDDING_DIMENSIONS, localEmbedding } from "./embeddings.js";
import { cosineSimilarity } from "./ranking.js";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

/** A well-formed provider response with `count` vectors of the right width. */
function embeddingsResponse(count: number, dimensions = EMBEDDING_DIMENSIONS): Response {
  return new Response(
    JSON.stringify({
      data: Array.from({ length: count }, () => ({
        embedding: new Array<number>(dimensions).fill(0.01),
      })),
    }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}

describe("local embedder", () => {
  it("produces deterministic unit vectors of the column's dimension", async () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    expect(embedder.name).toBe("local-lexical");

    const first = await embedder.embed("quarterly expense policy");
    const second = await embedder.embed("quarterly expense policy");

    // The vector column is vector(768); a mismatch fails at insert time.
    expect(first).toHaveLength(EMBEDDING_DIMENSIONS);
    expect(first).toEqual(second);

    const magnitude = Math.sqrt(first.reduce((total, value) => total + value * value, 0));
    expect(magnitude).toBeCloseTo(1, 5);
  });

  it("separates related from unrelated text across the relevance threshold", () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    const query = localEmbedding("what is the expense report deadline");
    const related = localEmbedding("expense reports must be submitted by the 5th of each month");
    const unrelated = localEmbedding("zzzz qqqq unmatchable gibberish token");

    const relatedDistance = 1 - cosineSimilarity(query, related);
    const unrelatedDistance = 1 - cosineSimilarity(query, unrelated);

    expect(relatedDistance).toBeLessThan(unrelatedDistance);

    // Retrieval filters on this ceiling, so the threshold has to fall between
    // the two. Otherwise the service either never finds anything or never
    // admits that it found nothing.
    expect(relatedDistance).toBeLessThan(embedder.maxCosineDistance);
    expect(unrelatedDistance).toBeGreaterThan(embedder.maxCosineDistance);
  });
});

describe("provider selection", () => {
  it("falls back to the local embedder when no endpoint is configured", () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    expect(embedder.name).toBe("local-lexical");
    // The lexical fallback matches wording rather than meaning, so it needs a
    // looser relevance ceiling than a neural encoder.
    expect(embedder.maxCosineDistance).toBeCloseTo(0.75);
  });

  it("uses a remote provider when one is configured, with a tighter ceiling", () => {
    const embedder = createEmbedder({
      EMBEDDINGS_BASE_URL: "http://localhost:11434/v1",
    } as NodeJS.ProcessEnv);

    expect(embedder.name).toBe("remote:nomic-embed-text-v1.5");
    expect(embedder.maxCosineDistance).toBeCloseTo(0.3);
    expect(embedder.dimensions).toBe(EMBEDDING_DIMENSIONS);
  });

  it("honours an explicit relevance ceiling override", () => {
    const embedder = createEmbedder({ RETRIEVAL_MAX_DISTANCE: "0.42" } as NodeJS.ProcessEnv);
    expect(embedder.maxCosineDistance).toBeCloseTo(0.42);
  });

  it("ignores a nonsensical ceiling rather than disabling the relevance filter", () => {
    // A zero or negative ceiling would match nothing at all; a non-numeric value
    // must not silently become NaN, which compares false against everything.
    for (const value of ["0", "-1", "not-a-number", ""]) {
      const embedder = createEmbedder({ RETRIEVAL_MAX_DISTANCE: value } as NodeJS.ProcessEnv);
      expect(embedder.maxCosineDistance).toBeCloseTo(0.75);
    }
  });
});

describe("remote embedder", () => {
  const env = {
    EMBEDDINGS_BASE_URL: "http://localhost:11434/v1/",
    EMBEDDINGS_MODEL: "nomic-embed-text-v1.5",
    EMBEDDINGS_API_KEY: "secret-key",
  } as NodeJS.ProcessEnv;

  it("posts to /embeddings with the model, input and bearer credential", async () => {
    const fetchMock = vi.fn().mockResolvedValue(embeddingsResponse(1));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const vector = await createEmbedder(env).embed("expense policy");

    expect(vector).toHaveLength(EMBEDDING_DIMENSIONS);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    // The trailing slash in the base URL must not produce a double slash.
    expect(url).toBe("http://localhost:11434/v1/embeddings");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer secret-key");
    // nomic-embed-text-v1.5 needs a task prefix; omitted intent means a document.
    expect(JSON.parse(String(init.body))).toEqual({
      model: "nomic-embed-text-v1.5",
      input: ["search_document: expense policy"],
    });
  });

  it("omits the Authorization header when no key is configured", async () => {
    const fetchMock = vi.fn().mockResolvedValue(embeddingsResponse(1));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await createEmbedder({
      EMBEDDINGS_BASE_URL: "http://localhost:11434/v1",
    } as NodeJS.ProcessEnv).embed("text");

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect((init.headers as Record<string, string>).Authorization).toBeUndefined();
  });

  it("splits a large batch into requests the provider will accept", async () => {
    const fetchMock = vi.fn().mockImplementation((_url: string, init: RequestInit) => {
      const { input } = JSON.parse(String(init.body)) as { input: string[] };
      return Promise.resolve(embeddingsResponse(input.length));
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const texts = Array.from({ length: 70 }, (_, i) => `chunk ${i}`);
    const vectors = await createEmbedder(env).embedAll(texts);

    // One vector per chunk, or ingestion would associate embeddings with the
    // wrong text.
    expect(vectors).toHaveLength(70);
    expect(fetchMock).toHaveBeenCalledTimes(3); // 32 + 32 + 6
    for (const call of fetchMock.mock.calls) {
      const { input } = JSON.parse(String((call as [string, RequestInit])[1].body)) as {
        input: string[];
      };
      expect(input.length).toBeLessThanOrEqual(32);
    }
  });

  it("rejects vectors of the wrong width, without retrying a permanent fault", async () => {
    // document_chunks.embedding is vector(768); a mismatch means the wrong model
    // is configured. Silently padding or truncating would corrupt every distance,
    // and retrying cannot make a 384-dimension model return 768 values.
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(embeddingsResponse(1, 384)));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(createEmbedder(env).embed("text")).rejects.toThrow(
      /returned 384-dimension vectors/,
    );
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("rejects a response with the wrong number of vectors, without retrying", async () => {
    // A vector count that does not match the input count would pair embeddings
    // with the wrong chunks, which is worse than failing.
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(embeddingsResponse(1)));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(createEmbedder(env).embedAll(["a", "b"])).rejects.toThrow(
      /returned 1 vectors for 2 inputs/,
    );
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not retry a client error", async () => {
    // A 400 is a bad request, not a transient fault; retrying cannot fix it.
    const fetchMock = vi.fn().mockResolvedValue(new Response("bad model", { status: 400 }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(createEmbedder(env).embed("text")).rejects.toThrow(/400/);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("retries a rate limit and succeeds", async () => {
    let call = 0;
    const fetchMock = vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(
          ++call === 1 ? new Response("slow down", { status: 429 }) : embeddingsResponse(1),
        ),
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const vector = await createEmbedder(env).embed("text");

    expect(vector).toHaveLength(EMBEDDING_DIMENSIONS);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});

describe("task prefixes", () => {
  // https://huggingface.co/nomic-ai/nomic-embed-text-v1.5: "the text prompt must
  // include a task instruction prefix"; documents are embedded as
  // `search_document: <text>` and user queries as `search_query: <text>`.
  const base = { EMBEDDINGS_BASE_URL: "http://localhost:11434/v1" };

  /** The `input` array of every request the embedder sent. */
  const sentInputs = (fetchMock: ReturnType<typeof vi.fn>): string[][] =>
    fetchMock.mock.calls.map(
      (call) =>
        (JSON.parse(String((call as [string, RequestInit])[1].body)) as { input: string[] }).input,
    );

  const stub = (): ReturnType<typeof vi.fn> => {
    const fetchMock = vi.fn().mockImplementation((_url: string, init: RequestInit) => {
      const { input } = JSON.parse(String(init.body)) as { input: string[] };
      return Promise.resolve(embeddingsResponse(input.length));
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    return fetchMock;
  };

  it("prefixes documents and queries differently for the default nomic model", async () => {
    const fetchMock = stub();
    const embedder = createEmbedder(base as NodeJS.ProcessEnv);

    await embedder.embed("how do I claim expenses", "query");
    await embedder.embed("Expenses are due by the 5th.", "document");
    await embedder.embedAll(["first chunk", "second chunk"], "document");

    expect(sentInputs(fetchMock)).toEqual([
      ["search_query: how do I claim expenses"],
      ["search_document: Expenses are due by the 5th."],
      ["search_document: first chunk", "search_document: second chunk"],
    ]);
  });

  it("applies the prefix to every batch of a large ingest", async () => {
    const fetchMock = stub();
    const texts = Array.from({ length: 70 }, (_, i) => `chunk ${i}`);

    await createEmbedder(base as NodeJS.ProcessEnv).embedAll(texts);

    const inputs = sentInputs(fetchMock).flat();
    expect(inputs).toHaveLength(70);
    expect(inputs.every((input) => input.startsWith("search_document: "))).toBe(true);
  });

  it("sends raw text for a model that does not use task prefixes", async () => {
    const fetchMock = stub();
    const embedder = createEmbedder({
      ...base,
      EMBEDDINGS_MODEL: "text-embedding-3-small",
    } as NodeJS.ProcessEnv);

    await embedder.embed("a question", "query");
    await embedder.embed("a passage", "document");

    expect(sentInputs(fetchMock)).toEqual([["a question"], ["a passage"]]);
  });

  it("recognises the Ollama spelling of the nomic model", async () => {
    const fetchMock = stub();
    await createEmbedder({
      ...base,
      EMBEDDINGS_MODEL: "nomic-embed-text:latest",
    } as NodeJS.ProcessEnv).embed("q", "query");

    expect(sentInputs(fetchMock)).toEqual([["search_query: q"]]);
  });

  it("falls back to the nomic default, and its prefixes, when the model variable is blank", async () => {
    // compose forwards an unset EMBEDDINGS_MODEL as "". `??` kept the blank, which
    // sent an empty model name and, with it, no prefixes at all.
    const fetchMock = stub();
    const embedder = createEmbedder({ ...base, EMBEDDINGS_MODEL: "  " } as NodeJS.ProcessEnv);

    await embedder.embed("q", "query");

    expect(embedder.name).toBe("remote:nomic-embed-text-v1.5");
    expect(sentInputs(fetchMock)).toEqual([["search_query: q"]]);
  });

  it("can be forced on or off with EMBEDDINGS_TASK_PREFIXES", async () => {
    const fetchMock = stub();
    await createEmbedder({
      ...base,
      EMBEDDINGS_MODEL: "my-finetune",
      EMBEDDINGS_TASK_PREFIXES: "nomic",
    } as NodeJS.ProcessEnv).embed("q", "query");
    await createEmbedder({
      ...base,
      EMBEDDINGS_TASK_PREFIXES: "none",
    } as NodeJS.ProcessEnv).embed("q", "query");

    expect(sentInputs(fetchMock)).toEqual([["search_query: q"], ["q"]]);
  });

  it("rejects an unknown EMBEDDINGS_TASK_PREFIXES value at startup", () => {
    expect(() =>
      createEmbedder({ ...base, EMBEDDINGS_TASK_PREFIXES: "bge" } as NodeJS.ProcessEnv),
    ).toThrow(/auto, nomic or none/);
  });

  it("leaves the local lexical fallback untouched by intent", async () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    const asDocument = await embedder.embed("expense policy", "document");
    const asQuery = await embedder.embed("expense policy", "query");

    expect(asQuery).toEqual(asDocument);
    expect(asDocument).toEqual(localEmbedding("expense policy"));
    expect(await embedder.embedAll(["expense policy"], "query")).toEqual([asDocument]);
  });
});

describe("the semantic flag is declared, not inferred", () => {
  /**
   * Why this matters more than it looks.
   *
   * Every retrieval figure this service publishes depends on which provider was
   * live: the fallback matches shared characters while the evaluation queries
   * are deliberately paraphrased, so precision and recall mean different things
   * in the two regimes. `scripts/evaluate.mjs` therefore enforces its retrieval
   * gates only when the embedder is semantic.
   *
   * It used to determine that by regex-matching the provider *name* for
   * "lexical". That made the correctness of a gated metric depend on a string
   * that exists for logging — and a new provider named something innocuous
   * would have been scored and gated as semantic without anyone deciding so.
   *
   * The flag is now a property of the Embedder, which means adding a provider
   * forces the question to be answered, and these tests fail if either existing
   * answer is changed by accident.
   */
  it("reports the local fallback as not semantic", () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    expect(embedder.name).toBe("local-lexical");
    expect(embedder.semantic).toBe(false);
  });

  it("reports a configured remote endpoint as semantic", () => {
    const embedder = createEmbedder({
      EMBEDDINGS_BASE_URL: "http://localhost:11434/v1",
      EMBEDDINGS_MODEL: "nomic-embed-text-v1.5",
    } as NodeJS.ProcessEnv);
    expect(embedder.name).toContain("remote");
    expect(embedder.semantic).toBe(true);
  });

  it("treats a blank base URL as absent rather than as a configured provider", () => {
    // docker-compose forwards unset variables as the empty string, which is how
    // a whole service once read "" instead of its defaults. A blank value here
    // must fall back to the lexical embedder and report semantic: false — not
    // claim a remote provider that was never configured.
    const embedder = createEmbedder({ EMBEDDINGS_BASE_URL: "" } as NodeJS.ProcessEnv);
    expect(embedder.semantic).toBe(false);
    expect(embedder.name).toBe("local-lexical");
  });

  it("keeps the flag consistent with the 768-dimension contract", () => {
    // Both providers must satisfy the vector(768) column regardless of regime.
    for (const env of [
      {} as NodeJS.ProcessEnv,
      { EMBEDDINGS_BASE_URL: "http://localhost:11434/v1" } as NodeJS.ProcessEnv,
    ]) {
      expect(createEmbedder(env).dimensions).toBe(EMBEDDING_DIMENSIONS);
    }
  });
});
