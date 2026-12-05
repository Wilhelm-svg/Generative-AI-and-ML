import { beforeEach, describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";

const hybridRetrieve = vi.fn();
vi.mock("./vectordb.js", () => ({
  DEFAULT_TOP_K: 5,
  hybridRetrieve: (...args: unknown[]) => hybridRetrieve(...args),
}));

const executeToolCall = vi.fn();
vi.mock("./tools.js", () => ({
  executeToolCall: (...args: unknown[]) => executeToolCall(...args),
}));

const { citedChunks, detectToolIntent, handleChat, principalsFor, NO_CONTEXT_ANSWER } =
  await import("./orchestrator.js");
const { InMemoryKVStore, MemoryStore } = await import("./memory.js");
const { createEmbedder } = await import("./embeddings.js");
const { HttpError } = await import("./errors.js");

import type { OrchestratorDeps } from "./orchestrator.js";
import type { MemoryStore as MemoryStoreType } from "./memory.js";
import type { TokenPayload } from "./auth.js";
import type { RetrievedChunk } from "./types.js";

const token: TokenPayload = {
  userId: "alice",
  role: "user",
  allowedTools: ["send_email", "write_db_record"],
};

function chunk(index: number, text: string): RetrievedChunk {
  return {
    id: `chunk-${index}`,
    documentName: `doc-${index}.txt`,
    chunkIndex: index,
    text,
    permissions: ["alice"],
    score: 1 / (index + 1),
  };
}

const generate = vi.fn();

function deps(overrides: Partial<OrchestratorDeps> = {}): OrchestratorDeps {
  return {
    memoryStore: new MemoryStore(new InMemoryKVStore()),
    embedder: createEmbedder({} as NodeJS.ProcessEnv),
    systemPrompt: "system",
    generate,
    ...overrides,
  };
}

beforeEach(() => {
  hybridRetrieve.mockReset();
  executeToolCall.mockReset();
  generate.mockReset();
});

describe("citedChunks", () => {
  const chunks = [chunk(0, "alpha"), chunk(1, "beta"), chunk(2, "gamma")];

  it("resolves only the markers the model actually emitted", () => {
    // Retrieval casts a wide net on purpose, so attributing every retrieved
    // chunk would make an answer look better sourced than it is.
    expect(citedChunks("As stated in [2], beta applies.", chunks)).toEqual([chunks[1]]);
    expect(citedChunks("Both [1] and [3] agree.", chunks)).toEqual([chunks[0], chunks[2]]);
  });

  it("returns nothing when the answer cites nothing", () => {
    // An uncited answer is not grounded, and saying so is the honest signal.
    expect(citedChunks("I am not sure.", chunks)).toEqual([]);
  });

  it("deduplicates repeated markers and preserves excerpt order", () => {
    expect(citedChunks("[3] then [1] then [3] again", chunks)).toEqual([chunks[0], chunks[2]]);
  });

  it("ignores markers outside the retrieved range", () => {
    // A model that invents [9] must not crash the handler or fabricate a source.
    expect(citedChunks("see [9] and [0]", chunks)).toEqual([]);
  });

  it("never returns a chunk that was not retrieved, for any answer text", () => {
    fc.assert(
      fc.property(fc.string({ maxLength: 200 }), (answer) => {
        const cited = citedChunks(answer, chunks);
        return cited.every((item) => chunks.includes(item)) && new Set(cited).size === cited.length;
      }),
      { numRuns: 300 },
    );
  });
});

describe("detectToolIntent", () => {
  it("routes an email request that carries a parseable recipient", () => {
    const intent = detectToolIntent("send email to ops@example.com about the outage");
    expect(intent?.tool).toBe("send_email");
    expect(intent?.params.to).toBe("ops@example.com");
    expect(intent?.params.subject).toBe("the outage");
  });

  it("falls through to RAG when an email request has no recipient", () => {
    // Better to answer the question than to fail an action the user cannot fix.
    expect(detectToolIntent("send email to the team about the outage")).toBeNull();
  });

  it("routes record-writing phrasing", () => {
    expect(detectToolIntent("save to database: quarterly totals")?.tool).toBe("write_db_record");
  });

  it("does not treat an ordinary question as a tool call", () => {
    expect(detectToolIntent("What is the expense policy?")).toBeNull();
    expect(detectToolIntent("Who should I email about expenses?")).toBeNull();
  });
});

describe("principalsFor", () => {
  it("grants the caller their own id, their role and the shared bucket", () => {
    expect(principalsFor(token)).toEqual(["alice", "user", "default"]);
  });
});

describe("handleChat", () => {
  it("declines to answer, and never calls the model, when nothing is retrieved", async () => {
    hybridRetrieve.mockResolvedValue([]);

    const response = await handleChat({ message: "unknown topic" }, deps(), token);

    expect(response.answer).toBe(NO_CONTEXT_ANSWER);
    expect(response.citations).toEqual([]);
    // Generating from an empty context is precisely how RAG hallucinates.
    expect(generate).not.toHaveBeenCalled();
  });

  it("answers from retrieved context and cites only what the model used", async () => {
    hybridRetrieve.mockResolvedValue([chunk(0, "Reports are due by the 5th."), chunk(1, "unused")]);
    generate.mockResolvedValue({
      content: "Reports are due by the 5th [1].",
      tokensIn: 120,
      tokensOut: 18,
      model: "test-model",
    });

    const setUsage = vi.fn();
    const response = await handleChat({ message: "When are reports due?" }, deps(), token, {
      setUsage,
    });

    expect(response.citations).toEqual([
      { documentName: "doc-0.txt", chunkId: "chunk-0", chunkIndex: 0 },
    ]);
    // Evaluation must judge the answer against the evidence it actually cited.
    expect(response.contexts).toEqual(["Reports are due by the 5th."]);
    // Usage is reported to the wrapping span so request_logs keeps one row per request.
    expect(setUsage).toHaveBeenCalledWith({ tokensIn: 120, tokensOut: 18, model: "test-model" });
  });

  it("passes the numbered excerpts and prior turns to the model", async () => {
    const store = new MemoryStore(new InMemoryKVStore());
    await store.appendInteraction("alice", "earlier question", "user");

    hybridRetrieve.mockResolvedValue([chunk(0, "Receipts required over 25 EUR.")]);
    generate.mockResolvedValue({ content: "[1]", tokensIn: 1, tokensOut: 1, model: "m" });

    await handleChat({ message: "receipts?" }, deps({ memoryStore: store }), token);

    const [systemPrompt, userPrompt] = generate.mock.calls[0] as [string, string];
    expect(systemPrompt).toBe("system");
    expect(userPrompt).toContain("[1] (doc-0.txt) Receipts required over 25 EUR.");
    expect(userPrompt).toContain("earlier question");
    expect(userPrompt).toContain("receipts?");
  });

  it("surfaces a retrieval outage as 503 rather than as an empty corpus", async () => {
    // Reporting "nothing found" during a database outage is the most misleading
    // thing this service could do: it looks like a correct, empty answer.
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    hybridRetrieve.mockRejectedValue(
      new Error('connection terminated: host=db.internal port=5432 db="ai_platform"'),
    );

    try {
      await expect(handleChat({ message: "anything" }, deps(), token)).rejects.toThrow(HttpError);
      await expect(handleChat({ message: "anything" }, deps(), token)).rejects.toMatchObject({
        status: 503,
        code: "retrieval_unavailable",
      });

      // The driver's message names the host, port and database name. That is
      // useful to an operator and useful to an attacker, so it goes to stderr
      // and the client gets the condition and its code instead.
      const thrown: unknown = await handleChat({ message: "anything" }, deps(), token).then(
        () => null,
        (error: unknown) => error,
      );
      expect((thrown as Error).message).not.toMatch(/db\.internal|5432|ai_platform/);
      expect(consoleError.mock.calls.map((call) => String(call[0])).join("\n")).toContain(
        "db.internal",
      );
    } finally {
      consoleError.mockRestore();
    }
  });

  it("executes a tool instead of retrieving when the message is an action", async () => {
    executeToolCall.mockResolvedValue({
      tool: "write_db_record",
      success: true,
      message: "Record written",
    });

    const response = await handleChat({ message: "store this: totals" }, deps(), token);

    expect(response.toolResult?.success).toBe(true);
    expect(response.citations).toEqual([]);
    expect(hybridRetrieve).not.toHaveBeenCalled();
    // The tool call must carry the token subject, not a value from the body.
    expect(executeToolCall).toHaveBeenCalledWith(
      expect.objectContaining({ tool: "write_db_record", userId: "alice" }),
      { userId: "alice", allowedTools: token.allowedTools },
      { requestId: undefined },
    );
  });

  it("passes the request id to the tool and to the model for log correlation", async () => {
    executeToolCall.mockResolvedValue({ tool: "write_db_record", success: true, message: "ok" });
    await handleChat({ message: "store this: x" }, deps(), token, undefined, "req-9");
    expect(executeToolCall.mock.calls[0][2]).toEqual({ requestId: "req-9" });

    hybridRetrieve.mockResolvedValue([chunk(0, "context")]);
    generate.mockResolvedValue({ content: "[1]", tokensIn: 1, tokensOut: 1, model: "m" });
    await handleChat({ message: "question" }, deps(), token, undefined, "req-10");
    expect(generate.mock.calls[0][2]).toBe("req-10");
  });

  describe("refusal and the evidence an answer is judged against", () => {
    it("marks the no-context path as refused, with nothing retrieved", async () => {
      hybridRetrieve.mockResolvedValue([]);

      const response = await handleChat({ message: "unknown topic" }, deps(), token);

      expect(response).toMatchObject({ refused: true, contexts: [], retrieved: [] });
    });

    it("does not call an uncited answer a refusal, and judges it against what was retrieved", async () => {
      // A confident answer with no [n] marker is exactly the ungrounded case. It
      // used to come back with no contexts, so it was never judged, and a harness
      // that counted zero citations as a refusal scored it as one.
      hybridRetrieve.mockResolvedValue([
        chunk(0, "Reports are due by the 5th."),
        chunk(1, "Other"),
      ]);
      generate.mockResolvedValue({
        content: "Reports are due by the 20th.",
        tokensIn: 1,
        tokensOut: 1,
        model: "m",
      });

      const response = await handleChat({ message: "When are reports due?" }, deps(), token);

      expect(response.refused).toBe(false);
      expect(response.citations).toEqual([]);
      expect(response.contexts).toEqual(["Reports are due by the 5th.", "Other"]);
    });

    it("judges a cited answer against only the cited chunks", async () => {
      hybridRetrieve.mockResolvedValue([chunk(0, "cited text"), chunk(1, "unused text")]);
      generate.mockResolvedValue({ content: "See [1].", tokensIn: 1, tokensOut: 1, model: "m" });

      const response = await handleChat({ message: "q" }, deps(), token);

      expect(response.refused).toBe(false);
      expect(response.contexts).toEqual(["cited text"]);
    });

    it("reports every retrieved chunk, in rank order, with its document id", async () => {
      hybridRetrieve.mockResolvedValue([
        { ...chunk(0, "a"), documentId: "doc-A" },
        { ...chunk(1, "b"), documentId: "doc-B" },
        chunk(2, "c"),
      ]);
      generate.mockResolvedValue({ content: "[2]", tokensIn: 1, tokensOut: 1, model: "m" });

      const response = await handleChat({ message: "q" }, deps(), token);

      // Retrieval is scored on this list, not on what the model chose to cite.
      expect(response.retrieved).toEqual([
        { documentId: "doc-A", documentName: "doc-0.txt", chunkId: "chunk-0", chunkIndex: 0 },
        { documentId: "doc-B", documentName: "doc-1.txt", chunkId: "chunk-1", chunkIndex: 1 },
        { documentId: null, documentName: "doc-2.txt", chunkId: "chunk-2", chunkIndex: 2 },
      ]);
    });

    it("leaves `refused` unset for a tool call", async () => {
      executeToolCall.mockResolvedValue({ tool: "write_db_record", success: true, message: "ok" });
      const response = await handleChat({ message: "store this: x" }, deps(), token);
      expect(response.refused).toBeUndefined();
    });
  });

  describe("a memory failure after the tool has acted", () => {
    const failingStore = (): MemoryStoreType => {
      const store = new MemoryStore(new InMemoryKVStore());
      vi.spyOn(store, "appendInteraction").mockRejectedValue(new Error("redis went away"));
      return store;
    };

    it("does not fail the request, and logs it with the request id", async () => {
      // The email has been sent. A 5xx here makes the client retry, and the retry
      // sends it again.
      const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
      executeToolCall.mockResolvedValue({
        tool: "send_email",
        success: true,
        message: "Email sent",
      });

      try {
        const response = await handleChat(
          { message: "send email to ops@example.com about x" },
          deps({ memoryStore: failingStore() }),
          token,
          undefined,
          "req-mem",
        );

        expect(response.toolResult?.success).toBe(true);
        const logged = consoleError.mock.calls.map((entry) => String(entry[0])).join("\n");
        expect(logged).toContain("req-mem");
        expect(logged).toContain("send_email");
        expect(logged).toContain("redis went away");
      } finally {
        consoleError.mockRestore();
      }
    });

    it("still fails the request when no side effect happened", async () => {
      // Nothing irreversible occurred, so surfacing the fault is the honest result.
      executeToolCall.mockResolvedValue({ tool: "send_email", success: false, message: "denied" });
      await expect(
        handleChat(
          { message: "send email to ops@example.com about x" },
          deps({ memoryStore: failingStore() }),
          token,
        ),
      ).rejects.toThrow(/redis went away/);

      hybridRetrieve.mockResolvedValue([]);
      await expect(
        handleChat({ message: "plain question" }, deps({ memoryStore: failingStore() }), token),
      ).rejects.toThrow(/redis went away/);
    });
  });

  it("records the turn in memory after answering", async () => {
    const store = new MemoryStore(new InMemoryKVStore());
    hybridRetrieve.mockResolvedValue([]);

    await handleChat({ message: "first" }, deps({ memoryStore: store }), token);
    await handleChat({ message: "second" }, deps({ memoryStore: store }), token);

    expect((await store.getMemory("alice"))?.recentInteractions).toEqual(["first", "second"]);
  });

  it("does not remember a turn whose generation failed", async () => {
    // A remembered turn that was never answered corrupts later context.
    const store = new MemoryStore(new InMemoryKVStore());
    hybridRetrieve.mockResolvedValue([chunk(0, "context")]);
    generate.mockRejectedValue(new Error("model exploded"));

    await expect(
      handleChat({ message: "doomed" }, deps({ memoryStore: store }), token),
    ).rejects.toThrow(/model exploded/);

    expect(await store.getMemory("alice")).toBeNull();
  });

  it("requests the configured number of candidates", async () => {
    hybridRetrieve.mockResolvedValue([]);
    await handleChat({ message: "q" }, deps({ topK: 3 }), token);

    expect(hybridRetrieve).toHaveBeenCalledWith(
      "q",
      ["alice", "user", "default"],
      expect.anything(),
      3,
    );
  });
});
