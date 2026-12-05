import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  detectHallucination,
  evaluateRAG,
  getEvalRows,
  getEvalSummary,
  saveEvalResult,
  scoreAnswerRelevance,
  scoreGroundedness,
} from "./evaluation.js";

// vi.mock is hoisted above the import, so no top-level await is needed (which the
// service tsconfigs that compile shared/** reject with TS1378).
const { query } = vi.hoisted(() => ({ query: vi.fn() }));
vi.mock("./db.js", () => ({
  getDbAsync: () => Promise.resolve({ query: (...args: unknown[]) => query(...args) }),
}));

/**
 * The judge is exercised against a stubbed `fetch`: no key exists in CI and a
 * real call would be billable. What matters here is what each *failure* turns
 * into, because the old code turned every one of them into a plausible value
 * (0.5, or "not hallucinated") that then went into the averages.
 */

const originalFetch = globalThis.fetch;

function completion(content: string, finishReason = "stop"): Response {
  return new Response(
    JSON.stringify({ choices: [{ message: { content }, finish_reason: finishReason }] }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}

function stubFetch(responder: () => Response | Promise<Response>): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(responder()));
  globalThis.fetch = fetchMock;
  return fetchMock;
}

beforeEach(() => {
  query.mockReset();
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("judge scores", () => {
  it("returns the judge's score and reasoning when it answers properly", async () => {
    stubFetch(() => completion('{"score": 0.8, "reasoning": "mostly supported"}'));

    expect(await scoreGroundedness("q", "a", "ctx", "key")).toEqual({
      score: 0.8,
      reasoning: "mostly supported",
      judgeFailed: false,
    });
    expect(await scoreAnswerRelevance("q", "a", "key")).toMatchObject({ score: 0.8 });
  });

  it("clamps a score outside the range rather than failing the row", async () => {
    stubFetch(() => completion('{"score": 7}'));
    expect((await scoreGroundedness("q", "a", "ctx", "key")).score).toBe(1);

    stubFetch(() => completion('{"score": -3}'));
    expect((await scoreAnswerRelevance("q", "a", "key")).score).toBe(0);
  });

  it("reports a failure as null, never as a middling 0.5", async () => {
    const failures: [string, () => Response][] = [
      ["HTTP error", () => new Response("rate limited", { status: 429 })],
      ["not JSON", () => completion("I think it is fine.")],
      ["no score", () => completion('{"reasoning": "forgot the score"}')],
      ["non-numeric score", () => completion('{"score": "high"}')],
      ["empty content", () => completion("   ")],
      ["truncated", () => completion('{"score": 0.9, "reasoning": "cut', "length")],
    ];

    for (const [label, responder] of failures) {
      stubFetch(responder);
      for (const result of [
        await scoreGroundedness("q", "a", "ctx", "key"),
        await scoreAnswerRelevance("q", "a", "key"),
      ]) {
        expect(result, label).toMatchObject({ score: null, judgeFailed: true });
      }
    }
  });

  it("reports a network failure as null", async () => {
    globalThis.fetch = vi.fn().mockRejectedValue(new TypeError("fetch failed")) as never;
    expect(await scoreGroundedness("q", "a", "ctx", "key")).toMatchObject({
      score: null,
      judgeFailed: true,
    });
  });

  it("gives the judge room for a reasoning model's tokens", async () => {
    // Groq counts reasoning tokens as output (https://console.groq.com/docs/reasoning),
    // so a 256-token cap could be consumed before the verdict began.
    const fetchMock = stubFetch(() => completion('{"score": 1}'));

    await scoreGroundedness("q", "a", "ctx", "key");

    const [, init] = fetchMock.mock.calls[0] as [string, { body: string }];
    const body = JSON.parse(init.body) as Record<string, unknown>;
    expect(body).not.toHaveProperty("max_tokens");
    expect(body.max_completion_tokens).toBeGreaterThanOrEqual(1024);
  });
});

describe("detectHallucination", () => {
  it("returns the verdict and confidence", async () => {
    stubFetch(() => completion('{"hallucinated": true, "confidence": 0.9, "reasoning": "20th"}'));

    expect(await detectHallucination("a", "ctx", "key")).toEqual({
      hallucinated: true,
      confidence: 0.9,
      reasoning: "20th",
      judgeFailed: false,
    });
  });

  it("keeps a clear verdict whose confidence is missing", async () => {
    stubFetch(() => completion('{"hallucinated": false}'));

    expect(await detectHallucination("a", "ctx", "key")).toMatchObject({
      hallucinated: false,
      confidence: null,
      judgeFailed: false,
    });
  });

  it("fails open to null, not to 'not hallucinated'", async () => {
    // "Could not check" and "checked and clean" are different claims. Reporting the
    // second for the first is how a judge outage reads as a perfect hallucination rate.
    for (const responder of [
      () => new Response("down", { status: 503 }),
      () => completion("no idea"),
      () => completion('{"hallucinated": "maybe"}'),
      () => completion("{}"),
    ]) {
      stubFetch(responder);
      expect(await detectHallucination("a", "ctx", "key")).toEqual({
        hallucinated: null,
        confidence: null,
        reasoning: "Evaluation failed",
        judgeFailed: true,
      });
    }
  });
});

describe("evaluateRAG", () => {
  it("flags the row when any one of the three judge calls failed", async () => {
    let call = 0;
    stubFetch(() => {
      call += 1;
      // Calls are issued together; fail only the second.
      return call === 2
        ? new Response("boom", { status: 500 })
        : completion('{"score": 0.5, "hallucinated": false}');
    });

    const result = await evaluateRAG("q", "a", "ctx", "key");

    expect(result.judgeFailed).toBe(true);
    const nulls = [result.groundedness, result.answerRelevance, result.hallucinated].filter(
      (value) => value === null,
    );
    expect(nulls).toHaveLength(1);
  });

  it("is clean when every call succeeds", async () => {
    stubFetch(() => completion('{"score": 0.7, "hallucinated": false, "confidence": 0.6}'));

    expect(await evaluateRAG("q", "a", "ctx", "key")).toMatchObject({
      groundedness: 0.7,
      answerRelevance: 0.7,
      hallucinated: false,
      hallucinationConfidence: 0.6,
      judgeFailed: false,
    });
  });
});

describe("saveEvalResult", () => {
  it("stores a failed verdict as NULL and records the failure beside the reasoning", async () => {
    query.mockResolvedValue({ rows: [] });

    await saveEvalResult(
      "proj",
      "rag",
      "q",
      "a",
      {
        groundedness: null,
        answerRelevance: 0.8,
        hallucinated: null,
        judgeFailed: true,
        reasoning: { groundedness: "Evaluation failed", answerRelevance: "ok", hallucination: "x" },
      },
      "run-1:4",
    );

    const [sql, values] = query.mock.calls[0] as [string, unknown[]];
    expect(sql).toMatch(/INSERT INTO eval_results/);
    expect(values.slice(0, 8)).toEqual(["proj", "rag", "run-1:4", "q", "a", null, 0.8, null]);
    expect(JSON.parse(String(values[8]))).toMatchObject({
      judge_failed: true,
      answerRelevance: "ok",
    });
  });

  it("does not throw when the insert fails", async () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    query.mockRejectedValue(new Error("db down"));
    try {
      await expect(saveEvalResult("p", "rag", "q", "a", {})).resolves.toBeUndefined();
      expect(consoleError).toHaveBeenCalled();
    } finally {
      consoleError.mockRestore();
    }
  });
});

describe("getEvalSummary", () => {
  const summaryRow = { total_evals: 3, judged_evals: 2, judge_failed_evals: 1 };

  it("is unscoped by default, which keeps existing callers working", async () => {
    query.mockResolvedValue({ rows: [summaryRow] });

    expect(await getEvalSummary("proj")).toEqual(summaryRow);

    const [, values] = query.mock.calls[0] as [string, unknown[]];
    expect(values).toEqual(["proj", null]);
  });

  it("scopes to a request id prefix without interpolating it into the SQL", async () => {
    query.mockResolvedValue({ rows: [summaryRow] });

    await getEvalSummary("proj", { queryIdPrefix: "run-9:" });

    const [sql, values] = query.mock.calls[0] as [string, unknown[]];
    expect(values).toEqual(["proj", "run-9:"]);
    expect(sql).not.toContain("run-9");
    // starts_with, not LIKE: a prefix containing % or _ must not become a pattern.
    expect(sql).toMatch(/starts_with\(query_id, \$2\)/);
  });

  it("excludes rows with a missing verdict from the averages and the rate denominator", async () => {
    query.mockResolvedValue({ rows: [summaryRow] });

    await getEvalSummary("proj");

    const [sql] = query.mock.calls[0] as [string, unknown[]];
    // AVG skips NULLs; COUNT(hallucination) counts only rows that have a verdict.
    expect(sql).toMatch(/AVG\(groundedness\)/);
    expect(sql).toMatch(/NULLIF\(COUNT\(hallucination\),0\)/);
    expect(sql).toMatch(/judged_evals/);
    expect(sql).toMatch(/judge_failed_evals/);
  });
});

describe("getEvalRows", () => {
  it("returns per-request verdicts for a scope, bounded", async () => {
    const rows = [{ query_id: "run-9:1", judged: true, hallucinated: false }];
    query.mockResolvedValue({ rows });

    expect(await getEvalRows("proj", { queryIdPrefix: "run-9:" })).toEqual(rows);

    const [sql, values] = query.mock.calls[0] as [string, unknown[]];
    expect(values).toEqual(["proj", "run-9:", 2000]);
    expect(sql).toMatch(/LIMIT \$3/);
  });

  it("defaults to no scope", async () => {
    query.mockResolvedValue({ rows: [] });
    await getEvalRows("proj");
    expect((query.mock.calls[0] as [string, unknown[]])[1].slice(0, 2)).toEqual(["proj", null]);
  });
});
