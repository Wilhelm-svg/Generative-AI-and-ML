/**
 * HTTP contract: auth gates, RBAC, the error envelope, correlation, validation
 * and tenant scoping.
 *
 * ── WHAT THIS REPLACES ──────────────────────────────────────────────────────
 *
 * The previous `server.test.ts` had eight tests and `integration.test.ts` had
 * twenty-eight, and between them they asserted none of the above — because none
 * of it existed. What they did contain:
 *
 *   - a conditional assertion (`if (allPreds.length > 0) { ... }`), so the test
 *     passed with zero checks whenever the array was empty;
 *   - two tests in `integration.test.ts` that computed a boolean
 *     (`hasContractFeature`, `hasChargesFeature`) and then only `console.log`ged
 *     it, so the value was assigned and discarded;
 *   - `server.close()` as the last statement of each test rather than in an
 *     `afterEach`, so a failing expect leaked the port and the next test in the
 *     file inherited the mess;
 *   - a comment referencing "missing tenure, balance, numProducts" — fields from
 *     a bank-churn dataset this model has never had.
 *
 * Every assertion here is unconditional. The store is in-memory on purpose: SQL
 * correctness is the integration suite's job, and this file is about the HTTP
 * surface.
 */

import http from "node:http";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { createServer } from "./server";
import { generateToken } from "./auth";
import { InMemoryPredictionStore } from "./store";
import { CHURN, NO_CHURN, MODEL_VERSION, decisionThreshold } from "./engine";
import { setRateLimitBackend, type RateLimitBackend } from "../../shared/security.js";

/**
 * A rate-limit backend that always allows, matching the Lua script's contract:
 * `[allowed, remaining, oldestScore]`.
 *
 * Injected because without it this suite attempted a real Redis connection on
 * every `/predict`. The limiter fails *closed* by design, so with no Redis
 * present each of those requests ended as a 503 `rate_limiter_unavailable` —
 * and because the node-redis client retries before giving up, the suite also
 * spent five minutes doing it and buried the real assertion failures under
 * hundreds of lines of `[security] Redis error`.
 *
 * Injecting a fake is the right fix rather than setting
 * `RATE_LIMIT_FAIL_OPEN=true` for the suite. Fail-closed is the behaviour that
 * ships, and a test environment that flips a security control to make tests
 * pass is testing a configuration nobody runs. This way the limiter is exercised
 * through its real code path, and both the deny and the degraded paths get
 * asserted explicitly below instead of being an ambient accident.
 */
const allowAll: RateLimitBackend = {
  eval: () => Promise.resolve([1, 59, 0]),
};

/** Denies every request, for the 429 path. */
const denyAll: RateLimitBackend = {
  eval: () => Promise.resolve([0, 0, Date.now() - 30_000]),
};

/** Throws, for the fail-closed 503 path. */
const brokenLimiter: RateLimitBackend = {
  eval: () => Promise.reject(new Error("connection refused")),
};

/** A valid Telco record. Every field the model requires, all in range. */
function validFields(
  overrides: Record<string, number | string> = {},
): Record<string, number | string> {
  return {
    tenure: 2,
    MonthlyCharges: 95,
    TotalCharges: 190,
    SeniorCitizen: 0,
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    ...overrides,
  };
}

/** A long-tenure, two-year-contract customer: the model's low-risk archetype. */
function loyalFields(): Record<string, number | string> {
  return validFields({
    tenure: 70,
    MonthlyCharges: 25,
    TotalCharges: 1750,
    InternetService: "DSL",
    Contract: "Two year",
    OnlineSecurity: "Yes",
    TechSupport: "Yes",
    PaperlessBilling: "No",
    PaymentMethod: "Bank transfer (automatic)",
  });
}

interface Reply {
  status: number;
  body: Record<string, unknown>;
  headers: http.IncomingHttpHeaders;
}

let server: http.Server;
let port: number;

beforeEach(async () => {
  setRateLimitBackend(allowAll);
  // A fresh store per test, so ordering and tenancy assertions cannot be
  // satisfied by residue from an earlier one.
  server = createServer(new InMemoryPredictionStore());
  await new Promise<void>((resolve) => server.listen(0, resolve));
  port = (server.address() as { port: number }).port;
});

afterEach(async () => {
  // Cleared so a test that installed a denying or broken backend cannot leak it
  // into the next one — the failure mode would be an unrelated test failing
  // with a 429, which is a miserable thing to debug.
  setRateLimitBackend(null);
  // In an afterEach, so a failing assertion still releases the port.
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

async function call(
  method: string,
  path: string,
  options: { body?: unknown; token?: string; headers?: Record<string, string> } = {},
): Promise<Reply> {
  const response = await fetch(`http://127.0.0.1:${port}${path}`, {
    method,
    headers: {
      ...(options.body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(options.token ? { Authorization: `Bearer ${options.token}` } : {}),
      ...options.headers,
    },
    ...(options.body === undefined ? {} : { body: JSON.stringify(options.body) }),
  });
  const text = await response.text();
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    body = { raw: text };
  }
  return {
    status: response.status,
    body: body as Record<string, unknown>,
    headers: Object.fromEntries(response.headers.entries()),
  };
}

const userToken = (): string => generateToken({ userId: "alice", role: "user" });
const otherToken = (): string => generateToken({ userId: "bob", role: "user" });
const adminToken = (): string => generateToken({ userId: "root", role: "admin" });
const readonlyToken = (): string => generateToken({ userId: "ro", role: "readonly" });

// ── Liveness and readiness ─────────────────────────────────────────────────

describe("health and status", () => {
  it("GET /health touches no dependencies", async () => {
    // If liveness consulted the database, an outage would kill a container that
    // is itself fine, and restarting it would not fix the database.
    const reply = await call("GET", "/health");
    expect(reply.status).toBe(200);
    expect(reply.body.status).toBe("healthy");
    expect(reply.body.service).toBe("ai-decision-system");
  });

  it("GET /status names the model that actually runs", async () => {
    const reply = await call("GET", "/status");
    expect(reply.status).toBe(200);
    // `/telemetry` used to report "stacked-ensemble-xgb-lgbm-rf", an
    // architecture that has no representation at inference time.
    expect(reply.body.model).toBe(MODEL_VERSION);
    expect(reply.body.modelKind).toBe("logistic-regression");
    expect(String(reply.body.model)).not.toContain("ensemble");
  });

  it("GET /status reports the decision threshold and label vocabulary", async () => {
    const reply = await call("GET", "/status");
    // Compared against the engine's own export rather than a literal, so a
    // retrain that moves the threshold does not require editing this test —
    // what matters is that /status reports whatever the engine actually uses.
    expect(reply.body.decisionThreshold).toBeCloseTo(decisionThreshold(), 10);
    expect(reply.body.labels).toEqual([CHURN, NO_CHURN]);
  });

  it("GET /status hides operational detail from anonymous callers", async () => {
    const reply = await call("GET", "/status");
    expect(reply.body.observability).toBeUndefined();
    expect(reply.body.predictions).toBeUndefined();
  });

  it("GET /status gives an admin the observability key even when degraded", async () => {
    // Present but explicitly unavailable, rather than absent: omitting it is
    // indistinguishable from "nothing has happened yet", and zeros would claim
    // the wrong one of those.
    const reply = await call("GET", "/status", { token: adminToken() });
    const observability = reply.body.observability as Record<string, unknown>;
    expect(observability.available).toBe(false);
  });
});

// ── Correlation ────────────────────────────────────────────────────────────

describe("correlation", () => {
  it("emits X-Request-Id on success", async () => {
    const reply = await call("GET", "/health");
    expect(reply.headers["x-request-id"]).toBeTruthy();
  });

  it("adopts an inbound X-Request-Id so a trace can span services", async () => {
    const reply = await call("GET", "/health", { headers: { "X-Request-Id": "trace-me" } });
    expect(reply.headers["x-request-id"]).toBe("trace-me");
  });

  it("echoes the correlation id inside error bodies", async () => {
    const reply = await call("GET", "/telemetry");
    expect(reply.status).toBe(401);
    expect(reply.body.requestId).toBe(reply.headers["x-request-id"]);
  });
});

// ── Error envelope ─────────────────────────────────────────────────────────

describe("error envelope", () => {
  it("401 carries error, code and requestId", async () => {
    const reply = await call("GET", "/telemetry");
    expect(reply.status).toBe(401);
    // The service answered `{ error: "Not found" }` with no code, so no shared
    // client could branch on the failure.
    expect(Object.keys(reply.body)).toEqual(expect.arrayContaining(["error", "code", "requestId"]));
    expect(reply.body.code).toBe("unauthorized");
  });

  it("an unknown route is 404 in the shared envelope", async () => {
    const reply = await call("GET", "/nope");
    expect(reply.status).toBe(404);
    expect(reply.body.code).toBe("not_found");
    expect(Array.isArray(reply.body.endpoints)).toBe(true);
  });

  it("a known path with the wrong verb is 405 with an Allow header", async () => {
    const reply = await call("GET", "/predict", { token: userToken() });
    expect(reply.status).toBe(405);
    expect(reply.body.code).toBe("method_not_allowed");
    expect(reply.headers.allow).toContain("POST");
  });

  it("malformed JSON is 400 invalid_json, not a 500", async () => {
    const response = await fetch(`http://127.0.0.1:${port}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${userToken()}` },
      body: "{not json",
    });
    expect(response.status).toBe(400);
    expect(((await response.json()) as Record<string, unknown>).code).toBe("invalid_json");
  });

  it("malformed percent-encoding in a path is 400 invalid_path, not a 500", async () => {
    // `decodeURIComponent` threw URIError in the router, before authorize().
    const reply = await call("GET", "/predictions/%E0%A4%A");
    expect(reply.status).toBe(400);
    expect(reply.body.code).toBe("invalid_path");
    expect(Object.keys(reply.body)).toEqual(expect.arrayContaining(["error", "code", "requestId"]));
  });

  it("an oversized body is 413 before it is parsed", async () => {
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields(), padding: "x".repeat(32 * 1024) },
    });
    expect(reply.status).toBe(413);
    expect(reply.body.code).toBe("payload_too_large");
  });
});

// ── Auth gates ─────────────────────────────────────────────────────────────

describe("authentication and authorisation", () => {
  it.each([
    ["POST", "/predict"],
    ["GET", "/predictions"],
    ["GET", "/predictions/anything"],
    ["GET", "/insights"],
    ["GET", "/telemetry"],
  ])("anonymous %s %s is 401", async (method, path) => {
    // Every one of these was wide open.
    const reply = await call(method, path, {
      body: method === "POST" ? { fields: validFields() } : undefined,
    });
    expect(reply.status).toBe(401);
  });

  it("rejects a token signed for a different service", async () => {
    // Every service shares JWT_SECRET, so the `iss` claim is the only thing
    // making a token non-portable.
    const { createJwtAuth } = await import("../../shared/auth.js");
    const foreign = createJwtAuth("enterprise-ai-copilot").generateToken({
      userId: "alice",
      role: "admin",
    });
    const reply = await call("GET", "/telemetry", { token: foreign });
    expect(reply.status).toBe(401);
  });

  it("rejects an alg:none forgery", async () => {
    const header = Buffer.from(JSON.stringify({ alg: "none", typ: "JWT" })).toString("base64url");
    const claims = Buffer.from(
      JSON.stringify({
        iss: "ai-decision-system",
        sub: "attacker",
        role: "admin",
        exp: Math.floor(Date.now() / 1000) + 3600,
      }),
    ).toString("base64url");
    const reply = await call("GET", "/telemetry", { token: `${header}.${claims}.` });
    expect(reply.status).toBe(401);
  });

  it("telemetry requires admin, not merely authentication", async () => {
    const reply = await call("GET", "/telemetry", { token: userToken() });
    expect(reply.status).toBe(403);
    expect(reply.body.code).toBe("forbidden");
  });

  it("readonly cannot submit a prediction", async () => {
    // Scoring runs a model and writes a durable row a retention team may act
    // on, so it needs `execute` — the same reasoning that keeps readonly out of
    // the planning agent's /run and the automation system's /jobs.
    const reply = await call("POST", "/predict", {
      token: readonlyToken(),
      body: { fields: validFields() },
    });
    expect(reply.status).toBe(403);
    expect(reply.body.code).toBe("forbidden");
  });

  it("readonly can read predictions", async () => {
    const reply = await call("GET", "/predictions", { token: readonlyToken() });
    expect(reply.status).toBe(200);
  });
});

// ── Validation ─────────────────────────────────────────────────────────────

describe("input validation", () => {
  it("accepts a valid record", async () => {
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });
    expect(reply.status).toBe(201);
  });

  it("rejects a non-numeric number instead of coercing it to zero", async () => {
    // `{"tenure": "banana"}` used to pass validation and score as a
    // zero-tenure customer, returning a confident recommendation.
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields({ tenure: "banana" }) },
    });
    expect(reply.status).toBe(400);
    expect(reply.body.code).toBe("invalid_field");
    expect(String(reply.body.error)).toContain("tenure");
  });

  it.each(["   ", "", "0x10", "1e1", " 5", "5 "])(
    "rejects the non-decimal string %j for a numeric field",
    async (value) => {
      // `Number("   ")` is 0, `Number("0x10")` is 16 and `Number("1e1")` is 10,
      // so each used to pass as a finite number.
      const reply = await call("POST", "/predict", {
        token: userToken(),
        body: { fields: validFields({ MonthlyCharges: value }) },
      });
      expect(reply.status).toBe(400);
      expect(reply.body.code).toBe("invalid_field");
      expect(String(reply.body.error)).toContain("MonthlyCharges");
    },
  );

  it.each<[string, number | string]>([
    ["a plain integer string", "5"],
    ["a plain decimal string", "5.5"],
    ["a JSON number", 5],
  ])("accepts %s for a numeric field", async (_label, value) => {
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields({ MonthlyCharges: value }) },
    });
    expect(reply.status).toBe(201);
  });

  it("rejects a tenure outside the trained range", async () => {
    // The model was measured at AUC 0.4924 when extrapolating across tenure
    // bands, so answering about tenure 200 would be answering confidently in a
    // region the only available measurement calls noise.
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields({ tenure: 200 }) },
    });
    expect(reply.status).toBe(400);
    expect(String(reply.body.error)).toContain("extrapolate");
  });

  it("rejects a categorical value the model has no weight for", async () => {
    // An unknown category one-hots to all zeros, which the model reads as
    // "every category absent" — a customer that cannot exist, scored without
    // complaint.
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields({ Contract: "Monthly-ish" }) },
    });
    expect(reply.status).toBe(400);
    expect(String(reply.body.error)).toContain("Contract");
  });

  it("reports every problem at once, not just the first", async () => {
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields({ tenure: -1, Contract: "nope", SeniorCitizen: 7 }) },
    });
    expect(reply.status).toBe(400);
    const message = String(reply.body.error);
    expect(message).toContain("tenure");
    expect(message).toContain("Contract");
    expect(message).toContain("SeniorCitizen");
  });

  it("rejects a missing fields object", async () => {
    const reply = await call("POST", "/predict", { token: userToken(), body: {} });
    expect(reply.status).toBe(400);
    expect(reply.body.code).toBe("invalid_field");
  });

  it("rejects an unknown label filter", async () => {
    const reply = await call("GET", "/predictions?label=maybe", { token: userToken() });
    expect(reply.status).toBe(400);
    expect(reply.body.code).toBe("invalid_field");
  });
});

// ── Prediction ─────────────────────────────────────────────────────────────

describe("POST /predict", () => {
  it("answers 201 with a label, confidence, explanation and recommendation", async () => {
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });

    expect(reply.status).toBe(201);
    expect(typeof reply.body.id).toBe("string");
    expect([CHURN, NO_CHURN]).toContain(reply.body.label);
    expect(reply.body.confidence).toBeGreaterThanOrEqual(0);
    expect(reply.body.confidence).toBeLessThanOrEqual(1);
    expect(Array.isArray(reply.body.explanation)).toBe(true);
    expect(String(reply.body.recommendation).length).toBeGreaterThan(0);
  });

  it("records which model produced the decision", async () => {
    // `predictions.model_version` existed from the beginning and nothing wrote
    // it, so every stored decision was anonymous as to its origin.
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });
    expect(reply.body.modelVersion).toBe(MODEL_VERSION);

    const stored = await call("GET", `/predictions/${String(reply.body.id)}`, {
      token: userToken(),
    });
    expect(stored.body.modelVersion).toBe(MODEL_VERSION);
  });

  it("returns a time-to-churn estimate", async () => {
    // `estimateTimeToChurn` was exported and called by no route, so the
    // Kaplan-Meier survival table was dead weight while the root README
    // advertised "WHEN they churn".
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });
    const estimate = reply.body.timeToChurn as Record<string, unknown>;
    expect(typeof estimate.medianMonths).toBe("number");
    expect(Array.isArray(estimate.rangeMonths)).toBe(true);
    expect(["low", "medium", "high"]).toContain(estimate.confidence);
  });

  it("ignores a caller-supplied id", async () => {
    // The id becomes `predictions.prediction_id`, which is UNIQUE — so letting
    // a caller choose it would let one caller block another's writes.
    const reply = await call("POST", "/predict", {
      token: userToken(),
      body: { id: "chosen-by-caller", fields: validFields() },
    });
    expect(reply.body.id).not.toBe("chosen-by-caller");
  });

  it("scores a month-to-month fibre customer as higher risk than a loyal one", async () => {
    // Directional, not a hardcoded probability: the ordering is the claim the
    // model has to honour, and it survives retraining.
    const risky = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });
    const loyal = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: loyalFields() },
    });

    expect(Number(risky.body.confidence)).toBeGreaterThan(Number(loyal.body.confidence));
  });
});

// ── Retrieval and scoping ──────────────────────────────────────────────────

describe("retrieval", () => {
  async function submit(token: string): Promise<string> {
    const reply = await call("POST", "/predict", { token, body: { fields: validFields() } });
    expect(reply.status).toBe(201);
    return String(reply.body.id);
  }

  it("round-trips a prediction", async () => {
    const token = userToken();
    const id = await submit(token);

    const reply = await call("GET", `/predictions/${id}`, { token });
    expect(reply.status).toBe(200);
    expect(reply.body.id).toBe(id);
  });

  it("an unknown id is 404", async () => {
    const reply = await call("GET", "/predictions/does-not-exist", { token: userToken() });
    expect(reply.status).toBe(404);
    expect(reply.body.code).toBe("not_found");
  });

  it("lists only the caller's own predictions", async () => {
    const alice = userToken();
    const bob = otherToken();
    await submit(alice);
    await submit(bob);

    const mine = await call("GET", "/predictions", { token: alice });
    expect(mine.status).toBe(200);
    expect(mine.body.count).toBe(1);
    expect(mine.body.userId).toBe("alice");
  });

  it("another caller's prediction reads as absent, not forbidden", async () => {
    // 404 rather than 403, so prediction ids cannot be enumerated.
    const id = await submit(userToken());
    const reply = await call("GET", `/predictions/${id}`, { token: otherToken() });
    expect(reply.status).toBe(404);
  });

  it("an admin sees every caller's predictions", async () => {
    await submit(userToken());
    await submit(otherToken());

    const reply = await call("GET", "/predictions", { token: adminToken() });
    expect(reply.body.count).toBe(2);
  });

  it("filters by label", async () => {
    const token = userToken();
    await submit(token);

    const churn = await call(`GET`, `/predictions?label=${encodeURIComponent(CHURN)}`, { token });
    expect(churn.status).toBe(200);
    const predictions = churn.body.predictions as { label: string }[];
    expect(predictions.every((prediction) => prediction.label === CHURN)).toBe(true);
  });
});

// ── Insights ───────────────────────────────────────────────────────────────

describe("GET /insights", () => {
  it("reports how many records it considered when there are too few", async () => {
    const reply = await call("GET", "/insights", { token: userToken() });
    expect(reply.status).toBe(200);
    expect(reply.body.insights).toEqual([]);
    // Reported rather than implied, so an empty list is distinguishable from
    // "no patterns found".
    expect(reply.body.recordsConsidered).toBe(0);
    expect(reply.body.recordsRequired).toBe(10);
  });

  it("produces insights once the threshold is met", async () => {
    const token = userToken();
    for (let index = 0; index < 10; index += 1) {
      const reply = await call("POST", "/predict", {
        token,
        body: { fields: validFields({ tenure: index % 60 }) },
      });
      expect(reply.status).toBe(201);
    }

    const reply = await call("GET", "/insights", { token });
    expect(reply.body.recordsConsidered).toBe(10);
    expect((reply.body.insights as unknown[]).length).toBeGreaterThanOrEqual(3);
  });

  it("is scoped, so one caller's volume does not unlock another's insights", async () => {
    const alice = userToken();
    for (let index = 0; index < 10; index += 1) {
      await call("POST", "/predict", { token: alice, body: { fields: validFields() } });
    }

    const bob = await call("GET", "/insights", { token: otherToken() });
    expect(bob.body.recordsConsidered).toBe(0);
    expect(bob.body.insights).toEqual([]);
  });
});

// ── Token issuer ───────────────────────────────────────────────────────────

describe("POST /token", () => {
  it("issues a token in the shared envelope", async () => {
    const reply = await call("POST", "/token", { body: { userId: "demo", role: "user" } });
    expect(reply.status).toBe(200);
    expect(reply.body.tokenType).toBe("Bearer");
    expect(reply.body.role).toBe("user");
    expect(Number(reply.body.expiresIn)).toBeGreaterThan(0);
    expect(String(reply.body.token).split(".")).toHaveLength(3);
  });

  it("requires a userId", async () => {
    const reply = await call("POST", "/token", { body: { role: "user" } });
    expect(reply.status).toBe(400);
    expect(reply.body.code).toBe("invalid_field");
  });

  it("rejects an unknown role", async () => {
    const reply = await call("POST", "/token", { body: { userId: "demo", role: "superuser" } });
    expect(reply.status).toBe(400);
    expect(reply.body.code).toBe("invalid_field");
  });
});

// ── Rate limiting ──────────────────────────────────────────────────────────

describe("rate limiting", () => {
  /**
   * Asserted explicitly, because until now it was an ambient accident.
   *
   * This suite made no attempt to control the limiter, so its behaviour under
   * test depended on whether a Redis happened to be listening on localhost.
   * With one, every request was allowed and the deny path was dead code; with
   * none, the limiter failed closed and a third of the suite was asserting
   * against a 503 it did not expect. Neither is a test.
   */
  it("answers 429 with a retry hint when the subject is over its limit", async () => {
    setRateLimitBackend(denyAll);
    const refused = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });

    expect(refused.status).toBe(429);
    expect(refused.body.code).toBe("rate_limited");
    // The caller is told when to come back; a bare 429 makes the client guess.
    expect(String(refused.body.error)).toMatch(/\d+s/);
  });

  it("fails closed with 503, not open, when the limiter is unreachable", async () => {
    /**
     * The security property, stated as a test.
     *
     * An unavailable limiter must not silently become an unlimited one. The
     * distinction between this and the 429 above is also why the code is
     * separate: `rate_limiter_unavailable` is an operator's problem and
     * `rate_limited` is the caller's, and a single 429 for both would send the
     * operator looking at the wrong thing.
     */
    setRateLimitBackend(brokenLimiter);
    const refused = await call("POST", "/predict", {
      token: userToken(),
      body: { fields: validFields() },
    });

    expect(refused.status).toBe(503);
    expect(refused.body.code).toBe("rate_limiter_unavailable");
  });

  it("does not rate-limit liveness, so a limiter outage cannot kill the container", async () => {
    // /health is what the Dockerfile HEALTHCHECK probes. If the limiter gated
    // it, an unreachable Redis would fail the healthcheck and — with
    // `restart: unless-stopped` — restart the container in a loop over a
    // dependency a restart cannot fix.
    setRateLimitBackend(brokenLimiter);
    expect((await call("GET", "/health")).status).toBe(200);
  });
});
