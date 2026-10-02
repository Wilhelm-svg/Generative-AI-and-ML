/**
 * HTTP contract smoke test against a live instance.
 *
 * The unit suite verifies these behaviours against an in-process server with an
 * in-memory store. This verifies them against the real container, real Postgres
 * and real Redis, because the two can disagree — and on this service they did,
 * completely. Every statement in pgStore.ts named columns that do not exist
 * (`input_fields` against a schema with `input_features`, `label` against
 * `prediction`, `explanation` against `top_features`), it inserted a
 * `randomUUID()` into a `SERIAL` primary key, and it never supplied
 * `prediction_id`, which is `UNIQUE NOT NULL`. So `POST /predict` answered 500
 * for every caller in the deployed image while the entire unit suite passed
 * green, because the suite never touched Postgres.
 *
 *   docker compose up -d postgres redis ai-decision-system   # from pythonProject/
 *   npm run smoke
 *
 * Division of labour with the evaluation harness: this script asks "does the
 * deployed service behave?" and makes no claim about whether the model is any
 * good. `npm run evaluate` answers that, hermetically, against a labelled
 * holdout. Two separate questions, two separate exit codes — a run that fails
 * should say which one broke.
 *
 * Exits non-zero if any assertion fails.
 */

const BASE = process.env.BASE_URL ?? "http://localhost:4000";

let passed = 0;
const failures = [];

function check(name, condition, detail = "") {
  if (condition) {
    passed += 1;
    console.log(`  ok   ${name}`);
  } else {
    failures.push(`${name}${detail ? ` — ${detail}` : ""}`);
    console.log(`  FAIL ${name}${detail ? ` — ${detail}` : ""}`);
  }
}

async function call(method, path, { body, token, headers = {}, rawBody } = {}) {
  const response = await fetch(BASE + path, {
    method,
    headers: {
      ...(body || rawBody ? { "Content-Type": "application/json" } : {}),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...headers,
    },
    body: rawBody ?? (body ? JSON.stringify(body) : undefined),
  });
  const text = await response.text();
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    json = { raw: text };
  }
  return { status: response.status, body: json, headers: response.headers };
}

/**
 * A customer inside the training ranges.
 *
 * All eighteen required fields, with categorical values drawn from the model's
 * own one-hot categories. The service README's curl example omitted four of
 * these and used `"Churn"` capitalisation the validator does not accept, so
 * copying it produced a 400 — the example had clearly never been run.
 */
function customer(overrides = {}) {
  return {
    fields: {
      tenure: 2,
      MonthlyCharges: 94.4,
      TotalCharges: 188.8,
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
    },
  };
}

console.log(`Smoke test against ${BASE}\n`);

// ── Tokens ────────────────────────────────────────────────────────────────

const issued = await call("POST", "/token", {
  body: { userId: `smoke-${Date.now()}`, role: "user" },
});
if (issued.status !== 200) {
  console.error(
    `Cannot mint a token (${issued.status}). The image sets NODE_ENV=production, which ` +
      `disables /token; the compose stack sets ENABLE_DEMO_TOKEN_ENDPOINT=true.`,
  );
  process.exit(1);
}
const user = issued.body.token;
const admin = (await call("POST", "/token", { body: { userId: "smoke-admin", role: "admin" } }))
  .body.token;
const other = (await call("POST", "/token", { body: { userId: "smoke-other", role: "user" } })).body
  .token;
const readonly = (await call("POST", "/token", { body: { userId: "smoke-ro", role: "readonly" } }))
  .body.token;

console.log("token issuance");
{
  check("token response names its type", issued.body.tokenType === "Bearer");
  check("token response states expiry", Number(issued.body.expiresIn) > 0);
  check("token response echoes the role", issued.body.role === "user");

  const noUser = await call("POST", "/token", { body: { role: "user" } });
  check("missing userId is 400", noUser.status === 400, `got ${noUser.status}`);

  const badRole = await call("POST", "/token", { body: { userId: "x", role: "superuser" } });
  check("unknown role is 400", badRole.status === 400, `got ${badRole.status}`);
}

console.log("\ncorrelation and error envelope");
{
  const health = await call("GET", "/health");
  check("GET /health is 200", health.status === 200);
  check("health touches no dependencies", health.body.status === "healthy");
  check("X-Request-Id present on success", Boolean(health.headers.get("x-request-id")));

  const adopted = await call("GET", "/health", { headers: { "X-Request-Id": "smoke-trace-1" } });
  check("inbound X-Request-Id is adopted", adopted.headers.get("x-request-id") === "smoke-trace-1");

  // The envelope was `{ error: string }` with no code and no correlation id, so
  // no shared client could treat this service like its four siblings.
  const failed = await call("GET", "/predictions");
  check("error body carries requestId", typeof failed.body.requestId === "string");
  check("error body carries a machine-readable code", failed.body.code === "unauthorized");
  check("error requestId matches the header", failed.body.requestId === failed.headers.get("x-request-id"));
}

console.log("\nauthentication and authorisation");
{
  // Every one of these answered 200 before this work — including the one that
  // returns named customers' contracts, tenures and payment methods.
  const anon = await call("POST", "/predict", { body: customer() });
  check("anonymous predict is 401", anon.status === 401, `got ${anon.status}`);
  check("anonymous list is 401", (await call("GET", "/predictions")).status === 401);
  check("anonymous insights is 401", (await call("GET", "/insights")).status === 401);
  check("anonymous telemetry is 401", (await call("GET", "/telemetry")).status === 401);
  check(
    "non-admin telemetry is 403",
    (await call("GET", "/telemetry", { token: user })).status === 403,
  );
  check(
    "admin telemetry is 200",
    (await call("GET", "/telemetry", { token: admin })).status === 200,
  );

  // /predict requires `execute`, not `chat`: it runs a model and writes a
  // durable row a retention team may act on, so readonly must not reach it —
  // the same exclusion the planning agent's /run and the automation /jobs apply.
  const asReadonly = await call("POST", "/predict", { token: readonly, body: customer() });
  check("readonly cannot predict", asReadonly.status === 403, `got ${asReadonly.status}`);
  check("...with code forbidden", asReadonly.body.code === "forbidden");
  check(
    "readonly can still read",
    (await call("GET", "/predictions", { token: readonly })).status === 200,
  );

  const forged = await call("GET", "/predictions", { token: "not.a.jwt" });
  check("a malformed token is 401", forged.status === 401, `got ${forged.status}`);
}

console.log("\nroute semantics");
{
  const wrongVerb = await call("DELETE", "/predictions", { token: user });
  check("DELETE /predictions is 405", wrongVerb.status === 405, `got ${wrongVerb.status}`);
  check("405 sends an Allow header", Boolean(wrongVerb.headers.get("allow")));

  const getOnPredict = await call("GET", "/predict", { token: user });
  check("GET /predict is 405", getOnPredict.status === 405, `got ${getOnPredict.status}`);

  const unknown = await call("GET", "/nope");
  check("unknown route is 404", unknown.status === 404);
  check("404 lists the real endpoints", Array.isArray(unknown.body.endpoints));

  const root = await call("GET", "/");
  check("GET / is 200", root.status === 200);
  check("root names the served model version", typeof root.body.modelVersion === "string");
  check(
    "root does not advertise a stacked ensemble",
    !JSON.stringify(root.body).includes("stacked-ensemble"),
    JSON.stringify(root.body.modelVersion),
  );
}

console.log("\nreadiness");
{
  const status = await call("GET", "/status");
  check("GET /status is 200", status.status === 200, JSON.stringify(status.body).slice(0, 160));
  check("database reported connected", status.body.database === "connected", String(status.body.database));
  check("status is ok", status.body.status === "ok", String(status.body.status));
  check("model kind is stated honestly", status.body.modelKind === "logistic-regression");
  check(
    "does not name a model that never runs",
    !String(status.body.model).includes("stacked-ensemble"),
    String(status.body.model),
  );
  check("decision threshold is reported", typeof status.body.decisionThreshold === "number");
  check("required field count is 18", status.body.requiredFields === 18, String(status.body.requiredFields));
  check("labels are the engine's own", Array.isArray(status.body.labels) && status.body.labels.includes("Churn"));
  check("anonymous /status hides spend", status.body.observability === undefined);

  const asAdmin = await call("GET", "/status", { token: admin });
  check("admin /status includes the ledger", asAdmin.body.observability !== undefined);
  check("ledger reports availability explicitly", asAdmin.body.observability?.available === true);
  // Distinguishable from "cost nothing": an unpriced model has an unknown cost.
  check(
    "ledger separates unpriced requests",
    typeof asAdmin.body.observability?.unpriced_requests === "number",
  );
  check("admin /status includes prediction stats", asAdmin.body.predictions !== undefined);
}

console.log("\nrequest validation");
{
  // `{"tenure": "banana"}` used to pass validation and score as a zero-tenure
  // customer, returning a confident label with a recommendation attached.
  const nonNumeric = await call("POST", "/predict", {
    token: user,
    body: customer({ tenure: "banana" }),
  });
  check("non-numeric tenure is 400", nonNumeric.status === 400, `got ${nonNumeric.status}`);
  check("...with code invalid_field", nonNumeric.body.code === "invalid_field");
  check(
    "400 names the offending field",
    String(nonNumeric.body.error ?? "").includes("tenure"),
    String(nonNumeric.body.error),
  );

  const outOfRange = await call("POST", "/predict", {
    token: user,
    body: customer({ tenure: 200 }),
  });
  check("out-of-range tenure is 400", outOfRange.status === 400, `got ${outOfRange.status}`);
  check(
    "...and explains the training range rather than clamping",
    /training data/i.test(String(outOfRange.body.error)),
    String(outOfRange.body.error),
  );

  const badEnum = await call("POST", "/predict", {
    token: user,
    body: customer({ Contract: "Monthly" }),
  });
  check("unknown category is 400", badEnum.status === 400, `got ${badEnum.status}`);
  check(
    "...and lists the permitted values",
    String(badEnum.body.error ?? "").includes("Month-to-month"),
    String(badEnum.body.error),
  );

  const missing = await call("POST", "/predict", { token: user, body: { fields: { tenure: 5 } } });
  check("missing fields is 400", missing.status === 400);
  // All problems at once, not one 400 per round trip.
  check(
    "400 reports every problem at once",
    String(missing.body.error ?? "").split(";").length > 5,
    String(missing.body.error).slice(0, 120),
  );

  const notJson = await call("POST", "/predict", { token: user, rawBody: "{not json" });
  check("malformed JSON is 400", notJson.status === 400, `got ${notJson.status}`);
  check("...with code invalid_json", notJson.body.code === "invalid_json");

  const oversized = await call("POST", "/predict", {
    token: user,
    rawBody: JSON.stringify({ fields: { pad: "x".repeat(32 * 1024) } }),
  });
  check("oversized body is 413", oversized.status === 413, `got ${oversized.status}`);
  check("...with code payload_too_large", oversized.body.code === "payload_too_large");
}

console.log("\nprediction (real model, real database)");
let predictionId;
{
  // A month-to-month fibre customer two months in on electronic check: the
  // highest-risk combination in the training data.
  const created = await call("POST", "/predict", { token: user, body: customer() });
  check("predict is 201", created.status === 201, JSON.stringify(created.body).slice(0, 200));
  predictionId = created.body.id;

  check("response carries an id", typeof predictionId === "string" && predictionId.length > 0);
  check(
    "label is one of the engine's two",
    created.body.label === "Churn" || created.body.label === "No Churn",
    String(created.body.label),
  );
  check(
    "confidence is a probability",
    Number(created.body.confidence) > 0 && Number(created.body.confidence) < 1,
    String(created.body.confidence),
  );
  check(
    "this high-risk profile is labelled Churn",
    created.body.label === "Churn",
    `${created.body.label} @ ${created.body.confidence}`,
  );

  const explanation = created.body.explanation ?? [];
  check("explanation is present", Array.isArray(explanation) && explanation.length > 0);
  check("explanation is at most three features", explanation.length <= 3);
  check(
    "explanation is ordered strongest first",
    explanation.every((item, i) => i === 0 || explanation[i - 1].magnitude >= item.magnitude),
  );
  check(
    "explanation names real features",
    explanation.every((item) => typeof item.feature === "string" && item.feature !== "undefined"),
  );
  check("recommendation is actionable", String(created.body.recommendation ?? "").length > 20);

  // Computed by code no route called, while the root README advertised "WHEN
  // they churn" as a feature of the service.
  check("time-to-churn estimate is returned", created.body.timeToChurn !== undefined);
  check(
    "...with a median and a range",
    typeof created.body.timeToChurn?.medianMonths === "number" &&
      Array.isArray(created.body.timeToChurn?.rangeMonths),
  );
  check("response names the model version", typeof created.body.modelVersion === "string");
}

console.log("\npersistence (this is what answered 500 in the deployed image)");
{
  const fetched = await call("GET", `/predictions/${predictionId}`, { token: user });
  check("the stored prediction is retrievable", fetched.status === 200, `got ${fetched.status}`);
  check("round-trips its id", fetched.body.id === predictionId);
  check("round-trips its label", ["Churn", "No Churn"].includes(fetched.body.label));
  check("round-trips its input features", typeof fetched.body.input === "object");
  check(
    "round-trips its explanation",
    Array.isArray(fetched.body.explanation) && fetched.body.explanation.length > 0,
  );
  // The column existed and nothing ever wrote it, so every stored row held NULL
  // and there was no way to tell which model produced a decision.
  check(
    "records which model produced it",
    typeof fetched.body.modelVersion === "string" && fetched.body.modelVersion.length > 0,
    String(fetched.body.modelVersion),
  );

  const listed = await call("GET", "/predictions", { token: user });
  check("own listing is 200", listed.status === 200);
  check(
    "own listing contains it",
    (listed.body.predictions ?? []).some((row) => row.id === predictionId),
  );

  const filtered = await call("GET", "/predictions?label=Churn", { token: user });
  check("label filter is 200", filtered.status === 200);
  check(
    "label filter returns only churn rows",
    (filtered.body.predictions ?? []).every((row) => row.label === "Churn"),
  );

  // The lowercase spelling the engine never emits. getStats aggregated on it,
  // so every count it returned was zero.
  const badLabel = await call("GET", "/predictions?label=churn", { token: user });
  check("lowercase label is rejected", badLabel.status === 400, `got ${badLabel.status}`);
}

console.log("\ntenancy");
{
  const asOther = await call("GET", `/predictions/${predictionId}`, { token: other });
  // 404 rather than 403, so the endpoint cannot be used to enumerate ids.
  check("another caller cannot read it", asOther.status === 404, `got ${asOther.status}`);

  const theirs = await call("GET", "/predictions", { token: other });
  check(
    "another caller's listing excludes it",
    !(theirs.body.predictions ?? []).some((row) => row.id === predictionId),
  );

  const asAdmin = await call("GET", `/predictions/${predictionId}`, { token: admin });
  check("admin can read any prediction", asAdmin.status === 200, `got ${asAdmin.status}`);
}

console.log("\ninsights");
{
  const insights = await call("GET", "/insights", { token: user });
  check("GET /insights is 200", insights.status === 200);
  check("insights are returned as an array", Array.isArray(insights.body.insights));
  // Reported rather than implied, so an empty list is not ambiguous between
  // "no patterns found" and "not enough data yet".
  check("records considered is reported", typeof insights.body.recordsConsidered === "number");
  check("records required is reported", typeof insights.body.recordsRequired === "number");
}

console.log("\ntelemetry");
{
  const telemetry = await call("GET", "/telemetry", { token: admin });
  check("GET /telemetry is 200", telemetry.status === 200);
  // An object, not a bare array — the other four services answer an object and
  // the contract suite asserts it.
  check("telemetry is an object", !Array.isArray(telemetry.body));
  check("telemetry names the project", telemetry.body.project === "ai-decision-system");

  const requests = telemetry.body.requests ?? [];
  check("telemetry returns real rows", requests.length > 0, `got ${requests.length}`);

  // Every one of these used to be a hardcoded literal: latencyMs 0, tokensIn 0,
  // tokensOut 0, costUsd 0, success true, and a model name that never ran.
  check(
    "rows report measured latency",
    requests.some((row) => Number(row.latencyMs) > 0),
    JSON.stringify(requests[0] ?? {}).slice(0, 160),
  );
  check(
    "rows name the model that actually served",
    requests.some((row) => typeof row.modelId === "string" && row.modelId.includes("logreg")),
    String(requests[0]?.modelId),
  );
  check(
    "success is a real boolean, not always true",
    requests.every((row) => typeof row.success === "boolean"),
  );
  check(
    "a local model's cost is zero rather than absent",
    requests.some((row) => row.costUsd === 0),
    String(requests[0]?.costUsd),
  );
  check(
    "rows carry the endpoint",
    requests.some((row) => typeof row.endpoint === "string" && row.endpoint.startsWith("/")),
  );
}

console.log("\nnumerical fidelity: the API returns the model that was measured");
{
  /**
   * The gap this closes.
   *
   * `npm run evaluate` scores `dist/engine.js` in process and reports AUC
   * 0.8493. Everything above checks that `POST /predict` returns *a plausible*
   * probability. Neither establishes that the number crossing the HTTP boundary
   * is the number that was measured — so a rounding change, a serialisation
   * quirk or a store that mangled the score would leave the evaluation reading
   * 0.8493 while callers received something else, and every test would pass.
   *
   * This takes real holdout customers, computes the expected probability with
   * the same compiled engine the harness uses, and asserts the API agrees. It
   * is the difference between inferring that the served model is the evaluated
   * model and testing it.
   */
  const { createRequire } = await import("node:module");
  const require = createRequire(import.meta.url);
  const engine = require("../dist/ai-decision-system/src/engine.js");
  const fixture = JSON.parse(
    (await import("node:fs")).readFileSync(
      new URL("../tests/fixtures/holdout.json", import.meta.url),
      "utf-8",
    ),
  );

  check(
    "the container serves the same model version the harness scored",
    (await call("GET", "/status")).body.model === engine.MODEL_VERSION,
    `api=${(await call("GET", "/status")).body.model} engine=${engine.MODEL_VERSION}`,
  );

  // Spread across the score range rather than taken from the top, so this
  // covers both tails and the middle where rounding behaves differently.
  const stride = Math.floor(fixture.cases.length / 12);
  const sampled = fixture.cases.filter((_, i) => i % stride === 0).slice(0, 12);

  let parityFailures = 0;
  let worstDelta = 0;
  for (const testCase of sampled) {
    const expected = engine.churnProbability({ fields: testCase.fields });
    const expectedLabel = expected >= engine.decisionThreshold() ? "Churn" : "No Churn";
    const response = await call("POST", "/predict", {
      token: user,
      body: { fields: testCase.fields },
    });

    if (response.status !== 201) {
      parityFailures += 1;
      console.log(`  FAIL ${testCase.id} returned ${response.status}`);
      continue;
    }
    // predict() rounds to 4dp for the response; compare at that precision.
    const delta = Math.abs(Number(response.body.confidence) - expected);
    worstDelta = Math.max(worstDelta, delta);
    if (delta > 1e-4 || response.body.label !== expectedLabel) {
      parityFailures += 1;
      console.log(
        `  FAIL ${testCase.id} api=${response.body.confidence}/${response.body.label} ` +
          `engine=${expected.toFixed(6)}/${expectedLabel}`,
      );
    }
  }
  check(
    `${sampled.length} real holdout customers score identically over HTTP and in-process`,
    parityFailures === 0,
    `${parityFailures} mismatch(es), worst delta ${worstDelta.toExponential(2)}`,
  );

  /**
   * Attribution arithmetic, not just attribution shape.
   *
   * Everything above checks that `explanation` has at most three entries, is
   * ordered, and names real features. None of it checks the numbers are right —
   * and "exact per-feature attribution" is this service's entire product claim.
   * An explainer with an inverted sign or a missing standardisation would pass
   * every other assertion in this file.
   */
  const probe = fixture.cases[0];
  const attributed = await call("POST", "/predict", {
    token: user,
    body: { fields: probe.fields },
  });
  const contributions = attributed.body.explanation ?? [];
  const localExplain = engine.explain({ fields: probe.fields }, attributed.body.label);

  check(
    "the explanation returned over HTTP matches the engine's own computation",
    contributions.length === localExplain.length &&
      contributions.every(
        (item, i) =>
          item.feature === localExplain[i].feature &&
          item.impact === localExplain[i].impact &&
          Math.abs(item.magnitude - localExplain[i].magnitude) < 1e-9,
      ),
    JSON.stringify({ api: contributions, engine: localExplain }).slice(0, 220),
  );
  check(
    "every contribution is a signed magnitude, not an absolute value with a label",
    contributions.every(
      (item) => item.magnitude > 0 && ["positive", "negative"].includes(item.impact),
    ),
  );

  /**
   * Persisted precision.
   *
   * `confidence` is stored as NUMERIC(5,4). The calibration measurement — ECE
   * 0.0163 — is computed in process and assumes the stored value is the scored
   * value. If the column truncated, every historical row and every insight
   * keyed on confidence would be subtly wrong while the harness stayed green.
   */
  const persisted = await call("GET", `/predictions/${attributed.body.id}`, { token: user });
  check(
    "the stored confidence is the confidence that was returned",
    Number(persisted.body.confidence) === Number(attributed.body.confidence),
    `returned=${attributed.body.confidence} stored=${persisted.body.confidence}`,
  );
  /**
   * Compared field by field, not as serialised JSON.
   *
   * The first version of this assertion compared `JSON.stringify` of both sides
   * and failed — correctly, but for a reason that is not a defect. The column is
   * `jsonb`, and Postgres normalises jsonb on write: it reorders object keys
   * into its own internal order and drops duplicates. So the bytes differ while
   * the value does not, and a string comparison is testing Postgres's storage
   * format rather than this service's behaviour.
   *
   * Worth leaving the reasoning here, because the fix looks like weakening the
   * test and is not: key order in a JSON object carries no meaning, so asserting
   * on it would be a test that fails when nothing is wrong — which is how a
   * suite trains people to ignore it. What matters is that every feature, every
   * direction and every magnitude comes back unchanged, and that is what this
   * now checks.
   */
  const storedExplanation = persisted.body.explanation ?? [];
  check(
    "the stored explanation survives the round trip, field by field",
    storedExplanation.length === contributions.length &&
      contributions.every(
        (item, i) =>
          storedExplanation[i].feature === item.feature &&
          storedExplanation[i].impact === item.impact &&
          Number(storedExplanation[i].magnitude) === Number(item.magnitude),
      ),
    JSON.stringify({ stored: storedExplanation, returned: contributions }).slice(0, 240),
  );
}

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length > 0) {
  console.error(`\nFailures:\n${failures.map((failure) => `  - ${failure}`).join("\n")}`);
  process.exit(1);
}
