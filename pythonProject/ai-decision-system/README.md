# AI Decision System

Customer-churn scoring over HTTP: a label, a calibrated probability, an exact
per-feature attribution, an estimated time-to-churn and a recommendation —
persisted, tenant-scoped and auditable.

Project 5 of five. Port 4000.

---

## What actually runs

A single logistic regression over 55 standardised features:

```
z = INTERCEPT + Σ wᵢ·(xᵢ − μᵢ)/σᵢ        p = 1/(1 + e⁻ᶻ)
label = p ≥ 0.5400 ? "Churn" : "No Churn"
```

Inference is hand-written TypeScript in `src/engine.ts` — no runtime ML
dependency, no model server, no network call. A prediction is a dot product, so
it costs nothing per request and returns in under a millisecond.

`src/engine.ts` is **generated**. `train_model.py` writes it, weights and
header and all, so edit the generator rather than the file.

### The model this is not

`train_model.py` trains a stacked ensemble — XGBoost, LightGBM and a random
forest under a logistic-regression meta-learner, with Optuna hyperparameter
search. None of that serves traffic. The stack cannot be expressed as a dot
product, so the script trains a *separate standalone logistic regression* on the
same 55 features and exports that. Its own comment says so: *"The stacked
ensemble is too complex to implement in TS, so we export a simpler model."*

That mattered, because this repository had been publishing the ensemble's
numbers as the service's numbers:

- the engine header was titled `Stacked Ensemble (XGBoost + LightGBM + RF + LR)`
- `GET /telemetry` reported `modelId: "stacked-ensemble-xgb-lgbm-rf"` on every row
- the AUC of 0.8462 quoted everywhere is the *ensemble's* held-out score

The model answering requests had never been measured at all. Its threshold was
not its own either: 0.5400 was chosen by maximising F1 over the *ensemble's*
validation probabilities and then applied to this model's output. Two
classifiers that rank alike can still place their probability mass differently,
so a transferred operating point is an assumption.

`npm run evaluate` measures the shipped model, at its shipped threshold, against
a committed holdout set. That is the only place in this project where a
performance claim about the served model comes from.

---

## Measured numbers

**The ensemble**, held-out 30% stratified test split, as printed by
`train_model.py`:

| Metric | Train | Test |
|---|---|---|
| ROC AUC | 0.8808 | 0.8462 |
| F1 @ 0.5400 | 0.6709 | 0.6168 |
| Accuracy | 0.8193 | 0.7866 |
| Brier | — | 0.1775 |
| PR-AUC | — | 0.6588 |

Churn base rate is ≈0.265, so a Brier of 0.1948 and a PR-AUC of 0.265 are what
predicting the base rate forever would score.

**The served model** — this file, measured by `npm run evaluate` against the
committed 2,113-row holdout, every figure reproducible with one command:

| Metric | Measured | Gate | Trivial baseline |
|---|---|---|---|
| ROC AUC | **0.8495** | ≥ 0.82 | 0.5000 (coin flip) |
| PR-AUC | **0.6698** | ≥ 0.63 | 0.2655 (always churn) |
| Brier | **0.1630** | ≤ 0.175 | 0.1950 (always base rate) |
| Expected calibration error | **0.1506** | ≤ 0.17 | — |
| Accuracy @ 0.5400 | 76.4% | reported | 73.5% (always stay) |
| Precision @ 0.5400 | 53.9% | reported | 26.5% |
| Recall @ 0.5400 | 77.4% | ≥ 70% | 100% (always churn) |
| F1 @ 0.5400 | 0.6354 | ≥ 0.60 | — |

At the shipped threshold: 434 churners caught, 127 missed, 371 loyal customers
contacted unnecessarily. Which of those costs more is a business decision, which
is why the threshold is exported from the engine and reported on `/status`
instead of being assumed to be 0.5.

Two things worth drawing out.

**The simpler model is not the weaker one.** The served logistic regression beats
the ensemble it was treated as a lesser substitute for, on every ranking metric
— AUC 0.8495 against 0.8462, PR-AUC 0.6698 against 0.6588, Brier 0.1630 against
0.1775. Not by much, and the two figures come from different harnesses so it is
not a perfectly controlled comparison, but serving the model whose attribution
is exact costs nothing in accuracy. That is a better result than the trade-off
this README used to describe, and nobody knew it either way until it was
measured.

**The probabilities are overconfident, and that is the real defect.** ECE is
0.1506 and *every* decile over-predicts: the 0.0–0.1 bucket churns at 1.2%, the
0.4–0.5 bucket at 24%, the 0.8–0.9 bucket at 68%. The cause is
`class_weight="balanced"` on the exported model, which reweights the minority
class and shifts the intercept, so the output stops being an estimate of
P(churn) at the true base rate. Right for a thresholded decision, wrong for a
number shown to a person — and this service does both, because it persists the
confidence, returns it, and `insights.ts` thresholds on it to flag
"high-confidence churn". **Read `confidence` as a ranking score, not as a
probability.** The fix is Platt scaling or isotonic regression on a validation
split in `train_model.py`; it is gated at its current value so it cannot quietly
get worse, and the harness names the direction of the bias rather than leaving
it to be inferred from the table.

### Why one metric reads ≈0.5

`train_model.py` reports a *tenure-band extrapolation* AUC of 0.4924 ± 0.0826
over six expanding folds. Until recently this was labelled `WALK-FORWARD` and
described as *"simulates production deployment: train on past, test on future"*,
printed next to a tick.

It is not a backtest. The Telco dataset is a single cross-sectional snapshot —
every customer observed at the same moment, no event timestamp anywhere in it —
so there is no time axis to walk forward along. The fold generator sorts by
`tenure` and treats that as time, but tenure is a property of the customer, not
a clock.

Sorting that way puts the result at chance by construction. It removes the
model's strongest signal (`log_tenure` carries the largest-magnitude weight,
with `loyalty_score` and `tenure_sq` behind it), and it induces severe covariate
shift, because short-tenure customers churn far more often than long-tenure
ones, so each fold trains on one base rate and is scored on another.

So the figure does not mean the model performs at chance. It means the model does
not extrapolate to tenure ranges it was not trained on. That is a real
limitation, and `src/validation.ts` turns it into a rejected request rather than
a confident guess. The number is kept under an accurate name rather than
deleted, because deleting an inconvenient measurement is worse than mislabelling
one.

---

## Quick start

```bash
# From pythonProject/
docker compose up -d postgres redis ai-decision-system
curl localhost:4000/health
```

Or from source:

```bash
npm ci
npm run build --workspace=ai-decision-system
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
JWT_SECRET=dev-secret \
node ai-decision-system/dist/ai-decision-system/src/index.js
```

`DATABASE_URL` is **required** — the process exits 1 without it. There is an
in-memory store, but it exists for tests; it is not a fallback for a running
service. A service that silently kept working without its database is how
`POST /predict` came to answer 500 on every request while reporting itself
healthy.

---

## API

Every route except `/`, `/health`, `/status` and `/token` requires a bearer
token. Mint one locally:

```bash
TOKEN=$(curl -s -X POST localhost:4000/token \
  -H 'Content-Type: application/json' \
  -d '{"userId":"demo","role":"user"}' | jq -r .token)
```

`POST /token` mints a token for any identity you ask for, including `admin`, so
it is disabled when `NODE_ENV=production` unless `ENABLE_DEMO_TOKEN_ENDPOINT` is
set. The compose stack opts in; a real deployment must not.

| Route | Permission | Notes |
|---|---|---|
| `GET /` | — | service, model version, endpoint list |
| `GET /health` | — | liveness; touches no dependencies |
| `GET /status` | — | readiness; spend and prediction stats are admin-only |
| `POST /token` | — | demo issuer, disabled in production |
| `POST /predict` | `execute` | 201; scores and persists |
| `GET /predictions` | `chat` | own rows; `?label=Churn\|No%20Churn` |
| `GET /predictions/:id` | `chat` | own row, else 404 |
| `GET /insights` | `chat` | needs ≥10 of your own records |
| `GET /telemetry` | `admin` | request ledger |

`POST /predict` requires `execute`, not `chat`. Scoring looks like a read, but it
runs a model and writes a durable row that a retention team may act on — someone
gets contacted, or discounted, because of it. That is the same reason `readonly`
cannot reach project 2's `/run` or project 3's `/jobs`.

Errors are `{ error, code, requestId }` on every route, and every response
carries `X-Request-Id`. An inbound `X-Request-Id` is adopted, so a trace spans
services.

### Scoring a customer

All eighteen fields are required. Categorical values must be one of the
categories the model has a weight for; numeric values must fall inside the
training ranges.

```bash
curl -X POST localhost:4000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "fields": {
      "tenure": 2,
      "MonthlyCharges": 94.40,
      "TotalCharges": 188.80,
      "SeniorCitizen": 0,
      "Partner": "No",
      "Dependents": "No",
      "PhoneService": "Yes",
      "MultipleLines": "No",
      "InternetService": "Fiber optic",
      "OnlineSecurity": "No",
      "OnlineBackup": "No",
      "DeviceProtection": "No",
      "TechSupport": "No",
      "StreamingTV": "No",
      "StreamingMovies": "No",
      "Contract": "Month-to-month",
      "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check"
    }
  }'
```

```json
{
  "id": "…",
  "label": "Churn",
  "confidence": 0.7421,
  "explanation": [
    { "feature": "log_tenure", "impact": "positive", "magnitude": 0.4132 },
    { "feature": "Contract_Month-to-month", "impact": "positive", "magnitude": 0.2514 },
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.2208 }
  ],
  "recommendation": "New customer at high risk — assign a dedicated success manager and prioritise onboarding.",
  "timeToChurn": { "medianMonths": 4, "rangeMonths": [1, 11], "confidence": "high" },
  "modelVersion": "churn-logreg-55f-thr0.5400"
}
```

The `confidence` and `magnitude` values above are illustrative of the shape, not
of a specific run — run the request to get real ones.

### Field reference

| Field | Type | Accepted |
|---|---|---|
| `tenure` | integer | 0–72 |
| `MonthlyCharges` | number | 0–118.75 |
| `TotalCharges` | number | 0–8684.8 |
| `SeniorCitizen` | integer | 0 or 1 |
| `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | string | `No`, `Yes` |
| `MultipleLines` | string | `No`, `Yes`, `No phone service` |
| `InternetService` | string | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | string | `No`, `Yes`, `No internet service` |
| `Contract` | string | `Month-to-month`, `One year`, `Two year` |
| `PaymentMethod` | string | `Bank transfer (automatic)`, `Credit card (automatic)`, `Electronic check`, `Mailed check` |

The numeric bounds are the training data's observed extremes, not defensive
round numbers, and that follows from the extrapolation measurement above: a
model measured as unable to extrapolate should refuse rather than guess. A
rejection names the field, the range and the reason. Out-of-range values are not
silently clamped, because clamping 200 months to 72 produces a plausible answer
to a question nobody asked.

**Known gap: fields are validated individually, not against each other.** A
record can satisfy every rule above and still describe a customer who cannot
exist — `tenure: 0` with `TotalCharges: 8684.80`, or 70 months of service with a
total of one month's charge. `charges_per_month` is `TotalCharges / (tenure + 1)`,
so the first of those lands tens of standard deviations from the training mean,
and enough terms align that the log-odds exceed ~37 — at which point
`1/(1+e⁻ᶻ)` is *exactly* 1.0 in double precision and the service returns
certainty rather than a probability. The property test in `engine.test.ts` found
this and now generates `TotalCharges` from tenure × charge, with the reasoning
recorded there.

No cross-field rule has been added, deliberately: the safe bound is not obvious,
the committed holdout demonstrates that all 2,113 real customers pass the
current rules, and a guard that rejects legitimate records is worse than no
guard. It is a gap, it is written down, and closing it needs a measurement of
the real joint distribution rather than a plausible-looking inequality.

There is deliberately **no prompt-injection screening** on this service, unlike
the other four. It has no prompt and no free-text field: the input is four
bounded numbers and fourteen closed enumerations, and the model is a dot product.
There is no interpreter downstream for an instruction to reach. Scanning an
enumeration for *"ignore all previous instructions"* would add a security-shaped
control that cannot fail, and controls that cannot fail are how the ones that
matter stop being read.

---

## Environment

| Variable | Required | Default | Notes |
|---|---|---|---|
| `DATABASE_URL` | **yes** | — | process exits 1 if unset or blank |
| `JWT_SECRET` | strongly recommended | ephemeral | without it a restart invalidates every token and replicas reject each other's |
| `REDIS_URL` | for rate limiting | — | the limiter fails **closed**: unreachable Redis rejects rather than silently allowing |
| `PORT` | no | `4000` | |
| `MAX_BODY_BYTES` | no | `16384` | enforced while reading, not after buffering |
| `ENABLE_DEMO_TOKEN_ENDPOINT` | no | off in production | re-enables `POST /token` |
| `DISABLE_TOKEN_ENDPOINT` | no | — | force off regardless of environment |
| `CORS_ORIGIN` | no | `*` | |

---

## Development

```bash
npm run lint         --workspace=ai-decision-system
npm run format:check --workspace=ai-decision-system
npm run typecheck    --workspace=ai-decision-system   # source AND tests
npm run build        --workspace=ai-decision-system
npm run coverage     --workspace=ai-decision-system   # enforces thresholds
```

All five run in CI on every push, in the same `test-node` matrix as the other
three Node services. Until this work they were not: this service sat in a
separate `test-node-pending-review` job that ran `npm test` and nothing else.

`tsconfig.test.json` exists because the tests were never type-checked —
`tsconfig.json` excludes `**/*.test.ts` so the build does not emit them, which
also meant nothing checked them.

`src/engine.ts` is in `.prettierignore` because it is generated, but it is still
linted, type-checked and compiled. A generated file that does not compile is a
broken build.

### Integration tests

Unit tests use the in-memory store, which is exactly why they could not catch
the defect that mattered. These run against real Postgres:

```bash
DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
  npm run test:integration --workspace=ai-decision-system
```

### Model evaluation

```bash
python scripts/export_holdout.py   # once; needs network + pandas, sklearn
npm run build --workspace=ai-decision-system
npm run evaluate --workspace=ai-decision-system
```

`export_holdout.py` imports `load_data`, `clean_data` and `engineer_features`
from `train_model.py` and calls `train_test_split` with identical arguments,
rather than reimplementing any of it. That is the point: a holdout set is only a
holdout set if the model never saw it, which depends on reproducing the exact
split. A reimplementation would drift, and the failure mode of that drift is
silent — you would be reporting training accuracy as holdout accuracy.

The fixture is committed because `train_model.py` fetches its data over the
network, which is not a property to hang a CI gate on.

`npm run evaluate` needs no key, no network and no running service, and is
deterministic. It therefore runs on **every push**, unlike the other four
projects' harnesses, which call a hosted model and sit behind
`workflow_dispatch`.

Its gates: ROC AUC, PR-AUC and Brier against both trivial baselines and
regression floors; F1 and recall at the shipped threshold; zero trained features
that the feature builder fails to compute; zero holdout rows rejected by the
service's own validator; zero disagreements between `predict()` and
`churnProbability()`; and a fixture whose recorded model version matches the
engine's, so a retrain cannot silently turn training rows into "holdout" rows.

### Smoke test

```bash
docker compose up -d postgres redis ai-decision-system
npm run smoke --workspace=ai-decision-system
```

### Retraining

```bash
pip install scikit-learn pandas numpy scipy xgboost lightgbm optuna
python train_model.py
```

This rewrites `src/engine.ts`. Afterwards, re-run `export_holdout.py` — the
split changes, and the evaluation harness will refuse a fixture whose model
version no longer matches.

---

## What was wrong

This service was the last on the platform to be reviewed, and it is worth being
specific about what that review found, because every item passed a green test
suite.

**The database layer did not work.** Every statement in `pgStore.ts` named
columns that do not exist: `input_fields` against a schema declaring
`input_features`, `label` against `prediction`, `explanation` against
`top_features`. It inserted `randomUUID()` into a `SERIAL` primary key. It never
supplied `prediction_id`, which is `UNIQUE NOT NULL`. `POST /predict` answered
500 for every caller in the deployed image, and the 39-test unit suite passed
throughout because it used the in-memory store.

**There was no authentication.** Not weak authentication — none. `POST /predict`
scored and persisted for anonymous callers. `GET /predictions` returned every row
in the table to anyone who could reach the port, each carrying a named
customer's contract, tenure, payment method and monthly charges. `GET /telemetry`
served the request ledger on the same terms.

**`/telemetry` was fabricated.** It did not read the request ledger. It listed
stored predictions and attached literals: `latencyMs: 0`, `tokensIn: 0`,
`tokensOut: 0`, `costUsd: 0`, `success: true`, and a model id naming an
architecture that never runs. `success: true` was hardcoded, so a failed request
could not be represented.

**Validation checked presence and nothing else.** `engine.toNumber` coerces
anything unparseable to 0, so `{"tenure": "banana"}` validated, scored as a
zero-tenure customer, and came back with a confident label and a recommendation
attached.

**A trained feature was never computed.** `log_monthly` is index 2 of the
exported weight vector, with a weight of 0.0371 and a mean of 4.0456 — and
`engineerFeatures` never produced it. The scoring loop reads
`features[name] ?? 0`, so the lookup fell through to zero on every request and
the term stopped being a feature: it became a constant −0.32 shift in log-odds,
more than half the intercept, applied to every prediction. Nothing failed. The
build passed, the suite was green, every response looked plausible, and the
monotonicity tests were unaffected because a constant offset preserves ordering.
Only a measurement against labels could find it, and there was no measurement.
`engine.missingFeatures()` now exists so it cannot recur silently, and it is
asserted in the unit suite and gated in the evaluation harness.

**Three spellings of one label.** The engine emits `"Churn"`; `insights.ts`
filtered on `"churn"`, so one of its insights could never fire; `pgStore.getStats`
aggregated on `'churn'`/`'no-churn'`, so every count it returned was zero. Two of
the three were unreachable and no test crossed the boundary between them.

**The image could not be built.** The Dockerfile `COPY`d an
`ai-decision-system/frontend` directory that has never existed in this
repository, so `docker build` failed resolving the path — meaning the
`docker-build` CI job had been red for this service for its entire life, and
`image-scan` omitted it, so the one image nobody could build was also the one
image nobody scanned. It was also still on `node:20-alpine`, which left support
on 2026-04-30. Its `HEALTHCHECK` probed `/predictions`, which now requires a
token and therefore answers 401 — with `restart: unless-stopped`, a permanent
restart loop on a working service.

**Tests that could not fail.** `debug.test.ts` contained no assertions and never
imported `expect`. `integration.test.ts` used the in-memory store despite its
name, and several of its cases computed a value and then only `console.log`ged
it. Two titles in `engine.test.ts` claimed more than their bodies checked:
*"explanation always contains exactly 3 features"* asserted `length >= 1`, and
*"returns confidence exactly 0 or 1 at boundary inputs"* asserted a range every
possible output satisfies — of a quantity a logistic function can never reach.

**The README.** The previous version of this file claimed 7,032 customers (the
pipeline uses all 7,043 — the eleven blank `TotalCharges` rows are imputed, not
dropped), 5-fold cross-validation (it is 6 folds, of something else entirely), 4
engineered features (55), 14 required fields (18), "80% accuracy on training
data" as the headline metric, a `frontend/index.html` dashboard that does not
exist, an `eval_results` table written by code that does not exist, a Logistic
Regression "trained from scratch, no sklearn" (training is sklearn end to end;
only inference is hand-written), `DATABASE_URL` as optional when the process
exits without it, and a `curl` example missing four required fields and using
values the validator rejects.

---

## Related

- `../README.md` — the platform, and how the five services share auth, an error
  envelope, a correlation id and a request ledger
- `../tests/contracts.test.ts` — the cross-service contract suite, which this
  service is now part of
- `infra/postgres/init.sql` — the `predictions` and `request_logs` schema
