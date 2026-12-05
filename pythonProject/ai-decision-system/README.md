# AI Decision System

Customer-churn scoring over HTTP: a label, a risk score, an exact per-feature
attribution, an estimated time-to-churn and a recommendation — persisted,
tenant-scoped and auditable.

The score is P(churn), returned as `churnProbability` and, under its legacy
name, `confidence`. It measures as calibrated (expected calibration error
0.0162 on the committed holdout, 2026-12-05). It used to be 0.1506, and the
reason is written up below.

Project 5 of five. Port 4000.

---

## What actually runs

A single logistic regression over 55 standardised features:

```
z = INTERCEPT + Σ wᵢ·(xᵢ − μᵢ)/σᵢ        p = 1/(1 + e⁻ᶻ)
label = p ≥ 0.3350 ? "Churn" : "No Churn"
```

The threshold is **0.3350**, chosen out of sample: `TunedThresholdClassifierCV`
(scikit-learn 1.9) scores F1 on the held-out fold of a 5-fold split of the
training rows, picks the best of a 161-point grid, and refits the model on all
training rows with that threshold fixed. The previous 0.3300 was F1-maximised on
a "validation" split that was a subset of the rows the model had just been
fitted on, so it was tuned in-sample; before that it was the *ensemble's*
0.5400.

The served model's identity is `MODEL_HASH`, a SHA-256 over the feature names,
weights, intercept, scaler means and stds, and threshold, exposed on
`GET /status` as `modelHash` and recorded in the holdout fixture's provenance.
The current model is
`96a61d4da3757eee302d46493ff8bffad834459cefb999275b318960fd0f3bc0`, version
`churn-logreg-55f-thr0.3350-96a61d4da375`. The old version string encoded only
the threshold, so two different weight vectors could share it.

Inference is hand-written TypeScript in `src/engine.ts` — no runtime ML
dependency, no model server, no network call, no per-request cost. A prediction
is 55 multiply-adds and one `exp`, which measures at **2.3 µs**, or about
440,000 predictions per second on one thread, timed over all 2,113 holdout rows
through `predict()` after warm-up.

That figure is scoring only. End-to-end `POST /predict` latency includes JSON
parsing, validation, a Postgres write and a ledger write, and is recorded per
request in `request_logs` — visible on `GET /telemetry` rather than asserted
here.

`src/engine.ts` is **generated**. `train_model.py` writes it, weights and
header and all, so edit the generator rather than the file.

### Why a logistic regression and not the ensemble

`train_model.py` also trains a stacked ensemble — XGBoost, LightGBM and a random
forest under a logistic-regression meta-learner, 110 Optuna trials, each scored
by 5-fold cross-validation. **It is a benchmark, not a candidate.** Nothing
deploys it, and its only job is to answer the question any reviewer should ask
first: does the extra complexity earn its place?

On this dataset it does not. Measured 2026-12-05 by `train_model.py` (written to
`training-report.json`): both models scored on the same held-out 2,113 rows,
through the same metric code, each at its own out-of-fold F1 threshold.

The comparison is now like for like. The ensemble's meta-learner used to be
fitted with `class_weight="balanced"` while the served model was not, and the
served model's `C` was tuned under balanced weights and then reused unweighted.
So the old Brier gap (0.1804 against 0.1337) compared a prior-shifted model
with a calibrated one. Both are now unweighted, `C` is tuned for the unweighted
configuration that ships, and both thresholds are chosen out of fold.

**Threshold-independent — these decide the comparison.** Differences are
ensemble minus logistic regression, with a *paired* percentile bootstrap (2,000
seeded resamples; each resample scores both models on the same rows):

| Metric | Stacked ensemble | Logistic regression (served) | Δ (95% paired CI) | Reading |
|---|---|---|---|---|
| ROC AUC | 0.8465 | 0.8497 | −0.0031 (−0.0078 to +0.0012) | no detectable difference |
| Brier (proper score) | 0.1475 | **0.1335** | +0.0140 (+0.0104 to +0.0178) | **LR better** |
| PR-AUC | 0.6577 | 0.6696 | not bootstrapped | — |
| Train→test AUC gap | +0.0355 | **+0.0037** | — | LR generalises better |

The AUC interval includes zero, so **the ensemble does not out-discriminate the
logistic regression**, and the LR's 0.0031 lead is not a demonstrated win
either. The Brier interval excludes zero: with the weighting confound removed
the gap shrank from 0.047 to 0.014, and it is still real.

**At each model's own operating point** — reported, not decisive

| Metric | Stacked ensemble @ 0.29 | Logistic regression @ 0.335 |
|---|---|---|
| F1 | **0.6356** | 0.6333 |
| Recall | 0.7184 | **0.7326** |
| Precision | **0.5700** | 0.5577 |
| Accuracy | **78.1%** | 77.5% |

That split is the honest way to read it. Precision, recall, accuracy and F1 all
move when a threshold moves, and these two models sit at different operating
points by construction — so those four describe a *choice* as much as a
capability, and any model can be made to win precision by thresholding higher.
ROC AUC and PR-AUC cannot be changed by thresholding, and Brier is a proper
scoring rule over the probabilities themselves.

At these operating points the two models are close: the ensemble misses 158
churners and the logistic regression 150. Which trade is correct is a business
decision, which is why the threshold is exported from the engine and reported on
`/status` rather than assumed.

So shipping the simpler model costs nothing measurable in discrimination, is
measurably better calibrated, and brings two things the ensemble cannot:

- **The attribution is exact.** For a linear model in log-odds each feature's
  contribution is precisely wᵢ·(xᵢ−μᵢ)/σᵢ. The three drivers returned with every
  prediction *are* the arithmetic of the decision, not a post-hoc approximation
  of it.
- **It costs nothing to run.** 55 multiply-adds and one `exp`: no model server,
  no runtime ML dependency, 2.3 µs per call.

Keeping the ensemble in the pipeline is deliberate. Delete it and "why a
logistic regression?" becomes unanswerable; keep it and the answer is a table
that regenerates on every retrain. If a future feature set makes the trees win,
the pipeline will say so.

**This is also the part of the project that was most wrong before.** The engine
header was titled `Stacked Ensemble (XGBoost + LightGBM + RF + LR)`,
`GET /telemetry` reported `modelId: "stacked-ensemble-xgb-lgbm-rf"` on every
row, and the AUC quoted throughout was the *ensemble's*. The model answering
requests had never been scored at all, and its threshold had been transferred
from the ensemble's validation probabilities. Those are fixed: both models are
measured side by side, the served model's own numbers go into its header, and
`npm run evaluate` independently reproduces them against a committed holdout
through the compiled artefact.

---

## Measured numbers

**The benchmark ensemble**, held-out 30% stratified test split, as printed by
`train_model.py` on 2026-12-05 and recorded in `training-report.json`:

| Metric | Train | Test |
|---|---|---|
| ROC AUC | 0.8820 | 0.8465 |
| PR-AUC | 0.7334 | 0.6577 |
| F1 @ 0.2900 | 0.6697 | 0.6356 |
| Precision / recall | 0.6120 / 0.7393 | 0.5700 / 0.7184 |
| Accuracy | 0.8065 | 0.7814 |
| Brier | 0.1385 | 0.1475 |

Churn base rate is 0.2655, so a Brier of 0.1950 and a PR-AUC of 0.2655 are what
predicting the base rate forever would score.

**The served model** — this file, measured by `npm run evaluate` against the
committed 2,113-row holdout on 2026-12-05, every figure reproducible with one
command:

| Metric | Measured | 95% CI | Gate | Trivial baseline |
|---|---|---|---|---|
| ROC AUC | **0.8497** | 0.8316–0.8667 | ≥ 0.82 | 0.5000 (coin flip) |
| PR-AUC | **0.6696** | 0.6297–0.7115 | ≥ 0.64 | 0.2655 (always churn) |
| Brier | **0.1335** | 0.1254–0.1425 | ≤ 0.145 | 0.1950 (always base rate) |
| Expected calibration error | **0.0162** | — | ≤ 0.035 | — |
| Accuracy @ 0.3350 | 77.5% | — | reported | 73.5% (always stay) |
| Precision @ 0.3350 | 55.8% | — | reported | 26.5% |
| Recall @ 0.3350 | 73.3% | — | ≥ 70% | 100% (always churn) |
| F1 @ 0.3350 | 0.6333 | — | ≥ 0.61 | — |

Previous model (threshold 0.3300 tuned in-sample): AUC 0.8493 (0.8311–0.8663),
PR-AUC 0.6689 (0.6291–0.7107), Brier 0.1337 (0.1256–0.1426), ECE 0.0163,
recall 74.0%. Every change is inside the intervals. The gates were not moved:
the recall and F1 floors were set from that in-sample operating point, and the
new model clears both.

Intervals are percentile bootstrap over 2,000 seeded resamples of the holdout.
They describe sampling variability in the *evaluation* — how much each figure
would move on a different 2,113 customers from the same population. They do not
cover variability from a different train/test split or search seed; that needs
repeated nested cross-validation, and it is in the limitations rather than
implied here.

> **Two measurements, one number.** The model-selection table above is
> scikit-learn scoring the fitted Python model; this table is `npm run evaluate`
> scoring the **exported TypeScript engine**. In the 2026-12-05 run they agree to
> four decimals on AUC (0.8497), PR-AUC (0.6696), Brier (0.1335) and recall
> (0.7326), and the confusion matrices are identical. The previous model showed
> a 0.0002 AUC gap from serialising the parameters at finite precision; the
> Python evaluation now uses the same rounded threshold the engine serves.
> Everywhere this repository states "the served model scores X", X is the
> harness figure.

At the shipped threshold: 411 churners caught, 150 missed, 326 loyal customers
contacted unnecessarily. Which of those costs more is a business decision, which
is why the threshold is exported from the engine and reported on `/status`
instead of being assumed to be 0.5.

### Concurrency, measured

The 2.3 µs above is the scoring call in isolation. It is the most flattering
number in this file and it answers nothing useful on its own: a request also
parses JSON, validates eighteen fields, takes a Redis round trip for the rate
limiter and writes two rows to Postgres. `npm run load --workspace=ai-decision-system`
measures the whole path.

Measured 2026-10-02 on 12× AMD Ryzen 5 220 (Radeon 740M), 16.4 GB, against the
Compose stack on the same host — so the client, the service, Postgres and Redis
all contend for the same twelve cores. 400 requests per level, 30 warm-up
discarded, holdout row `cases[0]` as the body:

| Concurrency | req/s | p50 | p95 | p99 | 2xx |
|---|---|---|---|---|---|
| 1 | 72 | 15.0 ms | 19.2 ms | 22.1 ms | 400 / 400 |
| 4 | 461 | 8.0 ms | 13.0 ms | 19.5 ms | 400 / 400 |
| 16 | **1180** | 12.0 ms | 17.6 ms | 45.3 ms | 400 / 400 |
| 64 | 1148 | 46.0 ms | 66.1 ms | 77.1 ms | 400 / 400 |
| 128 | 1056 | 90.8 ms | 162.6 ms | 191.2 ms | 400 / 400 |

**Throughput peaks at 1,180 req/s around concurrency 16 and does not improve
after that.** From 16 to 128, throughput falls slightly while p95 grows nine
times. Past 16, additional callers buy queueing rather than work, so 16 is the
operating point — not 128, which is where a latency-only reading of the table
would put it. No request failed at any level.

The single-caller row is slower *per request* than the concurrency-4 row, which
looks wrong and is left in. The service is not faster under load; at
concurrency 1 it is idle between requests. CPU frequency scaling and a cold
connection pool both produce this, the harness does not separate them, and
smoothing it away would remove the only row the others can be read against.

**A single API consumer is served 60 requests and then gets `429`** — measured
by probing one identity sequentially until it is refused, not read off the
constant. That is the sliding-window limit in `shared/security.ts` doing exactly
what it is configured to do, and it is the ceiling almost every real caller
meets, because it binds at 60/min long before the host's 1,180/s does. More
throughput for one tenant is a limiter decision, not a hardware one.

That ordering is also why the sweep rotates identity every 45 requests. The
first version of this harness did not, and reported *2,028 req/s at concurrency
16* — which was the rate at which the service can **reject** a throttled
request, with `429×400` sitting in the same row. It was caught because the
harness breaks non-2xx out by status code instead of folding them into an error
rate; as "0.3% errors" it would have passed for a good result.

No threshold is enforced on any of this, and it is not in CI. Throughput is a
property of the machine, so a gate would fail on a busy laptop and pass on an
idle one. Re-measuring takes one command and about ninety seconds:

```bash
# From pythonProject/
docker compose up -d postgres redis ai-decision-system
npm run load --workspace=ai-decision-system
```

### What a real response looks like

Customer `5178-LMXOP`, the highest-probability row in the committed holdout,
scored by `churn-logreg-55f-thr0.3350-96a61d4da375` (engine output, 2026-12-05):

```json
{
  "label": "Churn",
  "churnProbability": 0.9269,
  "confidence": 0.9269,
  "explanation": [
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.7121 },
    { "feature": "log_tenure",       "impact": "positive", "magnitude": 0.484 },
    { "feature": "loyalty_score",    "impact": "positive", "magnitude": 0.2198 }
  ],
  "recommendation": "High monthly charges are associated with higher churn in the training data — consider a price-lock or bundle discount. New customer with an elevated churn score — consider a dedicated success manager and prioritised onboarding."
}
```

**What the numbers mean.** `churnProbability` is P(churn) whichever label is
returned. `confidence` is the same value, kept for backward compatibility
because it is persisted in `predictions.confidence` and averaged by `/status`;
it is *not* the probability of the returned label (for "No Churn" that is
1 − confidence). Each `magnitude` is |wᵢ·(xᵢ−μᵢ)/σᵢ| in **log-odds, relative
to the training-mean customer** (every standardised feature at 0, where
z = INTERCEPT); `GET /status` reports this as `attributionBaseline`. The
attribution says what moves the model's score; it does not show that changing a
feature would change the customer's behaviour, so the recommendations are
phrased as associations and options to test, not as predicted effects.

Producing that example found a defect, which is worth recording because of how
it was found rather than what it was. `log_tenure` and `loyalty_score` are both
tenure-derived and map to the same piece of advice, so the recommendation
repeated "assign a dedicated success manager and prioritise onboarding" twice in
one string. Every existing assertion — non-empty, mentions the right themes,
correct for the verdict — passes on a duplicated sentence. Nothing short of
reading one real output would have caught it.

The advice is now deduplicated by **what it says** rather than by which feature
produced it, with a regression test per verdict asserting no sentence repeats and
one asserting the deduplication cannot empty the string.

### The threshold change broke the cost ledger, silently

Worth recording because it is the kind of coupling that only shows up once
something routine happens.

`shared/observability.ts` prices every model so that spend can be attributed per
request. The decision system was listed there at zero — deliberately, with a
comment explaining that an *absent* model also costs 0 but means "we do not know
what this cost", whereas a model with no provider behind it is known to cost
nothing, and those two zeros are numerically identical and semantically
opposite.

The entry was keyed on the exact string `churn-logreg-55f-thr0.5400`. But
`MODEL_VERSION` encodes the decision threshold, and retuning a threshold is
routine. When it moved to 0.3300 the served model fell out of the pricing table,
so every prediction logged `No price for model 'churn-logreg-55f-thr0.3300'` and
recorded the *unknown* zero instead of the *free* zero — defeating the exact
distinction the comment existed to protect.

The copilot and the planning agent each had a pricing test. This service did
not, which is the only reason it was silent.

Fixed at the cause rather than by editing the string: local in-process models are
priced by family prefix, because a local model's cost does not depend on its
threshold, so the price should not be looked up by a string containing one.
`src/pricing.test.ts` reads `MODEL_VERSION` from the engine and asserts it is
priced, asserts a *further* retune stays priced, and asserts a genuinely unknown
model is still reported as unpriced — so the prefix rule cannot quietly widen
until the warning becomes unreachable.

### One global threshold hides a large effect

The aggregate recall of 73.3% is an average over segments that behave
completely differently. Measured per segment (2026-12-05):

| Segment | n | Base rate | ROC AUC | Recall |
|---|---|---|---|---|
| Contract = Month-to-month | 1,171 | 42.4% | 0.7622 | 82.1% |
| Contract = One year | 439 | 12.1% | 0.7610 | **7.5%** |
| Contract = Two year | 503 | 2.4% | 0.7198 | **0.0%** |
| tenure 61–72 | 408 | 4.7% | 0.7933 | **10.5%** |
| InternetService = No | 458 | 8.5% | 0.8745 | **2.6%** |

Read the AUC column next to the recall column. **Not one two-year-contract
customer in the holdout is flagged** — and yet the model ranks that segment with
an AUC of 0.7198, so the information is present and the operating point throws
it away. A two-year customer about to leave is scored correctly *relative to
other two-year customers* and still never reaches 0.335, because almost nobody
in a 2.4%-base-rate segment does.

In practice that makes this a **month-to-month churn detector**. That may well be
the right product — those are the customers a retention offer can still reach —
but it is a consequence of using one global cut-off, not a decision anyone took,
and it is invisible in every aggregate metric above. Fixing it means per-segment
thresholds or a cost-sensitive objective, which is a product decision. The
harness reports it; it does not choose.

Weakest calibration is `tenure 0–12` at ECE 0.040 against 0.0162 overall;
`SeniorCitizen = yes` is at 0.038 on 348 customers — worth knowing for a
protected-characteristic proxy, and small enough to be sampling noise at that n. The full per-segment table is
in `eval-report.md`.

### The calibration story, because it is the most instructive part

`churnProbability` (and its alias `confidence`) is a **calibrated
probability**: ECE 0.0162 on 2026-12-05, with 3 deciles over-predicting and 7
under-predicting. The largest gaps in well-populated buckets are ±0.058 (0.4–0.5
and 0.7–0.8); the 0.9–1.0 bucket holds 3 rows. That matters because this
service does not merely emit a label — it returns the confidence, persists it on
every row, and `insights.ts` thresholds on it at 0.75 to flag high-confidence
churn. A number consumed that way has to mean what it says.

It did not, until recently, and the route to fixing it is the part worth reading.

The export model was fitted with `class_weight="balanced"`, which weights each
class by n/(k·nᶜ) — equivalent to fitting on a dataset where churn and retention
are equally frequent. So it estimated P(churn | x) under a 50/50 prior while the
data's prior is 26.55%. Measured: **ECE 0.1506, with all ten deciles
over-predicting** — the 0.4–0.5 bucket churned at 24%, the 0.8–0.9 bucket at
68%. Right for a thresholded decision; wrong for a number shown to a person.

Nothing corrected for it either, despite the generated header listing
*"Calibration: Platt scaling"* among the model's properties. `train_model.py`
imported `CalibratedClassifierCV` and never called it; the unused import was the
only thing in the repository corresponding to the claim.

That was a diagnosis, so the harness tested it rather than asserting it. Adding
ln(π/(1−π)) = −1.018 to every log-odds — the textbook prior-shift correction,
fitted to nothing, using no holdout label — removed **90.2%** of the calibration
error. The cause was established, not guessed.

The fix then addressed the cause rather than post-processing the symptom: the
export model now fits **unweighted**, because unweighted maximum-likelihood
logistic regression is calibrated on the training distribution by construction,
and the class imbalance moves to the decision threshold, which is where a
decision belongs. Estimating a probability and choosing an operating point are
two different jobs, and balanced weighting conflated them.

| | ECE | Brier | ROC AUC | F1 |
|---|---|---|---|---|
| Balanced weighting | 0.1506 | 0.1630 | 0.8495 | 0.6354 |
| Unweighted, threshold tuned in-sample (previous) | 0.0163 | 0.1337 | 0.8493 | 0.6355 |
| **Unweighted, C tuned unweighted, threshold out of fold (shipped 2026-12-05)** | **0.0162** | **0.1335** | 0.8497 | 0.6333 |

Calibration error down 89% from the balanced model, Brier down 18%,
discrimination and F1 unchanged within noise.

The harness keeps a standing guard against the defect returning: it reapplies
that same prior correction every run and asserts it makes calibration *worse*.
On a correctly calibrated model there is no prior shift left to undo, so an
improvement would mean `class_weight` had crept back.

---

## Model design notes

The parts a reviewer would want to interrogate, including the ones that are
wrong.

**Why a logistic regression, when an ensemble was available.** Not because it
scores better — though on this holdout it does. Because the attribution is
*exact*. For a linear model in log-odds, each feature's contribution is
precisely wᵢ·(xᵢ−μᵢ)/σᵢ, so the three drivers returned with every prediction are
the actual arithmetic of the decision rather than a post-hoc approximation of
it. For a service whose product is "why", a model you can explain exactly is
worth more than a fraction of a point of AUC — and here it did not even cost
that. It also runs as a dot product: no model server, no runtime ML dependency,
no per-request cost, 2.3 µs per scoring call.

**55 features from 18 raw fields.** Four numerics, 14 closed categoricals, and
engineered terms: log transforms on tenure and monthly charge, two ratios, a
quadratic tenure term, ordinal risk encodings for contract/internet/payment, five
binary flags, and one-hot expansions.

**The one-hot encoding is deliberately redundant, and the weights show it.**
`pd.get_dummies(..., drop_first=False)` emits every level, so `Partner_No` and
`Partner_Yes` sum to 1 and the design matrix is rank-deficient against the
intercept. Under L2 that is still identifiable, and the penalty splits the effect
symmetrically across the collinear pair — visible directly in the exported
vector:

```
Partner_No     +0.002109991394049928
Partner_Yes    -0.002109991394049928
Dependents_No  +0.05259137490175633
Dependents_Yes -0.052591374901756346
```

Exactly antisymmetric, which is the signature of ridge distributing a single
effect over two redundant columns. It costs a degree of freedom per categorical
and makes an individual coefficient meaningless in isolation — only the
*difference* between levels carries meaning. It does not affect the served
output, because `explain()` reports per-feature contributions for the record in
hand rather than raw weights, and the contributions still sum correctly. Dropping
one level per categorical would be tidier and would change nothing measurable.

**Two statistics are computed before the train/test split.** This is real
leakage and it is worth naming precisely rather than defending.

`engineer_features` runs on the full cleaned frame, and almost every feature is
row-local — logs, ratios, flags, one-hots — so they carry no cross-row
information. Two do not:

- `value_score = 1 − MonthlyCharges / MonthlyCharges.max()` divides by the
  dataset-wide maximum, which is a single order statistic crossing the split.

  Its effect here is **zero**, and that is measured rather than assumed. The
  divisor is 118.75; the highest `MonthlyCharges` anywhere in the 2,113-row
  holdout is 116.80. The maximising row therefore lies in the training split, so
  `max(train) == max(full)` and the feature takes exactly the value it would
  have had under a correctly fitted pipeline. Verifiable in one line against the
  committed fixture.

  It is still the wrong pattern — it happens to be harmless on this split and
  nothing guarantees that after a reshuffle — so the correct form computes the
  maximum on the training split and exports it. Related, and now fixed: the
  generator used to emit `const maxM = 118.75;` as a literal while Python
  computed it, so the two would have diverged silently on any other data. It is
  passed through from the pipeline.
- The Kaplan-Meier survival table is fitted on the full cleaned frame, so the
  median-months-to-churn figures returned by `timeToChurn` were computed using
  holdout customers. Same category, larger surface: this one feeds a reported
  output rather than a feature.

Neither invalidates the headline metrics — the `StandardScaler` *is* fitted on
the training split only, which is where the leakage that matters usually
hides — but both are the wrong pattern, and a reviewer who spotted them before
reading this paragraph would be right to.

**Three binary flags use unvalidated cut-points.** `is_new` at tenure ≤ 3,
`is_loyal` at ≥ 48, `high_charges` at ≥ 80. They are plausible and nothing
justifies them: no search, no sensitivity analysis. The model may be reading
them as noise, and the honest statement is that their value is unmeasured.

**The extrapolation probe measures the ensemble, not the served model.**
`walk_forward_validation` builds its own stacked classifier per fold, so the AUC
0.4614 ± 0.1250 figure (5 scorable folds, 2026-12-05, `training-report.json`)
describes the ensemble's behaviour across tenure bands.
`validation.ts` uses that result to justify refusing out-of-range input for the
*logistic regression*. The conclusion is very likely to hold for both — the
mechanism is the loss of `log_tenure`, which is the largest-magnitude weight in
the served model too — but it is measured for one model and applied to another,
and that is an inference rather than a measurement.

---

## Known limitations

One list, so none of this has to be discovered. Ordered by how much it would
change a decision made from this model's output.

**1. Uncertainty is evaluation-only.** `npm run evaluate` reports percentile
bootstrap intervals over the holdout, which capture how much each figure would
move on a different sample of 2,113 customers. They do *not* capture variability
from a different train/test split or a different search seed. The honest version
is repeated nested cross-validation; this is one split, and the headline numbers
should be read with that in mind. It also means the served model's 0.0031 lead
over the benchmark ensemble on ROC AUC should be treated as "no worse", not as a
demonstrated improvement — the paired 95% interval for the difference,
−0.0078 to +0.0012, includes zero.

**2. `timeToChurn` is a segment median, not a hazard model.** Kaplan-Meier
medians by contract × internet service, looked up and scaled by a confidence
factor. It carries no per-customer covariates beyond those two fields, no
censoring treatment, and no interval. A Cox model or an accelerated-failure-time
model is the right tool; this is a defensible placeholder that should not be
mistaken for survival analysis. Some segments rest on very few churners —
"Two year, no internet" on 5 — which is why the table carries `n`.

**3. One statistic still crosses the train/test split.** `value_score` divides
by the dataset-wide maximum of `MonthlyCharges`. Its effect is measurably zero
here (the divisor is 118.75; the holdout's maximum is 116.80, so the maximising
row is in the training split and `max(train) == max(full)`), but it is the wrong
pattern and it only stays harmless by luck of this particular split. Fixing it
means engineering train and test separately, which changes split plumbing that
`scripts/export_holdout.py` must reproduce exactly — worth doing deliberately
rather than in passing. The survival table had the same defect and *has* been
fixed: it is now fitted on training rows only, because unlike `value_score` it
feeds a reported output.

**4. Three feature cut-points are unvalidated.** `is_new` at tenure ≤ 3,
`is_loyal` at ≥ 48, `high_charges` at ≥ 80. Plausible, conventional, and
supported by no search or sensitivity analysis. They may be contributing noise.

**5. Subgroup performance is reported but not gated.** The evaluation breaks
discrimination and calibration down by senior-citizen status, contract, internet
service and tenure band. Nothing fails on a weak subgroup, because a minimum
acceptable subgroup performance is a policy decision and picking a number
without one would be the same unexamined-threshold mistake this project exists
to correct. What *is* gated is that every segment keeps being measured.

**6. No drift detection.** Every prediction persists its `model_version`, inputs
and confidence, so the data to detect drift is accumulating. Nothing compares
live score distributions against the holdout, and nothing alerts.

**7. The one-hot encoding is redundant.** `drop_first=False` leaves the design
matrix rank-deficient against the intercept; L2 splits each effect symmetrically
across the collinear pair. Identifiable and harmless to the output, but it costs
a degree of freedom per categorical and makes individual coefficients
meaningless in isolation. Left as-is because changing it alters the feature count
and therefore the model version, fixture and every documented number, for no
measurable gain.

**8. It is one snapshot of one telecom.** No temporal structure, so the model
cannot say *when* behaviour changed. It does not extrapolate past tenure 72 or a
monthly charge of 118.75 — enforced in `validation.ts` rather than hoped for.
Nothing retrains it on a schedule.

**9. Fields are validated individually, not against each other.** See the gap
noted under the field reference: a record can satisfy every rule and still
describe a customer who cannot exist.

### Why one metric reads ≈0.5

`train_model.py` reports a *tenure-band extrapolation* AUC of 0.4614 ± 0.1250
over five scorable expanding folds (2026-12-05; it read 0.4924 ± 0.0826 before
the TotalCharges imputation was fixed and the tree learners were made
deterministic). Until recently this was labelled `WALK-FORWARD` and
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
| `GET /predictions` | `chat` | own rows, newest first; `?label=Churn\|No%20Churn`, `?limit=` (1-1000, default 100), `?cursor=` from the previous reply's `nextCursor` (`null` on the last page) |
| `GET /predictions/:id` | `chat` | own row, else 404 |
| `GET /insights` | `chat` | needs ≥10 of your own records; reads only the most recent 1000 (`recordsWindow`) |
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
  "churnProbability": 0.7609,
  "confidence": 0.7609,
  "explanation": [
    { "feature": "log_tenure", "impact": "positive", "magnitude": 0.4004 },
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.2919 },
    { "feature": "loyalty_score", "impact": "positive", "magnitude": 0.2128 }
  ],
  "recommendation": "New customer with an elevated churn score — consider a dedicated success manager and prioritised onboarding. High monthly charges are associated with higher churn in the training data — consider a price-lock or bundle discount.",
  "timeToChurn": { "medianMonths": 4, "rangeMonths": [1, 12], "confidence": "high" },
  "modelVersion": "churn-logreg-55f-thr0.3350-96a61d4da375"
}
```

These values are the compiled engine's output for exactly these fields on
2026-12-05 (`id` omitted). `confidence` equals `churnProbability` by contract;
see [What a real response looks like](#what-a-real-response-looks-like) for what
each number means.

`modelVersion` is **not** illustrative, and it read `churn-logreg-55f-thr0.5400`
here until this pass. That string is a fact a reader can check against
`GET /status`, so a stale one is a mismatch rather than a simplification — the
same class of error as the `p ≥ 0.5400` left in the scoring formula at the top of
this file.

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
powershell -ExecutionPolicy Bypass -File ai-decision-system\make-fixture.ps1   # after a retrain only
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
`churnProbability()` (label, the `churnProbability` field, and the `confidence`
alias); a model hash recomputed from the compiled engine's parameters that must
equal `MODEL_HASH`, the fixture's `provenance.modelHash` and
`training-report.json`'s `modelHash`, so a retrain cannot silently turn training
rows into "holdout" rows and a hand-edited weight cannot pass; and a fixture
whose recorded model version matches the engine's.

### Smoke test

```bash
docker compose up -d postgres redis ai-decision-system
npm run smoke --workspace=ai-decision-system
```

102 assertions against the running container, real Postgres and real Redis. The
last group is the one worth knowing about.

**Numerical fidelity: the API returns the model that was measured.** Everything
else in this project establishes that the evaluation harness scores
`dist/engine.js` at AUC 0.8497, and that `POST /predict` returns *a plausible*
probability. Neither establishes that the number crossing the HTTP boundary is
the number that was measured — so a rounding change, a serialisation quirk or a
store that mangled a score would leave the harness reading 0.8497 while callers
received something else, and every other test would still pass.

So the smoke run takes twelve real holdout customers spread across the score
range, computes each expected probability with the same compiled engine the
harness uses, and asserts the API agrees to 4dp with a matching label. It also
checks that `/status` reports the same model version the harness scored, that
the explanation returned over HTTP is identical to the engine's own computation,
that the stored confidence equals the returned confidence, and that the stored
explanation survives Postgres field by field.

That last one failed on its first run, and the reason is worth recording: the
column is `jsonb`, and Postgres normalises jsonb on write by reordering object
keys. The bytes differ while the value does not. The assertion was comparing
serialised JSON — testing Postgres's storage format rather than this service —
and now compares feature, direction and magnitude individually.

The complementary check lives in `engine.test.ts`: `allContributions()` exposes
all 55 contributions so a unit test can assert the identity that makes "exact
attribution" true rather than slogan —

```
Σ wᵢ·(xᵢ − μᵢ)/σᵢ  +  INTERCEPT  =  z  =  logit(p)
```

An explainer with an inverted sign, a dropped standardisation or a constant
offset passes every shape-based assertion and fails that one.

### Retraining

```powershell
powershell -ExecutionPolicy Bypass -File ai-decision-system\train.ps1
powershell -ExecutionPolicy Bypass -File ai-decision-system\make-fixture.ps1
```

This rewrites `src/engine.ts` and `training-report.json`; the fixture step
re-exports the holdout so its `modelHash` matches. The evaluation harness
refuses a fixture or report recorded for a different model hash.

**Retraining is reproducible, and that was checked rather than assumed.** The
pieces:

- Python dependencies are locked with exact versions and hashes in
  `requirements.txt`, compiled from `requirements.in` by
  `uv pip compile --generate-hashes --python-version 3.11` inside
  `python:3.11-slim` (pinned by digest in both scripts), and installed with
  `pip install --require-hashes`. Locked: scikit-learn 1.9.1, pandas 3.1.2,
  numpy 2.4.6, scipy 1.17.1, xgboost 3.2.0, lightgbm 4.7.0, optuna 5.1.0.
- The dataset URL is pinned to commit `1fd6fd7` of
  `IBM/telco-customer-churn-on-icp4d` (the only commit that touches the file),
  and `load_data` refuses bytes whose SHA-256 is not
  `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- Every estimator, split, Optuna sampler and bootstrap is seeded;
  `PYTHONHASHSEED`, `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` are fixed; every
  `n_jobs` is 1 and LightGBM runs with `deterministic=True, force_row_wise=True`.
- `engine.ts` contains only the served model. The ensemble's metrics, the paired
  comparison and the tenure probe go to `training-report.json`, which carries no
  timestamps.

On 2026-12-05 two full-budget runs (30/30/30/20 Optuna trials) in separate fresh
containers, each starting from an empty copy of the Python inputs, wrote
`src/engine.ts` with SHA-256
`9f705fb21c8283417c7d503debff1412cbcc73b4880c53178b5b098f4892863e` both times,
and `training-report.json` with
`128f0f73c290745f0b1d2f5ee7760ab1b6a5518117604dcd613c0167dfebdd4c` both times.
Both runs installed from a local wheel directory that had been downloaded once
with `--require-hashes`, because a direct download over this network returned a
corrupted `nvidia-nccl-cu12` wheel that the hash check rejected. Each install
re-verified every hash.

**Warnings are no longer suppressed.** `train_model.py` used to start with
`warnings.filterwarnings("ignore")`, and that hid a training defect: under pandas
3.x, `df["TotalCharges"].fillna(..., inplace=True)` is chained assignment, which
never updates `df`, so the 11 tenure-0 rows trained on NaN-derived zeros while
serving imputes `TotalCharges || MonthlyCharges`. The fill is now a plain
assignment, and `pandas.errors.ChainedAssignmentError` is raised as an error.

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
