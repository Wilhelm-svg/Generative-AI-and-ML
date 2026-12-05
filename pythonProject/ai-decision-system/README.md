# AI Decision System

Customer-churn scoring over HTTP: a label, a risk score, an exact per-feature
attribution, an estimated time-to-churn and a recommendation — persisted,
tenant-scoped and auditable.

A *risk score*, not a calibrated probability. The distinction is measured, it is
0.1506 of expected calibration error, and it is written up below rather than
rounded off in an opening sentence.

Project 5 of five. Port 4000.

---

## What actually runs

A single logistic regression over 55 standardised features:

```
z = INTERCEPT + Σ wᵢ·(xᵢ − μᵢ)/σᵢ        p = 1/(1 + e⁻ᶻ)
label = p ≥ 0.3300 ? "Churn" : "No Churn"
```

The threshold is **0.3300**, F1-maximised on this model's own validation
predictions. It read `0.5400` here until this pass, which was the *ensemble's*
threshold — the same transfer-between-models mistake described below, left
behind in the one place a reader would check first.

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

On this dataset it does not. Both models scored on the same held-out 2,113 rows,
through the same metric code, each at its own F1-optimal threshold:

**Threshold-independent — these decide the comparison**

| Metric | Stacked ensemble | Logistic regression (served) | Verdict |
|---|---|---|---|
| ROC AUC | 0.8470 | 0.8495 *(95% CI 0.8311–0.8663)* | indistinguishable |
| PR-AUC | 0.6610 | 0.6690 *(95% CI 0.6291–0.7107)* | indistinguishable |
| Brier (proper score) | 0.1804 | **0.1337** *(95% CI 0.1256–0.1426)* | **LR decisively better** |
| Train→test AUC gap | +0.0360 | **+0.0038** | LR generalises better |

The confidence intervals are what make this honest rather than flattering. The
ensemble's AUC of 0.8470 sits *inside* the logistic regression's interval, so
claiming a win on a 0.0025 difference over 2,113 rows would be over-reading the
data. **The correct claim is that the ensemble does not out-discriminate the
logistic regression.**

Brier is different: the ensemble's 0.1804 is nowhere near the interval
0.1256–0.1426. That advantage is real, large, and it is the one that matters for
a service returning a probability rather than only a label.

**At each model's own operating point** — reported, not decisive

| Metric | Stacked ensemble @ 0.54 | Logistic regression @ 0.33 |
|---|---|---|
| F1 | 0.6163 | **0.6355** |
| Recall | 0.6399 | **0.7398** |
| Precision | **0.5944** | 0.5570 |
| Accuracy | **78.9%** | 77.5% |

That split is the honest way to read it. Precision, recall, accuracy and F1 all
move when a threshold moves, and these two models sit at different operating
points by construction — so those four describe a *choice* as much as a
capability, and any model can be made to win precision by thresholding higher.
ROC AUC and PR-AUC cannot be changed by thresholding, and Brier is a proper
scoring rule over the probabilities themselves.

Where the ensemble leads on precision and accuracy, that is its higher
threshold showing: it predicts churn less often, so it is right more often when
it does, and it misses 202 churners where the logistic regression misses 146.
Which trade is correct is a business decision, which is why the threshold is
exported from the engine and reported on `/status` rather than assumed.

So shipping the simpler model costs nothing measurable in discrimination, gains
materially in calibration, and brings two things the ensemble cannot:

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
`train_model.py`:

| Metric | Train | Test |
|---|---|---|
| ROC AUC | 0.8830 | 0.8470 |
| PR-AUC | 0.7354 | 0.6610 |
| F1 @ 0.5400 | 0.6736 | 0.6163 |
| Precision / recall | 0.6591 / 0.6888 | 0.5944 / 0.6399 |
| Accuracy | 0.8229 | 0.7885 |
| Brier | 0.1712 | 0.1804 |

Churn base rate is 0.2655, so a Brier of 0.1950 and a PR-AUC of 0.2655 are what
predicting the base rate forever would score.

**The served model** — this file, measured by `npm run evaluate` against the
committed 2,113-row holdout, every figure reproducible with one command:

| Metric | Measured | 95% CI | Gate | Trivial baseline |
|---|---|---|---|---|
| ROC AUC | **0.8493** | 0.8311–0.8663 | ≥ 0.82 | 0.5000 (coin flip) |
| PR-AUC | **0.6689** | 0.6291–0.7107 | ≥ 0.64 | 0.2655 (always churn) |
| Brier | **0.1337** | 0.1256–0.1426 | ≤ 0.145 | 0.1950 (always base rate) |
| Expected calibration error | **0.0163** | — | ≤ 0.035 | — |
| Accuracy @ 0.3300 | 77.5% | — | reported | 73.5% (always stay) |
| Precision @ 0.3300 | 55.7% | — | reported | 26.5% |
| Recall @ 0.3300 | 74.0% | — | ≥ 70% | 100% (always churn) |
| F1 @ 0.3300 | 0.6355 | — | ≥ 0.61 | — |

Intervals are percentile bootstrap over 2,000 seeded resamples of the holdout.
They describe sampling variability in the *evaluation* — how much each figure
would move on a different 2,113 customers from the same population. They do not
cover variability from a different train/test split or search seed; that needs
repeated nested cross-validation, and it is in the limitations rather than
implied here.

> **Why AUC appears as both 0.8495 and 0.8493, and which one to quote.** The
> model-selection table above reports **0.8495**; this table reports **0.8493**.
> Both are correct and they are not the same measurement:
>
> - **0.8495** is scikit-learn scoring the fitted Python model on its test split.
>   That is the right number for the ensemble comparison, because both models
>   have to be scored by the same code for the comparison to mean anything.
> - **0.8493** is `npm run evaluate` scoring the **exported TypeScript engine**
>   on the committed holdout. That is the number to quote as the service's
>   performance, because `engine.ts` is what answers a request.
>
> The 0.0002 difference is the cost of serialising 55 weights, means and standard
> deviations into source at finite precision. It is reported rather than rounded
> away, because the gap existing at all is the evidence that the export is
> faithful — a mismatch of any size larger than this would mean the artefact and
> the fitted model had diverged. Everywhere this repository states "the served
> model scores X", X is the harness figure.

At the shipped threshold: 415 churners caught, 146 missed, 330 loyal customers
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
scored by `churn-logreg-55f-thr0.3300`:

```json
{
  "label": "Churn",
  "confidence": 0.9213,
  "explanation": [
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.6788 },
    { "feature": "log_tenure",       "impact": "positive", "magnitude": 0.443 },
    { "feature": "loyalty_score",    "impact": "positive", "magnitude": 0.207 }
  ],
  "recommendation": "High monthly charges are a churn driver — offer a price-lock or bundle discount. New customer at high risk — assign a dedicated success manager and prioritise onboarding."
}
```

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

The aggregate recall of 74% is an average over segments that behave completely
differently. Measured per segment:

| Segment | n | Base rate | ROC AUC | Recall |
|---|---|---|---|---|
| Contract = Month-to-month | 1,171 | 42.4% | 0.7618 | 82.7% |
| Contract = One year | 439 | 12.1% | 0.7590 | **9.4%** |
| Contract = Two year | 503 | 2.4% | 0.7215 | **0.0%** |
| tenure 61–72 | 408 | 4.7% | 0.7923 | **10.5%** |
| InternetService = No | 458 | 8.5% | 0.8746 | **2.6%** |

Read the AUC column next to the recall column. **Not one two-year-contract
customer in the holdout is flagged** — and yet the model ranks that segment with
an AUC of 0.7215, so the information is present and the operating point throws
it away. A two-year customer about to leave is scored correctly *relative to
other two-year customers* and still never reaches 0.33, because almost nobody in
a 2.4%-base-rate segment does.

In practice that makes this a **month-to-month churn detector**. That may well be
the right product — those are the customers a retention offer can still reach —
but it is a consequence of using one global cut-off, not a decision anyone took,
and it is invisible in every aggregate metric above. Fixing it means per-segment
thresholds or a cost-sensitive objective, which is a product decision. The
harness reports it; it does not choose.

Weakest calibration is `SeniorCitizen = yes` at ECE 0.045 against 0.0163
overall, on 348 customers — worth knowing for a protected-characteristic proxy,
and small enough to be sampling noise at that n. The full per-segment table is
in `eval-report.md`.

### The calibration story, because it is the most instructive part

`confidence` is a **calibrated probability**: ECE 0.0163, and across the ten
deciles the observed churn rate tracks the predicted rate to within about a
point everywhere the buckets are well populated. That matters because this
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
| **Unweighted (shipped)** | **0.0163** | **0.1337** | 0.8493 | 0.6355 |

Calibration error down 89%, Brier down 18%, discrimination and F1 unchanged
within noise. Recall moved 77.4% → 74.0% and precision 53.9% → 55.7%, which is a
different point on the same curve — and now a point chosen on this model's own
validation split rather than inherited from the ensemble's.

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
Partner_No     +0.002278301176592359
Partner_Yes    -0.002278301176592359
Dependents_No  +0.053027664317433554
Dependents_Yes -0.053027664317433575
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
0.4924 ± 0.0826 figure describes the ensemble's behaviour across tenure bands.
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
should be read with that in mind. It also means the served model's small lead
over the benchmark ensemble on ROC AUC should be treated as "no worse", not as a
demonstrated improvement — the intervals overlap.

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
  "confidence": 0.7421,
  "explanation": [
    { "feature": "log_tenure", "impact": "positive", "magnitude": 0.4132 },
    { "feature": "Contract_Month-to-month", "impact": "positive", "magnitude": 0.2514 },
    { "feature": "monthly_to_total", "impact": "positive", "magnitude": 0.2208 }
  ],
  "recommendation": "New customer at high risk — assign a dedicated success manager and prioritise onboarding.",
  "timeToChurn": { "medianMonths": 4, "rangeMonths": [1, 11], "confidence": "high" },
  "modelVersion": "churn-logreg-55f-thr0.3300"
}
```

The `confidence` and `magnitude` values above are illustrative of the shape, not
of a specific run — run the request to get real ones. For a response captured
from the committed holdout with every number real, see
[What a real response looks like](#what-a-real-response-looks-like).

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

102 assertions against the running container, real Postgres and real Redis. The
last group is the one worth knowing about.

**Numerical fidelity: the API returns the model that was measured.** Everything
else in this project establishes that the evaluation harness scores
`dist/engine.js` at AUC 0.8493, and that `POST /predict` returns *a plausible*
probability. Neither establishes that the number crossing the HTTP boundary is
the number that was measured — so a rounding change, a serialisation quirk or a
store that mangled a score would leave the harness reading 0.8493 while callers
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
