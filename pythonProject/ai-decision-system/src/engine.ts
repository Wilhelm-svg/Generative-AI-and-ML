/**
 * Prediction Engine — logistic regression over 55 standardised features
 * =====================================================================
 *
 * Dataset : Telco Customer Churn (IBM). All 7,043 published rows are used.
 *           11 rows have a blank TotalCharges; `clean_data` imputes those with
 *           MonthlyCharges rather than dropping them, so nothing is discarded.
 *           The README's "7,032 customers" is the count you get if you drop
 *           them instead, which this pipeline does not do — 7,032 and 7,043
 *           were both quoted here as if they described the same thing.
 *           `customerID` and `gender` are dropped as non-predictors.
 * Split   : stratified 70/30 train/test
 *
 * ── WHAT ACTUALLY RUNS HERE ─────────────────────────────────────────────────
 *
 * A single logistic regression: z = INTERCEPT + Σ wᵢ·(xᵢ − μᵢ)/σᵢ.
 *
 * This header used to be titled "Stacked Ensemble (XGBoost + LightGBM + RF +
 * LR)", and `/telemetry` reported `modelId: "stacked-ensemble-xgb-lgbm-rf"`.
 * Neither was true of anything that runs here.
 *
 * train_model.py really does train that stack. Then, because the stack cannot
 * be expressed as a dot product, it trains a *separate, standalone* logistic
 * regression on the same 55 features and exports that instead
 * — the weights below. Its own comment says so: "The stacked ensemble is too
 * complex to implement in TS, so we export a simpler model."
 *
 * ── WHY THE SIMPLE MODEL IS THE ONE THAT SHIPS ──────────────────────────────
 *
 * Not because the ensemble was too awkward to serve — because it does not beat
 * this model. Both scored on the same held-out rows, through the same metric
 * code, each at its own F1-optimal threshold:
 *
 *                          ensemble    this model
 *   Threshold-independent (these decide it):
 *     ROC AUC              0.8470      0.8495
 *     PR-AUC               0.6610      0.6690
 *     Brier                0.1804      0.1337
 *   At each model's own operating point:
 *     F1                   0.6163      0.6355
 *     Precision            0.5944      0.5570
 *     Recall               0.6399      0.7398
 *     Accuracy             0.7885      0.7747
 *
 * The split matters. Precision, recall, accuracy and F1 move when a threshold
 * moves, and these two models sit at different operating points by
 * construction, so they describe a choice as much as a capability. ROC AUC and
 * PR-AUC cannot be changed by thresholding, and the Brier score is a proper
 * scoring rule over the probabilities themselves — those are the comparison,
 * and this model is ahead on all three.
 *
 * So a stacked ensemble of XGBoost, LightGBM and a random forest, tuned over
 * 110 Optuna trials, does not out-rank a 55-weight dot product on this dataset.
 * The ensemble is therefore kept as a benchmark rather than a candidate: it is
 * what makes "we ship a logistic regression" a measured decision instead of a
 * preference. Where it leads on precision and accuracy, that is its higher
 * threshold — it predicts churn less often, so it is right more often when it
 * does and misses more churners.
 *
 * Shipping this model also buys two things the ensemble cannot. The attribution
 * is exact — each feature's contribution is precisely wᵢ·(xᵢ−μᵢ)/σᵢ, not an
 * approximation of it — and inference is a dot product, so there is no model
 * server, no runtime ML dependency and no per-request cost.
 *
 * ── TWO THINGS THAT USED TO BE WRONG ────────────────────────────────────────
 *
 *   1. This model's accuracy was never measured. `full_evaluation` scored only
 *      the stack, and those were the only numbers published — so the model
 *      answering requests had no measured performance at all, and the figures
 *      quoted for it belonged to something else. Both models are now scored
 *      above, and `scripts/evaluate.mjs` independently scores *this file*
 *      through its compiled public API against a committed holdout.
 *   2. Its threshold belonged to another model. The shipped value was
 *      F1-maximised on the *stack's* validation probabilities and then applied
 *      here. It is now chosen on this model's own validation predictions —
 *      0.3300 — from a split carved out of the training data, so the
 *      holdout stays out-of-sample.
 *
 * This model is also fitted WITHOUT `class_weight="balanced"`, unlike the
 * stack's meta-learner. Balanced weighting is equivalent to fitting on a 50/50
 * dataset, so it returns probabilities calibrated to a prior the data does not
 * have: expected calibration error measured 0.1506 with all ten deciles
 * over-predicting, and a single prior-shift constant accounted for 90.2% of it.
 * Unweighted maximum likelihood is calibrated on the training distribution by
 * construction, and the class imbalance is handled in the threshold instead,
 * which is where a decision belongs. Estimating a probability and choosing an
 * operating point are separate jobs. ECE after the change: 0.0163.
 *
 * ── MEASURED PERFORMANCE OF THIS MODEL ──────────────────────────────────────
 *
 * These are this file's own numbers — the model that answers requests — not the
 * ensemble's. Earlier revisions printed the ensemble's here and labelled them as
 * if they belonged to the served model.
 *
 *   IN-SAMPLE     (train): AUC=0.8533 | F1=0.6444 | Acc=0.7866
 *   OUT-OF-SAMPLE (test) : AUC=0.8495 | F1=0.6355 | Acc=0.7747
 *   Brier (test)         : 0.1337   (0=perfect, 0.25=uninformative)
 *   PR-AUC (test)        : 0.6690
 *   Precision / recall   : 0.5570 / 0.7398  @ threshold 0.3300
 *   Train→test AUC gap   : +0.0038
 *   Regularisation       : L2, C=0.0050 (selected by Optuna on the training split)
 *
 * `scripts/evaluate.mjs` reproduces these independently against a committed
 * holdout, through the compiled artefact, and fails the build if they regress.
 *
 * ── THE TENURE-EXTRAPOLATION PROBE, AND WHY IT READS ≈0.5 ───────────────────
 *
 *   Tenure-band extrapolation: AUC=0.4777 ± 0.1368 (5 expanding folds)
 *
 * This number used to be labelled "WALK-FORWARD" and described as "simulates
 * production deployment: train on past, test on future", printed beside a tick
 * on the overfitting gap. It is none of those things, and read next to a tick
 * it said the opposite of what it means.
 *
 * The Telco dataset is a single cross-sectional snapshot: every customer is
 * observed at the same moment, and there is no event timestamp anywhere in it.
 * There is therefore no temporal order to walk forward through. The fold
 * generator sorts by `tenure` and calls that time — but tenure is a *feature of
 * the customer*, not a clock. A customer with tenure=1 and one with tenure=70
 * are both observed today.
 *
 * Sorting on tenure does two things that put the result at chance by
 * construction:
 *
 *   1. It removes the model's strongest signal. `log_tenure` carries the
 *      largest-magnitude weight in the vector below, with loyalty_score and
 *      tenure_sq close behind. Inside a narrow tenure band those features
 *      barely vary, so there is almost nothing left to discriminate on.
 *   2. It induces severe covariate shift. Short-tenure customers churn far more
 *      than long-tenure ones, so each fold trains on one base rate and is
 *      scored on another.
 *
 * So this figure does **not** mean the model is at chance on its actual task.
 * It means the model does not extrapolate to tenure ranges it was not trained
 * on — a real and useful limitation, which `src/validation.ts` turns into a
 * rejected request rather than a confident guess. It is kept under an accurate
 * name rather than deleted, because deleting an inconvenient measurement is
 * worse than mislabelling one.
 *
 * SHAP method: wᵢ·(xᵢ − μᵢ)/σᵢ — exact for a logistic regression, which is one
 *              genuine advantage of serving the meta-learner alone.
 * Survival   : Kaplan-Meier median time-to-churn by contract × internet.
 *
 * Generated by train_model.py — do not edit manually, run python train_model.py
 */

import type { InputRecord, FeatureContribution, ValidationError } from "./types";

// ── Model identity ─────────────────────────────────────────────────────────
//
// Recorded on every persisted prediction (`predictions.model_version`), which
// previously held NULL for every row: the column existed and nothing wrote it,
// so there was no way to tell which model produced a stored decision. For a
// service whose whole product is explainable decisions, "which model said this"
// is not an optional field.
//
// Derived from what the model *is* rather than from a date, so it changes when
// the model changes and can be checked against this file. It names the served
// architecture — not the training pipeline.
export const MODEL_VERSION = "churn-logreg-55f-thr0.3300";

// ── Labels ─────────────────────────────────────────────────────────────────
//
// Exported as constants because the vocabulary had drifted into three forms.
// The engine emits "Churn"/"No Churn"; `insights.ts` filtered on `"churn"`, so
// its high-confidence-churn insight could never fire on real data; and
// `pgStore.getStats` aggregated on `'churn'`/`'no-churn'`, so every count it
// returned was zero. Three spellings, two of them unreachable, and no test that
// crossed the boundary between them.
export const CHURN = "Churn";
export const NO_CHURN = "No Churn";
export type ChurnLabel = typeof CHURN | typeof NO_CHURN;

// ── Required input fields ──────────────────────────────────────────────────
export const REQUIRED_FIELDS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"];

// ── Model parameters ──────────────────────────────────────────────────────
const THRESHOLD   = 0.3300;
const INTERCEPT   = -1.543174;
const FEATURE_NAMES: string[] = ["SeniorCitizen", "log_tenure", "log_monthly", "monthly_to_total", "charges_per_month", "tenure_sq", "value_score", "loyalty_score", "contract_risk", "internet_risk", "payment_risk", "is_new", "is_loyal", "high_charges", "no_support", "paperless_echeck", "Partner_No", "Partner_Yes", "Dependents_No", "Dependents_Yes", "PhoneService_No", "PhoneService_Yes", "MultipleLines_No", "MultipleLines_No phone service", "MultipleLines_Yes", "InternetService_DSL", "InternetService_Fiber optic", "InternetService_No", "OnlineSecurity_No", "OnlineSecurity_No internet service", "OnlineSecurity_Yes", "OnlineBackup_No", "OnlineBackup_No internet service", "OnlineBackup_Yes", "DeviceProtection_No", "DeviceProtection_No internet service", "DeviceProtection_Yes", "TechSupport_No", "TechSupport_No internet service", "TechSupport_Yes", "StreamingTV_No", "StreamingTV_No internet service", "StreamingTV_Yes", "StreamingMovies_No", "StreamingMovies_No internet service", "StreamingMovies_Yes", "Contract_Month-to-month", "Contract_One year", "Contract_Two year", "PaperlessBilling_No", "PaperlessBilling_Yes", "PaymentMethod_Bank transfer (automatic)", "PaymentMethod_Credit card (automatic)", "PaymentMethod_Electronic check", "PaymentMethod_Mailed check"];
const WEIGHTS: number[]       = [0.05152851586908411, -0.21777247533513577, 0.044507607474965724, 0.22240189151505593, 0.02012590781007088, -0.10790171083628057, -0.06870293584150973, -0.16209327508887716, 0.18815401933814677, 0.09918795333013548, 0.04664826219236834, 0.06805382387403124, -0.030886436613031306, 0.0379163170539387, 0.08975571597212151, 0.06664019761864404, 0.004362188080927493, -0.004362188080927493, 0.05074286603188361, -0.050742866031883604, 0.019734629527848668, -0.019734629527848668, -0.0780254439337225, 0.019734629527848668, 0.06685397935694791, -0.10401348668350448, 0.1275243401368233, -0.03396297419400009, 0.07583497736987241, -0.03396297419400009, -0.05279784716228172, 0.05800048925960417, -0.03396297419400009, -0.03096643873841114, 0.024534055577242486, -0.03396297419400009, 0.003840870092340444, 0.06186883889510087, -0.03396297419400009, -0.037161672234651916, -0.02633495156714694, -0.03396297419400009, 0.054923047642099834, -0.04212986617540331, -0.03396297419400009, 0.07079263272122378, 0.17749895352866638, -0.048313214035218204, -0.16036362544997973, -0.08042450291885662, 0.08042450291885661, -0.012531086138183342, -0.027130666427943245, 0.055067684596830924, -0.02297277409188328];
const MEANS: number[]         = [0.161055, 3.040498, 4.045588, 0.154026, 59.175233, 0.320544, 0.453052, 0.450989, 0.653347, 0.612475, 0.625963, 0.147667, 0.326775, 0.385396, 0.359229, 0.249493, 0.518864, 0.481136, 0.702434, 0.297566, 0.100609, 0.899391, 0.476065, 0.100609, 0.423327, 0.341785, 0.441582, 0.216633, 0.494726, 0.216633, 0.288641, 0.434483, 0.216633, 0.348884, 0.434077, 0.216633, 0.34929, 0.489047, 0.216633, 0.29432, 0.389655, 0.216633, 0.393712, 0.391684, 0.216633, 0.391684, 0.548479, 0.209736, 0.241785, 0.407708, 0.592292, 0.220284, 0.21643, 0.335497, 0.227789];
const STDS: number[]          = [0.367581, 1.153978, 0.58144, 0.273771, 30.710564, 0.347895, 0.254658, 0.342276, 0.417194, 0.389748, 0.307551, 0.35477, 0.469034, 0.486689, 0.479775, 0.43272, 0.499644, 0.499644, 0.457188, 0.457188, 0.30081, 0.30081, 0.499427, 0.30081, 0.494086, 0.474308, 0.496576, 0.41195, 0.499972, 0.41195, 0.453131, 0.495689, 0.41195, 0.476617, 0.495635, 0.41195, 0.476746, 0.49988, 0.41195, 0.455737, 0.487672, 0.41195, 0.488572, 0.488127, 0.41195, 0.488127, 0.497644, 0.40712, 0.428165, 0.491408, 0.491408, 0.414438, 0.411811, 0.472164, 0.419406];

// ── Survival table (median months-to-churn by contract × internet) ─────────
//
// `n` is in the type because `fit_survival_model` writes it: it is the number of
// churned customers the segment's median was computed from, which is what tells
// you whether to trust it — "Two year|No" rests on 5 customers.
//
// It was omitted from the declaration while being present in the data, so every
// entry raised TS2353 and `python train_model.py` emitted a file that did not
// compile. That went unnoticed because the committed engine.ts had been edited
// by hand rather than regenerated, which is precisely the failure mode that
// makes "this file is generated" worth enforcing rather than asserting.
const SURVIVAL_TABLE: Record<
  string,
  { median: number; p25: number; p75: number; n: number }
> = {
  "Month-to-month|Fiber optic": {
    "median": 10.0,
    "p25": 3.0,
    "p75": 26.0,
    "n": 819
  },
  "Month-to-month|DSL": {
    "median": 4.0,
    "p25": 1.0,
    "p75": 12.0,
    "n": 276
  },
  "Month-to-month|No": {
    "median": 1.0,
    "p25": 1.0,
    "p75": 5.0,
    "n": 64
  },
  "One year|Fiber optic": {
    "median": 56.0,
    "p25": 44.0,
    "p75": 66.0,
    "n": 69
  },
  "One year|DSL": {
    "median": 38.0,
    "p25": 21.2,
    "p75": 44.8,
    "n": 38
  },
  "One year|No": {
    "median": 21.5,
    "p25": 13.5,
    "p75": 46.0,
    "n": 6
  },
  "Two year|Fiber optic": {
    "median": 68.0,
    "p25": 59.5,
    "p75": 70.5,
    "n": 23
  },
  "Two year|DSL": {
    "median": 66.0,
    "p25": 64.0,
    "p75": 67.0,
    "n": 9
  },
  "Two year|No": {
    "median": 10.0,
    "p25": 2.0,
    "p75": 30.0,
    "n": 4
  },
  "_overall": {
    "median": 10.0,
    "p25": 2.0,
    "p75": 30.0,
    "n": 1308
  }
};

// ── Feature engineering (mirrors train_model.py Section 3) ────────────────
function engineerFeatures(fields: Record<string, number | string>): Record<string, number> {
  const f = (k: string): number => toNumber(fields[k]);

  const tenure  = f("tenure");
  const monthly = f("MonthlyCharges");
  const total   = f("TotalCharges") || monthly;
  const senior  = f("SeniorCitizen");
  // Emitted from the data, not hardcoded: this is the same
  // `MonthlyCharges.max()` that Section 3 divides by, so the two cannot drift.
  const maxM    = 118.75;

  const log_tenure        = Math.log1p(tenure);
  // FEATURE_NAMES[2]. This line was missing while the weight, mean and std for
  // log_monthly stayed in the arrays above, so the lookup
  // `features["log_monthly"] ?? 0` fell through to 0 on every single request and
  // the term collapsed to a constant shift in log-odds of w·(0 − μ)/σ ≈ −0.32.
  // Not a rounding difference: that is over half the intercept, applied to every
  // customer, and it invalidated the threshold tuned here in Python where this
  // feature *is* computed. Keep this in step with Section 3 above.
  const log_monthly       = Math.log1p(monthly);
  const monthly_to_total  = monthly / (total + 1);
  const charges_per_month = total / (tenure + 1);
  const tenure_sq         = Math.pow(tenure / 72, 2);
  const value_score       = 1.0 - clamp(monthly / maxM, 0, 1);
  const loyalty_score     = tenure / 72.0;

  const contract = String(fields["Contract"] ?? "");
  const internet = String(fields["InternetService"] ?? "");
  const payment  = String(fields["PaymentMethod"] ?? "");

  const contract_risk = contract === "Month-to-month" ? 1.0 : contract === "One year" ? 0.5 : 0.0;
  const internet_risk = internet === "Fiber optic"    ? 1.0 : internet === "DSL"      ? 0.5 : 0.0;
  const payment_risk  = payment  === "Electronic check" ? 1.0 :
                        payment  === "Mailed check"      ? 0.7 : 0.3;

  const is_new       = tenure <= 3  ? 1 : 0;
  const is_loyal     = tenure >= 48 ? 1 : 0;
  const high_charges = monthly >= 80 ? 1 : 0;
  const no_support   = (String(fields["TechSupport"] ?? "") === "No" &&
                        String(fields["OnlineSecurity"] ?? "") === "No") ? 1 : 0;
  const paperless_echeck = (String(fields["PaperlessBilling"] ?? "") === "Yes" &&
                             payment === "Electronic check") ? 1 : 0;

  const oh = (field: string, val: string): number =>
    String(fields[field] ?? "") === val ? 1 : 0;

  return {
    SeniorCitizen: senior,
    log_tenure, log_monthly, monthly_to_total, charges_per_month, tenure_sq,
    value_score, loyalty_score,
    contract_risk, internet_risk, payment_risk,
    is_new, is_loyal, high_charges, no_support, paperless_echeck,
    Partner_No:  oh("Partner", "No"),  Partner_Yes: oh("Partner", "Yes"),
    Dependents_No: oh("Dependents", "No"), Dependents_Yes: oh("Dependents", "Yes"),
    PhoneService_No: oh("PhoneService", "No"), PhoneService_Yes: oh("PhoneService", "Yes"),
    MultipleLines_No: oh("MultipleLines", "No"), MultipleLines_Yes: oh("MultipleLines", "Yes"),
    "MultipleLines_No phone service": oh("MultipleLines", "No phone service"),
    InternetService_DSL: oh("InternetService", "DSL"),
    "InternetService_Fiber optic": oh("InternetService", "Fiber optic"),
    InternetService_No: oh("InternetService", "No"),
    OnlineSecurity_No: oh("OnlineSecurity", "No"), OnlineSecurity_Yes: oh("OnlineSecurity", "Yes"),
    "OnlineSecurity_No internet service": oh("OnlineSecurity", "No internet service"),
    OnlineBackup_No: oh("OnlineBackup", "No"), OnlineBackup_Yes: oh("OnlineBackup", "Yes"),
    "OnlineBackup_No internet service": oh("OnlineBackup", "No internet service"),
    DeviceProtection_No: oh("DeviceProtection", "No"), DeviceProtection_Yes: oh("DeviceProtection", "Yes"),
    "DeviceProtection_No internet service": oh("DeviceProtection", "No internet service"),
    TechSupport_No: oh("TechSupport", "No"), TechSupport_Yes: oh("TechSupport", "Yes"),
    "TechSupport_No internet service": oh("TechSupport", "No internet service"),
    StreamingTV_No: oh("StreamingTV", "No"), StreamingTV_Yes: oh("StreamingTV", "Yes"),
    "StreamingTV_No internet service": oh("StreamingTV", "No internet service"),
    StreamingMovies_No: oh("StreamingMovies", "No"), StreamingMovies_Yes: oh("StreamingMovies", "Yes"),
    "StreamingMovies_No internet service": oh("StreamingMovies", "No internet service"),
    "Contract_Month-to-month": oh("Contract", "Month-to-month"),
    "Contract_One year": oh("Contract", "One year"),
    "Contract_Two year": oh("Contract", "Two year"),
    PaperlessBilling_No: oh("PaperlessBilling", "No"), PaperlessBilling_Yes: oh("PaperlessBilling", "Yes"),
    "PaymentMethod_Bank transfer (automatic)": oh("PaymentMethod", "Bank transfer (automatic)"),
    "PaymentMethod_Credit card (automatic)": oh("PaymentMethod", "Credit card (automatic)"),
    "PaymentMethod_Electronic check": oh("PaymentMethod", "Electronic check"),
    "PaymentMethod_Mailed check": oh("PaymentMethod", "Mailed check"),
  };
}

// ── Input validation ──────────────────────────────────────────────────────
export function validateRecord(record: unknown, requiredFields: string[]): ValidationError | null {
  if (record === null || typeof record !== "object" ||
      !("fields" in record) ||
      typeof (record as Record<string, unknown>).fields !== "object" ||
      (record as Record<string, unknown>).fields === null) {
    return { error: "MISSING_FIELDS", missing: requiredFields };
  }
  const fields = (record as InputRecord).fields;
  const missing = requiredFields.filter(f => !(f in fields) || fields[f] === undefined || fields[f] === null);
  return missing.length > 0 ? { error: "MISSING_FIELDS", missing } : null;
}

// ── Predict (WHO + confidence) ────────────────────────────────────────────
export function predict(record: InputRecord): { label: ChurnLabel; confidence: number } {
  const err = validateRecord(record, REQUIRED_FIELDS);
  if (err) throw new Error(`Validation error: missing fields [${err.missing.join(", ")}]`);

  const features = engineerFeatures(record.fields);

  // Logistic regression: z = intercept + Σ weight_i × (value_i − mean_i) / std_i
  let z = INTERCEPT;
  for (let i = 0; i < FEATURE_NAMES.length; i++) {
    const val = features[FEATURE_NAMES[i]] ?? 0;
    const std = STDS[i] > 0 ? STDS[i] : 1;
    z += WEIGHTS[i] * (val - MEANS[i]) / std;
  }

  const churnProba = 1 / (1 + Math.exp(-z));
  const label: ChurnLabel = churnProba >= THRESHOLD ? CHURN : NO_CHURN;
  return { label, confidence: Math.round(churnProba * 10000) / 10000 };
}

/** The decision threshold the shipped model uses. Exported so the evaluation
 * harness scores the confusion matrix at the threshold that actually runs,
 * rather than at an assumed 0.5. */
export function decisionThreshold(): number {
  return THRESHOLD;
}

/**
 * The churn probability alone, without the label.
 *
 * Exposed for the evaluation harness: AUC, PR-AUC and the Brier score are all
 * computed on the continuous score, and thresholding first throws away the
 * information they need. `predict` rounds to 4dp for the API response, which is
 * fine for display and lossy for ranking.
 */
export function churnProbability(record: InputRecord): number {
  const features = engineerFeatures(record.fields);
  let z = INTERCEPT;
  for (let i = 0; i < FEATURE_NAMES.length; i++) {
    const val = features[FEATURE_NAMES[i]] ?? 0;
    const std = STDS[i] > 0 ? STDS[i] : 1;
    z += (WEIGHTS[i] * (val - MEANS[i])) / std;
  }
  return 1 / (1 + Math.exp(-z));
}

/**
 * Trained features that `engineerFeatures` does not actually produce.
 *
 * Exists because `log_monthly` was in FEATURE_NAMES, with a weight, a mean and a
 * standard deviation, and was never computed — so `features[name] ?? 0` quietly
 * substituted 0 and turned a real feature into a constant bias of about −0.32 in
 * log-odds on every prediction. Nothing failed. The service started, every test
 * passed, every response looked reasonable, and the number was wrong.
 *
 * The `?? 0` fallback is what made it silent, and it cannot simply be removed:
 * it is also what makes a genuinely absent one-hot read as zero, which is
 * correct. So the mismatch is detected explicitly instead. Returns the offenders
 * rather than a boolean so the failure message can name them.
 *
 * Asserted in engine.test.ts and gated in scripts/evaluate.mjs. Cheap, and it
 * closes the gap between "the weights loaded" and "the weights are being used".
 */
export function missingFeatures(record: InputRecord): string[] {
  const features = engineerFeatures(record.fields);
  return FEATURE_NAMES.filter((name) => !(name in features));
}

/** The intercept, exposed so the attribution identity can be checked. */
export function modelIntercept(): number {
  return INTERCEPT;
}

/**
 * Every feature's contribution, unlimited and unsorted.
 *
 * `explain()` returns the top three, which is right for an API response and
 * useless for verifying the arithmetic: three of fifty-five cannot be summed
 * back to anything. This returns all of them so a test can assert the identity
 * that makes "exact attribution" a true claim rather than a slogan —
 *
 *     Σ wᵢ·(xᵢ − μᵢ)/σᵢ  +  INTERCEPT  =  z  =  logit(p)
 *
 * An explainer with an inverted sign, a dropped standardisation, or a constant
 * offset satisfies every shape-based assertion and fails this one.
 */
export function allContributions(record: InputRecord): FeatureContribution[] {
  const features = engineerFeatures(record.fields);
  const contributions: FeatureContribution[] = [];
  for (let i = 0; i < FEATURE_NAMES.length; i++) {
    const val = features[FEATURE_NAMES[i]] ?? 0;
    const std = STDS[i] > 0 ? STDS[i] : 1;
    const shap = (WEIGHTS[i] * (val - MEANS[i])) / std;
    contributions.push({
      feature: FEATURE_NAMES[i],
      impact: shap >= 0 ? "positive" : "negative",
      magnitude: Math.abs(shap),
    });
  }
  return contributions;
}

// ── Explain (WHY — true SHAP for logistic regression) ─────────────────────
export function explain(record: InputRecord, _label: string): FeatureContribution[] {
  const features = engineerFeatures(record.fields);
  const contributions: FeatureContribution[] = [];

  for (let i = 0; i < FEATURE_NAMES.length; i++) {
    const val  = features[FEATURE_NAMES[i]] ?? 0;
    const std  = STDS[i] > 0 ? STDS[i] : 1;
    const shap = WEIGHTS[i] * (val - MEANS[i]) / std;
    if (Math.abs(shap) > 1e-4) {
      contributions.push({
        feature:   FEATURE_NAMES[i],
        impact:    shap >= 0 ? "positive" : "negative",
        magnitude: Math.round(Math.abs(shap) * 10000) / 10000,
      });
    }
  }

  return contributions
    .sort((a, b) => b.magnitude - a.magnitude)
    .slice(0, 3);
}

// ── Survival (WHEN — months until likely churn) ───────────────────────────
export function estimateTimeToChurn(
  record: InputRecord,
  churnProba: number
): { medianMonths: number; rangeMonths: [number, number]; confidence: string } {
  const contract = String(record.fields["Contract"] ?? "Month-to-month");
  const internet = String(record.fields["InternetService"] ?? "Fiber optic");
  const tenure   = Number(record.fields["tenure"] ?? 0);
  const key      = `${contract}|${internet}`;

  const entry = SURVIVAL_TABLE[key] ?? SURVIVAL_TABLE["_overall"];
  const remaining = Math.max(0, entry.median - tenure);
  const rangeMin  = Math.max(0, entry.p25 - tenure);
  const rangeMax  = Math.max(0, entry.p75 - tenure);

  // Adjust estimate by churn probability (higher prob → sooner)
  const urgencyFactor = churnProba >= 0.7 ? 0.5 : churnProba >= 0.5 ? 0.75 : 1.0;
  const adjustedMonths = Math.round(remaining * urgencyFactor);

  const confidence = churnProba >= 0.7 ? "high" : churnProba >= 0.4 ? "medium" : "low";

  return {
    medianMonths: adjustedMonths,
    rangeMonths: [Math.round(rangeMin * urgencyFactor), Math.round(rangeMax * urgencyFactor)],
    confidence,
  };
}

// ── Recommend (WHAT to do) ────────────────────────────────────────────────
export function recommend(
  label: string,
  explanation: FeatureContribution[],
  fields?: Record<string, number | string>
): string {
  const top = explanation.filter(e => e.feature && e.feature !== "undefined").slice(0, 3).map(e => e.feature);
  const tenure   = fields ? Number(fields["tenure"] ?? 0) : 0;
  const monthly  = fields ? Number(fields["MonthlyCharges"] ?? 0) : 0;
  const contract = fields ? String(fields["Contract"] ?? "") : "";
  const internet = fields ? String(fields["InternetService"] ?? "") : "";

  // Deduplicated, because several features map to the same advice. `log_tenure`
  // and `loyalty_score` are both tenure-derived, so a customer whose top three
  // drivers include both used to be told to "assign a dedicated success manager"
  // twice in one string. The advice is keyed by what it says, not by which
  // feature produced it, so a repeated recommendation collapses to one.
  if (label === "Churn") {
    const advice = [
      ...new Set(top.map(f => churnAdvice(f, tenure, monthly, contract, internet)).filter(Boolean)),
    ].join(" ");
    return advice || "Consider a personalised retention offer for this customer.";
  }
  const advice = [
    ...new Set(top.map(f => retentionAdvice(f, tenure, contract)).filter(Boolean)),
  ].join(" ");
  return advice || "Customer appears stable — continue standard engagement.";
}

// ── Helpers ───────────────────────────────────────────────────────────────
function clamp(v: number, min: number, max: number): number {
  return Math.min(Math.max(v, min), max);
}

function toNumber(v: number | string | undefined): number {
  if (v === undefined || v === null || v === "") return 0;
  const n = Number(v);
  return isNaN(n) ? 0 : n;
}

function churnAdvice(f: string, tenure: number, monthly: number, contract: string, internet: string): string {
  if (f.includes("contract_risk") || f.includes("Contract")) {
    if (contract === "Month-to-month") return "Offer a discounted annual or two-year contract to significantly reduce churn risk.";
    return "";
  }
  if (f.includes("log_tenure") || f.includes("loyalty") || f.includes("is_new")) {
    if (tenure <= 3)  return "New customer at high risk — assign a dedicated success manager and prioritise onboarding.";
    if (tenure <= 12) return "Early-stage customer churning — offer a loyalty discount or service upgrade.";
    return "Unexpected churn for a long-tenure customer — escalate to retention team immediately.";
  }
  if (f.includes("monthly") || f.includes("charges") || f.includes("value_score")) {
    if (monthly >= 80) return "High monthly charges are a churn driver — offer a price-lock or bundle discount.";
    return "Review pricing plan and offer a tailored discount to improve perceived value.";
  }
  if (f.includes("internet_risk") || f.includes("InternetService")) {
    if (internet === "Fiber optic") return "Fibre optic customers churn more — offer a speed upgrade, price lock, or premium SLA.";
    return "";
  }
  if (f.includes("payment_risk") || f.includes("PaymentMethod") || f.includes("paperless_echeck")) {
    return "Encourage automatic payment setup to reduce friction and missed payments.";
  }
  if (f.includes("no_support") || f.includes("TechSupport") || f.includes("OnlineSecurity")) {
    return "Enrol customer in proactive tech support and security bundle to increase stickiness.";
  }
  return "";
}

function retentionAdvice(f: string, tenure: number, contract: string): string {
  if (f.includes("contract_risk") || f.includes("Contract")) {
    if (contract === "Two year")  return "Two-year contract in place — customer is well retained. Consider upsell opportunity.";
    if (contract === "One year")  return "Annual contract customer — approaching renewal window, proactively offer renewal incentive.";
    return "";
  }
  if (f.includes("log_tenure") || f.includes("loyalty") || f.includes("is_loyal")) {
    if (tenure >= 48) return "Long-tenured loyal customer — reward with a VIP loyalty benefit or referral programme.";
    if (tenure >= 12) return "Established customer — eligible for loyalty programme enrolment.";
    return "New customer — focus on onboarding quality and early engagement to build long-term retention.";
  }
  if (f.includes("value_score") || f.includes("monthly") || f.includes("charges")) {
    return "Good value customer — candidate for upsell to a higher-tier plan.";
  }
  return "";
}
