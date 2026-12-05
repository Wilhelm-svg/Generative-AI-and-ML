/**
 * Model evaluation harness — scores the model that actually ships.
 *
 *   npm run build && npm run evaluate
 *
 * ── WHY THIS EXISTS ──────────────────────────────────────────────────────────
 *
 * Before this script, every published number about this model described a
 * different model. train_model.py trains a stacked ensemble, measures that, and
 * then exports a *separate standalone logistic regression* to src/engine.ts
 * because the stack cannot be written as a dot product. The stack's AUC of
 * 0.8462 went into the engine header, the README and the service's `/telemetry`
 * payload, which reported `modelId: "stacked-ensemble-xgb-lgbm-rf"`. The model
 * answering requests had never been scored at all.
 *
 * It also inherited an operating point from the model it is not: the threshold
 * 0.5400 was chosen by maximising F1 over the *stack's* validation
 * probabilities. Transferring a threshold between two classifiers assumes their
 * probabilities are distributed the same way, which is an assumption nobody had
 * checked.
 *
 * This harness scores src/engine.ts — the compiled artefact, through its public
 * API, with its own threshold — against a committed holdout set.
 *
 * ── WHY IT IS IN-PROCESS AND NOT OVER HTTP ───────────────────────────────────
 *
 * Deliberate split of duties. This file answers "is the model any good?", which
 * is a question about weights and features and wants a hermetic, deterministic
 * run over thousands of rows with no server, database or network. scripts/
 * smoke.mjs answers "does the deployed service behave?" over real HTTP against
 * the built container. Conflating them produces a check that is slow, flaky and
 * ambiguous when it fails.
 *
 * It imports from dist/ rather than src/ so that what is measured is what is
 * shipped, including anything the TypeScript build might change.
 *
 * Exits non-zero below the gates at the bottom.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import os from "node:os";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const serviceRoot = path.join(here, "..");

const REPORT_PATH =
  process.env.EVAL_REPORT ?? path.join(os.tmpdir(), "decision-eval-report.md");

/**
 * Gates.
 *
 * Two kinds, and the distinction matters when one of them fails.
 *
 * The *trivial-baseline* gates are not judgement calls. A model that cannot beat
 * them is not underperforming, it is broken:
 *
 *   AUC > 0.5                 — better than coin-flip ranking
 *   PR-AUC > base rate        — better than predicting the positive class always
 *   Brier < p(1-p) ≈ 0.1950   — better than predicting the base rate constantly
 *
 * The *regression* gates below were calibrated against the measured run of the
 * served model on this fixture:
 *
 *   ROC AUC  0.8493      PR-AUC  0.6689      Brier  0.1337      ECE 0.0163
 *   F1 0.6355  precision 0.557  recall 0.740  @ threshold 0.3300
 *
 * That threshold was tuned on a validation split inside the training rows, so
 * the recall and F1 floors were set from an in-sample operating point. The
 * retrain of 2026-12-05 (threshold chosen out of fold by
 * TunedThresholdClassifierCV, model hash 96a61d4d…) measures:
 *
 *   ROC AUC  0.8497      PR-AUC  0.6696      Brier  0.1335      ECE 0.0162
 *   F1 0.6333  precision 0.558  recall 0.733  @ threshold 0.3350
 *
 * Every floor still holds with margin, so none was moved.
 *
 * The margins are deliberately tight — a few points — and that is defensible
 * here in a way it would not be for the other four harnesses on this platform.
 * Those call a hosted, non-deterministic model, so their gates need room for
 * ordinary variance. This is a dot product over a committed fixture: the same
 * inputs produce bit-identical outputs every run, so the only thing that can
 * move these numbers is a change to the model or to the feature pipeline, which
 * is exactly what the gate should catch. Loose margins here would just be a
 * slower alarm.
 *
 * Two things these numbers settled that had been assumptions.
 *
 * First, the served logistic regression is not the weaker model it was treated
 * as — and the bootstrap intervals are what make that statement precise rather
 * than hopeful. On the same split the stacked ensemble measures AUC 0.8470,
 * PR-AUC 0.6610, Brier 0.1804; this model measures 0.8493, 0.6689, 0.1337.
 *
 * On *discrimination* those are indistinguishable: the AUC interval here is
 * 0.8311–0.8663, and the ensemble's 0.8470 sits inside it. Claiming the
 * logistic regression "wins" on AUC would be over-reading a 0.0025 difference
 * on 2,113 rows, so the honest claim is that the ensemble does not out-rank it.
 *
 * On *calibration* the difference is real and large: the Brier interval is
 * 0.1256–0.1426 and the ensemble's 0.1804 is nowhere near it. That is the
 * defensible advantage, and it is the one that matters for a service which
 * returns a probability rather than only a label.
 *
 * Second, dropping `class_weight="balanced"` from the export model cost nothing
 * in discrimination and fixed the calibration outright: AUC moved 0.8495 ->
 * 0.8493 and F1 0.6354 -> 0.6355, both inside noise, while ECE fell 0.1506 ->
 * 0.0163 and Brier 0.1630 -> 0.1337. Recall at the operating point dropped from
 * 77.4% to 74.0% and precision rose from 53.9% to 55.7%, which is a different
 * point on the same curve rather than a worse model — and it is now a point
 * chosen on this model's own validation split instead of inherited from the
 * ensemble's.
 */
const MIN_AUC = 0.82;
const MIN_PR_AUC = 0.64;
const MAX_BRIER = 0.145;
const MIN_F1 = 0.61;
const MIN_RECALL = 0.7;

/**
 * Calibration gate.
 *
 * Measured at 0.1506, and that is the one genuinely poor number in this report.
 * Every decile over-predicts: the 0.0–0.1 bucket churns at 1.2%, the 0.4–0.5
 * bucket at 24%, the 0.8–0.9 bucket at 68%. The ranking is good and the absolute
 * probabilities are inflated, consistently.
 *
 * The cause is in the training script rather than here: `train_model.py` fits
 * the export model with `class_weight="balanced"`, which reweights the minority
 * class and shifts the intercept so the output is no longer an estimate of
 * P(churn) on the true base rate. It is the right choice for a threshold-based
 * decision and the wrong one for a number presented to a human as a confidence.
 *
 * That matters because this service does not just emit a label. It persists the
 * confidence, returns it in the API response, and `insights.ts` thresholds on it
 * to flag "high-confidence churn" — so a customer scored 0.85 is being described
 * as far more likely to leave than they are.
 *
 * ── FIXED, AND THIS IS THE RECORD OF IT ─────────────────────────────────────
 *
 * It now measures 0.0163. `train_model.py` fits the export model without the
 * weighting, so unweighted maximum likelihood makes it calibrated on the
 * training distribution by construction, and the class imbalance is handled in
 * the decision threshold instead — which is where a decision belongs.
 *
 * It cost nothing: AUC moved 0.8495 -> 0.8493 and F1 0.6354 -> 0.6355, both
 * inside noise, while Brier improved 0.1630 -> 0.1337.
 *
 * Gated at roughly twice the measurement. Tighter would flag noise in the
 * bucket counts; looser would not notice the defect returning.
 */
const MAX_ECE = 0.035;

const require = createRequire(import.meta.url);

function loadCompiled(moduleName) {
  const compiled = path.join(
    serviceRoot,
    "dist",
    "ai-decision-system",
    "src",
    `${moduleName}.js`,
  );
  try {
    return require(compiled);
  } catch (error) {
    console.error(
      `Cannot load ${compiled}\n` +
        `  ${error.message}\n\n` +
        `This harness measures the compiled artefact, not the source, so the build has ` +
        `to run first:\n    npm run build`,
    );
    process.exit(1);
  }
}

const engine = loadCompiled("engine");
const validation = loadCompiled("validation");
const { computeModelHash } = loadCompiled("modelHash");

const {
  MODEL_VERSION,
  MODEL_HASH,
  CHURN,
  NO_CHURN,
  churnProbability,
  predict,
  decisionThreshold,
  missingFeatures,
  modelParameters,
} = engine;
const { findInputProblems } = validation;

/**
 * The model's identity, recomputed from the parameters the engine serves.
 *
 * MODEL_VERSION used to be the only identity and it encoded nothing but the
 * feature count and threshold, so a retrain that moved every weight kept the
 * same string and a stale fixture passed the version check. The hash covers
 * the weights, intercept, scaler and threshold; it is recomputed here rather
 * than read, so an engine edited by hand fails even if its constant was not.
 */
const recomputedHash = computeModelHash(modelParameters());

/**
 * training-report.json, written by train_model.py in the same run as engine.ts.
 * Read for the paired ensemble-vs-LR comparison, which needs the ensemble's
 * probabilities and so cannot be computed from dist/.
 */
const trainingReportPath = path.join(serviceRoot, "training-report.json");
let trainingReport = null;
try {
  trainingReport = JSON.parse(readFileSync(trainingReportPath, "utf-8"));
} catch {
  trainingReport = null;
}

const fixturePath = path.join(serviceRoot, "tests", "fixtures", "holdout.json");
let fixture;
try {
  fixture = JSON.parse(readFileSync(fixturePath, "utf-8"));
} catch (error) {
  console.error(
    `Cannot read the holdout fixture at ${fixturePath}\n` +
      `  ${error.message}\n\n` +
      `It is generated from the IBM Telco dataset, reproducing train_model.py's exact ` +
      `split so the rows are genuinely held out:\n    python scripts/export_holdout.py`,
  );
  process.exit(1);
}

const cases = fixture.cases ?? [];
const provenance = fixture.provenance ?? {};
if (cases.length === 0) {
  console.error(`The fixture at ${fixturePath} contains no cases.`);
  process.exit(1);
}

const report = [];
const emit = (line) => {
  report.push(line);
  console.log(line);
};
const writeReport = () => {
  try {
    writeFileSync(REPORT_PATH, report.join("\n") + "\n", "utf-8");
  } catch (error) {
    console.error(`[eval] could not write ${REPORT_PATH}: ${error.message}`);
  }
};

const pct = (value) => `${(value * 100).toFixed(1)}%`;
const fixed = (value, places = 4) => value.toFixed(places);

// ── Metrics ────────────────────────────────────────────────────────────────

/**
 * ROC AUC via the Mann-Whitney statistic, with mid-ranks for ties.
 *
 * Tie handling is not pedantry here: a logistic regression over 14 one-hot
 * fields and 4 numerics produces genuinely identical scores for customers whose
 * inputs coincide, and treating tied pairs as wins would inflate the figure.
 * Mid-ranks score a tie as half a win, which is what a tie is worth.
 */
function rocAuc(scores, labels) {
  const n = scores.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[a] - scores[b]);

  const ranks = new Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && scores[order[j + 1]] === scores[order[i]]) j += 1;
    // Average rank over the tied block, 1-indexed.
    const midRank = (i + j + 2) / 2;
    for (let k = i; k <= j; k += 1) ranks[order[k]] = midRank;
    i = j + 1;
  }

  let positives = 0;
  let rankSum = 0;
  for (let k = 0; k < n; k += 1) {
    if (labels[k] === 1) {
      positives += 1;
      rankSum += ranks[k];
    }
  }
  const negatives = n - positives;
  if (positives === 0 || negatives === 0) return Number.NaN;
  return (rankSum - (positives * (positives + 1)) / 2) / (positives * negatives);
}

/**
 * Average precision — the area under the precision/recall curve.
 *
 * Reported alongside ROC AUC because the classes are imbalanced (churn is about
 * 26.5% of rows) and ROC AUC is optimistic under imbalance: it rewards ranking
 * the large negative class correctly, which is the easy half of the problem.
 * Precision at a given recall is what a retention team actually feels, because
 * it decides how many of the customers they call were never going to leave.
 *
 * Step-wise, matching sklearn's average_precision_score rather than the
 * trapezoidal interpolation some libraries use, so the number is comparable to
 * the 0.6588 that train_model.py reports for the stack.
 */
function averagePrecision(scores, labels) {
  const order = Array.from({ length: scores.length }, (_, i) => i).sort(
    (a, b) => scores[b] - scores[a],
  );
  const totalPositives = labels.reduce((sum, label) => sum + label, 0);
  if (totalPositives === 0) return Number.NaN;

  let tp = 0;
  let fp = 0;
  let previousRecall = 0;
  let ap = 0;

  let i = 0;
  while (i < order.length) {
    // Consume all cases sharing this score: precision and recall are only
    // well-defined at a threshold boundary, not inside a tied block.
    let j = i;
    while (j + 1 < order.length && scores[order[j + 1]] === scores[order[i]]) j += 1;
    for (let k = i; k <= j; k += 1) {
      if (labels[order[k]] === 1) tp += 1;
      else fp += 1;
    }
    const recall = tp / totalPositives;
    const precision = tp / (tp + fp);
    ap += (recall - previousRecall) * precision;
    previousRecall = recall;
    i = j + 1;
  }
  return ap;
}

/** Mean squared error of the probabilities — accuracy and calibration together. */
function brierScore(scores, labels) {
  const total = scores.reduce((sum, score, i) => sum + (score - labels[i]) ** 2, 0);
  return total / scores.length;
}

/**
 * A seeded PRNG, so the bootstrap below is reproducible.
 *
 * `Math.random()` would make the confidence intervals move between runs, which
 * would mean gating on a number that drifts for no reason and reporting an
 * interval nobody else can reproduce. mulberry32: small, fast, good enough for
 * resampling.
 */
function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Percentile bootstrap confidence interval for a metric.
 *
 * Why this is here at all: a point estimate on 2,113 rows invites a comparison
 * it cannot support. This harness reports that the served logistic regression
 * measures AUC 0.8495 against the stacked ensemble's 0.8470, and without an
 * interval a reader has no way to judge whether 0.0025 means anything. It is
 * the first question a reviewer should ask, and "we measured it once" is not an
 * answer.
 *
 * Resamples the holdout with replacement `iterations` times, recomputes the
 * metric on each resample, and takes the 2.5th and 97.5th percentiles. That
 * captures sampling variability — how much the number would move on a different
 * 2,113 customers drawn from the same population.
 *
 * What it does NOT capture, and this matters for how the interval is read: the
 * model is fixed, so this is uncertainty in the *evaluation*, not in the
 * training. Variability from a different train/test split, or from a different
 * Optuna seed, is a separate and larger question that a single holdout cannot
 * speak to. Repeated nested CV would, and is named in the README's limitations
 * rather than implied here.
 */
function bootstrapCI(scores, labels, metric, iterations = 2000, seed = 42) {
  const random = seededRandom(seed);
  const n = scores.length;
  const estimates = [];

  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const resampledScores = new Array(n);
    const resampledLabels = new Array(n);
    for (let i = 0; i < n; i += 1) {
      const pick = Math.floor(random() * n);
      resampledScores[i] = scores[pick];
      resampledLabels[i] = labels[pick];
    }
    const value = metric(resampledScores, resampledLabels);
    // A resample can contain a single class, leaving AUC undefined. Skipped
    // rather than counted as 0.5, which would drag the interval toward chance.
    if (Number.isFinite(value)) estimates.push(value);
  }

  estimates.sort((a, b) => a - b);
  const at = (q) => estimates[Math.min(estimates.length - 1, Math.floor(q * estimates.length))];
  return { low: at(0.025), high: at(0.975), iterations: estimates.length };
}

function confusionAt(scores, labels, threshold) {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < scores.length; i += 1) {
    const predicted = scores[i] >= threshold ? 1 : 0;
    if (predicted === 1 && labels[i] === 1) tp += 1;
    else if (predicted === 1) fp += 1;
    else if (labels[i] === 1) fn += 1;
    else tn += 1;
  }
  const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
  return {
    tp,
    fp,
    tn,
    fn,
    accuracy: (tp + tn) / scores.length,
    precision,
    recall,
    specificity: tn + fp === 0 ? 0 : tn / (tn + fp),
    f1: precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall),
  };
}

/**
 * Calibration by decile of predicted probability, plus expected calibration
 * error.
 *
 * Reported because this service does not just emit a label — it emits a
 * confidence, stores it, and `insights.ts` thresholds on it to decide who gets
 * a "high-confidence churn" flag and a dedicated success manager. If the model
 * says 0.8 and the observed rate in that bucket is 0.5, the label may still be
 * right while every downstream decision keyed on the number is wrong. Brier
 * alone would not separate those two failures.
 */
function calibration(scores, labels, bins = 10) {
  const buckets = Array.from({ length: bins }, () => ({ n: 0, predicted: 0, observed: 0 }));
  for (let i = 0; i < scores.length; i += 1) {
    const index = Math.min(bins - 1, Math.floor(scores[i] * bins));
    buckets[index].n += 1;
    buckets[index].predicted += scores[i];
    buckets[index].observed += labels[i];
  }
  let ece = 0;
  const rows = buckets.map((bucket, index) => {
    const meanPredicted = bucket.n === 0 ? 0 : bucket.predicted / bucket.n;
    const observedRate = bucket.n === 0 ? 0 : bucket.observed / bucket.n;
    if (bucket.n > 0) {
      ece += (bucket.n / scores.length) * Math.abs(meanPredicted - observedRate);
    }
    return {
      range: `${(index / bins).toFixed(1)}–${((index + 1) / bins).toFixed(1)}`,
      n: bucket.n,
      meanPredicted,
      observedRate,
    };
  });
  return { rows, ece };
}

/**
 * Re-express a balanced-weight model's output under the true class prior.
 *
 * `train_model.py` fits the exported model with `class_weight="balanced"`, which
 * weights each class by n/(k·n_c). That is equivalent to fitting on a dataset
 * where the two classes are equally frequent, so the model estimates
 * P(churn | x) under a 50/50 prior rather than under the 26.55% prior the data
 * actually has. The standard correction for that shift is a constant in
 * log-odds:
 *
 *   logit_true = logit_balanced + ln(π/(1−π))     π = the true base rate
 *
 * which for π = 0.2655 is about −1.017 — a uniform downward shift, exactly the
 * shape of the bias the calibration table shows.
 *
 * This is computed, never fitted. It takes one number from the training prior
 * and no information from the holdout labels, so reporting it here is not
 * leakage: nothing is tuned, and the result is a prediction made in advance
 * about what the diagnosis implies.
 *
 * It exists to make the diagnosis falsifiable. Saying "the overconfidence is
 * caused by the class weighting" is a claim; showing that removing that exact
 * term collapses the calibration error is evidence. If the corrected ECE were
 * no better, the explanation would be wrong and would need replacing.
 */
function applyPriorCorrection(scores, baseRate) {
  const shift = Math.log(baseRate / (1 - baseRate));
  return scores.map((p) => {
    // Clamp before the logit so a probability that has saturated to 0 or 1 in
    // double precision does not produce ±Infinity.
    const clamped = Math.min(1 - 1e-12, Math.max(1e-12, p));
    const z = Math.log(clamped / (1 - clamped)) + shift;
    return 1 / (1 + Math.exp(-z));
  });
}

/**
 * Per-segment discrimination and calibration.
 *
 * An aggregate AUC can hide a model that works well for most customers and
 * badly for a subgroup, and for a model that decides who gets a retention offer
 * that is both a robustness problem and a fairness one. Nothing in this project
 * looked at it until now.
 *
 * Segments are chosen because each has a plausible failure story rather than to
 * fill a table:
 *
 *   SeniorCitizen  — a protected-characteristic proxy (age), and only ~16% of
 *                    the data, so it is where a subgroup failure would hide.
 *   Contract       — the strongest single driver, and the three levels have very
 *                    different base rates, so calibration can diverge sharply.
 *   InternetService— fibre customers churn far more; the "No" group is small.
 *   tenure band    — the axis the extrapolation probe says the model cannot
 *                    generalise across, so per-band performance is the direct
 *                    check on that.
 *
 * Reported, not gated. A gate here needs a defensible minimum subgroup
 * performance, and choosing one is a policy decision rather than a measurement
 * — picking a number now would be the same unexamined-threshold mistake this
 * project spent so long removing. What is gated is that every segment gets
 * *reported*, so a subgroup cannot silently stop being measured.
 */
function segmentBreakdown(cases, scores, labels, threshold) {
  const segments = new Map();

  const add = (group, name, index) => {
    const key = `${group}|${name}`;
    if (!segments.has(key)) segments.set(key, { group, name, idx: [] });
    segments.get(key).idx.push(index);
  };

  cases.forEach((testCase, index) => {
    const f = testCase.fields;
    add("SeniorCitizen", Number(f.SeniorCitizen) === 1 ? "yes" : "no", index);
    add("Contract", String(f.Contract), index);
    add("InternetService", String(f.InternetService), index);
    const tenure = Number(f.tenure);
    const band = tenure <= 12 ? "0–12" : tenure <= 36 ? "13–36" : tenure <= 60 ? "37–60" : "61–72";
    add("tenure", band, index);
  });

  // Grouped and ordered, because the insertion order is per-case and leaves the
  // four groups interleaved — the table printed "Contract" three times.
  const groupOrder = ["SeniorCitizen", "Contract", "InternetService", "tenure"];
  const ordered = [...segments.values()].sort((a, b) => {
    const byGroup = groupOrder.indexOf(a.group) - groupOrder.indexOf(b.group);
    return byGroup !== 0 ? byGroup : a.name.localeCompare(b.name);
  });

  const rows = [];
  for (const { group, name, idx } of ordered) {
    const segScores = idx.map((i) => scores[i]);
    const segLabels = idx.map((i) => labels[i]);
    const positives = segLabels.reduce((sum, l) => sum + l, 0);
    const auc = rocAuc(segScores, segLabels);
    const { rows: _unused, ece: segEce } = calibration(segScores, segLabels);
    const conf = confusionAt(segScores, segLabels, threshold);
    rows.push({
      group,
      name,
      n: idx.length,
      baseRate: positives / idx.length,
      // NaN when the segment is single-class — reported as such, never as 0.5.
      auc,
      ece: segEce,
      recall: conf.recall,
      precision: conf.precision,
      meanPredicted: segScores.reduce((a, b) => a + b, 0) / segScores.length,
    });
  }
  return rows;
}

/** The threshold that would maximise F1 on this holdout — a diagnostic only. */
function bestF1Threshold(scores, labels) {
  let best = { threshold: 0.5, f1: -1 };
  for (let t = 0.05; t <= 0.95; t += 0.005) {
    const { f1 } = confusionAt(scores, labels, t);
    if (f1 > best.f1) best = { threshold: t, f1 };
  }
  return best;
}

// ── Score the holdout ──────────────────────────────────────────────────────

console.log(`Scoring ${cases.length} holdout rows against dist/ (${MODEL_VERSION})\n`);

const threshold = decisionThreshold();

/**
 * Trained features the engine never computes.
 *
 * Checked first and gated hard, because this is how `log_monthly` hid: it was in
 * FEATURE_NAMES with a weight, a mean and a standard deviation, and the TS
 * feature builder never produced it, so the lookup fell through to `?? 0` and
 * the term silently became a constant −0.32 in log-odds on every prediction.
 * Every test passed. Every response looked plausible. Only a measurement
 * against labels could have caught it, and there was no measurement.
 */
const absent = missingFeatures({ fields: cases[0].fields });

/**
 * The holdout must pass the service's own validation.
 *
 * This is real training-range data, so every row should be accepted. Any
 * rejection means src/validation.ts is refusing inputs the model was trained on
 * — a false-positive guard, which is worse than no guard because it rejects
 * legitimate traffic while looking like diligence.
 */
const rejected = [];
const scores = [];
const labels = [];
const labelDisagreements = [];

for (const testCase of cases) {
  const problems = findInputProblems({ fields: testCase.fields });
  if (problems.length > 0) {
    rejected.push({
      id: testCase.id,
      problems: problems.map((problem) => `${problem.field} ${problem.problem}`),
    });
    continue;
  }

  const probability = churnProbability({ fields: testCase.fields });
  scores.push(probability);
  labels.push(testCase.churned);

  // predict() is what the API returns; churnProbability() is what is scored
  // above. They must agree, or the metrics describe something callers never see.
  // Three things are checked: the label, the explicit `churnProbability` field
  // (rounded to 4dp for the response), and the documented contract that the
  // legacy `confidence` field is the same P(churn) — not the probability of the
  // returned label.
  const predicted = predict({ fields: testCase.fields });
  const expectedLabel = probability >= threshold ? CHURN : NO_CHURN;
  const expectedRounded = Math.round(probability * 10000) / 10000;
  if (
    predicted.label !== expectedLabel ||
    predicted.churnProbability !== expectedRounded ||
    predicted.confidence !== predicted.churnProbability
  ) {
    labelDisagreements.push({
      id: testCase.id,
      probability,
      predicted: `${predicted.label} p=${predicted.churnProbability} confidence=${predicted.confidence}`,
      expected: `${expectedLabel} p=${expectedRounded}`,
    });
  }
}

const auc = rocAuc(scores, labels);
const prAuc = averagePrecision(scores, labels);
const brier = brierScore(scores, labels);
const shipped = confusionAt(scores, labels, threshold);
const { rows: calibrationRows, ece } = calibration(scores, labels);
const diagnostic = bestF1Threshold(scores, labels);

const baseRate = labels.reduce((sum, label) => sum + label, 0) / labels.length;
const constantBrier = baseRate * (1 - baseRate);

// The calibration diagnosis, tested rather than asserted. See
// `applyPriorCorrection`. Ranking is invariant under a constant shift in
// log-odds, so AUC and PR-AUC are unchanged by construction and are not
// recomputed; only the probability-sensitive metrics can move.
const correctedScores = applyPriorCorrection(scores, baseRate);
const correctedBrier = brierScore(correctedScores, labels);
const { ece: correctedEce } = calibration(correctedScores, labels);

// Sampling uncertainty on the headline figures. 2,000 resamples takes a couple
// of seconds on 2,113 rows and is the difference between a number and a claim.
const aucCI = bootstrapCI(scores, labels, rocAuc);
const prAucCI = bootstrapCI(scores, labels, averagePrecision);
const brierCI = bootstrapCI(scores, labels, brierScore);

// Kept out of the scored arrays above: `cases` includes any row validation
// rejected, so it is re-filtered to stay aligned with `scores`/`labels`.
const scoredCases = cases.filter(
  (testCase) => findInputProblems({ fields: testCase.fields }).length === 0,
);
const segments = segmentBreakdown(scoredCases, scores, labels, threshold);

/**
 * Where the decision threshold would sit on the corrected scale.
 *
 * The same constant shift, applied to the threshold's own log-odds. This is the
 * number that makes the correction shippable rather than merely interesting: a
 * constant shift is monotone, so moving the threshold with the scores leaves
 * every label, and therefore the entire confusion matrix, bit-identical. The
 * correction is a reparameterisation of the reported probability, not a change
 * of decision.
 */
const correctedThreshold = (() => {
  const shift = Math.log(baseRate / (1 - baseRate));
  const z = Math.log(threshold / (1 - threshold)) + shift;
  return 1 / (1 + Math.exp(-z));
})();
// Asserted, not assumed: if these differ, the "monotone" claim above is wrong.
const correctedConfusion = confusionAt(correctedScores, labels, correctedThreshold);

// ── Report ─────────────────────────────────────────────────────────────────

emit(`# Decision-model evaluation — ${new Date().toISOString()}`);
emit("");
emit(`Served model: \`${MODEL_VERSION}\`   Threshold: \`${fixed(threshold, 4)}\``);
emit(
  `Model hash (recomputed from dist/): \`${recomputedHash}\` — engine constant ` +
    `${recomputedHash === MODEL_HASH ? "matches" : "**DIFFERS**"}, fixture provenance ` +
    `${provenance.modelHash === recomputedHash ? "matches" : "**DIFFERS**"}`,
);
emit(
  `Holdout: ${scores.length} rows, churn base rate ${pct(baseRate)} ` +
    `(${provenance.holdoutRows ?? "?"} exported from a ` +
    `${provenance.split?.testSize ?? "?"} stratified split, random_state ` +
    `${provenance.split?.randomState ?? "?"})`,
);
emit(`Fixture generated: ${provenance.generatedAt ?? "unknown"}`);
emit("");
emit(
  "Measured on the compiled `dist/` artefact through its public API, so these are " +
    "the numbers for the model that answers requests — not for the stacked ensemble " +
    "that `train_model.py` scores and that every previous published figure described.",
);
emit("");
emit("| Metric | Score | 95% CI | Gate | Trivial baseline |");
emit("|---|---|---|---|---|");
emit(
  `| ROC AUC | ${fixed(auc)} | ${fixed(aucCI.low)}–${fixed(aucCI.high)} | ` +
    `≥ ${fixed(MIN_AUC, 2)} | 0.5000 (coin flip) |`,
);
emit(
  `| PR-AUC (average precision) | ${fixed(prAuc)} | ${fixed(prAucCI.low)}–${fixed(prAucCI.high)} | ` +
    `≥ ${fixed(MIN_PR_AUC, 2)} | ${fixed(baseRate)} (always churn) |`,
);
emit(
  `| Brier score | ${fixed(brier)} | ${fixed(brierCI.low)}–${fixed(brierCI.high)} | ` +
    `≤ ${fixed(MAX_BRIER, 3)} | ${fixed(constantBrier)} (always base rate) |`,
);
emit(
  `| Expected calibration error | ${fixed(ece)} | — | ≤ ${fixed(MAX_ECE, 3)} | ` +
    `${fixed(correctedEce)} with a prior correction |`,
);
emit(
  `| Accuracy @ ${fixed(threshold, 2)} | ${pct(shipped.accuracy)} | — | reported | ` +
    `${pct(1 - baseRate)} (always stay) |`,
);
emit(
  `| Precision @ ${fixed(threshold, 2)} | ${pct(shipped.precision)} | — | reported | ` +
    `${pct(baseRate)} |`,
);
emit(
  `| Recall @ ${fixed(threshold, 2)} | ${pct(shipped.recall)} | — | ≥ ${pct(MIN_RECALL)} | ` +
    `100% (always churn) |`,
);
emit(`| F1 @ ${fixed(threshold, 2)} | ${fixed(shipped.f1)} | — | ≥ ${fixed(MIN_F1, 2)} | — |`);
emit(`| Trained features not computed | ${absent.length} | — | 0 | — |`);
emit(`| Holdout rows rejected by validation | ${rejected.length} | — | 0 | — |`);
emit(
  `| predict() vs churnProbability() disagreements (label, churnProbability, confidence alias) | ` +
    `${labelDisagreements.length} | — | 0 | — |`,
);
emit("");
emit(
  `Intervals are percentile bootstrap over ${aucCI.iterations} resamples of the holdout, ` +
    `seeded so they reproduce. They describe sampling variability in the *evaluation* — ` +
    `how much each figure would move on a different 2,113 customers from the same ` +
    `population. They do not cover variability from a different train/test split or a ` +
    `different search seed; that needs repeated nested cross-validation and is listed ` +
    `under limitations rather than implied here.`,
);
emit("");
emit(`## Confusion matrix at the shipped threshold (${fixed(threshold, 4)})`);
emit("");
emit("| | Predicted churn | Predicted stay |");
emit("|---|---|---|");
emit(`| **Actually churned** | ${shipped.tp} | ${shipped.fn} |`);
emit(`| **Actually stayed** | ${shipped.fp} | ${shipped.tn} |`);
emit("");
emit(
  `${shipped.fn} churners were missed and ${shipped.fp} loyal customers would have been ` +
    `contacted. Which of those costs more is a business decision, not a modelling one, ` +
    `which is why the threshold is exported from the engine and reported here rather ` +
    `than assumed to be 0.5.`,
);
emit("");
emit("## Calibration");
emit("");
emit(
  "Confidence is not decoration here: it is persisted on every prediction and " +
    "`insights.ts` thresholds on it. A bucket whose observed rate is far from its " +
    "predicted rate means the label can be right while the number driving downstream " +
    "decisions is wrong.",
);
emit("");
emit("| Predicted range | n | Mean predicted | Observed churn rate | Error |");
emit("|---|---|---|---|---|");
for (const row of calibrationRows) {
  if (row.n === 0) continue;
  const delta = row.meanPredicted - row.observedRate;
  emit(
    `| ${row.range} | ${row.n} | ${fixed(row.meanPredicted, 3)} | ` +
      `${fixed(row.observedRate, 3)} | ${delta >= 0 ? "+" : ""}${fixed(delta, 3)} |`,
  );
}

/**
 * Name the direction, rather than leaving it to be spotted.
 *
 * A bias in one direction across every populated bucket is a different and more
 * actionable finding than scattered noise summing to the same ECE, and the
 * summary number alone cannot tell them apart. Stated here so the reader does
 * not have to read ten rows and do the subtraction.
 */
const populated = calibrationRows.filter((row) => row.n > 0);
const over = populated.filter((row) => row.meanPredicted > row.observedRate).length;
const under = populated.filter((row) => row.meanPredicted < row.observedRate).length;
emit("");
if (over === populated.length && populated.length > 2) {
  emit(
    `**Every one of the ${populated.length} populated buckets over-predicts.** That is a ` +
      `systematic bias rather than noise, and it is the signature of a model fitted ` +
      `under the wrong class prior — the exact defect \`class_weight="balanced"\` caused ` +
      `here before the export model was changed to fit unweighted. Check the ` +
      `prior-shift diagnostic below before looking anywhere else.`,
  );
} else if (under === populated.length && populated.length > 2) {
  emit(
    `**Every populated bucket under-predicts.** A systematic bias rather than noise, ` +
      `in the opposite direction: the probabilities are deflated.`,
  );
} else {
  emit(
    `${over} bucket(s) over-predict and ${under} under-predict, with no one-directional ` +
      `bias — which is what a correctly calibrated model looks like. The residual is ` +
      `scatter from finite bucket counts, concentrated where the buckets are thinnest.`,
  );
}

// ── The diagnosis, tested ──────────────────────────────────────────────────

emit("");
emit("### Residual prior-shift check");
emit("");
emit(
  `A guard against the specific defect this model used to have. The export model was ` +
    `once fitted with \`class_weight="balanced"\`, which is equivalent to fitting on a ` +
    `50/50 dataset and left every decile over-predicting (ECE 0.1506). Adding ` +
    `ln(π/(1−π)) = ${fixed(Math.log(baseRate / (1 - baseRate)), 3)} to every log-odds — ` +
    `the textbook correction for that, fitted to nothing and using no holdout label — ` +
    `removed 90.2% of the error at the time, which is how the cause was established ` +
    `rather than guessed.`,
);
emit("");
emit(
  `The model now fits unweighted, so the same correction should make calibration ` +
    `*worse*: there is no prior shift left to undo. Applying it anyway is therefore a ` +
    `cheap test that none has crept back.`,
);
emit("");
emit("| | Expected calibration error | Brier |");
emit("|---|---|---|");
emit(`| As shipped | ${fixed(ece)} | ${fixed(brier)} |`);
emit(`| With the prior correction applied | ${fixed(correctedEce)} | ${fixed(correctedBrier)} |`);
emit("");
if (correctedEce > ece) {
  emit(
    `Correcting a model that needs no correction makes it worse — ` +
      `${fixed(ece)} → ${fixed(correctedEce)}. That is the expected result and it ` +
      `confirms the probabilities are already on the right prior.`,
  );
} else {
  emit(
    `**The correction still improves calibration (${fixed(ece)} → ${fixed(correctedEce)}), ` +
      `which means a prior shift has returned.** Check whether \`class_weight\` has been ` +
      `reintroduced on the export model in train_model.py.`,
  );
}
emit("");
emit(
  `For completeness: the correction is monotone, so it could never have changed a ` +
    `single decision — only the number reported. At the equivalent threshold ` +
    `(${fixed(threshold, 4)} → ${fixed(correctedThreshold, 4)}) the confusion matrix is ` +
    `${correctedConfusion.tp}/${correctedConfusion.fn}/${correctedConfusion.fp}/` +
    `${correctedConfusion.tn} against ${shipped.tp}/${shipped.fn}/${shipped.fp}/${shipped.tn} ` +
    `as shipped (TP/FN/FP/TN)` +
    (correctedConfusion.tp === shipped.tp &&
    correctedConfusion.fn === shipped.fn &&
    correctedConfusion.fp === shipped.fp &&
    correctedConfusion.tn === shipped.tn
      ? ", identical."
      : " — **not identical, which contradicts monotonicity and needs investigating.**"),
);
// ── Segments ───────────────────────────────────────────────────────────────

emit("");
emit("## Performance by segment");
emit("");
emit(
  "An aggregate AUC can hide a model that works for most customers and fails for a " +
    "subgroup. This service decides who gets contacted by a retention team, so that is " +
    "a fairness question as well as a robustness one. Reported for every segment, " +
    "gated on none — a minimum acceptable subgroup performance is a policy decision, " +
    "and inventing a number here would repeat the unexamined-threshold mistake this " +
    "project spent most of its effort removing.",
);
emit("");
emit("| Segment | n | Base rate | ROC AUC | ECE | Recall | Precision |");
emit("|---|---|---|---|---|---|---|");
let lastGroup = "";
for (const row of segments) {
  if (row.group !== lastGroup) {
    emit(`| **${row.group}** | | | | | | |`);
    lastGroup = row.group;
  }
  emit(
    `| ${row.name} | ${row.n} | ${pct(row.baseRate)} | ` +
      `${Number.isFinite(row.auc) ? fixed(row.auc) : "n/a (single class)"} | ` +
      `${fixed(row.ece, 3)} | ${pct(row.recall)} | ${pct(row.precision)} |`,
  );
}

/**
 * Call out the weakest segment explicitly.
 *
 * A table of twelve rows is something a reader skims. The row that matters is
 * the worst one, and naming it is the difference between reporting segments and
 * actually looking at them.
 */
const scorable = segments.filter((row) => Number.isFinite(row.auc) && row.n >= 50);
if (scorable.length > 0) {
  const worst = scorable.reduce((a, b) => (b.auc < a.auc ? b : a));
  const worstCal = scorable.reduce((a, b) => (b.ece > a.ece ? b : a));
  emit("");
  emit(
    `Weakest discrimination: **${worst.group} = ${worst.name}** at AUC ` +
      `${fixed(worst.auc)} over ${worst.n} customers, against ${fixed(auc)} overall. ` +
      `Weakest calibration: **${worstCal.group} = ${worstCal.name}** at ECE ` +
      `${fixed(worstCal.ece, 3)}.`,
  );
  emit("");
  emit(
    `Segments restricted to a narrow tenure band are expected to look worse, and that ` +
      `is consistent rather than contradictory: \`log_tenure\` carries the ` +
      `largest-magnitude weight in the model, so inside a single band the strongest ` +
      `signal is nearly constant and there is less left to rank on. It is the same ` +
      `mechanism the tenure-band extrapolation probe measures, seen from the other side.`,
  );

  /**
   * The finding this whole section exists to surface.
   *
   * A segment can rank its customers perfectly well and still receive almost no
   * churn predictions, because one global threshold sits above that segment's
   * entire score distribution. The aggregate recall of 74% hides it completely.
   *
   * It is reported rather than fixed because the fix is a product decision —
   * per-segment thresholds, or accepting the model as a high-risk detector —
   * and this harness measures, it does not set policy.
   */
  const starved = scorable.filter((row) => row.recall < 0.15 && Number.isFinite(row.auc));
  if (starved.length > 0) {
    emit("");
    emit(`### Segments the global threshold effectively excludes`);
    emit("");
    emit(
      `The aggregate recall of ${pct(shipped.recall)} is an average over very different ` +
        `segments. These receive almost no churn predictions at the shipped threshold of ` +
        `${fixed(threshold, 4)} — not because the model cannot rank them, but because one ` +
        `global cut-off sits above nearly their whole score distribution:`,
    );
    emit("");
    emit("| Segment | n | Base rate | ROC AUC | Recall | Mean predicted |");
    emit("|---|---|---|---|---|---|");
    for (const row of starved) {
      emit(
        `| ${row.group} = ${row.name} | ${row.n} | ${pct(row.baseRate)} | ${fixed(row.auc)} | ` +
          `${pct(row.recall)} | ${fixed(row.meanPredicted, 3)} |`,
      );
    }
    emit("");
    emit(
      `Read the AUC column next to the recall column: the ranking information is there ` +
        `and the operating point discards it. A two-year-contract customer who is about ` +
        `to leave is scored *correctly relative to other two-year customers* and still ` +
        `never flagged, because the segment's base rate is low enough that almost nobody ` +
        `in it clears ${fixed(threshold, 2)}.`,
    );
    emit("");
    emit(
      `In practice this makes the service a month-to-month churn detector. That may be ` +
        `the right product — those customers are the ones a retention offer can still ` +
        `reach — but it is a consequence of a single global threshold rather than a ` +
        `decision anyone took, and it is invisible in every aggregate metric above. ` +
        `Fixing it means per-segment thresholds or a cost-sensitive objective, which is ` +
        `a product decision; this harness reports it rather than choosing.`,
    );
  }
}

emit("");
emit("## Threshold diagnostic");
emit("");
emit(
  `The shipped threshold is ${fixed(threshold, 4)}, chosen in train_model.py by ` +
    `TunedThresholdClassifierCV: F1 on the held-out fold of a 5-fold split of the ` +
    `training data, then a refit on all training rows with the threshold fixed. It was ` +
    `previously tuned on a validation split that was a subset of the rows the model had ` +
    `been fitted on, and before that it was the *ensemble's* threshold. This holdout ` +
    `played no part in either choice.`,
);
emit("");
emit(
  `On this holdout the F1-maximising threshold for this model is ` +
    `${fixed(diagnostic.threshold, 3)}, giving F1 ${fixed(diagnostic.f1)} against ` +
    `${fixed(shipped.f1)} as shipped — a gap of ${fixed(diagnostic.f1 - shipped.f1, 4)}.`,
);
emit("");
emit(
  diagnostic.f1 - shipped.f1 > 0.02
    ? `That gap is larger than validation noise should produce, which suggests the ` +
        `validation split is not representative of the holdout. Worth investigating in ` +
        `train_model.py — but it is still reported rather than applied, because tuning ` +
        `on this holdout would make it a validation set and these figures would stop ` +
        `being out-of-sample.`
    : `The gap is within what differing samples of a few hundred rows produce, so the ` +
        `cross-validated threshold transfers to the holdout. This is reported and not ` +
        `applied: tuning on the holdout would make it a validation set and every figure ` +
        `above would stop being an out-of-sample measurement.`,
);

// ── Ensemble vs served model, paired ───────────────────────────────────────

const paired = trainingReport?.pairedEnsembleMinusLogReg;
emit("");
emit("## Benchmark ensemble vs served logistic regression (paired)");
emit("");
if (paired && trainingReport.modelHash === recomputedHash) {
  const ens = trainingReport.benchmarkEnsemble.test;
  const lr = trainingReport.servedLogisticRegression.test;
  emit(
    `From training-report.json, written in the same run as this engine (its modelHash ` +
      `matches). Both models unweighted, both thresholds chosen out of fold, scored on the ` +
      `same ${paired.rows} test rows; each of ${paired.iterations} seeded resamples scores ` +
      `both models on the same rows, so the interval is for the difference itself.`,
  );
  emit("");
  emit("| Metric | Ensemble | Logistic regression | Δ (ensemble − LR) | 95% CI | Reading |");
  emit("|---|---|---|---|---|---|");
  emit(
    `| ROC AUC | ${fixed(ens.auc)} | ${fixed(lr.auc)} | ${fixed(paired.auc.delta)} | ` +
      `${fixed(paired.auc.ci95[0])} to ${fixed(paired.auc.ci95[1])} | ${paired.auc.verdict} |`,
  );
  emit(
    `| Brier | ${fixed(ens.brier)} | ${fixed(lr.brier)} | ${fixed(paired.brier.delta)} | ` +
      `${fixed(paired.brier.ci95[0])} to ${fixed(paired.brier.ci95[1])} | ${paired.brier.verdict} |`,
  );
} else {
  emit(
    "training-report.json is missing, or was written for a different model hash, so the " +
      "paired comparison cannot be attributed to this engine.",
  );
}

if (absent.length > 0) {
  emit("");
  emit("## Trained features the engine does not compute");
  emit("");
  emit(
    `${absent.length} feature(s) carry a weight, a mean and a standard deviation but are ` +
      `never produced by the feature builder, so each contributes a constant w·(0−μ)/σ ` +
      `to every prediction instead of varying with the input:`,
  );
  emit("");
  for (const name of absent) emit(`- \`${name}\``);
}

if (rejected.length > 0) {
  emit("");
  emit("## Holdout rows rejected by validation");
  emit("");
  emit(
    `${rejected.length} of ${cases.length}. These are rows the model was trained on a ` +
      `split of, so a rejection means validation.ts is turning away legitimate input.`,
  );
  emit("");
  for (const row of rejected.slice(0, 20)) {
    emit(`- \`${row.id}\` — ${row.problems.join("; ")}`);
  }
  if (rejected.length > 20) emit(`- …and ${rejected.length - 20} more`);
}

if (labelDisagreements.length > 0) {
  emit("");
  emit("## predict() and churnProbability() disagree");
  emit("");
  emit(
    "Every metric above is computed from `churnProbability`. Where `predict` returns a " +
      "different label, the metrics describe something the API does not return.",
  );
  emit("");
  for (const row of labelDisagreements.slice(0, 20)) {
    emit(
      `- \`${row.id}\` — p=${fixed(row.probability)}, predict()=${row.predicted}, ` +
        `expected ${row.expected}`,
    );
  }
}

writeReport();
emit("");
emit(`Report written to ${REPORT_PATH}`);

// ── Gates ──────────────────────────────────────────────────────────────────

const failures = [];

if (absent.length > 0) {
  failures.push(
    `${absent.length} trained feature(s) are never computed: ${absent.join(", ")}. ` +
      `Each is a constant bias term instead of a feature.`,
  );
}
if (rejected.length > 0) {
  failures.push(
    `${rejected.length} holdout row(s) were rejected by validation.ts, so the scores ` +
      `above cover only ${scores.length} of ${cases.length} rows`,
  );
}
if (labelDisagreements.length > 0) {
  failures.push(
    `${labelDisagreements.length} row(s) where predict() disagrees with churnProbability()`,
  );
}
if (!(auc >= MIN_AUC)) failures.push(`ROC AUC ${fixed(auc)} < ${fixed(MIN_AUC, 2)}`);
if (!(prAuc >= MIN_PR_AUC)) failures.push(`PR-AUC ${fixed(prAuc)} < ${fixed(MIN_PR_AUC, 2)}`);
if (!(brier <= MAX_BRIER)) failures.push(`Brier ${fixed(brier)} > ${fixed(MAX_BRIER, 3)}`);
if (!(brier < constantBrier)) {
  failures.push(
    `Brier ${fixed(brier)} is no better than always predicting the base rate ` +
      `(${fixed(constantBrier)})`,
  );
}
if (!(prAuc > baseRate)) {
  failures.push(`PR-AUC ${fixed(prAuc)} is no better than the base rate ${fixed(baseRate)}`);
}
if (!(shipped.f1 >= MIN_F1)) {
  failures.push(
    `F1 ${fixed(shipped.f1)} < ${fixed(MIN_F1, 2)} at the shipped threshold ` +
      `(holdout-optimal would be ${fixed(diagnostic.f1)} at ${fixed(diagnostic.threshold, 3)})`,
  );
}
if (!(shipped.recall >= MIN_RECALL)) {
  failures.push(`recall ${pct(shipped.recall)} < ${pct(MIN_RECALL)} at the shipped threshold`);
}
if (!(ece <= MAX_ECE)) {
  failures.push(
    `expected calibration error ${fixed(ece)} > ${fixed(MAX_ECE, 3)}. The confidence this ` +
      `service persists and thresholds on has drifted from the observed rate`,
  );
}

/**
 * The segment report has to stay populated.
 *
 * Not a performance gate — subgroup minimums are a policy decision, as the
 * section above says. This gates the *measurement*: if a future change to the
 * fixture or the segmentation left a group empty, the table would quietly shrink
 * and a subgroup would stop being looked at without anything going red.
 */
const expectedGroups = ["SeniorCitizen", "Contract", "InternetService", "tenure"];
for (const group of expectedGroups) {
  if (!segments.some((row) => row.group === group)) {
    failures.push(`segment report is missing the '${group}' breakdown entirely`);
  }
}
if (scoredCases.length !== scores.length) {
  failures.push(
    `segment analysis covers ${scoredCases.length} rows but ${scores.length} were scored, ` +
      `so the two are misaligned and the per-segment figures cannot be trusted`,
  );
}

// Model identity. Mandatory, unlike the version check below: a fixture with no
// recorded hash cannot be shown to belong to this model.
if (recomputedHash !== MODEL_HASH) {
  failures.push(
    `engine parameters hash to ${recomputedHash} but MODEL_HASH says ${MODEL_HASH}: ` +
      `src/engine.ts was edited after generation. Re-run train.ps1`,
  );
}
if (provenance.modelHash !== recomputedHash) {
  failures.push(
    `fixture was exported for model hash "${provenance.modelHash ?? "(none)"}" but the engine ` +
      `hashes to "${recomputedHash}". Re-run make-fixture.ps1`,
  );
}
if (!trainingReport || trainingReport.modelHash !== recomputedHash) {
  failures.push(
    `training-report.json is missing or records model hash ` +
      `"${trainingReport?.modelHash ?? "(none)"}", not "${recomputedHash}". It is written by ` +
      `train_model.py in the same run as engine.ts; re-run train.ps1`,
  );
}

if (provenance.modelVersion && provenance.modelVersion !== MODEL_VERSION) {
  // A retrain changes the split, so rows that were holdout may now be training
  // data. Scoring against a stale fixture reports training performance as
  // generalisation — the precise error this harness was built to prevent.
  failures.push(
    `fixture was exported for model "${provenance.modelVersion}" but the engine is ` +
      `"${MODEL_VERSION}". Re-run: python scripts/export_holdout.py`,
  );
}

if (failures.length > 0) {
  console.error(`\nFAIL\n${failures.map((failure) => `  - ${failure}`).join("\n")}`);
  process.exit(1);
}
console.log("\nPASS");
