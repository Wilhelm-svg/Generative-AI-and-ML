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
 * The *regression* gates below are calibrated against the first measured run of
 * the served model on this fixture:
 *
 *   ROC AUC  0.8495      PR-AUC  0.6698      Brier  0.1630
 *   F1 0.6354  precision 0.539  recall 0.774  @ threshold 0.5400
 *   ECE 0.1506
 *
 * The margins are deliberately tight — about 0.03 — and that is defensible here
 * in a way it would not be for the other four harnesses on this platform. Those
 * call a hosted, non-deterministic model, so their gates need room for ordinary
 * variance. This is a dot product over a committed fixture: the same inputs
 * produce bit-identical outputs every run, so the only thing that can move these
 * numbers is a change to the model or to the feature pipeline, which is exactly
 * what the gate should catch. Loose margins here would just be a slower alarm.
 *
 * Worth recording what the first run showed, because it inverts the assumption
 * the gates were originally written around: the served logistic regression
 * *beats* the stacked ensemble it was treated as a lesser substitute for, on
 * every ranking metric (the ensemble measured AUC 0.8462, PR-AUC 0.6588, Brier
 * 0.1775 on the same split). Not by much, and the comparison is not quite
 * apples-to-apples since the ensemble's figures come from a different harness,
 * but the simpler model that makes the attribution exact is not costing
 * accuracy. That is a better outcome than the trade-off the README described —
 * and it was unknown for as long as nobody measured it.
 */
const MIN_AUC = 0.82;
const MIN_PR_AUC = 0.63;
const MAX_BRIER = 0.175;
const MIN_F1 = 0.6;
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
 * Gated just above the measurement so the number cannot quietly get worse, and
 * reported prominently rather than buried, because the honest fix is Platt
 * scaling or isotonic regression on a validation split in `train_model.py` and
 * that is a change to the model, not to this harness. Until then, the
 * documentation says the confidence ranks well and is not a calibrated
 * probability.
 */
const MAX_ECE = 0.17;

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

const {
  MODEL_VERSION,
  CHURN,
  NO_CHURN,
  churnProbability,
  predict,
  decisionThreshold,
  missingFeatures,
} = engine;
const { findInputProblems } = validation;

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
  const predicted = predict({ fields: testCase.fields });
  const expectedLabel = probability >= threshold ? CHURN : NO_CHURN;
  if (predicted.label !== expectedLabel) {
    labelDisagreements.push({
      id: testCase.id,
      probability,
      predicted: predicted.label,
      expected: expectedLabel,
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
emit("| Metric | Score | Gate | Trivial baseline |");
emit("|---|---|---|---|");
emit(`| ROC AUC | ${fixed(auc)} | ≥ ${fixed(MIN_AUC, 2)} | 0.5000 (coin flip) |`);
emit(
  `| PR-AUC (average precision) | ${fixed(prAuc)} | ≥ ${fixed(MIN_PR_AUC, 2)} | ` +
    `${fixed(baseRate)} (always churn) |`,
);
emit(
  `| Brier score | ${fixed(brier)} | ≤ ${fixed(MAX_BRIER, 2)} | ` +
    `${fixed(constantBrier)} (always base rate) |`,
);
emit(
  `| Expected calibration error | ${fixed(ece)} | ≤ ${fixed(MAX_ECE, 2)} | ` +
    `${fixed(correctedEce)} with the prior correction |`,
);
emit(`| Accuracy @ ${fixed(threshold, 2)} | ${pct(shipped.accuracy)} | reported | ${pct(1 - baseRate)} (always stay) |`);
emit(`| Precision @ ${fixed(threshold, 2)} | ${pct(shipped.precision)} | reported | ${pct(baseRate)} |`);
emit(`| Recall @ ${fixed(threshold, 2)} | ${pct(shipped.recall)} | ≥ ${pct(MIN_RECALL)} | 100% (always churn) |`);
emit(`| F1 @ ${fixed(threshold, 2)} | ${fixed(shipped.f1)} | ≥ ${fixed(MIN_F1, 2)} | — |`);
emit(`| Trained features not computed | ${absent.length} | 0 | — |`);
emit(`| Holdout rows rejected by validation | ${rejected.length} | 0 | — |`);
emit(`| predict() vs churnProbability() disagreements | ${labelDisagreements.length} | 0 | — |`);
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
    `**Every one of the ${populated.length} populated buckets over-predicts.** This is a ` +
      `systematic bias, not noise: the ranking is sound — see the AUC above — but the ` +
      `probabilities are inflated, so the ` +
      `\`confidence\` field is a good score and a poor probability.`,
  );
  emit("");
  emit(
    `The cause is \`class_weight="balanced"\` on the exported model in ` +
      `train_model.py, which reweights the minority class and shifts the intercept. ` +
      `That is the right choice for a thresholded decision and the wrong one for a ` +
      `number handed to a human, and this service does both: the confidence is ` +
      `persisted, returned, and thresholded by insights.ts to flag "high-confidence ` +
      `churn". The fix is Platt scaling or isotonic regression on a validation split ` +
      `in train_model.py — a change to the model, not to this harness.`,
  );
} else if (under === populated.length && populated.length > 2) {
  emit(
    `**Every populated bucket under-predicts.** A systematic bias rather than noise; ` +
      `the ranking may be sound while the probabilities are deflated.`,
  );
} else {
  emit(
    `${over} bucket(s) over-predict and ${under} under-predict, so the calibration ` +
      `error is not a one-directional bias.`,
  );
}

// ── The diagnosis, tested ──────────────────────────────────────────────────

emit("");
emit("### Testing that explanation");
emit("");
emit(
  `If the cause really is the class weighting, then undoing exactly that term — ` +
    `adding ln(π/(1−π)) = ${fixed(Math.log(baseRate / (1 - baseRate)), 3)} to every ` +
    `log-odds, which is the textbook correction for a model fitted under a 50/50 ` +
    `prior — should remove most of the error. Nothing is fitted to produce this: the ` +
    `shift comes from the base rate alone and uses no holdout label.`,
);
emit("");
emit("| | Expected calibration error | Brier |");
emit("|---|---|---|");
emit(`| As shipped | ${fixed(ece)} | ${fixed(brier)} |`);
emit(`| With the prior correction | ${fixed(correctedEce)} | ${fixed(correctedBrier)} |`);
emit("");
if (correctedEce < ece * 0.6) {
  emit(
    `The correction removes ${pct(1 - correctedEce / ece)} of the calibration error, which ` +
      `confirms the diagnosis: the ranking was never the problem and the intercept was. ` +
      `AUC and PR-AUC are unchanged by construction, since a constant shift in log-odds ` +
      `cannot reorder anything — which is also why this costs nothing in discrimination.`,
  );
} else {
  emit(
    `The correction does **not** substantially improve calibration ` +
      `(${fixed(ece)} → ${fixed(correctedEce)}), so the class-weighting explanation above ` +
      `is incomplete and should not be repeated until something better replaces it.`,
  );
}
emit("");
emit("");
emit(
  `**It costs nothing in decisions.** A constant shift in log-odds is monotone, so ` +
    `moving the threshold by the same amount — from ${fixed(threshold, 4)} to ` +
    `${fixed(correctedThreshold, 4)} — leaves every label unchanged. Verified here rather ` +
    `than asserted: the confusion matrix on the corrected scale at the corrected ` +
    `threshold is ${correctedConfusion.tp}/${correctedConfusion.fn}/${correctedConfusion.fp}/` +
    `${correctedConfusion.tn} against ${shipped.tp}/${shipped.fn}/${shipped.fp}/${shipped.tn} ` +
    `as shipped (TP/FN/FP/TN)` +
    (correctedConfusion.tp === shipped.tp &&
    correctedConfusion.fn === shipped.fn &&
    correctedConfusion.fp === shipped.fp &&
    correctedConfusion.tn === shipped.tn
      ? " — identical, as the monotonicity argument requires."
      : " — **not identical, so the argument above is wrong and needs revisiting.**"),
);
emit("");
emit(
  "So this is a reparameterisation of the reported probability, not a change of model " +
    "or of behaviour, and it would make `confidence` an honest probability at no cost " +
    "to discrimination. It is still not applied here, for one reason: the threshold is " +
    "not the only consumer of that scale. `insights.ts` calls a prediction " +
    "high-confidence at 0.75, the value is persisted on every historical row, and the " +
    "contract schema pins the field — so the change is a coordinated move across the " +
    "engine, the insight cut-points, the stored data and the cross-service contract, " +
    "and it needs its own verification rather than being bundled into a calibration " +
    "report. What it should not be is a mystery: the shift, the new threshold and the " +
    "proof that decisions do not move are all above.",
);
emit("");
emit(
  `Until it ships, the operating reading is: \`confidence\` ranks well and reads high. ` +
    `A prediction at the 0.75 mark \`insights.ts\` treats as high-confidence sits in a ` +
    `band that churns at roughly 52–68% in this holdout, not at 75%.`,
);
emit("");
emit("## Threshold diagnostic");
emit("");
emit(
  `The shipped threshold is ${fixed(threshold, 4)}, chosen by maximising F1 over the ` +
    `*stacked ensemble's* validation probabilities and then applied to this model. On ` +
    `this holdout the F1-maximising threshold for *this* model is ` +
    `${fixed(diagnostic.threshold, 3)}, giving F1 ${fixed(diagnostic.f1)} against ` +
    `${fixed(shipped.f1)} as shipped.`,
);
emit("");
emit(
  diagnostic.f1 - shipped.f1 > 0.02
    ? `That gap is the cost of the inherited operating point. It is reported and not ` +
        `applied: re-tuning on this holdout would make the holdout a validation set and ` +
        `this number would stop being an out-of-sample measurement. Re-tuning belongs in ` +
        `train_model.py, on the export model's own validation split.`
    : `The gap is small, so the inherited threshold is defensible for this model. Worth ` +
        `re-checking after any retrain, since nothing enforces that it stays true.`,
);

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
if (!(brier <= MAX_BRIER)) failures.push(`Brier ${fixed(brier)} > ${fixed(MAX_BRIER, 2)}`);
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
    `expected calibration error ${fixed(ece)} > ${fixed(MAX_ECE, 2)}. The confidence this ` +
      `service persists and thresholds on has drifted further from the observed rate`,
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
