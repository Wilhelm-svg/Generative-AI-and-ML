"""
train_model.py — Telco customer churn training pipeline
========================================================

What the model answers:
  1. WHO will churn   — binary classifier, threshold tuned for F1
  2. WHEN they churn  — Kaplan-Meier median time-to-churn by segment (months)
  3. WHY they churn   — exact per-feature attribution (weight × z-score)
  4. WHAT to do       — tiered action playbook by risk segment + top driver

IMPORTANT — what trains here is not what ships
----------------------------------------------
This script trains a stacked ensemble (XGBoost + LightGBM + Random Forest, with
an L2 logistic-regression meta-learner). `export_engine_ts` then exports *only
the meta-learner's coefficients* to src/engine.ts, because that is the only part
expressible as the dot product the TypeScript service evaluates.

So the served model is a logistic regression, and the test metrics printed below
are the stack's. Where they differ, the served model is the weaker one. The
header written into src/engine.ts says so, and scripts/evaluate.mjs measures the
served model directly rather than inheriting these numbers.

Validation:
  - In-sample     : training-set metrics (accuracy, AUC, F1, precision, recall)
  - Out-of-sample : held-out stratified 70/30 test split — this is the
                    generalisation estimate
  - Tenure-band extrapolation : 6 expanding folds ordered by tenure. This is a
                    robustness probe, NOT a walk-forward backtest. It used to be
                    labelled as one. The dataset is a single cross-sectional
                    snapshot with no event timestamps, so there is no time axis
                    to walk forward along; see walk_forward_validation() and the
                    src/engine.ts header for why the result sits near 0.5 by
                    construction and what it does and does not tell you.

Reproducibility: the training data is fetched from DATA_URL, which is pinned to
a commit rather than a branch, and its SHA-256 is checked against DATA_SHA256
before a single row is parsed. Dependencies are locked with hashes in
requirements.txt (compiled from requirements.in), every estimator, split,
sampler and bootstrap is seeded, and every parallel component runs with
N_JOBS threads. Two runs from scratch therefore write a byte-identical
src/engine.ts; the README records the two SHA-256 values that showed it.
Metrics of the benchmark ensemble and the tenure probe go to
training-report.json rather than into engine.ts, so the served artefact depends
only on the served model.

pip install --require-hashes -r requirements.txt
"""

# ── Imports ────────────────────────────────────────────────────────────────
import hashlib
import io
import json
import math
import os
import struct
import time
import urllib.request
import warnings
from typing import Any

import numpy as np
import pandas as pd
# Removed: `from sklearn.calibration import CalibratedClassifierCV,
# calibration_curve` and `from scipy.stats import ks_2samp`.
#
# All three were imported and never called. That is worth a note rather than a
# silent deletion, because the engine header this script generates used to list
# "Calibration: Platt scaling" among the model's properties — and the unused
# import was the only thing in the repository that corresponded to the claim.
# Nothing calibrated anything.
#
# It is also the measured cause of the one poor number in the evaluation report:
# expected calibration error 0.1506, with every decile over-predicting. A
# `CalibratedClassifierCV` wrapped around the export model, fitted on the
# validation split, is roughly what the header was describing and would be the
# real fix. See the calibration section of the service README.
#
# `ks_2samp` was presumably intended for a drift check that was never written.
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
    average_precision_score, brier_score_loss,
)
from sklearn.model_selection import (
    StratifiedKFold, TunedThresholdClassifierCV, train_test_split,
)
from sklearn.preprocessing import StandardScaler

# NOTE: optuna, xgboost and lightgbm are imported inside the two functions that
# use them rather than here.
#
# This is not style. `scripts/export_holdout.py` imports load_data, clean_data
# and engineer_features from this module — deliberately, so the committed
# evaluation fixture reproduces the training split exactly instead of
# reimplementing it and drifting. At module scope these three imports made that
# cost a gradient-boosting toolchain (plus the system libgomp they link against)
# to read a CSV and call train_test_split, which in a container is several
# hundred megabytes and a few minutes to produce a JSON file.
#
# Deferred, the data pipeline is importable with pandas and scikit-learn alone.
# Nothing else changes: both functions below import what they need on entry, and
# a missing dependency still fails immediately and by name when training runs.
#
# Warnings are NOT suppressed. This line used to be
# `warnings.filterwarnings("ignore")`, and it hid a real defect: under pandas
# 3.x Copy-on-Write, `df["TotalCharges"].fillna(..., inplace=True)` writes into
# a temporary copy and leaves `df` untouched, so the 11 blank-TotalCharges rows
# trained on NaN-derived zeros while the TypeScript engine imputes
# `|| monthly`. pandas announces exactly that with ChainedAssignmentError
# (https://pandas.pydata.org/docs/reference/api/pandas.errors.ChainedAssignmentError.html),
# and the blanket filter swallowed it. It is now escalated to an error so the
# same mistake cannot train a model again; FutureWarning and everything else
# keep the default behaviour and are printed.
warnings.simplefilter("error", pd.errors.ChainedAssignmentError)

# ── Constants ──────────────────────────────────────────────────────────────
#
# Pinned to the commit that added the file (1fd6fd7, "Add data set.", the only
# commit that touches it), not to `master`, and verified by SHA-256 before use.
# A branch URL makes every number below contingent on nobody pushing to it.
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv"
)
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
REQUIRED_FIELDS = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
    "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
RANDOM_STATE = 42
# Fixed rather than -1. With -1 the thread count is whatever the host has, and
# LightGBM's histogram sums are only order-stable across thread counts with
# `deterministic=True`; a fixed count removes the host from the result.
N_JOBS = 1
# The F1 threshold grid, unchanged from the previous hand-rolled search.
THRESHOLD_GRID = np.linspace(0.1, 0.9, 161)
ENGINE_TS_PATH = os.path.join(os.path.dirname(__file__), "src", "engine.ts")
# Run metrics that do not belong in the served artefact: the benchmark
# ensemble, the paired ensemble-vs-LR comparison and the tenure probe.
REPORT_PATH = os.path.join(os.path.dirname(__file__), "training-report.json")

# ── Search budget ──────────────────────────────────────────────────────────
#
# Overridable so the pipeline can be exercised end to end without waiting for
# the full search. The defaults are what produced the committed engine.ts and
# are what a real retrain should use; a smoke run can do
# OPTUNA_TRIALS_BASE=2 OPTUNA_TRIALS_META=2 python train_model.py
# and reach the export step in under a minute.
#
# Hardcoded before, which meant the only way to check that a change to this
# script worked was to run the whole search.
def _budget(name: str, default: int) -> int:
    """Read a trial count, treating blank as absent.

    `os.environ.get(name, "30")` returns the default only when the variable is
    *missing*. `docker run -e OPTUNA_TRIALS_BASE=` sets it to the empty string,
    which is present — so the default was skipped and `int("")` raised before
    the script printed a single line.

    This is the same mistake `src/index.ts` guards against for DATABASE_URL, for
    the same reason: in a compose file or a `docker run`, "unset" and "set to
    nothing" look identical to the author and different to the program.
    """
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got {raw!r}")
    if value < 1:
        raise SystemExit(f"{name} must be at least 1, got {value}")
    return value


TRIALS_BASE = _budget("OPTUNA_TRIALS_BASE", 30)
TRIALS_META = _budget("OPTUNA_TRIALS_META", 20)

# LightGBM is only order-stable across runs with these two set; see
# https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html#deterministic
_LGB_DETERMINISM = {"n_jobs": N_JOBS, "deterministic": True, "force_row_wise": True}

_STARTED = time.time()


def log(message: str) -> None:
    """Print with elapsed time, flushed.

    Progress reporting is not decoration on a script whose hyperparameter search
    is silent for twenty minutes at a stretch. Without it a working run and a
    hung run are indistinguishable, which is exactly the situation that makes
    someone kill a job that was fine.
    """
    elapsed = time.time() - _STARTED
    print(f"[{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}] {message}", flush=True)


def trial_reporter(label: str, total: int):
    """An Optuna callback that reports each completed trial.

    Optuna is configured at WARNING verbosity with no progress bar, so a study
    of thirty 5-fold-cross-validated trials prints nothing at all from start to
    finish.
    """

    def report(study: "optuna.Study", trial: "optuna.trial.FrozenTrial") -> None:
        value = trial.value if trial.value is not None else float("nan")
        log(
            f"    {label} trial {trial.number + 1}/{total}  "
            f"AUC={value:.4f}  best={study.best_value:.4f}"
        )

    return report


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(url: str = DATA_URL) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("SECTION 1 — DATA LOADING")
    print("=" * 70)
    print(f"  Fetching: {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if url == DATA_URL and digest != DATA_SHA256:
        raise SystemExit(
            f"Source CSV SHA-256 mismatch: expected {DATA_SHA256}, got {digest}. "
            f"Refusing to train on bytes that are not the pinned dataset."
        )
    print(f"  SHA-256 {digest} (verified)")
    df = pd.read_csv(io.BytesIO(payload))
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("SECTION 2 — CLEANING")
    print("=" * 70)
    df = df.copy()
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)
    # Drop gender column as it's not a predictor in our model
    if "gender" in df.columns:
        df.drop(columns=["gender"], inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    print(f"  TotalCharges: {n_missing} missing → imputed with MonthlyCharges")
    # Plain assignment. The previous `df["TotalCharges"].fillna(..., inplace=True)`
    # is chained assignment, which under pandas 3.x Copy-on-Write never updates
    # `df` — so these rows reached engineer_features as NaN and were zeroed there.
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])
    assert df["TotalCharges"].notna().all(), "TotalCharges imputation failed"
    df["Churn"] = (df["Churn"].str.strip().str.lower() == "yes").astype(int)
    churn_rate = df["Churn"].mean()
    print(f"  Churn rate: {churn_rate:.2%}  (imbalance ratio ≈ {(1-churn_rate)/churn_rate:.1f}:1)")
    print(f"  Final shape: {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> tuple:
    print("\n" + "=" * 70)
    print("SECTION 3 — FEATURE ENGINEERING")
    print("=" * 70)
    df = df.copy()

    # Numeric transforms
    df["log_tenure"]        = np.log1p(df["tenure"])
    df["log_monthly"]       = np.log1p(df["MonthlyCharges"])
    df["monthly_to_total"]  = df["MonthlyCharges"] / (df["TotalCharges"] + 1)
    df["charges_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["tenure_sq"]         = (df["tenure"] / 72) ** 2
    df["value_score"]       = 1.0 - (df["MonthlyCharges"] / df["MonthlyCharges"].max())
    df["loyalty_score"]     = df["tenure"] / 72.0

    # Risk scores (ordinal encoding of key categoricals)
    contract_map  = {"Month-to-month": 1.0, "One year": 0.5, "Two year": 0.0}
    internet_map  = {"Fiber optic": 1.0, "DSL": 0.5, "No": 0.0}
    payment_map   = {"Electronic check": 1.0, "Mailed check": 0.7,
                     "Bank transfer (automatic)": 0.3, "Credit card (automatic)": 0.3}
    df["contract_risk"]  = df["Contract"].map(contract_map).fillna(0.5)
    df["internet_risk"]  = df["InternetService"].map(internet_map).fillna(0.5)
    df["payment_risk"]   = df["PaymentMethod"].map(payment_map).fillna(0.5)

    # Binary flags
    df["is_new"]          = (df["tenure"] <= 3).astype(int)
    df["is_loyal"]        = (df["tenure"] >= 48).astype(int)
    df["high_charges"]    = (df["MonthlyCharges"] >= 80).astype(int)
    df["no_support"]      = ((df["TechSupport"] == "No") & (df["OnlineSecurity"] == "No")).astype(int)
    df["paperless_echeck"]= ((df["PaperlessBilling"] == "Yes") &
                             (df["PaymentMethod"] == "Electronic check")).astype(int)

    # One-hot encode categoricals
    cat_cols = [
        "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod",
    ]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    y = df.pop("Churn")
    # Drop raw fields that are captured by engineered features
    drop_cols = [c for c in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"] if c in df.columns]
    # Keep SeniorCitizen as it's a direct predictor
    drop_cols = [c for c in drop_cols if c != "SeniorCitizen"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    
    # Fill any remaining NaN values with 0
    X = X.fillna(0)

    print(f"  Engineered {len(feature_cols)} features")
    return X, y, feature_cols


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SURVIVAL ANALYSIS (time-to-churn estimate)
# ══════════════════════════════════════════════════════════════════════════════

def fit_survival_model(df_clean: pd.DataFrame) -> dict:
    """
    Kaplan-Meier inspired survival model.
    Estimates median time-to-churn by contract type and internet service.
    Returns a lookup table used in engine.ts to estimate 'months until churn'.
    """
    print("\n" + "=" * 70)
    print("SECTION 4 — SURVIVAL ANALYSIS (time-to-churn)")
    print("=" * 70)

    churners = df_clean[df_clean["Churn"] == 1]
    survival: dict[str, Any] = {}

    for contract in ["Month-to-month", "One year", "Two year"]:
        for internet in ["Fiber optic", "DSL", "No"]:
            subset = churners[
                (churners["Contract"] == contract) &
                (churners["InternetService"] == internet)
            ]["tenure"]
            if len(subset) >= 5:
                median_months = float(subset.median())
                p25 = float(subset.quantile(0.25))
                p75 = float(subset.quantile(0.75))
            else:
                # Fallback to overall churner median
                median_months = float(churners["tenure"].median())
                p25 = float(churners["tenure"].quantile(0.25))
                p75 = float(churners["tenure"].quantile(0.75))

            key = f"{contract}|{internet}"
            survival[key] = {
                "median": round(median_months, 1),
                "p25": round(p25, 1),
                "p75": round(p75, 1),
                "n": int(len(subset)),
            }
            print(f"  {contract} + {internet}: median={median_months:.1f}mo "
                  f"[{p25:.1f}–{p75:.1f}] (n={len(subset)})")

    # Overall churner stats
    survival["_overall"] = {
        "median": round(float(churners["tenure"].median()), 1),
        "p25": round(float(churners["tenure"].quantile(0.25)), 1),
        "p75": round(float(churners["tenure"].quantile(0.75)), 1),
        "n": int(len(churners)),
    }
    print(f"  Overall churner median tenure: {survival['_overall']['median']} months")
    return survival


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — TENURE-BAND EXTRAPOLATION PROBE
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward_validation(X: pd.DataFrame, y: pd.Series, n_folds: int = 6) -> dict:
    """
    Expanding-window probe over tenure-ordered folds: train on lower tenure
    bands, test on the next band up.

    This is NOT a walk-forward backtest, though it was documented as one
    ("simulates production deployment: train on past, test on future"). The
    Telco dataset is a single cross-sectional snapshot — every customer is
    observed at the same moment and there is no event timestamp in it — so there
    is no temporal order to walk forward through. Sorting by `tenure` sorts by a
    *feature of the customer*, not by a clock.

    What it therefore measures is extrapolation across tenure ranges, and it is
    near chance by construction for two reasons:

      1. It removes the model's strongest signal. log_tenure carries the
         largest-magnitude coefficient, with loyalty_score and tenure_sq close
         behind; within a narrow tenure band those barely vary.
      2. It induces severe covariate shift — short-tenure customers churn far
         more often, so each fold trains on one base rate and is scored on
         another.

    Kept, under an accurate name, because it is a real statement about a real
    limitation: the model should not be trusted outside its training tenure
    range, which is why src/validation.ts rejects out-of-range inputs instead of
    scoring them. The function name is left alone so as not to break callers;
    the printed and exported labels are what readers actually see.

    Read the held-out stratified test metrics (Section 4) for generalisation.
    """
    print("\n" + "=" * 70)
    print("SECTION 5 — TENURE-BAND EXTRAPOLATION PROBE (not a walk-forward backtest)")
    print("=" * 70)
    print("  Folds are ordered by tenure, which is a feature and not a clock.")
    print("  Expect AUC near 0.50: the folds strip the model's strongest")
    print("  predictor and shift the churn base rate between train and test.")
    print("  This measures extrapolation to unseen tenure ranges, nothing more.")

    # Deferred so this module stays importable without a gradient-boosting
    # toolchain — see the note beside the imports at the top of the file.
    import lightgbm as lgb
    import xgboost as xgb

    # Sort by tenure (a customer attribute — NOT a temporal order; see docstring)
    sort_idx = X["log_tenure"].argsort().values if "log_tenure" in X.columns else np.arange(len(X))
    X_sorted = X.iloc[sort_idx].reset_index(drop=True)
    y_sorted = y.iloc[sort_idx].reset_index(drop=True)

    n = len(X_sorted)
    fold_size = n // (n_folds + 1)
    min_train = fold_size * 2  # need at least 2 folds to start

    # Smallest test fold worth scoring.
    #
    # The arithmetic above leaves a degenerate final fold: with n=7,043 and
    # n_folds=6, fold_size is 1,006 and min_train is 2,012, so fold 6 starts at
    # 7,042 and tests exactly ONE customer. The old guard was
    # `if test_end <= test_start: break`, which does not catch a fold of size 1 —
    # so that fold ran, hit the `y_te.nunique() > 1` fallback, and recorded a
    # hardcoded AUC of 0.5000.
    #
    # The mean was then taken over five real measurements and one invented one,
    # and that mean is the number quoted in the engine header and used in the
    # service README to justify `validation.ts` refusing out-of-range input. A
    # figure that carries a design decision should not contain a placeholder.
    #
    # A fold is now scored only if it is large enough for an AUC to mean
    # anything and contains both classes; otherwise the sweep stops and the mean
    # is taken over the folds that actually produced a measurement, with the
    # count reported.
    MIN_FOLD_TEST = 100

    fold_results = []
    for fold in range(n_folds):
        train_end = min_train + fold * fold_size
        test_start = train_end
        test_end = min(test_start + fold_size, n)

        if test_end - test_start < MIN_FOLD_TEST:
            print(f"  Fold {fold+1}: only {test_end - test_start} test row(s) left — "
                  f"stopping rather than scoring a fold this small")
            break

        X_tr = X_sorted.iloc[:train_end]
        y_tr = y_sorted.iloc[:train_end]
        X_te = X_sorted.iloc[test_start:test_end]
        y_te = y_sorted.iloc[test_start:test_end]

        if y_te.nunique() < 2:
            # Single-class fold: ROC AUC is undefined, not 0.5. Reported and
            # skipped rather than filled in.
            print(f"  Fold {fold+1}: test fold is single-class "
                  f"(churn={y_te.mean():.1%}) — AUC undefined, fold skipped")
            continue

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Simple stacked ensemble for walk-forward (no HPO to save time)
        base_estimators = [
            ('xgb', xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, 
                                      random_state=RANDOM_STATE, eval_metric='logloss',
                                      n_jobs=N_JOBS)),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                       random_state=RANDOM_STATE, verbose=-1, **_LGB_DETERMINISM)),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=5, 
                                          random_state=RANDOM_STATE, n_jobs=N_JOBS))
        ]
        meta_learner = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000,
                                          random_state=RANDOM_STATE, solver="lbfgs")
        
        clf = StackingClassifier(estimators=base_estimators, final_estimator=meta_learner,
                                 cv=3, n_jobs=N_JOBS)
        log(f"  Fold {fold+1}/{n_folds}: fitting on {train_end:,} rows...")
        clf.fit(X_tr_s, y_tr)
        proba = clf.predict_proba(X_te_s)[:, 1]
        # No `else 0.5` fallback: single-class folds are filtered out above, so
        # this is always a real measurement.
        auc_score = roc_auc_score(y_te, proba)

        fold_results.append({
            "fold": fold + 1,
            "train_size": train_end,
            "test_size": test_end - test_start,
            "test_churn_rate": float(y_te.mean()),
            "auc": round(auc_score, 4),
        })
        print(f"  Fold {fold+1}: train={train_end:,} | test={test_end-test_start:,} "
              f"| churn={y_te.mean():.1%} | AUC={auc_score:.4f}")

    if len(fold_results) < 2:
        raise RuntimeError(
            f"Only {len(fold_results)} tenure band(s) produced a scorable fold. "
            f"The probe cannot support a conclusion from that, and the engine header "
            f"would quote it as if it could."
        )

    mean_auc = np.mean([r["auc"] for r in fold_results])
    std_auc  = np.std([r["auc"] for r in fold_results])
    print(f"\n  Tenure-band extrapolation AUC: {mean_auc:.4f} ± {std_auc:.4f} "
          f"over {len(fold_results)} scorable fold(s) of {n_folds} attempted")
    print("  Read this as 'does not extrapolate across tenure bands', NOT as")
    print("  'performs at chance'. Section 8's held-out test split is the")
    print("  generalisation estimate.")

    return {"folds": fold_results, "mean_auc": round(mean_auc, 4), "std_auc": round(std_auc, 4)}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — MODEL TRAINING (Stacked Ensemble with Optuna HPO)
# ══════════════════════════════════════════════════════════════════════════════

def train_model(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> tuple:
    print("\n" + "=" * 70)
    print("SECTION 6 — MODEL TRAINING (Stacked Ensemble: XGBoost + LightGBM + RF + LR)")
    print("=" * 70)

    # Deferred so this module stays importable without a gradient-boosting
    # toolchain — see the note beside the imports at the top of the file.
    import lightgbm as lgb
    import optuna
    import xgboost as xgb

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    # ── Optuna HPO for XGBoost ────────────────────────────────────────────────
    print("\n  [1/3] Optimizing XGBoost with Optuna...")
    def objective_xgb(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': RANDOM_STATE,
            'eval_metric': 'logloss',
            'n_jobs': N_JOBS,
            # `use_label_encoder` removed. It was retired in XGBoost 1.7 and
            # XGBoost itself says so on every fit:
            #   WARNING: Parameters: { "use_label_encoder" } are not used.
            # Printed five times per stack fit. Removing it changes no output —
            # the library was already ignoring it — and removes the noise that
            # trains people to skim past warnings.
        }
        clf = xgb.XGBClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    # Seeded sampler.
    #
    # All four studies ran with an unseeded TPE sampler, which made this pipeline
    # irreproducible — and misleadingly so, because RANDOM_STATE is threaded
    # through every estimator, every split and every fold, so the script looks
    # deterministic. It was not: each run explored a different hyperparameter
    # space, selected different parameters and exported a different weight
    # vector to engine.ts. Two people running `python train_model.py` on the
    # same data got two different models, and neither could reproduce the other
    # or the committed one.
    #
    # That also matters for the evaluation harness, which refuses a holdout
    # fixture whose recorded model version does not match the engine's: without
    # a seed there is no version of this model to match, only the last one
    # someone happened to produce.
    sampler = lambda: optuna.samplers.TPESampler(seed=RANDOM_STATE)  # noqa: E731

    study_xgb = optuna.create_study(
        direction='maximize', study_name='xgboost', sampler=sampler()
    )
    log(f"  XGBoost: {TRIALS_BASE} trials x 5-fold CV = {TRIALS_BASE * 5} fits")
    study_xgb.optimize(
        objective_xgb, n_trials=TRIALS_BASE, show_progress_bar=False,
        callbacks=[trial_reporter("xgb", TRIALS_BASE)],
    )
    best_xgb_params = study_xgb.best_params
    print(f"    Best XGBoost AUC: {study_xgb.best_value:.4f}")
    print(f"    Best params: {best_xgb_params}")

    # ── Optuna HPO for LightGBM ───────────────────────────────────────────────
    print("\n  [2/3] Optimizing LightGBM with Optuna...")
    def objective_lgb(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': RANDOM_STATE,
            'verbose': -1,
            **_LGB_DETERMINISM,
        }
        clf = lgb.LGBMClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_lgb = optuna.create_study(
        direction='maximize', study_name='lightgbm', sampler=sampler()
    )
    log(f"  LightGBM: {TRIALS_BASE} trials x 5-fold CV = {TRIALS_BASE * 5} fits")
    study_lgb.optimize(
        objective_lgb, n_trials=TRIALS_BASE, show_progress_bar=False,
        callbacks=[trial_reporter("lgb", TRIALS_BASE)],
    )
    best_lgb_params = study_lgb.best_params
    print(f"    Best LightGBM AUC: {study_lgb.best_value:.4f}")
    print(f"    Best params: {best_lgb_params}")

    # ── Optuna HPO for Random Forest ──────────────────────────────────────────
    print("\n  [3/3] Optimizing Random Forest with Optuna...")
    def objective_rf(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 5, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'random_state': RANDOM_STATE,
            'n_jobs': N_JOBS
        }
        clf = RandomForestClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_rf = optuna.create_study(
        direction='maximize', study_name='random_forest', sampler=sampler()
    )
    log(f"  Random Forest: {TRIALS_BASE} trials x 5-fold CV = {TRIALS_BASE * 5} fits")
    study_rf.optimize(
        objective_rf, n_trials=TRIALS_BASE, show_progress_bar=False,
        callbacks=[trial_reporter("rf", TRIALS_BASE)],
    )
    best_rf_params = study_rf.best_params
    print(f"    Best Random Forest AUC: {study_rf.best_value:.4f}")
    print(f"    Best params: {best_rf_params}")

    # ── Optuna HPO for Meta-Learner (Logistic Regression) ────────────────────
    # Tuned for the configuration that ships: unweighted. This objective used to
    # fit with class_weight='balanced' and the winning C was then reused for the
    # unweighted export model, so the regularisation that shipped had been
    # selected for a different model.
    print("\n  [Meta] Optimizing Logistic Regression C (unweighted, as shipped) with Optuna...")
    def objective_lr(trial):
        C = trial.suggest_float('C', 0.001, 10.0, log=True)
        clf = LogisticRegression(C=C, max_iter=1000,
                                 random_state=RANDOM_STATE, solver='lbfgs')
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_lr = optuna.create_study(
        direction='maximize', study_name='logistic_regression', sampler=sampler()
    )
    log(f"  Logistic regression: {TRIALS_META} trials x 5-fold CV = {TRIALS_META * 5} fits")
    study_lr.optimize(
        objective_lr, n_trials=TRIALS_META, show_progress_bar=False,
        callbacks=[trial_reporter("lr", TRIALS_META)],
    )
    best_C = study_lr.best_params['C']
    print(f"    Best LR AUC: {study_lr.best_value:.4f}")
    print(f"    Best C: {best_C:.4f}")

    # ── Build Stacked Ensemble ────────────────────────────────────────────────
    print("\n  Building stacked ensemble with optimized hyperparameters...")
    base_estimators = [
        ('xgb', xgb.XGBClassifier(**best_xgb_params, random_state=RANDOM_STATE,
                                  eval_metric='logloss', n_jobs=N_JOBS)),
        ('lgb', lgb.LGBMClassifier(**best_lgb_params, random_state=RANDOM_STATE, verbose=-1,
                                   **_LGB_DETERMINISM)),
        ('rf', RandomForestClassifier(**best_rf_params, random_state=RANDOM_STATE, n_jobs=N_JOBS))
    ]
    
    # Unweighted, like the served model. The meta-learner used
    # class_weight='balanced' while the served LR did not, so the Brier
    # comparison that justified shipping the LR compared a prior-shifted model
    # against a calibrated one and could not say which architecture was better.
    meta_learner = LogisticRegression(C=best_C, max_iter=1000,
                                      random_state=RANDOM_STATE, solver='lbfgs')
    
    stack = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=N_JOBS
    )
    
    log("  Fitting the stacked ensemble with a cross-validated threshold "
        "(5 threshold folds + refit, each 3 base models x 5 CV folds + meta)...")
    final_clf, threshold = tune_threshold(stack, X_tr_s, y_train, "stack")
    log("  Stacked ensemble fitted")

    print(f"\n  ✓ Stacked ensemble trained successfully")
    print(f"    Base models: XGBoost, LightGBM, Random Forest")
    print(f"    Meta-learner: Logistic Regression (C={best_C:.4f})")
    
    # ── The model that actually ships ─────────────────────────────────────────
    #
    # A standalone logistic regression on the engineered features. The stacked
    # ensemble above cannot be expressed as the dot product the TypeScript
    # engine evaluates, so this is what `export_engine_ts` writes to
    # src/engine.ts and what answers every request.
    #
    # NOTE: fitted WITHOUT class_weight="balanced", unlike the stack's
    # meta-learner above, and that is the fix for a measured defect rather than
    # an oversight.
    #
    # With balanced weighting, each class is weighted n/(k·n_c), which is
    # equivalent to fitting on a 50/50 dataset — so the model estimates
    # P(churn | x) under a 50/50 prior while the data's prior is 26.55%. It
    # ranks correctly and its probabilities are inflated. `scripts/evaluate.mjs`
    # measured that at an expected calibration error of 0.1506, with every one
    # of ten deciles over-predicting, and demonstrated the cause by showing that
    # a single prior-shift constant of ln(π/(1−π)) removed 90.2% of the error.
    #
    # That is a real problem here and not a cosmetic one, because this service
    # does not only threshold the score: it returns `confidence` to the caller,
    # persists it on every row, and `insights.ts` flags a prediction as
    # high-confidence at 0.75. A customer described as 75% likely to leave was
    # sitting in a band that churns at closer to 55%.
    #
    # Unweighted maximum-likelihood logistic regression is calibrated on the
    # training distribution by construction — the fitted probabilities average
    # to the base rate — so dropping the weighting addresses the cause instead
    # of post-processing the symptom. Class imbalance is then handled where it
    # belongs: in the decision threshold, chosen explicitly below. Estimating a
    # probability and choosing an operating point are two different jobs, and
    # balanced weighting conflates them.
    print(f"\n  Training standalone Logistic Regression for TypeScript export...")
    export_lr = LogisticRegression(C=best_C, max_iter=1000,
                                   random_state=RANDOM_STATE, solver='lbfgs')
    export_clf, export_threshold = tune_threshold(export_lr, X_tr_s, y_train, "export")
    print(f"  ✓ Export model trained, unweighted (for engine.ts)")

    return final_clf, threshold, scaler, best_C, export_clf, export_threshold


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — THRESHOLD OPTIMISATION
# ══════════════════════════════════════════════════════════════════════════════

def tune_threshold(estimator, X: np.ndarray, y: pd.Series, label: str) -> tuple:
    """Choose the F1-maximising threshold out of sample, then refit.

    The threshold used to be chosen on X_val, which was carved out of X_train —
    the rows both models had just been fitted on. In-sample probabilities are
    sharper than out-of-sample ones, so that threshold was tuned to a
    distribution the model never produces on new customers.

    TunedThresholdClassifierCV (scikit-learn 1.9,
    https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html)
    scores each candidate threshold on the held-out fold of every split, picks
    `best_threshold_`, and with `refit=True` refits the estimator on all of `X`
    as `estimator_`, so the threshold is never chosen on rows the scoring model
    was fitted on. Same objective (F1 on the churn class) and the same 161-point
    grid as the search it replaces.
    """
    print("\n" + "=" * 70)
    print(f"SECTION 7 — THRESHOLD OPTIMISATION [{label}] (F1, 5-fold out-of-fold)")
    print("=" * 70)
    tuned = TunedThresholdClassifierCV(
        estimator,
        scoring="f1",
        response_method="predict_proba",
        thresholds=THRESHOLD_GRID,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        refit=True,
        n_jobs=N_JOBS,
    )
    tuned.fit(X, y)
    # Rounded to the 4dp engine.ts serves, so Python evaluates the same cut-off.
    best = round(float(tuned.best_threshold_), 4)
    print(f"  Optimal threshold: {best:.4f}  (cross-validated F1={tuned.best_score_:.4f})")
    return tuned.estimator_, best


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — FULL EVALUATION (in-sample + out-of-sample)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(y_true: pd.Series, proba: np.ndarray, threshold: float, split: str) -> dict:
    preds = (proba >= threshold).astype(int)
    metrics = {
        "split":     split,
        "accuracy":  round(accuracy_score(y_true, preds), 4),
        "auc":       round(roc_auc_score(y_true, proba), 4),
        "avg_prec":  round(average_precision_score(y_true, proba), 4),
        "brier":     round(brier_score_loss(y_true, proba), 4),
        "f1":        round(f1_score(y_true, preds, zero_division=0), 4),
        "precision": round(precision_score(y_true, preds, zero_division=0), 4),
        "recall":    round(recall_score(y_true, preds, zero_division=0), 4),
        "cm":        confusion_matrix(y_true, preds).tolist(),
    }
    print(f"\n  [{split}]")
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    AUC-ROC:   {metrics['auc']:.4f}")
    print(f"    Avg Prec:  {metrics['avg_prec']:.4f}  (PR-AUC)")
    print(f"    Brier:     {metrics['brier']:.4f}  (lower=better, 0=perfect)")
    print(f"    F1:        {metrics['f1']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    print(f"    CM: TP={tp} FP={fp} FN={fn} TN={tn}")
    return metrics


def full_evaluation(
    clf, scaler, X_train, y_train, X_test, y_test, threshold, name: str = ""
) -> tuple[dict, dict]:
    print("\n" + "=" * 70)
    print(f"SECTION 8 — FULL EVALUATION{f': {name}' if name else ''}")
    print("=" * 70)
    train_proba = clf.predict_proba(scaler.transform(X_train))[:, 1]
    test_proba  = clf.predict_proba(scaler.transform(X_test))[:, 1]
    train_m = evaluate(y_train, train_proba, threshold, "In-sample (train)")
    test_m  = evaluate(y_test,  test_proba,  threshold, "Out-of-sample (test)")

    auc_gap = train_m["auc"] - test_m["auc"]
    f1_gap  = train_m["f1"]  - test_m["f1"]
    print(f"\n  Overfitting check:")
    print(f"    AUC gap  (train-test): {auc_gap:+.4f}  {'⚠ OVERFIT' if auc_gap > 0.05 else '✓ OK'}")
    print(f"    F1 gap   (train-test): {f1_gap:+.4f}   {'⚠ OVERFIT' if f1_gap > 0.10 else '✓ OK'}")
    return train_m, test_m


def paired_bootstrap(
    y_true: pd.Series, proba_a: np.ndarray, proba_b: np.ndarray, iterations: int = 2000,
) -> dict:
    """Paired percentile bootstrap of (A − B) for ROC AUC and Brier.

    Paired: each resample draws one set of row indices and scores BOTH models on
    it, so the interval is for the difference on the same customers rather than
    two independent intervals that overlap for reasons unrelated to the models.
    Seeded so the interval reproduces.
    """
    y = np.asarray(y_true)
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    d_auc, d_brier = [], []
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue  # single-class resample: AUC undefined, skipped not zeroed
        d_auc.append(roc_auc_score(y[idx], proba_a[idx]) - roc_auc_score(y[idx], proba_b[idx]))
        d_brier.append(brier_score_loss(y[idx], proba_a[idx]) - brier_score_loss(y[idx], proba_b[idx]))

    def summary(point: float, draws: list) -> dict:
        low, high = np.percentile(draws, [2.5, 97.5])
        return {"delta": round(float(point), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}

    return {
        "method": "paired percentile bootstrap, delta = ensemble - logistic regression",
        "iterations": len(d_auc),
        "seed": RANDOM_STATE,
        "rows": n,
        "auc": summary(roc_auc_score(y, proba_a) - roc_auc_score(y, proba_b), d_auc),
        "brier": summary(brier_score_loss(y, proba_a) - brier_score_loss(y, proba_b), d_brier),
    }


def served_parameters(
    export_clf: LogisticRegression, scaler: StandardScaler, threshold: float,
) -> dict:
    """The parameters exactly as engine.ts will hold them.

    Rounded here, once, so the hash below, the TypeScript literals and any
    Python-side use all describe the same doubles.
    """
    return {
        "weights": [float(w) for w in export_clf.coef_[0]],
        "intercept": float(f"{float(export_clf.intercept_[0]):.6f}"),
        "means": [round(float(m), 6) for m in scaler.mean_],
        "stds": [round(float(s), 6) for s in scaler.scale_],
        "threshold": float(f"{threshold:.4f}"),
    }


def model_hash(feature_names: list[str], params: dict) -> str:
    """SHA-256 identity of the served model.

    Canonical serialisation, reproduced byte for byte by scripts/evaluate.mjs:

        UTF-8( JSON(feature_names, no whitespace, ASCII-escaped) ) || 0x0A
        || float64-LE(weights[0..n)) || float64-LE(intercept)
        || float64-LE(means[0..n))   || float64-LE(stds[0..n))
        || float64-LE(threshold)

    Raw IEEE-754 bytes rather than decimal text, because Python and JavaScript
    format some doubles differently (1e-05 vs 0.00001) while agreeing on the
    bits. Any change to a weight, the intercept, the scaler or the threshold
    changes the hash; the old version string changed only with the threshold.
    """
    blob = bytearray(json.dumps(feature_names, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    blob += b"\n"
    values = (
        params["weights"] + [params["intercept"]] + params["means"] + params["stds"]
        + [params["threshold"]]
    )
    blob += struct.pack(f"<{len(values)}d", *values)
    return hashlib.sha256(bytes(blob)).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — EXPORT TO engine.ts
# ══════════════════════════════════════════════════════════════════════════════

def export_engine_ts(
    export_clf: LogisticRegression,  # Changed from meta_clf
    scaler: StandardScaler,
    feature_names: list[str],
    threshold: float,
    survival_table: dict,
    train_metrics: dict,
    test_metrics: dict,
    best_C: float,
    monthly_max: float,
) -> str:
    """Write src/engine.ts.

    `monthly_max` is the divisor `engineer_features` uses for `value_score`. It
    is passed in rather than hardcoded in the emitted body, which is what it
    used to be: the generator wrote `const maxM = 118.75;` while Section 3
    computed `df["MonthlyCharges"].max()`. Those agree on today's data and would
    diverge silently on any other, giving the TypeScript engine a different
    feature value from the one the weights were fitted against — the same class
    of defect as the missing `log_monthly`, and just as quiet.
    """
    print("\n" + "=" * 70)
    print("SECTION 9 — EXPORT TO src/engine.ts")
    print("=" * 70)

    params     = served_parameters(export_clf, scaler, threshold)
    weights    = params["weights"]
    intercept  = params["intercept"]
    means      = params["means"]
    stds       = params["stds"]

    auc_gap = train_metrics["auc"] - test_metrics["auc"]

    digest = model_hash(feature_names, params)
    # Keeps the `churn-logreg-` family prefix that shared/observability.ts prices
    # on, and now ends in the weights' identity, so two different models can no
    # longer share a version string just because they share a threshold.
    model_version = f"churn-logreg-{len(feature_names)}f-thr{threshold:.4f}-{digest[:12]}"

    header = f'''/**
 * Prediction Engine — logistic regression over {len(feature_names)} standardised features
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
 * regression on the same {len(feature_names)} features and exports that instead
 * — the weights below. Its own comment says so: "The stacked ensemble is too
 * complex to implement in TS, so we export a simpler model."
 *
 * ── WHY THE SIMPLE MODEL IS THE ONE THAT SHIPS ──────────────────────────────
 *
 * train_model.py scores both models on the same held-out rows and writes the
 * comparison — ROC AUC and Brier differences with a paired bootstrap 95% CI —
 * to training-report.json, not here. This file is the served artefact, and its
 * bytes depend only on the served model; the benchmark's numbers belong to a
 * different model and are kept out so a retrain of the ensemble cannot change
 * them. Both models are fitted unweighted and both thresholds are chosen out of
 * fold, so the comparison is between architectures rather than between a
 * prior-shifted model and a calibrated one.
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
 *   2. Its threshold belonged to another model, and then to rows the model
 *      had been fitted on. It was first F1-maximised on the *stack's*
 *      probabilities, then on this model's own predictions for a validation
 *      split that was a subset of its training rows. It is now chosen by
 *      TunedThresholdClassifierCV: F1 is scored on the held-out fold of a
 *      5-fold split of the training data, and the model is refitted on all
 *      training rows with the threshold fixed at {threshold:.4f}.
 *
 * This model is fitted WITHOUT `class_weight="balanced"`, and so is the
 * benchmark stack's meta-learner. Balanced weighting is equivalent to fitting on
 * a 50/50 dataset, so it returns probabilities calibrated to a prior the data
 * does not have: expected calibration error once measured 0.1506 with all ten
 * deciles over-predicting. Unweighted maximum likelihood is calibrated on the
 * training distribution by construction, and the class imbalance is handled in
 * the threshold instead. `scripts/evaluate.mjs` reports the current ECE.
 *
 * ── MEASURED PERFORMANCE OF THIS MODEL ──────────────────────────────────────
 *
 * These are this file's own numbers — the model that answers requests — not the
 * ensemble's. Earlier revisions printed the ensemble's here and labelled them as
 * if they belonged to the served model.
 *
 *   IN-SAMPLE     (train): AUC={train_metrics['auc']:.4f} | F1={train_metrics['f1']:.4f} | Acc={train_metrics['accuracy']:.4f}
 *   OUT-OF-SAMPLE (test) : AUC={test_metrics['auc']:.4f} | F1={test_metrics['f1']:.4f} | Acc={test_metrics['accuracy']:.4f}
 *   Brier (test)         : {test_metrics['brier']:.4f}   (0=perfect, 0.25=uninformative)
 *   PR-AUC (test)        : {test_metrics['avg_prec']:.4f}
 *   Precision / recall   : {test_metrics['precision']:.4f} / {test_metrics['recall']:.4f}  @ threshold {threshold:.4f}
 *   Train→test AUC gap   : {auc_gap:+.4f}
 *   Regularisation       : L2, C={best_C:.4f} (selected by Optuna on the training split, unweighted)
 *   Model hash (SHA-256) : {digest}
 *
 * `scripts/evaluate.mjs` reproduces these independently against a committed
 * holdout, through the compiled artefact, and fails the build if they regress.
 *
 * ── THE TENURE-EXTRAPOLATION PROBE, AND WHY IT READS ≈0.5 ───────────────────
 *
 * The probe's figure is in training-report.json (it is a stacked-ensemble
 * measurement, not a property of this file).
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
 * Attribution: wᵢ·(xᵢ − μᵢ)/σᵢ, in log-odds, relative to the training-mean
 *              customer (every standardised feature at 0, where z = INTERCEPT).
 *              Exact for a logistic regression. It says how far this
 *              customer's score moves from that baseline because of each
 *              feature; it is a correlational statement about the model, not a
 *              causal one about the customer.
 * Survival   : Kaplan-Meier median time-to-churn by contract × internet.
 *
 * Generated by train_model.py — do not edit manually, run python train_model.py
 */

import type {{ InputRecord, FeatureContribution, ValidationError }} from "./types";

// ── Model identity ─────────────────────────────────────────────────────────
//
// Recorded on every persisted prediction (`predictions.model_version`), which
// previously held NULL for every row: the column existed and nothing wrote it,
// so there was no way to tell which model produced a stored decision. For a
// service whose whole product is explainable decisions, "which model said this"
// is not an optional field.
//
// Derived from what the model *is* rather than from a date. It used to encode
// only the feature count and threshold, so a retrain that moved every weight
// and kept the threshold produced the same string. It now ends in the first 12
// hex digits of MODEL_HASH.
export const MODEL_VERSION = "{model_version}";

// SHA-256 over the canonical serialisation of (feature names, weights,
// intercept, means, stds, threshold) — see `model_hash` in train_model.py.
// `scripts/evaluate.mjs` recomputes it from `modelParameters()` and fails on a
// mismatch with this constant or with the holdout fixture's provenance.
export const MODEL_HASH = "{digest}";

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
'''

    weights_json   = json.dumps(weights)
    means_json     = json.dumps([round(m, 6) for m in means])
    stds_json      = json.dumps([round(s, 6) for s in stds])
    features_json  = json.dumps(feature_names)
    survival_json  = json.dumps(survival_table, indent=2)

    body = f'''
// ── Required input fields ──────────────────────────────────────────────────
export const REQUIRED_FIELDS = {json.dumps(REQUIRED_FIELDS)};

// ── Model parameters ──────────────────────────────────────────────────────
const THRESHOLD   = {threshold:.4f};
const INTERCEPT   = {intercept:.6f};
const FEATURE_NAMES: string[] = {features_json};
const WEIGHTS: number[]       = {weights_json};
const MEANS: number[]         = {means_json};
const STDS: number[]          = {stds_json};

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
  {{ median: number; p25: number; p75: number; n: number }}
> = {survival_json};

// ── Feature engineering (mirrors train_model.py Section 3) ────────────────
function engineerFeatures(fields: Record<string, number | string>): Record<string, number> {{
  const f = (k: string): number => toNumber(fields[k]);

  const tenure  = f("tenure");
  const monthly = f("MonthlyCharges");
  const total   = f("TotalCharges") || monthly;
  const senior  = f("SeniorCitizen");
  // Emitted from the data, not hardcoded: this is the same
  // `MonthlyCharges.max()` that Section 3 divides by, so the two cannot drift.
  const maxM    = {monthly_max};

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

  return {{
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
  }};
}}

// ── Input validation ──────────────────────────────────────────────────────
export function validateRecord(record: unknown, requiredFields: string[]): ValidationError | null {{
  if (record === null || typeof record !== "object" ||
      !("fields" in record) ||
      typeof (record as Record<string, unknown>).fields !== "object" ||
      (record as Record<string, unknown>).fields === null) {{
    return {{ error: "MISSING_FIELDS", missing: requiredFields }};
  }}
  const fields = (record as InputRecord).fields;
  const missing = requiredFields.filter(f => !(f in fields) || fields[f] === undefined || fields[f] === null);
  return missing.length > 0 ? {{ error: "MISSING_FIELDS", missing }} : null;
}}

// ── Predict (WHO + probability) ───────────────────────────────────────────
//
// `churnProbability` is P(churn | x), whichever label is returned.
//
// `confidence` is the same number, kept under its old name for backward
// compatibility: it is persisted in `predictions.confidence`, returned by every
// existing API response and averaged by `/status`, so redefining it would
// silently change the meaning of every stored row. It is NOT the probability of
// the predicted label — a "No Churn" answer with confidence 0.10 means a 10%
// chance of churn, i.e. 90% for the label. New callers should read
// `churnProbability`.
export function predict(
  record: InputRecord,
): {{ label: ChurnLabel; churnProbability: number; confidence: number }} {{
  const err = validateRecord(record, REQUIRED_FIELDS);
  if (err) throw new Error(`Validation error: missing fields [${{err.missing.join(", ")}}]`);

  const features = engineerFeatures(record.fields);

  // Logistic regression: z = intercept + Σ weight_i × (value_i − mean_i) / std_i
  let z = INTERCEPT;
  for (let i = 0; i < FEATURE_NAMES.length; i++) {{
    const val = features[FEATURE_NAMES[i]] ?? 0;
    const std = STDS[i] > 0 ? STDS[i] : 1;
    z += WEIGHTS[i] * (val - MEANS[i]) / std;
  }}

  const churnProba = 1 / (1 + Math.exp(-z));
  const label: ChurnLabel = churnProba >= THRESHOLD ? CHURN : NO_CHURN;
  const rounded = Math.round(churnProba * 10000) / 10000;
  return {{ label, churnProbability: rounded, confidence: rounded }};
}}

/**
 * The served parameters, exactly as held in this file.
 *
 * Exposed so `scripts/evaluate.mjs` can recompute MODEL_HASH from what actually
 * runs, rather than trusting the constant. Copies, so a caller cannot mutate
 * the model.
 */
export function modelParameters(): {{
  featureNames: string[];
  weights: number[];
  intercept: number;
  means: number[];
  stds: number[];
  threshold: number;
}} {{
  return {{
    featureNames: [...FEATURE_NAMES],
    weights: [...WEIGHTS],
    intercept: INTERCEPT,
    means: [...MEANS],
    stds: [...STDS],
    threshold: THRESHOLD,
  }};
}}

/** The decision threshold the shipped model uses. Exported so the evaluation
 * harness scores the confusion matrix at the threshold that actually runs,
 * rather than at an assumed 0.5. */
export function decisionThreshold(): number {{
  return THRESHOLD;
}}

/**
 * The churn probability alone, without the label.
 *
 * Exposed for the evaluation harness: AUC, PR-AUC and the Brier score are all
 * computed on the continuous score, and thresholding first throws away the
 * information they need. `predict` rounds to 4dp for the API response, which is
 * fine for display and lossy for ranking.
 */
export function churnProbability(record: InputRecord): number {{
  const features = engineerFeatures(record.fields);
  let z = INTERCEPT;
  for (let i = 0; i < FEATURE_NAMES.length; i++) {{
    const val = features[FEATURE_NAMES[i]] ?? 0;
    const std = STDS[i] > 0 ? STDS[i] : 1;
    z += (WEIGHTS[i] * (val - MEANS[i])) / std;
  }}
  return 1 / (1 + Math.exp(-z));
}}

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
export function missingFeatures(record: InputRecord): string[] {{
  const features = engineerFeatures(record.fields);
  return FEATURE_NAMES.filter((name) => !(name in features));
}}

/** The intercept, exposed so the attribution identity can be checked. */
export function modelIntercept(): number {{
  return INTERCEPT;
}}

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
export function allContributions(record: InputRecord): FeatureContribution[] {{
  const features = engineerFeatures(record.fields);
  const contributions: FeatureContribution[] = [];
  for (let i = 0; i < FEATURE_NAMES.length; i++) {{
    const val = features[FEATURE_NAMES[i]] ?? 0;
    const std = STDS[i] > 0 ? STDS[i] : 1;
    const shap = (WEIGHTS[i] * (val - MEANS[i])) / std;
    contributions.push({{
      feature: FEATURE_NAMES[i],
      impact: shap >= 0 ? "positive" : "negative",
      magnitude: Math.abs(shap),
    }});
  }}
  return contributions;
}}

// ── Explain (WHY — exact attribution for logistic regression) ─────────────
//
// Each magnitude is |wᵢ·(xᵢ − μᵢ)/σᵢ| in log-odds, measured against the
// training-mean customer (all standardised features at 0, z = INTERCEPT).
// "positive" means the feature moves this customer's score towards churn
// relative to that baseline. It describes what the model associates with
// churn in the training data; it does not show that changing the feature would
// change the customer's behaviour.
export const ATTRIBUTION_BASELINE = "training-mean customer, log-odds";

export function explain(record: InputRecord, _label: string): FeatureContribution[] {{
  const features = engineerFeatures(record.fields);
  const contributions: FeatureContribution[] = [];

  for (let i = 0; i < FEATURE_NAMES.length; i++) {{
    const val  = features[FEATURE_NAMES[i]] ?? 0;
    const std  = STDS[i] > 0 ? STDS[i] : 1;
    const shap = WEIGHTS[i] * (val - MEANS[i]) / std;
    if (Math.abs(shap) > 1e-4) {{
      contributions.push({{
        feature:   FEATURE_NAMES[i],
        impact:    shap >= 0 ? "positive" : "negative",
        magnitude: Math.round(Math.abs(shap) * 10000) / 10000,
      }});
    }}
  }}

  return contributions
    .sort((a, b) => b.magnitude - a.magnitude)
    .slice(0, 3);
}}

// ── Survival (WHEN — months until likely churn) ───────────────────────────
export function estimateTimeToChurn(
  record: InputRecord,
  churnProba: number
): {{ medianMonths: number; rangeMonths: [number, number]; confidence: string }} {{
  const contract = String(record.fields["Contract"] ?? "Month-to-month");
  const internet = String(record.fields["InternetService"] ?? "Fiber optic");
  const tenure   = Number(record.fields["tenure"] ?? 0);
  const key      = `${{contract}}|${{internet}}`;

  const entry = SURVIVAL_TABLE[key] ?? SURVIVAL_TABLE["_overall"];
  const remaining = Math.max(0, entry.median - tenure);
  const rangeMin  = Math.max(0, entry.p25 - tenure);
  const rangeMax  = Math.max(0, entry.p75 - tenure);

  // Adjust estimate by churn probability (higher prob → sooner)
  const urgencyFactor = churnProba >= 0.7 ? 0.5 : churnProba >= 0.5 ? 0.75 : 1.0;
  const adjustedMonths = Math.round(remaining * urgencyFactor);

  const confidence = churnProba >= 0.7 ? "high" : churnProba >= 0.4 ? "medium" : "low";

  return {{
    medianMonths: adjustedMonths,
    rangeMonths: [Math.round(rangeMin * urgencyFactor), Math.round(rangeMax * urgencyFactor)],
    confidence,
  }};
}}

// ── Recommend (WHAT to do) ────────────────────────────────────────────────
export function recommend(
  label: string,
  explanation: FeatureContribution[],
  fields?: Record<string, number | string>
): string {{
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
  if (label === "Churn") {{
    const advice = [
      ...new Set(top.map(f => churnAdvice(f, tenure, monthly, contract, internet)).filter(Boolean)),
    ].join(" ");
    return advice || "Consider a personalised retention offer for this customer.";
  }}
  const advice = [
    ...new Set(top.map(f => retentionAdvice(f, tenure, contract)).filter(Boolean)),
  ].join(" ");
  return advice || "Customer appears stable — continue standard engagement.";
}}

// ── Helpers ───────────────────────────────────────────────────────────────
function clamp(v: number, min: number, max: number): number {{
  return Math.min(Math.max(v, min), max);
}}

function toNumber(v: number | string | undefined): number {{
  if (v === undefined || v === null || v === "") return 0;
  const n = Number(v);
  return isNaN(n) ? 0 : n;
}}

// The wording below is deliberately associational. The attributions come from a
// model fitted to observational data, so "month-to-month customers churned more
// often" is supported and "a contract will reduce this customer's risk" is not:
// nobody has measured what an offer does. Suggestions are phrased as options to
// test, not as predicted effects.
function churnAdvice(f: string, tenure: number, monthly: number, contract: string, internet: string): string {{
  if (f.includes("contract_risk") || f.includes("Contract")) {{
    if (contract === "Month-to-month") return "Month-to-month contracts are associated with higher churn in the training data — consider offering a discounted annual or two-year contract.";
    return "";
  }}
  if (f.includes("log_tenure") || f.includes("loyalty") || f.includes("is_new")) {{
    if (tenure <= 3)  return "New customer with an elevated churn score — consider a dedicated success manager and prioritised onboarding.";
    if (tenure <= 12) return "Early-stage customer with an elevated churn score — consider a loyalty discount or service upgrade.";
    return "Elevated churn score for a long-tenure customer, which is unusual — consider a review by the retention team.";
  }}
  if (f.includes("monthly") || f.includes("charges") || f.includes("value_score")) {{
    if (monthly >= 80) return "High monthly charges are associated with higher churn in the training data — consider a price-lock or bundle discount.";
    return "Consider reviewing the pricing plan and testing a tailored discount.";
  }}
  if (f.includes("internet_risk") || f.includes("InternetService")) {{
    if (internet === "Fiber optic") return "Fibre optic customers churned more often in the training data — consider a speed upgrade, price lock, or premium SLA.";
    return "";
  }}
  if (f.includes("payment_risk") || f.includes("PaymentMethod") || f.includes("paperless_echeck")) {{
    return "Electronic-check payment is associated with higher churn in the training data — consider encouraging automatic payment.";
  }}
  if (f.includes("no_support") || f.includes("TechSupport") || f.includes("OnlineSecurity")) {{
    return "Customers without tech support or online security churned more often in the training data — consider offering a support and security bundle.";
  }}
  return "";
}}

function retentionAdvice(f: string, tenure: number, contract: string): string {{
  if (f.includes("contract_risk") || f.includes("Contract")) {{
    if (contract === "Two year")  return "Two-year contract in place — customer is well retained. Consider upsell opportunity.";
    if (contract === "One year")  return "Annual contract customer — approaching renewal window, proactively offer renewal incentive.";
    return "";
  }}
  if (f.includes("log_tenure") || f.includes("loyalty") || f.includes("is_loyal")) {{
    if (tenure >= 48) return "Long-tenured loyal customer — reward with a VIP loyalty benefit or referral programme.";
    if (tenure >= 12) return "Established customer — eligible for loyalty programme enrolment.";
    return "New customer — focus on onboarding quality and early engagement to build long-term retention.";
  }}
  if (f.includes("value_score") || f.includes("monthly") || f.includes("charges")) {{
    return "Good value customer — candidate for upsell to a higher-tier plan.";
  }}
  return "";
}}
'''

    full_source = header + body
    os.makedirs(os.path.dirname(ENGINE_TS_PATH), exist_ok=True)
    with open(ENGINE_TS_PATH, "w", encoding="utf-8") as fh:
        fh.write(full_source)

    size_kb = os.path.getsize(ENGINE_TS_PATH) / 1024
    print(f"  Written: {ENGINE_TS_PATH}  ({size_kb:.1f} KB)")
    print(f"  Features: {len(feature_names)}")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Model hash: {digest}")
    print(f"  engine.ts SHA-256: {hashlib.sha256(full_source.encode('utf-8')).hexdigest()}")
    return digest


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("\n" + "█" * 70)
    print("  TELCO CHURN TRAINING PIPELINE")
    print("  WHO | WHEN | WHY | WHAT")
    print("  Trains: stacked ensemble (XGBoost + LightGBM + RF + LR)")
    print("  Exports to engine.ts: a standalone logistic regression")
    print("█" * 70)

    df_raw   = load_data()
    df_clean = clean_data(df_raw)

    # Feature engineering
    #
    # NOTE: this runs on the full cleaned frame, and almost every feature is
    # row-local — logs, ratios, flags, one-hots — so they carry no cross-row
    # information. One does not: `value_score` divides by
    # `MonthlyCharges.max()`, a single order statistic that crosses the split.
    #
    # Its effect here is measurably zero. The divisor is 118.75 and the highest
    # MonthlyCharges anywhere in the 30% holdout is 116.80, so the maximising
    # row is in the training split and max(train) == max(full). It is still the
    # wrong pattern and it is named in the service README rather than hidden;
    # fixing it properly means engineering train and test separately, which
    # changes the split plumbing that scripts/export_holdout.py has to
    # reproduce exactly — a change worth making deliberately, not in passing.
    X, y, feature_cols = engineer_features(df_clean)

    # Tenure-band extrapolation probe. Not temporal robustness — this dataset has
    # no time axis. See the function's docstring.
    wf_result = walk_forward_validation(X, y, n_folds=6)

    # Stratified 70/30 split
    print("\n" + "=" * 70)
    print("STRATIFIED 70/30 TRAIN/TEST SPLIT")
    print("=" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    # No separate validation split. It used to be carved out of X_train, which
    # both models were then fitted on, so the thresholds tuned on it were
    # in-sample. Thresholds are now chosen out of fold inside X_train — see
    # tune_threshold().
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── Survival analysis (WHEN), fitted on the training rows only ───────────
    #
    # Moved to after the split, and this is a leakage fix rather than a tidy-up.
    #
    # It used to run on the full cleaned frame, so the median months-to-churn
    # figures exported to engine.ts were computed using holdout customers — and
    # unlike the `value_score` divisor above, this one feeds a *reported output*:
    # every `timeToChurn` in every API response came from this table. A caller
    # was being given an estimate partly derived from the very rows used to
    # claim the model generalises.
    #
    # `X_train.index` carries the original row labels through `train_test_split`,
    # so the cleaned frame can be subset to exactly the training customers.
    survival_table = fit_survival_model(df_clean.loc[X_train.index])
    # ── Training, with one threshold per model ────────────────────────────────
    #
    # Two thresholds, because there are two models and an operating point does
    # not transfer between them. Each is chosen out of fold by
    # TunedThresholdClassifierCV inside train_model(), and each model is then
    # refitted on all of X_train with its threshold fixed. Neither touches the
    # test set, so the holdout stays held out.
    clf, threshold, scaler, best_C, export_clf, export_threshold = train_model(
        X_train, y_train, X_test, y_test
    )

    # ── Head to head, on the same test set, through the same function ────────
    #
    # This is the comparison that decides which model ships, so it is made
    # properly: both models, the same held-out rows, the same `evaluate()` call,
    # each at its own F1-optimal threshold.
    #
    # It used to measure only the ensemble. The exported model's numbers came
    # later and from somewhere else entirely — scripts/evaluate.mjs, against the
    # committed holdout — so comparing them meant comparing two measurements
    # taken by different code, which is not a comparison anyone should rely on
    # to justify a modelling decision.
    stack_train_m, stack_test_m = full_evaluation(
        clf, scaler, X_train, y_train, X_test, y_test, threshold,
        name="stacked ensemble (benchmark, not served)",
    )
    export_train_m, export_test_m = full_evaluation(
        export_clf, scaler, X_train, y_train, X_test, y_test, export_threshold,
        name="logistic regression (SERVED, exported to engine.ts)",
    )

    print("\n" + "=" * 70)
    print("MODEL SELECTION — does the ensemble's complexity pay for itself?")
    print("=" * 70)
    print("  Same held-out rows, same metric code, each model at its own threshold.")
    print("")
    # Threshold-INDEPENDENT metrics decide this, and the others are reported.
    #
    # Counting wins across all seven would be the wrong test, because four of
    # them depend on where each model's threshold happens to sit. The two models
    # are at different operating points by construction — each threshold was
    # F1-maximised on its own validation predictions — so precision, recall,
    # accuracy and F1 describe a *choice* as much as a capability, and a model
    # can be made to win precision simply by thresholding higher.
    #
    # What cannot be moved by a threshold: ROC AUC and PR-AUC, which measure
    # ranking over all operating points, and the Brier score, which is a proper
    # scoring rule over the probabilities themselves. Those are the comparison.
    ranking = [
        ("ROC AUC", "auc", "higher"),
        ("PR-AUC", "avg_prec", "higher"),
        ("Brier (proper score)", "brier", "lower"),
    ]
    operating = [
        ("F1 @ own threshold", "f1", "higher"),
        ("Precision", "precision", "higher"),
        ("Recall", "recall", "higher"),
        ("Accuracy", "accuracy", "higher"),
    ]

    def winner_of(key: str, better: str) -> str:
        a, b = stack_test_m[key], export_test_m[key]
        if abs(a - b) < 1e-9:
            return "tie"
        return "logistic reg" if (b > a) == (better == "higher") else "ensemble"

    print(f"  {'Metric':<22} {'Ensemble':>12} {'Logistic reg':>14}   Better")
    print("  " + "-" * 64)
    print("  THRESHOLD-INDEPENDENT — these decide the comparison")
    for label, key, better in ranking:
        print(f"  {label:<22} {stack_test_m[key]:>12.4f} "
              f"{export_test_m[key]:>14.4f}   {winner_of(key, better)}")
    print("")
    print("  OPERATING POINT — reported, but each model is at its own threshold")
    for label, key, better in operating:
        print(f"  {label:<22} {stack_test_m[key]:>12.4f} "
              f"{export_test_m[key]:>14.4f}   {winner_of(key, better)}")
    print("  " + "-" * 64)
    print(f"  Train->test AUC gap    {stack_train_m['auc'] - stack_test_m['auc']:>12.4f} "
          f"{export_train_m['auc'] - export_test_m['auc']:>14.4f}   "
          f"{'logistic reg' if (export_train_m['auc'] - export_test_m['auc']) < (stack_train_m['auc'] - stack_test_m['auc']) else 'ensemble'}"
          "  (smaller is better)")
    print("")

    # ── Paired comparison on the same test rows ──────────────────────────────
    #
    # The point-estimate table above cannot say whether a gap is real. This
    # resamples the test rows once per iteration and scores both models on the
    # same resample, so the interval is for the difference itself.
    stack_test_proba = clf.predict_proba(scaler.transform(X_test))[:, 1]
    export_test_proba = export_clf.predict_proba(scaler.transform(X_test))[:, 1]
    paired = paired_bootstrap(y_test, stack_test_proba, export_test_proba)
    print(f"  Paired bootstrap ({paired['iterations']} resamples of {paired['rows']} test rows), "
          "ensemble minus logistic regression:")
    for key, label, better in (("auc", "ROC AUC", "higher"), ("brier", "Brier", "lower")):
        d = paired[key]
        low, high = d["ci95"]
        if low <= 0 <= high:
            verdict = "no detectable difference (CI includes 0)"
        elif (low > 0) == (better == "higher"):
            verdict = "ensemble better"
        else:
            verdict = "logistic regression better"
        d["verdict"] = verdict
        print(f"    Δ{label:<8} {d['delta']:+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  {verdict}")
    print("")
    print("  Both models are unweighted and both thresholds are chosen out of fold,")
    print("  so this compares architectures. Where the intervals include 0 the")
    print("  choice rests on exact attribution and zero serving cost, not accuracy.")

    # What the engine header reports: the SERVED model's own numbers.
    train_m, test_m = export_train_m, export_test_m

    # Export engine.ts (using export_clf for TypeScript compatibility)
    digest = export_engine_ts(
        export_clf=export_clf, scaler=scaler, feature_names=feature_cols,
        threshold=export_threshold, survival_table=survival_table,
        train_metrics=train_m, test_metrics=test_m,
        best_C=best_C,
        # The divisor `engineer_features` used for value_score. Computed on the
        # full cleaned frame, which is where it is computed above — see the
        # leakage note in the service README. Passed through so engine.ts cannot
        # hold a different constant from the one the weights were fitted with.
        monthly_max=float(df_clean["MonthlyCharges"].max()),
    )

    # ── training-report.json: the run metrics that are not the served model ──
    #
    # No timestamps or durations, so it is as reproducible as engine.ts.
    import sys

    import lightgbm, optuna, scipy, sklearn, xgboost  # noqa: E401 — versions only
    report = {
        "generatedBy": "train_model.py",
        "modelHash": digest,
        "data": {"url": DATA_URL, "sha256": DATA_SHA256, "rows": int(len(df_clean))},
        "split": {"testSize": 0.30, "randomState": RANDOM_STATE, "stratify": "Churn",
                  "trainRows": int(len(X_train)), "testRows": int(len(X_test))},
        "thresholdSelection": "TunedThresholdClassifierCV(scoring='f1', 5-fold stratified, "
                              "161-point grid 0.10-0.90, refit=True) on the training split",
        "searchBudget": {"trialsBase": TRIALS_BASE, "trialsMeta": TRIALS_META},
        "servedLogisticRegression": {"C": round(best_C, 6), "threshold": export_threshold,
                                     "train": export_train_m, "test": export_test_m},
        "benchmarkEnsemble": {"threshold": threshold, "train": stack_train_m, "test": stack_test_m},
        "pairedEnsembleMinusLogReg": paired,
        "tenureBandProbe": wf_result,
        "libraries": {
            "python": ".".join(map(str, sys.version_info[:3])),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__, "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__, "optuna": optuna.__version__,
        },
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    print(f"  Written: {REPORT_PATH}")

    print("\n" + "█" * 70)
    print("  PIPELINE COMPLETE")
    print("")
    print("  SERVED MODEL — logistic regression, exported to src/engine.ts:")
    print(f"    Out-of-sample AUC: {export_test_m['auc']:.4f} | PR-AUC: {export_test_m['avg_prec']:.4f}")
    print(f"    F1: {export_test_m['f1']:.4f} | precision: {export_test_m['precision']:.4f} "
          f"| recall: {export_test_m['recall']:.4f}  @ threshold {export_threshold:.4f}")
    print(f"    Brier: {export_test_m['brier']:.4f}")
    print("")
    print("  BENCHMARK — stacked ensemble, trained to test whether the extra")
    print("  complexity is worth serving. It is not kept or deployed:")
    print(f"    Out-of-sample AUC: {stack_test_m['auc']:.4f} | PR-AUC: {stack_test_m['avg_prec']:.4f}")
    print(f"    F1: {stack_test_m['f1']:.4f} | Brier: {stack_test_m['brier']:.4f}")
    print("")
    print(f"  Tenure-band extrapolation: AUC {wf_result['mean_auc']:.4f} ± {wf_result['std_auc']:.4f} "
          f"over {len(wf_result['folds'])} folds")
    print("    A robustness probe, not a backtest. See walk_forward_validation().")
    print("")
    print("  Verify the exported artefact independently:")
    print("    npm run build && npm run evaluate   (in ai-decision-system/)")
    print("")
    print(f"  Engine: {ENGINE_TS_PATH}")
    print("█" * 70 + "\n")


if __name__ == "__main__":
    main()
