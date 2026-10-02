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

Reproducibility caveat: the training data is fetched over the network from
DATA_URL, so a rerun is only as reproducible as that URL. The evaluation harness
in scripts/evaluate.mjs uses a committed fixture for this reason.

pip install: scikit-learn pandas numpy scipy xgboost lightgbm optuna
"""

# ── Imports ────────────────────────────────────────────────────────────────
import json
import math
import os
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
from sklearn.model_selection import StratifiedKFold, train_test_split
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
warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
REQUIRED_FIELDS = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
    "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
RANDOM_STATE = 42
ENGINE_TS_PATH = os.path.join(os.path.dirname(__file__), "src", "engine.ts")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(url: str = DATA_URL) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("SECTION 1 — DATA LOADING")
    print("=" * 70)
    print(f"  Fetching: {url}")
    df = pd.read_csv(url)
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
    df["TotalCharges"].fillna(df["MonthlyCharges"], inplace=True)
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

    fold_results = []
    for fold in range(n_folds):
        train_end = min_train + fold * fold_size
        test_start = train_end
        test_end = min(test_start + fold_size, n)

        if test_end <= test_start:
            break

        X_tr = X_sorted.iloc[:train_end]
        y_tr = y_sorted.iloc[:train_end]
        X_te = X_sorted.iloc[test_start:test_end]
        y_te = y_sorted.iloc[test_start:test_end]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Simple stacked ensemble for walk-forward (no HPO to save time)
        base_estimators = [
            ('xgb', xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, 
                                      random_state=RANDOM_STATE, eval_metric='logloss')),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                       random_state=RANDOM_STATE, verbose=-1)),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=5, 
                                          random_state=RANDOM_STATE, n_jobs=-1))
        ]
        meta_learner = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000,
                                          random_state=RANDOM_STATE, solver="lbfgs")
        
        clf = StackingClassifier(estimators=base_estimators, final_estimator=meta_learner,
                                 cv=3, n_jobs=-1)
        clf.fit(X_tr_s, y_tr)
        proba = clf.predict_proba(X_te_s)[:, 1]
        auc_score = roc_auc_score(y_te, proba) if y_te.nunique() > 1 else 0.5

        fold_results.append({
            "fold": fold + 1,
            "train_size": train_end,
            "test_size": test_end - test_start,
            "test_churn_rate": float(y_te.mean()),
            "auc": round(auc_score, 4),
        })
        print(f"  Fold {fold+1}: train={train_end:,} | test={test_end-test_start:,} "
              f"| churn={y_te.mean():.1%} | AUC={auc_score:.4f}")

    mean_auc = np.mean([r["auc"] for r in fold_results])
    std_auc  = np.std([r["auc"] for r in fold_results])
    print(f"\n  Tenure-band extrapolation AUC: {mean_auc:.4f} ± {std_auc:.4f}")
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
            'use_label_encoder': False
        }
        clf = xgb.XGBClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_xgb = optuna.create_study(direction='maximize', study_name='xgboost')
    study_xgb.optimize(objective_xgb, n_trials=30, show_progress_bar=False)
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
            'verbose': -1
        }
        clf = lgb.LGBMClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_lgb = optuna.create_study(direction='maximize', study_name='lightgbm')
    study_lgb.optimize(objective_lgb, n_trials=30, show_progress_bar=False)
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
            'n_jobs': -1
        }
        clf = RandomForestClassifier(**params)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_rf = optuna.create_study(direction='maximize', study_name='random_forest')
    study_rf.optimize(objective_rf, n_trials=30, show_progress_bar=False)
    best_rf_params = study_rf.best_params
    print(f"    Best Random Forest AUC: {study_rf.best_value:.4f}")
    print(f"    Best params: {best_rf_params}")

    # ── Optuna HPO for Meta-Learner (Logistic Regression) ────────────────────
    print("\n  [Meta] Optimizing Logistic Regression meta-learner with Optuna...")
    def objective_lr(trial):
        C = trial.suggest_float('C', 0.001, 10.0, log=True)
        clf = LogisticRegression(C=C, class_weight='balanced', max_iter=1000,
                                 random_state=RANDOM_STATE, solver='lbfgs')
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_idx, val_idx in skf.split(X_tr_s, y_train):
            clf.fit(X_tr_s[tr_idx], y_train.iloc[tr_idx])
            proba = clf.predict_proba(X_tr_s[val_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[val_idx], proba))
        return np.mean(aucs)

    study_lr = optuna.create_study(direction='maximize', study_name='logistic_regression')
    study_lr.optimize(objective_lr, n_trials=20, show_progress_bar=False)
    best_C = study_lr.best_params['C']
    print(f"    Best LR AUC: {study_lr.best_value:.4f}")
    print(f"    Best C: {best_C:.4f}")

    # ── Build Stacked Ensemble ────────────────────────────────────────────────
    print("\n  Building stacked ensemble with optimized hyperparameters...")
    base_estimators = [
        ('xgb', xgb.XGBClassifier(**best_xgb_params, random_state=RANDOM_STATE, 
                                  eval_metric='logloss', use_label_encoder=False)),
        ('lgb', lgb.LGBMClassifier(**best_lgb_params, random_state=RANDOM_STATE, verbose=-1)),
        ('rf', RandomForestClassifier(**best_rf_params, random_state=RANDOM_STATE, n_jobs=-1))
    ]
    
    meta_learner = LogisticRegression(C=best_C, class_weight='balanced', max_iter=1000,
                                      random_state=RANDOM_STATE, solver='lbfgs')
    
    final_clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=-1
    )
    
    print("  Training final stacked ensemble on full training set...")
    final_clf.fit(X_tr_s, y_train)
    
    # Extract meta-learner for export
    meta_clf = final_clf.final_estimator_
    
    print(f"\n  ✓ Stacked ensemble trained successfully")
    print(f"    Base models: XGBoost, LightGBM, Random Forest")
    print(f"    Meta-learner: Logistic Regression (C={best_C:.4f})")
    
    # Train a standalone logistic regression on features for TypeScript export
    # (The stacked ensemble is too complex to implement in TS, so we export a simpler model)
    print(f"\n  Training standalone Logistic Regression for TypeScript export...")
    export_clf = LogisticRegression(C=best_C, class_weight='balanced', max_iter=1000,
                                     random_state=RANDOM_STATE, solver='lbfgs')
    export_clf.fit(X_tr_s, y_train)
    print(f"  ✓ Export model trained (for engine.ts)")

    return final_clf, scaler, best_C, meta_clf, export_clf


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — THRESHOLD OPTIMISATION
# ══════════════════════════════════════════════════════════════════════════════

def optimise_threshold(y_val: pd.Series, proba_val: np.ndarray) -> float:
    print("\n" + "=" * 70)
    print("SECTION 7 — THRESHOLD OPTIMISATION (F1 on validation set)")
    print("=" * 70)

    best_f1, best_thresh = -1.0, 0.5
    for t in np.linspace(0.1, 0.9, 161):
        preds = (proba_val >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, float(t)

    print(f"  Optimal threshold: {best_thresh:.3f}  (F1={best_f1:.4f})")
    return best_thresh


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
    clf, scaler, X_train, y_train, X_test, y_test, threshold
) -> tuple[dict, dict]:
    print("\n" + "=" * 70)
    print("SECTION 8 — FULL EVALUATION")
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
    wf_result: dict,
    best_C: float,
    monthly_max: float,
) -> None:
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

    weights    = export_clf.coef_[0].tolist()
    intercept  = float(export_clf.intercept_[0])
    means      = scaler.mean_.tolist()
    stds       = scaler.scale_.tolist()

    auc_gap = train_metrics["auc"] - test_metrics["auc"]

    model_version = f"churn-logreg-{len(feature_names)}f-thr{threshold:.4f}"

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
 * So the served model is not the stack, and it is not the stack's meta-learner
 * either. It is a third model, and two things follow that matter more than the
 * naming:
 *
 *   1. Its accuracy was never measured. `full_evaluation` scores the *stack*,
 *      and those are the numbers in the next section and the only ones this
 *      repository ever published. The model that actually answers requests had
 *      no measured performance at all.
 *   2. Its threshold was tuned for a different model. {threshold:.4f} was chosen
 *      by maximising F1 over the *stack's* validation probabilities, then
 *      applied to this model's output. Two classifiers that rank similarly can
 *      still put their probability mass in different places, so an operating
 *      point transferred between them is an assumption, not a measurement.
 *
 * `scripts/evaluate.mjs` closes both gaps: it scores this file, at this
 * threshold, against a committed holdout set.
 *
 * ── MEASURED PERFORMANCE (of the trained stack) ─────────────────────────────
 *
 *   IN-SAMPLE     (train): AUC={train_metrics['auc']:.4f} | F1={train_metrics['f1']:.4f} | Acc={train_metrics['accuracy']:.4f}
 *   OUT-OF-SAMPLE (test) : AUC={test_metrics['auc']:.4f} | F1={test_metrics['f1']:.4f} | Acc={test_metrics['accuracy']:.4f}
 *   Brier (test)         : {test_metrics['brier']:.4f}   (0=perfect, 0.25=uninformative)
 *   PR-AUC (test)        : {test_metrics['avg_prec']:.4f}
 *   Train→test AUC gap   : {auc_gap:+.4f}
 *   Meta-learner         : L2 logistic regression, C={best_C:.4f}, threshold F1-optimised at {threshold:.4f}
 *
 * Every figure above describes the stack, not this file. They are kept because
 * they are real measurements of a real model and they bound what the feature
 * set supports — but they are not this model's score, and they were presented
 * as if they were. For the served model's own numbers, run `npm run evaluate`.
 *
 * ── THE TENURE-EXTRAPOLATION PROBE, AND WHY IT READS ≈0.5 ───────────────────
 *
 *   Tenure-band extrapolation: AUC={wf_result['mean_auc']:.4f} ± {wf_result['std_auc']:.4f} ({len(wf_result['folds'])} expanding folds)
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

import type {{ InputRecord, FeatureContribution, ValidationError }} from "./types";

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
export const MODEL_VERSION = "{model_version}";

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
const SURVIVAL_TABLE: Record<string, {{median: number; p25: number; p75: number}}> = {survival_json};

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

// ── Predict (WHO + confidence) ────────────────────────────────────────────
export function predict(record: InputRecord): {{ label: ChurnLabel; confidence: number }} {{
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
  return {{ label, confidence: Math.round(churnProba * 10000) / 10000 }};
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

// ── Explain (WHY — true SHAP for logistic regression) ─────────────────────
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

  if (label === "Churn") {{
    const advice = top.map(f => churnAdvice(f, tenure, monthly, contract, internet)).filter(Boolean).join(" ");
    return advice || "Consider a personalised retention offer for this customer.";
  }}
  const advice = top.map(f => retentionAdvice(f, tenure, contract)).filter(Boolean).join(" ");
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

function churnAdvice(f: string, tenure: number, monthly: number, contract: string, internet: string): string {{
  if (f.includes("contract_risk") || f.includes("Contract")) {{
    if (contract === "Month-to-month") return "Offer a discounted annual or two-year contract to significantly reduce churn risk.";
    return "";
  }}
  if (f.includes("log_tenure") || f.includes("loyalty") || f.includes("is_new")) {{
    if (tenure <= 3)  return "New customer at high risk — assign a dedicated success manager and prioritise onboarding.";
    if (tenure <= 12) return "Early-stage customer churning — offer a loyalty discount or service upgrade.";
    return "Unexpected churn for a long-tenure customer — escalate to retention team immediately.";
  }}
  if (f.includes("monthly") || f.includes("charges") || f.includes("value_score")) {{
    if (monthly >= 80) return "High monthly charges are a churn driver — offer a price-lock or bundle discount.";
    return "Review pricing plan and offer a tailored discount to improve perceived value.";
  }}
  if (f.includes("internet_risk") || f.includes("InternetService")) {{
    if (internet === "Fiber optic") return "Fibre optic customers churn more — offer a speed upgrade, price lock, or premium SLA.";
    return "";
  }}
  if (f.includes("payment_risk") || f.includes("PaymentMethod") || f.includes("paperless_echeck")) {{
    return "Encourage automatic payment setup to reduce friction and missed payments.";
  }}
  if (f.includes("no_support") || f.includes("TechSupport") || f.includes("OnlineSecurity")) {{
    return "Enrol customer in proactive tech support and security bundle to increase stickiness.";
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

    # Survival analysis (WHEN)
    survival_table = fit_survival_model(df_clean)

    # Feature engineering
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
    # Validation split from training for threshold optimisation
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_STATE, stratify=y_train
    )
    print(f"  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    # Train stacked ensemble (WHO)
    clf, scaler, best_C, meta_clf, export_clf = train_model(X_train, y_train, X_test, y_test)

    # Threshold optimisation
    val_proba = clf.predict_proba(scaler.transform(X_val))[:, 1]
    threshold = optimise_threshold(y_val, val_proba)

    # Full evaluation (in-sample + out-of-sample)
    train_m, test_m = full_evaluation(clf, scaler, X_train, y_train, X_test, y_test, threshold)

    # Export engine.ts (using export_clf for TypeScript compatibility)
    export_engine_ts(
        export_clf=export_clf, scaler=scaler, feature_names=feature_cols,
        threshold=threshold, survival_table=survival_table,
        train_metrics=train_m, test_metrics=test_m,
        wf_result=wf_result, best_C=best_C,
        # The divisor `engineer_features` used for value_score. Computed on the
        # full cleaned frame, which is where it is computed above — see the
        # leakage note in the service README. Passed through so engine.ts cannot
        # hold a different constant from the one the weights were fitted with.
        monthly_max=float(df_clean["MonthlyCharges"].max()),
    )

    print("\n" + "█" * 70)
    print("  PIPELINE COMPLETE")
    print("")
    print("  Metrics below are for the STACKED ENSEMBLE, which is measured here:")
    print(f"    In-sample     AUC: {train_m['auc']:.4f} | F1: {train_m['f1']:.4f}")
    print(f"    Out-of-sample AUC: {test_m['auc']:.4f} | F1: {test_m['f1']:.4f}")
    print(f"    Brier (test)     : {test_m['brier']:.4f}")
    print(f"    Tenure-band extrapolation AUC: {wf_result['mean_auc']:.4f} ± {wf_result['std_auc']:.4f}")
    print("")
    print("  The model EXPORTED to engine.ts is a standalone logistic regression")
    print("  and is NOT scored above. Measure it with:")
    print("    npm run build && npm run evaluate   (in ai-decision-system/)")
    print("")
    print(f"  Engine: {ENGINE_TS_PATH}")
    print("█" * 70 + "\n")


if __name__ == "__main__":
    main()
