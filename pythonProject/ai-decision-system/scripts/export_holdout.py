"""
export_holdout.py — write the committed evaluation fixture.

    cd ai-decision-system
    python scripts/export_holdout.py

Produces tests/fixtures/holdout.json: every row of the 30% test split, with its
raw input fields and its true label. scripts/evaluate.mjs scores src/engine.ts
against it.

── WHY THIS SCRIPT EXISTS RATHER THAN A HAND-WRITTEN FIXTURE ─────────────────

Two reasons, and both are about the fixture being trustworthy rather than
convenient.

First, labels. A fixture with invented labels measures nothing. These rows carry
the actual Churn values from the IBM dataset.

Second, and less obvious: a holdout set is only a holdout set if the model never
saw it. That is not a property you can eyeball — it depends on reproducing the
exact split, so this script imports load_data, clean_data and engineer_features
from train_model and calls train_test_split with the identical arguments
(test_size=0.30, random_state=42, stratify=y) rather than reimplementing any of
it. If train_model's cleaning changes, this changes with it. A reimplementation
would drift, and the failure mode of that drift is silent: you would be
reporting training accuracy as holdout accuracy, which is exactly the class of
claim this repository is being cleaned of.

── WHY THE FIXTURE IS COMMITTED ──────────────────────────────────────────────

train_model.py fetches its data over the network from a GitHub raw URL. That
makes every number it prints contingent on a URL staying up and staying
identical, which is not a property to hang a CI gate on. Committing the holdout
makes `npm run evaluate` hermetic, deterministic and reviewable in a diff.

Requires the locked requirements.txt (make-fixture.ps1 installs it with
--require-hashes). Needs network access once, to fetch the pinned source CSV.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, SERVICE_ROOT)

# Imported, not copied — see the docstring. train_model guards its pipeline
# behind `if __name__ == "__main__"`, so importing it is cheap and side-effect
# free apart from the warning filter it installs at module scope (pandas
# ChainedAssignmentError becomes an error).
from train_model import (  # noqa: E402
    DATA_SHA256,
    DATA_URL,
    RANDOM_STATE,
    REQUIRED_FIELDS,
    clean_data,
    engineer_features,
    load_data,
)

FIXTURE_PATH = os.path.join(SERVICE_ROOT, "tests", "fixtures", "holdout.json")

# Must match src/engine.ts. Asserted by scripts/evaluate.mjs, which refuses to
# score a fixture exported for a different model — because after a retrain the
# split may differ and these rows may no longer be held out.
TEST_SIZE = 0.30


def read_engine_constant(name: str) -> str:
    """Pull an exported string constant out of the generated engine.

    Parsed rather than imported because engine.ts is TypeScript. Only used for
    provenance, so a regex-free split is adequate and a miss is not fatal.
    """
    engine_path = os.path.join(SERVICE_ROOT, "src", "engine.ts")
    needle = f'export const {name} = "'
    try:
        with open(engine_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(needle):
                    return line[len(needle) :].split('"', 1)[0]
    except OSError:
        pass
    return ""


def main() -> None:
    print("=" * 70)
    print("EXPORT HOLDOUT FIXTURE")
    print("=" * 70)

    raw = load_data()

    # customerID survives only here: clean_data drops it. Captured before
    # cleaning so each case has a stable, human-recognisable id to report
    # against, and so a reviewer can trace any row back to the source CSV.
    ids = (
        raw["customerID"].astype(str).tolist()
        if "customerID" in raw.columns
        else [f"row-{i}" for i in range(len(raw))]
    )

    # Hash the source so the fixture records exactly which bytes produced it. If
    # the upstream CSV is ever edited in place, the mismatch is visible instead
    # of being absorbed silently into "the numbers moved a bit".
    source_sha = hashlib.sha256(
        raw.to_csv(index=False).encode("utf-8")
    ).hexdigest()

    cleaned = clean_data(raw)
    X, y, feature_cols = engineer_features(cleaned)

    # Identical arguments to train_model.main(). Positional order matters: the
    # split is deterministic given (shape, random_state, stratify), so any
    # divergence here silently turns training rows into "holdout" rows.
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("\n" + "=" * 70)
    print("BUILDING FIXTURE")
    print("=" * 70)
    print(f"  Holdout rows: {len(X_test):,} of {len(X):,} ({TEST_SIZE:.0%} split)")

    cases = []
    for position in X_test.index:
        # Raw values, not engineered ones: the fixture must exercise the
        # TypeScript feature engineering, not bypass it. Feeding engineered
        # vectors straight in would have hidden the log_monthly bug entirely —
        # that feature was missing from the TS engineering step while being
        # present in Python's, so a fixture of engineered vectors would have
        # scored a model nobody serves.
        source_row = raw.loc[position]
        fields: dict[str, object] = {}
        for field in REQUIRED_FIELDS:
            value = source_row[field]
            if field == "TotalCharges":
                # Blank in 11 rows. clean_data imputes with MonthlyCharges, so
                # the fixture must do the same or those rows would disagree with
                # what the model was trained on.
                numeric = pd.to_numeric(value, errors="coerce")
                value = (
                    float(source_row["MonthlyCharges"])
                    if pd.isna(numeric)
                    else float(numeric)
                )
            elif field in ("tenure", "SeniorCitizen"):
                value = int(value)
            elif field == "MonthlyCharges":
                value = float(value)
            else:
                value = str(value)
            fields[field] = value

        cases.append(
            {
                "id": str(ids[position]),
                "fields": fields,
                # The engine's own vocabulary, so evaluate.mjs can compare
                # against predict() output without a translation table — the
                # translation tables are what produced three spellings of
                # "churn" in this codebase in the first place.
                "label": "Churn" if int(y_test.loc[position]) == 1 else "No Churn",
                "churned": int(y_test.loc[position]),
            }
        )

    base_rate = sum(case["churned"] for case in cases) / len(cases)

    fixture = {
        "provenance": {
            "generatedBy": "scripts/export_holdout.py",
            "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sourceUrl": DATA_URL,
            "sourceSha256": source_sha,
            "sourceRows": int(len(raw)),
            "rowsAfterCleaning": int(len(cleaned)),
            "featureCount": len(feature_cols),
            "split": {
                "function": "sklearn.model_selection.train_test_split",
                "testSize": TEST_SIZE,
                "randomState": RANDOM_STATE,
                "stratify": "Churn",
            },
            "holdoutRows": len(cases),
            "baseRate": round(base_rate, 6),
            # The CSV file's own digest, verified by load_data before use.
            "sourceFileSha256": DATA_SHA256,
            "modelVersion": read_engine_constant("MODEL_VERSION"),
            # The model's identity. scripts/evaluate.mjs refuses to score this
            # fixture against an engine whose recomputed hash differs.
            "modelHash": read_engine_constant("MODEL_HASH"),
            "note": (
                "Every row of the 30% stratified test split — not a sample, so "
                "there is no sampling parameter to justify. Labels are the "
                "dataset's own Churn values. Re-run this script after any "
                "retrain: a new split can move rows from test into train, and a "
                "stale fixture would report training performance as holdout "
                "performance."
            ),
        },
        "cases": cases,
    }

    os.makedirs(os.path.dirname(FIXTURE_PATH), exist_ok=True)
    with open(FIXTURE_PATH, "w", encoding="utf-8") as handle:
        json.dump(fixture, handle, indent=1)
        handle.write("\n")

    size_kb = os.path.getsize(FIXTURE_PATH) / 1024
    print(f"  Churn base rate: {base_rate:.4f}")
    print(f"  Model version:   {fixture['provenance']['modelVersion'] or '(unread)'}")
    print(f"  Model hash:      {fixture['provenance']['modelHash'] or '(unread)'}")
    print(f"  Written: {FIXTURE_PATH} ({size_kb:.0f} KB)")
    print("\nNext: npm run build && npm run evaluate")


if __name__ == "__main__":
    main()
