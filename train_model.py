"""
Train stroke outcome predictor on fused clinical + CT embeddings.

Targets:
  - final_infarct_volume_ml  (regression)
  - mrs_3_months             (classification: good outcome mRS <= 2)

Usage:
    python train_model.py --target final_infarct_volume_ml
    python train_model.py --target mrs_3_months
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import FUSED_CSV, MODEL_DIR, RANDOM_SEED, TARGET, TEST_SIZE


CLINICAL_COLS = [
    "Center", "Age",
    "Atrial fibrillation", "Hypertension", "Diabetes", "Hyperlipidemia",
    "Anticoagulation", "Lipid lowering drugs", "PAIs",
    "Glucose", "Leucocytes", "CRP", "INR",
    "Wake-up", "Referral",
    "NIHSS at admission", "mRS at admission", "mRS premorbid",
    "sex_encoded",
    "Onset to door_min", "Door to imaging_min",
    # Deliberately excluded: tici_encoded, Door to groin_min, Door to recanalization_min.
    # These are measured during/after the endovascular procedure -- tici_encoded in
    # particular is the recanalization grade, close to a proxy for whether treatment
    # succeeded, and correlates heavily with mRS 3-month outcome almost by definition.
    # Including them for an admission-time (pre-treatment) prediction model is data
    # leakage: the model would be predicting outcome partly from information about
    # how the outcome-determining treatment went.
]


def _get_feature_columns(df: pd.DataFrame, modality: str) -> list[str]:
    """Select feature columns based on modality choice."""
    if modality == "clinical":
        return [c for c in CLINICAL_COLS if c in df.columns]
    if modality == "ct":
        return [c for c in df.columns if c.startswith("ct_emb_")]
    # multimodal
    clin = [c for c in CLINICAL_COLS if c in df.columns]
    ct = [c for c in df.columns if c.startswith("ct_emb_")]
    return clin + ct


def _prepare_target(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Filter rows with valid target and prepare y array."""
    if target == "mrs_3_months":
        col = "mRS 3 months"
        mask = df[col].notna()
        sub = df[mask].copy()
        # Binary: good outcome (mRS 0-2) vs poor (3-6)
        y = (sub[col].astype(float) <= 2).astype(int).values
        return sub, y

    if target == "final_infarct_volume_ml":
        mask = df["final_infarct_volume_ml"].notna()
        sub = df[mask].copy()
        y = sub["final_infarct_volume_ml"].astype(float).values
        return sub, y

    raise ValueError(f"Unknown target: {target}")


def train(
    csv_path: Path = FUSED_CSV,
    target: str = TARGET,
    modality: str = "multimodal",
) -> dict:
    """Train and evaluate model, save artifacts."""
    df = pd.read_csv(csv_path)
    sub, y = _prepare_target(df, target)

    feature_cols = _get_feature_columns(sub, modality)
    X = sub[feature_cols].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    is_classification = target == "mrs_3_months"

    if is_classification:
        model = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=RANDOM_SEED
        )
    else:
        model = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=RANDOM_SEED
        )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics: dict = {"target": target, "modality": modality, "n_train": len(y_train), "n_test": len(y_test)}

    if is_classification:
        metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
        metrics["report"] = classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["poor (3-6)", "good (0-2)"],
            zero_division=0, output_dict=True,
        )
        print(f"\n=== mRS 3-month outcome (good=0-2) | {modality} ===")
        print(f"Accuracy: {metrics['accuracy']:.3f}")
        print(classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["poor (3-6)", "good (0-2)"],
            zero_division=0,
        ))
    else:
        metrics["mae"] = float(mean_absolute_error(y_test, y_pred))
        metrics["r2"] = float(r2_score(y_test, y_pred))
        print(f"\n=== Final infarct volume (mL) | {modality} ===")
        print(f"MAE:  {metrics['mae']:.2f} mL")
        print(f"R2:   {metrics['r2']:.3f}")

    # Save
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{target}_{modality}"
    joblib.dump(pipeline, MODEL_DIR / f"{tag}.joblib")
    with open(MODEL_DIR / f"{tag}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved -> {MODEL_DIR / f'{tag}.joblib'}")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=FUSED_CSV)
    parser.add_argument("--target", default=TARGET, choices=["final_infarct_volume_ml", "mrs_3_months"])
    parser.add_argument("--modality", default="multimodal", choices=["clinical", "ct", "multimodal"])
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(
            f"{args.csv} not found. Run `python build_dataset.py` first."
        )

    train(csv_path=args.csv, target=args.target, modality=args.modality)


if __name__ == "__main__":
    main()
