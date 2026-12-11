"""Train primary Random Forest classifier (300 trees, balanced weights) on 128-D RealSign ISL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.recognition.fingerspelling.specialist_router import DEFAULT_SPECIALIST_GROUPS  # noqa: E402
from app.vision.normalisation import FINGERSPELLING_FEATURE_DIM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train primary Random Forest fingerspelling model.")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, default=PROJECT_ROOT / "models/fingerspelling/rf_primary.joblib")
    parser.add_argument("--output-meta", type=Path, default=PROJECT_ROOT / "models/metadata/fingerspelling_metadata.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(args.data_npz, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    if X_train.shape[1] != FINGERSPELLING_FEATURE_DIM:
        raise ValueError(f"Expected {FINGERSPELLING_FEATURE_DIM}-D features, got {X_train.shape[1]}")

    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    val_preds = clf.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"model": clf, "classes": clf.classes_.tolist(), "feature_dim": FINGERSPELLING_FEATURE_DIM},
        args.output_model,
    )
    metadata = {
        "feature_dim": FINGERSPELLING_FEATURE_DIM,
        "classes": clf.classes_.tolist(),
        "specialist_groups": DEFAULT_SPECIALIST_GROUPS,
        "validation_accuracy": round(val_acc, 4),
        "validation_macro_f1": round(val_f1, 4),
    }
    args.output_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved primary RF to {args.output_model} (val_acc={val_acc:.4f}, val_f1={val_f1:.4f})")


if __name__ == "__main__":
    main()
