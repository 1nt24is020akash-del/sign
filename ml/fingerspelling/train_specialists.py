"""Train the 7 adaptive specialist RF/SVM classifiers for ambiguous ISL letter groups."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.recognition.fingerspelling.specialist_router import DEFAULT_SPECIALIST_GROUPS  # noqa: E402
from app.vision.normalisation import FINGERSPELLING_FEATURE_DIM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 7 specialist RF/SVM classifiers.")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models/fingerspelling/specialists")
    parser.add_argument("--classifier-type", choices=["rf", "svm"], default="svm")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(args.data_npz, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for group_name, target_classes in DEFAULT_SPECIALIST_GROUPS.items():
        train_mask = np.isin(y_train, target_classes)
        val_mask = np.isin(y_val, target_classes)
        if not np.any(train_mask) or len(np.unique(y_train[train_mask])) < 2:
            print(f"Skipping {group_name}: insufficient classes in training split.")
            continue

        if args.classifier_type == "svm":
            model = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, class_weight="balanced", random_state=args.seed),
            )
        else:
            model = RandomForestClassifier(
                n_estimators=250, class_weight="balanced", random_state=args.seed, n_jobs=-1
            )

        model.fit(X_train[train_mask], y_train[train_mask])
        val_acc = None
        if np.any(val_mask):
            val_acc = round(float(accuracy_score(y_val[val_mask], model.predict(X_val[val_mask]))), 4)

        out_path = args.output_dir / f"{group_name}.joblib"
        classes = (
            model.classes_.tolist()
            if hasattr(model, "classes_")
            else model[-1].classes_.tolist()
        )
        joblib.dump(
            {"model": model, "classes": classes, "feature_dim": FINGERSPELLING_FEATURE_DIM},
            out_path,
        )
        summary[group_name] = {"classes": classes, "val_accuracy": val_acc, "type": args.classifier_type}
        print(f"Trained {group_name} ({classes}) -> val_acc={val_acc}")

    (args.output_dir / "specialists_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    meta_path = PROJECT_ROOT / "models/metadata/fingerspelling_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["specialist_groups"] = DEFAULT_SPECIALIST_GROUPS
        meta["specialist_type"] = args.classifier_type
        meta["specialists_summary"] = summary
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
