"""Reproducible fingerspelling evaluation comparing primary RF vs adaptive specialists."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.recognition.fingerspelling.classifier import FingerspellingPrimaryClassifier  # noqa: E402
from app.recognition.fingerspelling.specialist_router import AdaptiveSpecialistRouter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fingerspelling primary and adaptive specialist models.")
    parser.add_argument("--data-npz", type=Path, required=True)
    parser.add_argument("--rf-path", type=Path, default=PROJECT_ROOT / "models/fingerspelling/rf_primary.joblib")
    parser.add_argument("--specialists-dir", type=Path, default=PROJECT_ROOT / "models/fingerspelling/specialists")
    parser.add_argument("--meta-path", type=Path, default=PROJECT_ROOT / "models/metadata/fingerspelling_metadata.json")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "models/metadata/fingerspelling_eval.json")
    args = parser.parse_args()

    primary = FingerspellingPrimaryClassifier(args.rf_path, args.meta_path)
    if primary.status.value != "ready":
        raise RuntimeError(primary.detail)
    router = AdaptiveSpecialistRouter(args.specialists_dir, args.meta_path)

    data = np.load(args.data_npz, allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]
    failed_detections = int(data["failed_detections"]) if "failed_detections" in data else 0
    total_images = int(data["total_images"]) if "total_images" in data else len(y_test)

    all_probs = primary.model.predict_proba(X_test)
    primary_preds = []
    adaptive_preds = []
    routed_count = 0
    for vec, probs_row in zip(X_test, all_probs):
        probs = {cls: float(p) for cls, p in zip(primary.classes, probs_row)}
        primary_preds.append(max(probs.items(), key=lambda x: x[1])[0])
        routed = router.refine(vec, probs)
        adaptive_preds.append(routed.letter)
        if routed.routed_specialist:
            routed_count += 1

    labels = sorted(set(y_test.tolist()) | set(primary.classes))

    def _metrics(y_true, y_pred):
        acc = float(accuracy_score(y_true, y_pred))
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        return {
            "accuracy": round(acc, 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
        }

    detection_rate = 1.0 - (failed_detections / max(1, total_images))
    primary_m = _metrics(y_test, primary_preds)
    adaptive_m = _metrics(y_test, adaptive_preds)

    report = {
        "test_samples": int(len(y_test)),
        "detection_rate": round(detection_rate, 4),
        "primary_only": primary_m,
        "adaptive_routed": adaptive_m,
        "end_to_end_effective_accuracy": round(adaptive_m["accuracy"] * detection_rate, 4),
        "routed_samples": routed_count,
        "specialist_status": router.status.value,
        "missing_specialists": router.missing_specialists,
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, adaptive_preds, labels=labels).tolist(),
        "per_class": classification_report(
            y_test, adaptive_preds, output_dict=True, zero_division=0
        ),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"confusion_matrix", "per_class"}}, indent=2))


if __name__ == "__main__":
    main()
