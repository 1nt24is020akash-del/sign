"""Primary Random Forest classifier for 128-D ISL fingerspelling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np

from app.schemas.messages import ComponentStatus, ModelAvailability
from app.vision.normalisation import FINGERSPELLING_FEATURE_DIM


DEFAULT_ISL_ALPHABET = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


class FingerspellingPrimaryClassifier:
    """Loads trusted Joblib RandomForestClassifier without fabricating predictions."""

    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model = None
        self.classes: List[str] = []
        self.status = ModelAvailability.UNAVAILABLE
        self.detail = "Primary Random Forest fingerspelling weights not loaded."
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            self.model = None
            self.classes = []
            self.status = ModelAvailability.UNAVAILABLE
            self.detail = (
                f"Primary Random Forest artifact missing at {self.model_path}. "
                "Train on RealSign ISL 128-D features via ml/fingerspelling/train.py."
            )
            return

        try:
            loaded = joblib.load(self.model_path)
            if isinstance(loaded, dict) and "model" in loaded:
                estimator = loaded["model"]
                classes = [str(c) for c in loaded.get("classes", getattr(estimator, "classes_", []))]
            else:
                estimator = loaded
                classes = [str(c) for c in getattr(estimator, "classes_", [])]

            n_features = getattr(estimator, "n_features_in_", FINGERSPELLING_FEATURE_DIM)
            if int(n_features) != FINGERSPELLING_FEATURE_DIM:
                raise ValueError(
                    f"Incompatible feature count {n_features}; expected {FINGERSPELLING_FEATURE_DIM}."
                )
            if not hasattr(estimator, "predict_proba"):
                raise ValueError("Loaded primary classifier does not implement predict_proba.")
            # Avoid joblib parallel thread-pool overhead on single-frame real-time inference
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = 1

            if not classes and self.metadata_path.exists():
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                classes = [str(c) for c in meta.get("classes", DEFAULT_ISL_ALPHABET)]

            self.model = estimator
            self.classes = classes or DEFAULT_ISL_ALPHABET
            self.status = ModelAvailability.READY
            self.detail = f"Loaded primary Random Forest ({len(self.classes)} classes)."
        except Exception as exc:
            self.model = None
            self.classes = []
            self.status = ModelAvailability.ERROR
            self.detail = f"Failed to load primary Random Forest classifier: {exc}"

    def predict_proba_dict(self, features: np.ndarray) -> Optional[Dict[str, float]]:
        """Return class -> probability mapping for one 128-D feature vector."""
        if self.model is None or self.status != ModelAvailability.READY:
            return None
        vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != FINGERSPELLING_FEATURE_DIM:
            raise ValueError(
                f"Expected {FINGERSPELLING_FEATURE_DIM} features, got {vec.shape[1]}."
            )
        probs = self.model.predict_proba(vec)[0]
        return {cls: float(p) for cls, p in zip(self.classes, probs)}

    def get_component_status(self) -> ComponentStatus:
        return ComponentStatus(
            status=self.status,
            detail=self.detail,
            artifact_path=str(self.model_path),
            loaded_count=len(self.classes),
            expected_count=26,
            metadata={
                "architecture": "RandomForest(n_estimators=300, class_weight='balanced')",
                "feature_dim": FINGERSPELLING_FEATURE_DIM,
                "classes": self.classes,
            },
        )
