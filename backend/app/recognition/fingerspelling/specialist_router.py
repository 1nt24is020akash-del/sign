"""Adaptive specialist RF/SVM classifier routing for ambiguous ISL letters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from app.schemas.messages import ComponentStatus, ModelAvailability
from app.vision.normalisation import FINGERSPELLING_FEATURE_DIM

# Evidence-derived 7 specialist ambiguity groups from RealSign ISL validation confusion matrix
DEFAULT_SPECIALIST_GROUPS: Dict[str, List[str]] = {
    "specialist_1_bpz": ["B", "P", "Z"],
    "specialist_2_nqs": ["N", "Q", "S"],
    "specialist_3_ip": ["I", "P"],
    "specialist_4_ejl": ["E", "J", "L"],
    "specialist_5_uvwy": ["U", "V", "W", "Y"],
    "specialist_6_fjtx": ["F", "J", "T", "X"],
    "specialist_7_hmny": ["H", "M", "N", "Y"],
}


@dataclass
class SpecialistModel:
    name: str
    classes: List[str]
    estimator: object


@dataclass
class RoutedPrediction:
    letter: str
    confidence: float
    probabilities: Dict[str, float]
    routed_specialist: Optional[str]
    top_candidates: List[Tuple[str, float]]


class AdaptiveSpecialistRouter:
    """Loads up to 7 RF/SVM specialist classifiers and refines ambiguous predictions."""

    def __init__(
        self,
        specialists_dir: Path,
        metadata_path: Path,
        ambiguity_confidence_trigger: float = 0.85,
        margin_trigger: float = 0.25,
    ) -> None:
        self.specialists_dir = specialists_dir
        self.metadata_path = metadata_path
        self.ambiguity_confidence_trigger = ambiguity_confidence_trigger
        self.margin_trigger = margin_trigger
        self.expected_groups: Dict[str, List[str]] = dict(DEFAULT_SPECIALIST_GROUPS)
        self.specialists: Dict[str, SpecialistModel] = {}
        self.missing_specialists: List[str] = []
        self.status = ModelAvailability.UNAVAILABLE
        self.detail = "No specialist classifiers loaded."
        self.load()

    def load(self) -> None:
        self.specialists = {}
        self.missing_specialists = []

        if self.metadata_path.exists():
            try:
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                groups = meta.get("specialist_groups")
                if isinstance(groups, dict) and groups:
                    self.expected_groups = {
                        str(k): [str(c) for c in v] for k, v in groups.items()
                    }
            except Exception:
                pass

        for group_name, default_classes in self.expected_groups.items():
            artifact_path = self.specialists_dir / f"{group_name}.joblib"
            if not artifact_path.exists():
                self.missing_specialists.append(group_name)
                continue
            try:
                loaded = joblib.load(artifact_path)
                if isinstance(loaded, dict) and "model" in loaded:
                    estimator = loaded["model"]
                    classes = [
                        str(c)
                        for c in loaded.get(
                            "classes", getattr(estimator, "classes_", default_classes)
                        )
                    ]
                else:
                    estimator = loaded
                    classes = [
                        str(c) for c in getattr(estimator, "classes_", default_classes)
                    ]

                n_features = getattr(estimator, "n_features_in_", FINGERSPELLING_FEATURE_DIM)
                if int(n_features) != FINGERSPELLING_FEATURE_DIM:
                    raise ValueError(
                        f"Specialist {group_name} expects {n_features} features, need {FINGERSPELLING_FEATURE_DIM}."
                    )
                if not hasattr(estimator, "predict_proba"):
                    raise ValueError(
                        f"Specialist {group_name} does not expose predict_proba."
                    )
                self.specialists[group_name] = SpecialistModel(
                    name=group_name, classes=classes, estimator=estimator
                )
            except Exception:
                self.missing_specialists.append(group_name)

        expected_count = len(self.expected_groups)
        loaded_count = len(self.specialists)
        if loaded_count == expected_count and expected_count > 0:
            self.status = ModelAvailability.READY
            self.detail = f"All {loaded_count}/{expected_count} specialist classifiers loaded."
        elif loaded_count > 0:
            self.status = ModelAvailability.DEGRADED
            self.detail = (
                f"Loaded {loaded_count}/{expected_count} specialists; "
                f"missing: {', '.join(self.missing_specialists)}."
            )
        else:
            self.status = ModelAvailability.UNAVAILABLE
            self.detail = (
                f"0/{expected_count} specialist classifiers found in {self.specialists_dir}."
            )

    def _find_matching_specialist(
        self, top_classes: List[str]
    ) -> Optional[SpecialistModel]:
        if not top_classes:
            return None
        # Prefer a specialist covering both top-1 and top-2 confused candidates
        if len(top_classes) >= 2:
            for spec in self.specialists.values():
                if top_classes[0] in spec.classes and top_classes[1] in spec.classes:
                    return spec
        for spec in self.specialists.values():
            if top_classes[0] in spec.classes:
                return spec
        return None

    def refine(
        self,
        features: np.ndarray,
        primary_probs: Dict[str, float],
    ) -> RoutedPrediction:
        """Apply specialist routing when top predictions are ambiguous and a specialist is loaded."""
        ranked = sorted(primary_probs.items(), key=lambda item: item[1], reverse=True)
        top_letter, top_conf = ranked[0]
        second_conf = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_conf - second_conf

        should_route = (
            top_conf < self.ambiguity_confidence_trigger or margin < self.margin_trigger
        )
        specialist = (
            self._find_matching_specialist([c for c, _ in ranked[:2]])
            if should_route
            else None
        )

        if specialist is None:
            return RoutedPrediction(
                letter=top_letter,
                confidence=round(float(top_conf), 4),
                probabilities=primary_probs,
                routed_specialist=None,
                top_candidates=[(c, round(float(p), 4)) for c, p in ranked[:3]],
            )

        vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
        spec_probs_arr = specialist.estimator.predict_proba(vec)[0]
        spec_probs = {
            cls: float(p) for cls, p in zip(specialist.classes, spec_probs_arr)
        }

        # Redistribute primary mass assigned to the specialist group proportionally
        group_mass = sum(primary_probs.get(c, 0.0) for c in specialist.classes)
        group_mass = max(group_mass, top_conf)
        merged = dict(primary_probs)
        for cls in specialist.classes:
            merged[cls] = 0.65 * (spec_probs.get(cls, 0.0) * group_mass) + 0.35 * primary_probs.get(cls, 0.0)

        total = sum(merged.values())
        if total > 0:
            merged = {k: v / total for k, v in merged.items()}

        new_ranked = sorted(merged.items(), key=lambda item: item[1], reverse=True)
        best_letter, best_conf = new_ranked[0]
        return RoutedPrediction(
            letter=best_letter,
            confidence=round(float(best_conf), 4),
            probabilities=merged,
            routed_specialist=specialist.name,
            top_candidates=[(c, round(float(p), 4)) for c, p in new_ranked[:3]],
        )

    def get_component_status(self) -> ComponentStatus:
        return ComponentStatus(
            status=self.status,
            detail=self.detail,
            artifact_path=str(self.specialists_dir),
            loaded_count=len(self.specialists),
            expected_count=len(self.expected_groups),
            missing_items=self.missing_specialists,
            metadata={
                "loaded_specialists": sorted(self.specialists.keys()),
                "groups": self.expected_groups,
            },
        )
