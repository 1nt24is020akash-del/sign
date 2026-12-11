"""Model manifest loading and startup status inspection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from app.recognition.continuous.inference import ContinuousRecognizer
from app.recognition.fingerspelling.classifier import FingerspellingPrimaryClassifier
from app.recognition.fingerspelling.specialist_router import AdaptiveSpecialistRouter
from app.schemas.messages import (
    ComponentStatus,
    ModelAvailability,
    ModelsStatusResponse,
)
from app.translation.nlp_translator import TranslationAdapter


class ModelRegistry:
    """Holds shared loaded models (read-only during inference) and manifest metadata."""

    def __init__(
        self,
        manifest_path: Path,
        continuous: ContinuousRecognizer,
        primary_rf: FingerspellingPrimaryClassifier,
        specialist_router: AdaptiveSpecialistRouter,
        translator: TranslationAdapter,
        holistic_probe: ComponentStatus,
        hand_probe: ComponentStatus,
    ) -> None:
        self.manifest_path = manifest_path
        self.continuous = continuous
        self.primary_rf = primary_rf
        self.specialist_router = specialist_router
        self.translator = translator
        self.holistic_probe = holistic_probe
        self.hand_probe = hand_probe
        self.manifest: Dict[str, Any] = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def get_models_status(self) -> ModelsStatusResponse:
        cont_status = self.continuous.get_component_status()
        rf_status = self.primary_rf.get_component_status()
        spec_status = self.specialist_router.get_component_status()
        nlp_status = ComponentStatus(
            status=ModelAvailability.READY,
            detail="Lightweight rule-based Python NLP translator active (offline).",
            metadata={"adapter": "lightweight_rule_nlp"},
        )

        statuses = [
            cont_status.status,
            rf_status.status,
            self.holistic_probe.status,
            self.hand_probe.status,
        ]
        if all(s == ModelAvailability.READY for s in statuses) and spec_status.status == ModelAvailability.READY:
            overall = ModelAvailability.READY
        elif any(s == ModelAvailability.READY for s in [cont_status.status, rf_status.status]):
            overall = ModelAvailability.DEGRADED
        elif any(s == ModelAvailability.ERROR for s in statuses):
            overall = ModelAvailability.ERROR
        else:
            overall = ModelAvailability.UNAVAILABLE

        return ModelsStatusResponse(
            overall_status=overall,
            continuous_model=cont_status,
            fingerspelling_primary=rf_status,
            fingerspelling_specialists=spec_status,
            holistic_extractor=self.holistic_probe,
            hand_extractor=self.hand_probe,
            nlp_module=nlp_status,
        )
