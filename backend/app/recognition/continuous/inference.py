"""Continuous BiGRU+CTC model loader and inference runner."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from app.recognition.continuous.ctc_decoder import decode_gloss_sequence
from app.recognition.continuous.model import BiGRUCTCModel
from app.schemas.messages import ComponentStatus, ModelAvailability
from app.vision.normalisation import CONTINUOUS_FEATURE_DIM


@dataclass
class ContinuousPrediction:
    glosses: List[str]
    confidence: Optional[float]
    latency_ms: float
    is_available: bool
    status_detail: str


class ContinuousRecognizer:
    """Loads trusted BiGRU+CTC checkpoints and executes torch.inference_mode()."""

    def __init__(self, model_path: Path, vocab_path: Path) -> None:
        self.model_path = model_path
        self.vocab_path = vocab_path
        self.model: Optional[BiGRUCTCModel] = None
        self.id_to_gloss: Dict[int, str] = {}
        self.blank_index: int = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.status = ModelAvailability.UNAVAILABLE
        self.detail = "Continuous BiGRU+CTC weights not loaded."
        self.load()

    def load(self) -> None:
        """Attempt to load checkpoint and vocabulary without using random weights."""
        if not self.model_path.exists():
            self.model = None
            self.status = ModelAvailability.UNAVAILABLE
            self.detail = (
                f"Trained BiGRU+CTC checkpoint missing at {self.model_path}. "
                "Train on ISL-CSLTR features via ml/continuous/train.py."
            )
            return

        try:
            vocab_data: Dict[str, object] = {}
            if self.vocab_path.exists():
                vocab_data = json.loads(self.vocab_path.read_text(encoding="utf-8"))

            checkpoint = torch.load(
                self.model_path, map_location=self.device, weights_only=True
            )
            if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
                raise ValueError(
                    "Checkpoint must be a dictionary containing 'state_dict' and 'config'."
                )

            cfg = checkpoint.get("config", {})
            input_dim = int(cfg.get("input_dim", CONTINUOUS_FEATURE_DIM))
            if input_dim != CONTINUOUS_FEATURE_DIM:
                raise ValueError(
                    f"Incompatible input_dim {input_dim}; expected {CONTINUOUS_FEATURE_DIM}."
                )

            ckpt_vocab = checkpoint.get("id_to_gloss") or vocab_data.get("id_to_gloss") or {}
            self.id_to_gloss = {int(k): str(v) for k, v in ckpt_vocab.items()}
            self.blank_index = int(cfg.get("blank_index", vocab_data.get("blank_index", 0)))
            num_classes = int(
                cfg.get("num_classes", max(self.id_to_gloss.keys(), default=0) + 1)
            )

            model = BiGRUCTCModel(
                input_dim=input_dim,
                hidden_dim=int(cfg.get("hidden_dim", 256)),
                num_layers=int(cfg.get("num_layers", 2)),
                num_classes=num_classes,
                dropout=float(cfg.get("dropout", 0.3)),
                use_input_norm=bool(cfg.get("use_input_norm", True)),
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.to(self.device)
            model.eval()
            self.model = model
            self.status = ModelAvailability.READY
            self.detail = (
                f"Loaded BiGRU+CTC ({num_classes - 1} gloss classes) on {self.device}."
            )
        except Exception as exc:
            self.model = None
            self.status = ModelAvailability.ERROR
            self.detail = f"Failed to load BiGRU+CTC checkpoint: {exc}"

    def get_component_status(self) -> ComponentStatus:
        return ComponentStatus(
            status=self.status,
            detail=self.detail,
            artifact_path=str(self.model_path),
            loaded_count=len(self.id_to_gloss),
            metadata={
                "architecture": "BiGRU+CTC",
                "feature_dim": CONTINUOUS_FEATURE_DIM,
                "blank_index": self.blank_index,
                "device": str(self.device),
            },
        )

    def get_vocabulary(self) -> List[str]:
        return [
            gloss
            for idx, gloss in sorted(self.id_to_gloss.items())
            if idx != self.blank_index and gloss != "<BLANK>"
        ]

    @torch.inference_mode()
    def predict(self, sequence: np.ndarray) -> ContinuousPrediction:
        """Run BiGRU+CTC inference on a [T, 228] sequence."""
        if self.model is None or self.status != ModelAvailability.READY:
            return ContinuousPrediction(
                glosses=[],
                confidence=None,
                latency_ms=0.0,
                is_available=False,
                status_detail=self.detail,
            )

        if sequence.ndim != 2 or sequence.shape[0] == 0:
            return ContinuousPrediction(
                glosses=[],
                confidence=None,
                latency_ms=0.0,
                is_available=True,
                status_detail="Waiting for frames.",
            )

        t0 = time.perf_counter()
        tensor = torch.from_numpy(sequence).unsqueeze(0).to(self.device)
        lengths = torch.tensor([sequence.shape[0]], dtype=torch.long)
        log_probs = self.model(tensor, lengths)[0]
        glosses, confidence = decode_gloss_sequence(
            log_probs,
            id_to_gloss=self.id_to_gloss,
            blank_index=self.blank_index,
            valid_length=sequence.shape[0],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ContinuousPrediction(
            glosses=glosses,
            confidence=confidence,
            latency_ms=latency_ms,
            is_available=True,
            status_detail="ok",
        )
