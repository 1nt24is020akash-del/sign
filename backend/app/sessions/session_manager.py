"""Isolated per-WebSocket recognition session state and shared message composer."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.recognition.continuous.sequence_buffer import SequenceBuffer
from app.recognition.fingerspelling.probability_buffer import (
    AveragedLetterResult,
    TemporalProbabilityBuffer,
)
from app.schemas.messages import RecognitionMode, TokenItem
from app.translation.nlp_translator import TranslationAdapter
from app.vision.hand_extractor import HandExtractor
from app.vision.holistic_extractor import HolisticExtractor


@dataclass
class RecognitionSession:
    """Strictly isolated recognition and message composition state for one client."""

    settings: Settings
    translator: TranslationAdapter
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    mode: RecognitionMode = RecognitionMode.CONTINUOUS
    active: bool = False
    _holistic: Optional[HolisticExtractor] = field(default=None, repr=False)
    _hands: Optional[HandExtractor] = field(default=None, repr=False)
    sequence_buffer: SequenceBuffer = field(init=False)
    probability_buffer: TemporalProbabilityBuffer = field(init=False)
    committed_tokens: List[TokenItem] = field(default_factory=list)
    provisional_glosses: List[str] = field(default_factory=list)
    confirmed_letters: List[str] = field(default_factory=list)
    pending_prediction: Optional[AveragedLetterResult] = None
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    last_continuous_confidence: Optional[float] = None

    def __post_init__(self) -> None:
        self.sequence_buffer = SequenceBuffer(
            max_length=self.settings.continuous_max_seq_len,
            inference_interval=self.settings.continuous_inference_interval,
        )
        self.probability_buffer = TemporalProbabilityBuffer(
            sample_stride=self.settings.fingerspelling_sample_stride,
            avg_window=self.settings.fingerspelling_avg_window,
            confidence_threshold=self.settings.fingerspelling_confidence_threshold,
        )

    def get_holistic_extractor(self) -> HolisticExtractor:
        if self._holistic is None:
            self._holistic = HolisticExtractor()
        return self._holistic

    def get_hand_extractor(self) -> HandExtractor:
        if self._hands is None:
            self._hands = HandExtractor()
        return self._hands

    def set_mode(self, mode: RecognitionMode) -> None:
        """Switch mode without overwriting committed message tokens."""
        self.mode = mode
        # Clear transient unconfirmed buffer predictions when switching modes
        self.pending_prediction = None

    def confirm_letter(self, prediction_id: Optional[str] = None) -> bool:
        """Append the pending letter prediction only on explicit user confirmation."""
        if self.pending_prediction is None:
            return False
        if prediction_id and prediction_id != self.pending_prediction.prediction_id:
            return False
        # Repeated letters (e.g. A P P L E) are intentionally preserved
        self.confirmed_letters.append(self.pending_prediction.letter)
        self.pending_prediction = None
        self.probability_buffer.reset()
        return True

    def reject_letter(self) -> None:
        self.pending_prediction = None
        self.probability_buffer.reset()

    def backspace(self) -> None:
        if self.confirmed_letters:
            self.confirmed_letters.pop()

    def clear_word(self) -> None:
        self.confirmed_letters.clear()
        self.pending_prediction = None

    def complete_word(self) -> Optional[str]:
        if not self.confirmed_letters:
            return None
        word = "".join(self.confirmed_letters)
        self.committed_tokens.append(
            TokenItem(
                value=word,
                source="fingerspelling",
                confirmed=True,
                timestamp=time.time(),
            )
        )
        self.confirmed_letters.clear()
        self.pending_prediction = None
        self.probability_buffer.reset()
        return word

    def complete_sentence(self) -> List[str]:
        """Commit provisional continuous glosses into shared committed tokens."""
        newly_committed: List[str] = []
        if self.provisional_glosses:
            for gloss in self.provisional_glosses:
                self.committed_tokens.append(
                    TokenItem(
                        value=gloss,
                        source="continuous",
                        confirmed=True,
                        timestamp=time.time(),
                        confidence=self.last_continuous_confidence,
                    )
                )
                newly_committed.append(gloss)
            self.provisional_glosses.clear()
            self.sequence_buffer.reset()
            self.last_continuous_confidence = None
        return newly_committed

    def undo_last_token(self) -> bool:
        if self.committed_tokens:
            self.committed_tokens.pop()
            return True
        return False

    def clear_message(self) -> None:
        self.committed_tokens.clear()
        self.provisional_glosses.clear()
        self.confirmed_letters.clear()
        self.pending_prediction = None
        self.last_continuous_confidence = None
        self.sequence_buffer.reset()
        self.probability_buffer.reset()

    def compose_state_payload(self) -> Dict[str, Any]:
        committed_glosses = [t.value for t in self.committed_tokens]
        translation = self.translator.translate(committed_glosses)
        return {
            "session_id": self.session_id,
            "mode": self.mode.value,
            "active": self.active,
            "provisional_glosses": list(self.provisional_glosses),
            "committed_glosses": committed_glosses,
            "committed_tokens": [t.model_dump() for t in self.committed_tokens],
            "confirmed_letters": list(self.confirmed_letters),
            "current_word": "".join(self.confirmed_letters),
            "translated_text": translation.translated_text,
            "applied_rules": translation.applied_rules,
            "pending_prediction": (
                {
                    "prediction_id": self.pending_prediction.prediction_id,
                    "letter": self.pending_prediction.letter,
                    "confidence": self.pending_prediction.confidence,
                    "is_low_confidence": self.pending_prediction.is_low_confidence,
                    "routed_specialist": self.pending_prediction.routed_specialist,
                    "top_candidates": self.pending_prediction.top_candidates,
                }
                if self.pending_prediction
                else None
            ),
            "telemetry": {
                "frames_received": self.frames_received,
                "frames_processed": self.frames_processed,
                "frames_dropped": self.frames_dropped,
                "buffer_frames": len(self.sequence_buffer),
            },
        }

    def close(self) -> None:
        self.active = False
        if self._holistic is not None:
            self._holistic.close()
            self._holistic = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None
