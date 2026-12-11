"""Temporal probability averaging every Nth (default 3rd) frame for fingerspelling."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class AveragedLetterResult:
    prediction_id: str
    letter: str
    confidence: float
    is_low_confidence: bool
    routed_specialist: Optional[str]
    top_candidates: List[Tuple[str, float]]
    sampled_frame_count: int


class TemporalProbabilityBuffer:
    """Samples every `sample_stride` frames and averages class probabilities over `avg_window`."""

    def __init__(
        self,
        sample_stride: int = 3,
        avg_window: int = 3,
        confidence_threshold: float = 0.55,
    ) -> None:
        self.sample_stride = max(1, sample_stride)
        self.avg_window = max(1, avg_window)
        self.confidence_threshold = confidence_threshold
        self._frame_counter = 0
        self._window: Deque[Dict[str, float]] = deque(maxlen=self.avg_window)
        self._last_specialist: Optional[str] = None
        self.active_prediction_id: Optional[str] = None
        self.active_letter: Optional[str] = None

    def should_evaluate_frame(self) -> bool:
        """Return True every `sample_stride` frames (default: every 3rd frame)."""
        self._frame_counter += 1
        return (self._frame_counter % self.sample_stride) == 0

    def push_probabilities(
        self,
        probabilities: Dict[str, float],
        routed_specialist: Optional[str] = None,
    ) -> AveragedLetterResult:
        """Add sampled probability map and return averaged letter prediction."""
        self._window.append(probabilities)
        self._last_specialist = routed_specialist

        averaged: Dict[str, float] = {}
        n = len(self._window)
        for prob_map in self._window:
            for cls, val in prob_map.items():
                averaged[cls] = averaged.get(cls, 0.0) + (val / n)

        ranked = sorted(averaged.items(), key=lambda item: item[1], reverse=True)
        best_letter, best_conf = ranked[0]
        prediction_id = str(uuid.uuid4())
        self.active_prediction_id = prediction_id
        self.active_letter = best_letter

        return AveragedLetterResult(
            prediction_id=prediction_id,
            letter=best_letter,
            confidence=round(float(best_conf), 4),
            is_low_confidence=best_conf < self.confidence_threshold,
            routed_specialist=routed_specialist,
            top_candidates=[(c, round(float(p), 4)) for c, p in ranked[:3]],
            sampled_frame_count=n,
        )

    def reset(self) -> None:
        self._frame_counter = 0
        self._window.clear()
        self._last_specialist = None
        self.active_prediction_id = None
        self.active_letter = None
