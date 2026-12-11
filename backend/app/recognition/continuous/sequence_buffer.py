"""Bounded temporal sequence buffer for BiGRU+CTC continuous recognition."""

from __future__ import annotations

from collections import deque
from typing import Deque, List

import numpy as np

from app.vision.normalisation import CONTINUOUS_FEATURE_DIM


class SequenceBuffer:
    """Maintains up to `max_length` 228-D feature frames and inference cadence."""

    def __init__(
        self,
        max_length: int = 256,
        inference_interval: int = 8,
        min_frames_for_inference: int = 24,
    ) -> None:
        self.max_length = max_length
        self.inference_interval = max(1, inference_interval)
        self.min_frames_for_inference = max(1, min_frames_for_inference)
        self._frames: Deque[np.ndarray] = deque(maxlen=max_length)
        self._frames_since_inference = 0
        self.provisional_glosses: List[str] = []

    def __len__(self) -> int:
        return len(self._frames)

    def push(self, feature_vector: np.ndarray) -> bool:
        """Append one 228-D frame; return True when inference interval is reached."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (CONTINUOUS_FEATURE_DIM,):
            raise ValueError(
                f"Expected {CONTINUOUS_FEATURE_DIM}-D vector, got shape {vec.shape}."
            )
        self._frames.append(vec)
        self._frames_since_inference += 1
        if (
            len(self._frames) >= self.min_frames_for_inference
            and self._frames_since_inference >= self.inference_interval
        ):
            self._frames_since_inference = 0
            return True
        return False

    def get_sequence(self) -> np.ndarray:
        """Return buffered frames as float32 array of shape [T, 228]."""
        if not self._frames:
            return np.zeros((0, CONTINUOUS_FEATURE_DIM), dtype=np.float32)
        return np.stack(list(self._frames), axis=0).astype(np.float32, copy=False)

    def reset(self) -> None:
        self._frames.clear()
        self._frames_since_inference = 0
        self.provisional_glosses = []
