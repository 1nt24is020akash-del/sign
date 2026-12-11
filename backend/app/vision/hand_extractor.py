"""MediaPipe Hand Landmarker extractor producing 128-D feature vectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.vision.normalisation import (
    FINGERSPELLING_FEATURE_DIM,
    LEFT_HAND_LANDMARKS,
    RIGHT_HAND_LANDMARKS,
    normalise_hands_frame,
)

DEFAULT_HAND_TASK_PATH = (
    Path(__file__).resolve().parents[3] / "models/mediapipe/hand_landmarker.task"
)


@dataclass
class HandExtractionResult:
    features: np.ndarray
    left_hand_present: bool
    right_hand_present: bool
    overlay_landmarks: Dict[str, List[List[float]]]
    error: Optional[str] = None

    @property
    def any_hand_present(self) -> bool:
        return self.left_hand_present or self.right_hand_present


def _to_coords(landmarks: Any, expected: int) -> Optional[np.ndarray]:
    if landmarks is None:
        return None
    seq = getattr(landmarks, "landmark", landmarks)
    if seq is None or len(seq) < expected:
        return None
    return np.array(
        [[lm.x, lm.y, getattr(lm, "z", 0.0)] for lm in seq[:expected]],
        dtype=np.float32,
    )


class HandExtractor:
    """Session-scoped MediaPipe Hand Landmarker extractor producing 128-D vectors."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        task_model_path: Optional[Path] = None,
    ) -> None:
        self._hands = None
        self._task_landmarker = None
        self._mp = None
        self._init_error: Optional[str] = None
        self._backend_name = "unavailable"
        model_path = task_model_path or DEFAULT_HAND_TASK_PATH

        try:
            import mediapipe as mp

            self._mp = mp
            if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and model_path.exists():
                from mediapipe.tasks.python import BaseOptions
                from mediapipe.tasks.python.vision import (
                    HandLandmarker,
                    HandLandmarkerOptions,
                    RunningMode,
                )

                options = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=RunningMode.IMAGE,
                    num_hands=max_num_hands,
                    min_hand_detection_confidence=min_detection_confidence,
                    min_hand_presence_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._task_landmarker = HandLandmarker.create_from_options(options)
                self._backend_name = "mediapipe.tasks.HandLandmarker"
            elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self._hands = mp.solutions.hands.Hands(
                    static_image_mode=static_image_mode,
                    max_num_hands=max_num_hands,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._backend_name = "mediapipe.solutions.hands"
            else:
                self._init_error = (
                    f"HandLandmarker task bundle missing at {model_path} and "
                    "legacy mp.solutions.hands is unavailable."
                )
        except Exception as exc:
            self._init_error = str(exc)

    @property
    def is_available(self) -> bool:
        return self._task_landmarker is not None or self._hands is not None

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def extract(self, rgb_frame: np.ndarray) -> HandExtractionResult:
        """Extract 128-D wrist/scale/depth-normalised features from an RGB uint8 frame."""
        if not self.is_available:
            return HandExtractionResult(
                features=np.zeros(FINGERSPELLING_FEATURE_DIM, dtype=np.float32),
                left_hand_present=False,
                right_hand_present=False,
                overlay_landmarks={},
                error=self._init_error or "Hand Landmarker unavailable.",
            )

        lh: Optional[np.ndarray] = None
        rh: Optional[np.ndarray] = None

        if self._task_landmarker is not None:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_frame),
            )
            results = self._task_landmarker.detect(mp_image)
            hand_list = getattr(results, "hand_landmarks", None) or []
            handedness_list = getattr(results, "handedness", None) or []
            for idx, hand_lms in enumerate(hand_list):
                label = None
                if idx < len(handedness_list) and handedness_list[idx]:
                    label = (
                        getattr(handedness_list[idx][0], "category_name", "")
                        or getattr(handedness_list[idx][0], "display_name", "")
                    ).lower()
                if label == "left" and lh is None:
                    lh = _to_coords(hand_lms, LEFT_HAND_LANDMARKS)
                elif label == "right" and rh is None:
                    rh = _to_coords(hand_lms, RIGHT_HAND_LANDMARKS)
                elif rh is None:
                    rh = _to_coords(hand_lms, RIGHT_HAND_LANDMARKS)
                elif lh is None:
                    lh = _to_coords(hand_lms, LEFT_HAND_LANDMARKS)
        else:
            results = self._hands.process(rgb_frame)
            multi_landmarks = getattr(results, "multi_hand_landmarks", None) or []
            multi_handedness = getattr(results, "multi_handedness", None) or []
            for idx, hand_lms in enumerate(multi_landmarks):
                label = None
                if idx < len(multi_handedness):
                    classifications = getattr(multi_handedness[idx], "classification", [])
                    if classifications:
                        label = getattr(classifications[0], "label", "").lower()
                if label == "left" and lh is None:
                    lh = _to_coords(hand_lms, LEFT_HAND_LANDMARKS)
                elif label == "right" and rh is None:
                    rh = _to_coords(hand_lms, RIGHT_HAND_LANDMARKS)
                elif rh is None:
                    rh = _to_coords(hand_lms, RIGHT_HAND_LANDMARKS)
                elif lh is None:
                    lh = _to_coords(hand_lms, LEFT_HAND_LANDMARKS)

        features = normalise_hands_frame(lh, rh)
        overlay: Dict[str, List[List[float]]] = {}
        if lh is not None:
            overlay["left_hand"] = np.round(lh[:, :2], 4).tolist()
        if rh is not None:
            overlay["right_hand"] = np.round(rh[:, :2], 4).tolist()

        return HandExtractionResult(
            features=features,
            left_hand_present=bool(features[126] > 0.5),
            right_hand_present=bool(features[127] > 0.5),
            overlay_landmarks=overlay,
        )

    def close(self) -> None:
        if self._task_landmarker is not None:
            try:
                self._task_landmarker.close()
            except Exception:
                pass
            self._task_landmarker = None
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None
