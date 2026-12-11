"""MediaPipe Holistic landmark extractor producing 228-D feature vectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.vision.normalisation import (
    CONTINUOUS_FEATURE_DIM,
    LEFT_HAND_LANDMARKS,
    POSE_LANDMARKS,
    RIGHT_HAND_LANDMARKS,
    normalise_holistic_frame,
)

DEFAULT_HOLISTIC_TASK_PATH = (
    Path(__file__).resolve().parents[3] / "models/mediapipe/holistic_landmarker.task"
)


@dataclass
class HolisticExtractionResult:
    features: np.ndarray
    left_hand_present: bool
    right_hand_present: bool
    pose_present: bool
    overlay_landmarks: Dict[str, List[List[float]]]
    error: Optional[str] = None

    @property
    def any_hand_present(self) -> bool:
        return self.left_hand_present or self.right_hand_present


def _landmark_list_to_array(landmark_list: Any, expected: int) -> Optional[np.ndarray]:
    if landmark_list is None:
        return None
    landmarks = getattr(landmark_list, "landmark", landmark_list)
    if landmarks is None or len(landmarks) < expected:
        return None
    return np.array(
        [[lm.x, lm.y, getattr(lm, "z", 0.0)] for lm in landmarks[:expected]],
        dtype=np.float32,
    )


class HolisticExtractor:
    """Session-scoped MediaPipe Holistic extractor (do not share across sessions)."""

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        task_model_path: Optional[Path] = None,
    ) -> None:
        self._holistic = None
        self._task_landmarker = None
        self._mp = None
        self._init_error: Optional[str] = None
        self._backend_name = "unavailable"
        model_path = task_model_path or DEFAULT_HOLISTIC_TASK_PATH

        try:
            import mediapipe as mp

            self._mp = mp
            if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and model_path.exists():
                from mediapipe.tasks.python import BaseOptions
                from mediapipe.tasks.python.vision import (
                    HolisticLandmarker,
                    HolisticLandmarkerOptions,
                    RunningMode,
                )

                options = HolisticLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=RunningMode.IMAGE,
                    min_pose_detection_confidence=min_detection_confidence,
                    min_hand_landmarks_confidence=min_detection_confidence,
                )
                self._task_landmarker = HolisticLandmarker.create_from_options(options)
                self._backend_name = "mediapipe.tasks.HolisticLandmarker"
            elif hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
                self._holistic = mp.solutions.holistic.Holistic(
                    static_image_mode=static_image_mode,
                    model_complexity=model_complexity,
                    smooth_landmarks=not static_image_mode,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._backend_name = "mediapipe.solutions.holistic"
            else:
                self._init_error = (
                    f"HolisticLandmarker task bundle missing at {model_path} and "
                    "legacy mp.solutions.holistic is unavailable."
                )
        except Exception as exc:
            self._init_error = str(exc)

    @property
    def is_available(self) -> bool:
        return self._task_landmarker is not None or self._holistic is not None

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def extract(self, rgb_frame: np.ndarray) -> HolisticExtractionResult:
        """Extract 228-D shoulder-normalised features from an RGB uint8 frame."""
        if not self.is_available:
            return HolisticExtractionResult(
                features=np.zeros(CONTINUOUS_FEATURE_DIM, dtype=np.float32),
                left_hand_present=False,
                right_hand_present=False,
                pose_present=False,
                overlay_landmarks={},
                error=self._init_error or "Holistic extractor unavailable.",
            )

        if self._task_landmarker is not None:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_frame),
            )
            results = self._task_landmarker.detect(mp_image)
        else:
            results = self._holistic.process(rgb_frame)

        lh = _landmark_list_to_array(
            getattr(results, "left_hand_landmarks", None), LEFT_HAND_LANDMARKS
        )
        rh = _landmark_list_to_array(
            getattr(results, "right_hand_landmarks", None), RIGHT_HAND_LANDMARKS
        )
        pose = _landmark_list_to_array(
            getattr(results, "pose_landmarks", None), POSE_LANDMARKS
        )

        features = normalise_holistic_frame(lh, rh, pose)
        overlay: Dict[str, List[List[float]]] = {}
        if lh is not None:
            overlay["left_hand"] = np.round(lh[:, :2], 4).tolist()
        if rh is not None:
            overlay["right_hand"] = np.round(rh[:, :2], 4).tolist()
        if pose is not None:
            overlay["pose"] = np.round(pose[:, :2], 4).tolist()

        return HolisticExtractionResult(
            features=features,
            left_hand_present=bool(features[225] > 0.5),
            right_hand_present=bool(features[226] > 0.5),
            pose_present=bool(features[227] > 0.5),
            overlay_landmarks=overlay,
        )

    def close(self) -> None:
        if self._task_landmarker is not None:
            try:
                self._task_landmarker.close()
            except Exception:
                pass
            self._task_landmarker = None
        if self._holistic is not None:
            try:
                self._holistic.close()
            except Exception:
                pass
            self._holistic = None
