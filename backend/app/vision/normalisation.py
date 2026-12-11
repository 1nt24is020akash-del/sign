"""Shared landmark normalisation for 228-D Holistic and 128-D Hand Landmarker features.

Training scripts and live backend inference MUST import these exact functions so
preprocessing never drifts between offline extraction and live webcam decoding.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

CONTINUOUS_FEATURE_DIM = 228
FINGERSPELLING_FEATURE_DIM = 128

LEFT_HAND_LANDMARKS = 21
RIGHT_HAND_LANDMARKS = 21
POSE_LANDMARKS = 33

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
WRIST_IDX = 0


def _sanitize_coords(arr: Optional[np.ndarray], expected_rows: int) -> tuple[np.ndarray, float]:
    """Validate an (N, 3) landmark array; return zero-filled array and presence flag."""
    if arr is None:
        return np.zeros((expected_rows, 3), dtype=np.float32), 0.0
    pts = np.asarray(arr, dtype=np.float32)
    if pts.shape != (expected_rows, 3) or not np.isfinite(pts).all():
        return np.zeros((expected_rows, 3), dtype=np.float32), 0.0
    if np.allclose(pts, 0.0):
        return np.zeros((expected_rows, 3), dtype=np.float32), 0.0
    return pts, 1.0


def normalise_holistic_frame(
    left_hand: Optional[np.ndarray],
    right_hand: Optional[np.ndarray],
    pose: Optional[np.ndarray],
) -> np.ndarray:
    """Convert raw Holistic landmarks into the 228-D shoulder-normalised vector.

    Layout (228 floats):
      [0:63]    Left hand (21 x 3), shoulder-centred and shoulder-span scaled
      [63:126]  Right hand (21 x 3), shoulder-centred and shoulder-span scaled
      [126:225] Pose (33 x 3), shoulder-centred and shoulder-span scaled
      [225:228] Presence flags [left_hand_present, right_hand_present, pose_present]
    """
    lh, lh_present = _sanitize_coords(left_hand, LEFT_HAND_LANDMARKS)
    rh, rh_present = _sanitize_coords(right_hand, RIGHT_HAND_LANDMARKS)
    ps, ps_present = _sanitize_coords(pose, POSE_LANDMARKS)

    if ps_present > 0.0:
        left_sh = ps[LEFT_SHOULDER_IDX]
        right_sh = ps[RIGHT_SHOULDER_IDX]
        center = (left_sh + right_sh) * 0.5
        span = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
        if not np.isfinite(span) or span < 1e-4:
            # Fallback to vertical torso or unit scale if shoulders overlap
            span = float(np.std(ps[:, :2]))
            if not np.isfinite(span) or span < 1e-4:
                span = 1.0
    else:
        # Without pose shoulders, centre around available hand wrists to stay bounded
        anchors = []
        if lh_present > 0.0:
            anchors.append(lh[WRIST_IDX])
        if rh_present > 0.0:
            anchors.append(rh[WRIST_IDX])
        center = (
            np.mean(np.stack(anchors, axis=0), axis=0)
            if anchors
            else np.zeros(3, dtype=np.float32)
        )
        span = 1.0

    if lh_present > 0.0:
        lh = np.clip((lh - center) / span, -10.0, 10.0)
    if rh_present > 0.0:
        rh = np.clip((rh - center) / span, -10.0, 10.0)
    if ps_present > 0.0:
        ps = np.clip((ps - center) / span, -10.0, 10.0)

    presence = np.array([lh_present, rh_present, ps_present], dtype=np.float32)
    vector = np.concatenate([lh.reshape(-1), rh.reshape(-1), ps.reshape(-1), presence])
    assert vector.shape == (CONTINUOUS_FEATURE_DIM,)
    return vector.astype(np.float32, copy=False)


def _normalise_single_hand(hand: np.ndarray) -> np.ndarray:
    """Wrist-centre, scale-normalise (XY max radius), and wrist-depth normalise Z."""
    wrist = hand[WRIST_IDX].copy()
    rel = hand - wrist  # wrist is now (0, 0, 0)
    xy_norms = np.linalg.norm(rel[:, :2], axis=1)
    scale = float(np.max(xy_norms))
    if not np.isfinite(scale) or scale < 1e-4:
        scale = float(np.max(np.linalg.norm(rel, axis=1)))
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0

    normed = np.empty_like(rel, dtype=np.float32)
    normed[:, 0] = rel[:, 0] / scale
    normed[:, 1] = rel[:, 1] / scale
    # Depth normalisation: wrist-relative Z scaled by hand XY span, clipped
    normed[:, 2] = np.clip(rel[:, 2] / scale, -5.0, 5.0)
    return np.clip(normed, -5.0, 5.0)


def normalise_hands_frame(
    left_hand: Optional[np.ndarray],
    right_hand: Optional[np.ndarray],
) -> np.ndarray:
    """Convert raw Hand Landmarker landmarks into the 128-D feature vector.

    Layout (128 floats):
      [0:63]    Left hand (21 x 3), wrist/scale/depth normalised (zeros if absent)
      [63:126]  Right hand (21 x 3), wrist/scale/depth normalised (zeros if absent)
      [126:128] Presence flags [left_hand_present, right_hand_present]
    """
    lh, lh_present = _sanitize_coords(left_hand, LEFT_HAND_LANDMARKS)
    rh, rh_present = _sanitize_coords(right_hand, RIGHT_HAND_LANDMARKS)

    if lh_present > 0.0:
        lh = _normalise_single_hand(lh)
    if rh_present > 0.0:
        rh = _normalise_single_hand(rh)

    presence = np.array([lh_present, rh_present], dtype=np.float32)
    vector = np.concatenate([lh.reshape(-1), rh.reshape(-1), presence])
    assert vector.shape == (FINGERSPELLING_FEATURE_DIM,)
    return vector.astype(np.float32, copy=False)
