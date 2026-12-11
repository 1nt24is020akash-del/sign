"""OpenCV JPEG frame decoding with strict payload validation."""

from __future__ import annotations

import cv2
import numpy as np


class FrameDecodeError(ValueError):
    """Raised when an incoming frame fails size or image integrity checks."""


def decode_jpeg_frame(jpeg_bytes: bytes, max_bytes: int = 1024 * 1024) -> np.ndarray:
    """Decode JPEG bytes into an RGB uint8 numpy array without storing to disk."""
    if not jpeg_bytes:
        raise FrameDecodeError("Empty frame payload.")
    if len(jpeg_bytes) > max_bytes:
        raise FrameDecodeError(
            f"Frame exceeds maximum allowed size ({len(jpeg_bytes)} > {max_bytes} bytes)."
        )

    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise FrameDecodeError("OpenCV failed to decode JPEG image bytes.")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb
