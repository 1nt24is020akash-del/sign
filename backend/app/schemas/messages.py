"""Pydantic schemas and binary frame header unpacking for API & WebSocket contracts."""

from __future__ import annotations

import struct
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

FRAME_HEADER_FORMAT = ">Id"  # big-endian uint32 seq + float64 timestamp_ms (12 bytes)
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FORMAT)


class ModelAvailability(str, Enum):
    READY = "ready"
    UNAVAILABLE = "unavailable"
    DEGRADED = "degraded"
    LOADING = "loading"
    ERROR = "error"


class RecognitionMode(str, Enum):
    CONTINUOUS = "continuous"
    FINGERSPELLING = "fingerspelling"


class ComponentStatus(BaseModel):
    status: ModelAvailability
    detail: str
    artifact_path: Optional[str] = None
    loaded_count: Optional[int] = None
    expected_count: Optional[int] = None
    missing_items: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ModelsStatusResponse(BaseModel):
    overall_status: ModelAvailability
    continuous_model: ComponentStatus
    fingerspelling_primary: ComponentStatus
    fingerspelling_specialists: ComponentStatus
    holistic_extractor: ComponentStatus
    hand_extractor: ComponentStatus
    nlp_module: ComponentStatus


class TokenItem(BaseModel):
    value: str
    source: Literal["continuous", "fingerspelling", "manual"]
    confirmed: bool = True
    timestamp: float
    confidence: Optional[float] = None


class TranslateRequest(BaseModel):
    glosses: List[str] = Field(default_factory=list)
    tokens: List[TokenItem] = Field(default_factory=list)


class TranslateResponse(BaseModel):
    raw_glosses: List[str]
    translated_text: str
    applied_rules: List[str] = Field(default_factory=list)
    adapter: str = "lightweight_rule_nlp"


class WSControlMessage(BaseModel):
    type: Literal[
        "start",
        "stop",
        "set_mode",
        "confirm_letter",
        "reject_letter",
        "backspace",
        "clear_word",
        "insert_space",
        "complete_word",
        "complete_sentence",
        "undo",
        "clear_message",
        "reset",
    ]
    mode: Optional[RecognitionMode] = None
    prediction_id: Optional[str] = None


def unpack_binary_frame(payload: bytes) -> tuple[int, float, bytes]:
    """Unpack `[uint32 seq][float64 timestamp_ms][jpeg_bytes]` binary frame payload.

    Falls back cleanly only if payload explicitly starts with JPEG SOI `0xFFD8`
    so legacy raw-JPEG clients are still rejected or handled unambiguously; here
    we enforce the documented 12-byte header when length >= 12 and not raw JPEG.
    """
    if len(payload) <= FRAME_HEADER_SIZE:
        raise ValueError("Binary frame payload too short for frame header and JPEG data.")

    # Reject raw unframed JPEG without header to enforce unambiguous seq+timestamp contract
    if payload[:2] == b"\xff\xd8":
        raise ValueError(
            "Missing 12-byte binary frame header (uint32 seq + float64 timestamp_ms)."
        )

    seq, timestamp_ms = struct.unpack(FRAME_HEADER_FORMAT, payload[:FRAME_HEADER_SIZE])
    jpeg_bytes = payload[FRAME_HEADER_SIZE:]
    if len(jpeg_bytes) < 2 or jpeg_bytes[:2] != b"\xff\xd8":
        raise ValueError("Payload after binary header is not a valid JPEG image.")
    return seq, timestamp_ms, jpeg_bytes
