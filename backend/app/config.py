"""Application configuration loaded from environment variables."""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _split_csv(value: str) -> List[str]:
    return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]


def origin_matches(origin: str, patterns: List[str]) -> bool:
    """Match an Origin header against exact origins or wildcard patterns (e.g. https://*.vercel.app)."""
    normalized = origin.strip().rstrip("/")
    for pattern in patterns:
        clean = pattern.strip().rstrip("/")
        if clean == "*" or normalized == clean:
            return True
        if "*" in clean and fnmatch.fnmatchcase(normalized, clean):
            return True
    return False


def split_cors_origins(patterns: List[str]) -> Tuple[List[str], Optional[str]]:
    """Split exact origins and wildcard patterns into CORSMiddleware arguments."""
    exact: List[str] = []
    regex_parts: List[str] = []
    for raw in patterns:
        clean = raw.strip().rstrip("/")
        if not clean:
            continue
        if "*" in clean:
            regex_parts.append("^" + re.escape(clean).replace(r"\*", "[^/]+") + "$")
        else:
            exact.append(clean)
    regex = "|".join(regex_parts) if regex_parts else None
    return exact, regex


def _resolve_path(raw: str) -> Path:
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the ISL Translator backend."""

    project_root: Path = PROJECT_ROOT
    backend_host: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    backend_port: int = int(os.getenv("BACKEND_PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    cors_origins: List[str] = field(
        default_factory=lambda: _split_csv(
            os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        )
    )
    ws_allowed_origins: List[str] = field(
        default_factory=lambda: _split_csv(
            os.getenv("WS_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        )
    )

    model_manifest_path: Path = _resolve_path(
        os.getenv("MODEL_MANIFEST_PATH", "models/manifest.json")
    )
    continuous_model_path: Path = _resolve_path(
        os.getenv("CONTINUOUS_MODEL_PATH", "models/continuous/bigru_ctc.pth")
    )
    continuous_vocab_path: Path = _resolve_path(
        os.getenv("CONTINUOUS_VOCAB_PATH", "models/metadata/continuous_vocab.json")
    )
    fingerspelling_rf_path: Path = _resolve_path(
        os.getenv("FINGERSPELLING_RF_PATH", "models/fingerspelling/rf_primary.joblib")
    )
    fingerspelling_specialists_dir: Path = _resolve_path(
        os.getenv(
            "FINGERSPELLING_SPECIALISTS_DIR", "models/fingerspelling/specialists"
        )
    )
    fingerspelling_metadata_path: Path = _resolve_path(
        os.getenv(
            "FINGERSPELLING_METADATA_PATH",
            "models/metadata/fingerspelling_metadata.json",
        )
    )

    max_frame_bytes: int = int(os.getenv("MAX_FRAME_BYTES", str(1024 * 1024)))
    ws_frame_queue_size: int = int(os.getenv("WS_FRAME_QUEUE_SIZE", "4"))

    continuous_max_seq_len: int = int(os.getenv("CONTINUOUS_MAX_SEQ_LEN", "256"))
    continuous_inference_interval: int = int(
        os.getenv("CONTINUOUS_INFERENCE_INTERVAL", "8")
    )
    fingerspelling_sample_stride: int = int(
        os.getenv("FINGERSPELLING_SAMPLE_STRIDE", "3")
    )
    fingerspelling_avg_window: int = int(
        os.getenv("FINGERSPELLING_AVG_WINDOW", "3")
    )
    fingerspelling_confidence_threshold: float = float(
        os.getenv("FINGERSPELLING_CONFIDENCE_THRESHOLD", "0.55")
    )

    enable_bedrock_adapter: bool = (
        os.getenv("ENABLE_BEDROCK_ADAPTER", "false").lower() == "true"
    )
    aws_region: str = os.getenv("AWS_REGION", "ap-south-1")


settings = Settings()
