"""REST API endpoints for health, model availability, vocabulary, media, config, and translation."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import cv2
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.config import settings
from app.schemas.messages import (
    ModelsStatusResponse,
    TranslateRequest,
    TranslateResponse,
)

router = APIRouter(prefix="/api", tags=["isl-api"])

CSLTR_VIDEOS_ROOT = (
    settings.project_root
    / "data/raw/isl_csltr/ISL_CSLRT_Corpus/Videos_Sentence_Level"
)
CSLTR_MANIFEST_PATH = settings.project_root / "data/annotations/isl_csltr_manifest.csv"
REALSIGN_LETTERS_DIR = settings.project_root / "data/raw/realsign_isl/Letters"


def _pick_browser_playable_video(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    candidates = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov"}
    )
    if not candidates:
        return None
    for cand in candidates:
        cap = cv2.VideoCapture(str(cand))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        cap.release()
        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).lower()
        if codec in {"h264", "avc1"}:
            return cand
    return candidates[0]


@lru_cache(maxsize=1)
def _load_sentence_catalog() -> List[Dict[str, object]]:
    if not CSLTR_MANIFEST_PATH.exists():
        return []
    seen: Dict[str, Dict[str, object]] = {}
    with CSLTR_MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sentence = (row.get("sentence") or "").strip()
            glosses = (row.get("glosses") or "").strip()
            rel = (row.get("video_path") or "").strip()
            if not sentence or not rel:
                continue
            folder_name = rel.split("/")[0]
            if folder_name not in seen:
                folder_path = CSLTR_VIDEOS_ROOT / folder_name
                seen[folder_name] = {
                    "id": folder_name,
                    "sentence": sentence,
                    "glosses": glosses.split(),
                    "video_available": folder_path.is_dir(),
                    "video_url": f"/api/media/sentence?id={folder_name}",
                }
    return list(seen.values())


@router.get("/health")
async def get_health(request: Request) -> dict:
    registry = request.app.state.registry
    models_status = registry.get_models_status()
    return {
        "status": "ok",
        "service": "isl-translator-backend",
        "overall_model_status": models_status.overall_status.value,
        "active_sessions": len(request.app.state.active_sessions),
    }


@router.get("/models/status", response_model=ModelsStatusResponse)
async def get_models_status(request: Request) -> ModelsStatusResponse:
    registry = request.app.state.registry
    return registry.get_models_status()


@router.get("/vocabulary")
async def get_vocabulary(request: Request) -> dict:
    registry = request.app.state.registry
    continuous_vocab = registry.continuous.get_vocabulary()
    alphabet_classes = registry.primary_rf.classes
    sentences = _load_sentence_catalog() if continuous_vocab else []
    alphabet_media = [
        {
            "letter": ch,
            "image_available": (REALSIGN_LETTERS_DIR / f"{ch}.jpg").exists(),
            "image_url": f"/api/media/alphabet/{ch}",
        }
        for ch in alphabet_classes
    ]

    return {
        "continuous": {
            "available": registry.continuous.status.value == "ready",
            "status": registry.continuous.status.value,
            "dataset": "ISL-CSLTR",
            "license": "CC BY 4.0 (Elakkiya R & Natarajan B, Mendeley DOI: 10.17632/kcmpdxky7p.1)",
            "total_glosses": len(continuous_vocab),
            "labels": continuous_vocab,
            "sentences": sentences,
            "note": (
                "Populated directly from loaded continuous model metadata."
                if continuous_vocab
                else "No continuous BiGRU+CTC checkpoint loaded; vocabulary unavailable until trained."
            ),
        },
        "fingerspelling": {
            "available": registry.primary_rf.status.value == "ready",
            "status": registry.primary_rf.status.value,
            "dataset": "RealSign ISL",
            "license": "CC0 1.0 Universal (RealSign62/RealSign-Indian-Sign-Language-Dataset)",
            "total_classes": len(alphabet_classes),
            "labels": alphabet_classes,
            "alphabet_media": alphabet_media,
            "specialist_groups": registry.specialist_router.expected_groups,
            "loaded_specialists": sorted(registry.specialist_router.specialists.keys()),
            "missing_specialists": registry.specialist_router.missing_specialists,
            "note": (
                "Populated directly from loaded primary Random Forest classifier."
                if alphabet_classes
                else "No fingerspelling classifier weights loaded; A-Z recognition unavailable until trained."
            ),
        },
    }


@router.get("/media/alphabet/{letter}")
async def get_alphabet_reference_image(letter: str) -> FileResponse:
    clean = letter.strip().upper()
    if len(clean) != 1 or not ("A" <= clean <= "Z"):
        raise HTTPException(status_code=400, detail="Letter must be A-Z.")
    img_path = (REALSIGN_LETTERS_DIR / f"{clean}.jpg").resolve()
    if not img_path.is_file() or img_path.parent != REALSIGN_LETTERS_DIR.resolve():
        raise HTTPException(status_code=404, detail=f"Reference image not found for {clean}.")
    return FileResponse(img_path, media_type="image/jpeg")


@router.get("/media/sentence")
async def get_sentence_demo_video(id: str = Query(..., min_length=1, max_length=160)) -> FileResponse:
    root_resolved = CSLTR_VIDEOS_ROOT.resolve()
    folder = (CSLTR_VIDEOS_ROOT / id).resolve()
    if not str(folder).startswith(str(root_resolved)) or not folder.is_dir():
        raise HTTPException(status_code=404, detail="Sentence demonstration folder not found.")
    video_path = _pick_browser_playable_video(folder)
    if video_path is None:
        raise HTTPException(status_code=404, detail="No demonstration video available for sentence.")
    return FileResponse(video_path, media_type="video/mp4")


@router.get("/config")
async def get_config() -> dict:
    return {
        "continuous": {
            "feature_dim": 228,
            "max_seq_len": settings.continuous_max_seq_len,
            "inference_interval": settings.continuous_inference_interval,
        },
        "fingerspelling": {
            "feature_dim": 128,
            "sample_stride": settings.fingerspelling_sample_stride,
            "avg_window": settings.fingerspelling_avg_window,
            "confidence_threshold": settings.fingerspelling_confidence_threshold,
        },
        "frame_limits": {
            "max_frame_bytes": settings.max_frame_bytes,
            "ws_frame_queue_size": settings.ws_frame_queue_size,
        },
        "optional_bedrock_enabled": settings.enable_bedrock_adapter,
    }


@router.post("/translate", response_model=TranslateResponse)
async def translate_glosses(payload: TranslateRequest, request: Request) -> TranslateResponse:
    registry = request.app.state.registry
    tokens = payload.glosses if payload.glosses else [t.value for t in payload.tokens]
    result = registry.translator.translate(tokens)
    return TranslateResponse(
        raw_glosses=result.raw_glosses,
        translated_text=result.translated_text,
        applied_rules=result.applied_rules,
        adapter=result.adapter,
    )
