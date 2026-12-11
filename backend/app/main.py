"""FastAPI application entrypoint with lifespan model loading and graceful cleanup."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import settings, split_cors_origins
from app.recognition.continuous.inference import ContinuousRecognizer
from app.recognition.fingerspelling.classifier import FingerspellingPrimaryClassifier
from app.recognition.fingerspelling.specialist_router import AdaptiveSpecialistRouter
from app.schemas.messages import ComponentStatus, ModelAvailability
from app.translation.nlp_translator import build_translator
from app.utils.manifest import ModelRegistry
from app.vision.hand_extractor import HandExtractor
from app.vision.holistic_extractor import HolisticExtractor
from app.websocket.handler import ws_router


def _probe_extractors() -> tuple[ComponentStatus, ComponentStatus]:
    from app.vision.hand_extractor import DEFAULT_HAND_TASK_PATH
    from app.vision.holistic_extractor import DEFAULT_HOLISTIC_TASK_PATH

    try:
        import mediapipe as mp
    except Exception as exc:
        err = f"MediaPipe import failed: {exc}"
        return (
            ComponentStatus(status=ModelAvailability.UNAVAILABLE, detail=err, metadata={"feature_dim": 228}),
            ComponentStatus(status=ModelAvailability.UNAVAILABLE, detail=err, metadata={"feature_dim": 128}),
        )

    has_tasks = hasattr(mp, "tasks") and hasattr(mp.tasks, "vision")
    has_solutions = hasattr(mp, "solutions")

    if has_tasks and DEFAULT_HOLISTIC_TASK_PATH.exists():
        holistic_status = ComponentStatus(
            status=ModelAvailability.READY,
            detail="MediaPipe HolisticLandmarker ready (228-D features).",
            artifact_path=str(DEFAULT_HOLISTIC_TASK_PATH),
            metadata={"feature_dim": 228, "backend": "mediapipe.tasks.HolisticLandmarker"},
        )
    elif has_solutions and hasattr(mp.solutions, "holistic"):
        holistic_status = ComponentStatus(
            status=ModelAvailability.READY,
            detail="MediaPipe Holistic ready (228-D features).",
            metadata={"feature_dim": 228, "backend": "mediapipe.solutions.holistic"},
        )
    else:
        holistic_status = ComponentStatus(
            status=ModelAvailability.UNAVAILABLE,
            detail=f"HolisticLandmarker bundle missing at {DEFAULT_HOLISTIC_TASK_PATH}.",
            artifact_path=str(DEFAULT_HOLISTIC_TASK_PATH),
            metadata={"feature_dim": 228},
        )

    if has_tasks and DEFAULT_HAND_TASK_PATH.exists():
        hand_status = ComponentStatus(
            status=ModelAvailability.READY,
            detail="MediaPipe HandLandmarker ready (128-D features).",
            artifact_path=str(DEFAULT_HAND_TASK_PATH),
            metadata={"feature_dim": 128, "backend": "mediapipe.tasks.HandLandmarker"},
        )
    elif has_solutions and hasattr(mp.solutions, "hands"):
        hand_status = ComponentStatus(
            status=ModelAvailability.READY,
            detail="MediaPipe Hands ready (128-D features).",
            metadata={"feature_dim": 128, "backend": "mediapipe.solutions.hands"},
        )
    else:
        hand_status = ComponentStatus(
            status=ModelAvailability.UNAVAILABLE,
            detail=f"HandLandmarker bundle missing at {DEFAULT_HAND_TASK_PATH}.",
            artifact_path=str(DEFAULT_HAND_TASK_PATH),
            metadata={"feature_dim": 128},
        )

    return holistic_status, hand_status


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        continuous = ContinuousRecognizer(
            model_path=settings.continuous_model_path,
            vocab_path=settings.continuous_vocab_path,
        )
        primary_rf = FingerspellingPrimaryClassifier(
            model_path=settings.fingerspelling_rf_path,
            metadata_path=settings.fingerspelling_metadata_path,
        )
        specialist_router = AdaptiveSpecialistRouter(
            specialists_dir=settings.fingerspelling_specialists_dir,
            metadata_path=settings.fingerspelling_metadata_path,
        )
        translator = build_translator(
            enable_bedrock=settings.enable_bedrock_adapter,
            region=settings.aws_region,
        )
        holistic_probe, hand_probe = _probe_extractors()

        app.state.registry = ModelRegistry(
            manifest_path=settings.model_manifest_path,
            continuous=continuous,
            primary_rf=primary_rf,
            specialist_router=specialist_router,
            translator=translator,
            holistic_probe=holistic_probe,
            hand_probe=hand_probe,
        )
        app.state.active_sessions = {}
        try:
            yield
        finally:
            for session in list(app.state.active_sessions.values()):
                session.close()
            app.state.active_sessions.clear()

    app = FastAPI(
        title="Real-Time Indian Sign Language Translator API",
        description=(
            "Continuous Sign Recognition (228-D Holistic + BiGRU+CTC) and "
            "Adaptive Fingerspelling Fallback (128-D Hand Landmarker + RF/SVM specialists)."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    exact_origins, origin_regex = split_cors_origins(settings.cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=exact_origins,
        allow_origin_regex=origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    app.include_router(ws_router)
    return app


app = create_app()
