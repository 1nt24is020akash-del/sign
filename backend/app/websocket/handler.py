"""WebSocket endpoint `/ws/recognition` with bounded backpressure queue and session isolation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, Tuple

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.config import settings
from app.schemas.messages import (
    RecognitionMode,
    WSControlMessage,
    unpack_binary_frame,
)
from app.sessions.session_manager import RecognitionSession
from app.utils.manifest import ModelRegistry
from app.vision.frame_decoder import FrameDecodeError, decode_jpeg_frame

ws_router = APIRouter()


def _origin_allowed(websocket: WebSocket) -> bool:
    origin = websocket.headers.get("origin")
    if not origin:
        # Allow local non-browser clients (e.g., pytest / TestClient) when no Origin header
        return True
    if "*" in settings.ws_allowed_origins:
        return True
    return origin in settings.ws_allowed_origins


def _process_continuous_frame(
    session: RecognitionSession,
    registry: ModelRegistry,
    jpeg_bytes: bytes,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rgb = decode_jpeg_frame(jpeg_bytes, max_bytes=settings.max_frame_bytes)
    t_decode = time.perf_counter()

    extractor = session.get_holistic_extractor()
    if not extractor.is_available:
        return {
            "type": "recognition_update",
            "mode": "continuous",
            "status": "extractor_unavailable",
            "warning": extractor.init_error or "MediaPipe Holistic unavailable.",
            "provisional_glosses": session.provisional_glosses,
            "committed_glosses": [t.value for t in session.committed_tokens],
            "translated_text": session.compose_state_payload()["translated_text"],
            "confidence": None,
            "is_mock": False,
        }

    ext = extractor.extract(rgb)
    t_extract = time.perf_counter()

    if not ext.any_hand_present and not ext.pose_present:
        return {
            "type": "recognition_update",
            "mode": "continuous",
            "status": "no_hands_detected",
            "warning": "No hands or upper-body pose detected. Adjust lighting and framing.",
            "provisional_glosses": session.provisional_glosses,
            "committed_glosses": [t.value for t in session.committed_tokens],
            "translated_text": session.compose_state_payload()["translated_text"],
            "confidence": None,
            "landmarks": ext.overlay_landmarks,
            "detected_hands": 0,
            "presence": {"left_hand": False, "right_hand": False, "pose": False},
            "latency_ms": {
                "decode": round((t_decode - t0) * 1000, 2),
                "extract": round((t_extract - t_decode) * 1000, 2),
                "inference": 0.0,
            },
            "is_mock": False,
        }

    if registry.continuous.status.value != "ready":
        # Keep landmark extraction live and verified without faking recognition
        session.sequence_buffer.push(ext.features)
        return {
            "type": "recognition_update",
            "mode": "continuous",
            "status": "model_unavailable",
            "warning": registry.continuous.detail,
            "provisional_glosses": [],
            "committed_glosses": [t.value for t in session.committed_tokens],
            "translated_text": session.compose_state_payload()["translated_text"],
            "confidence": None,
            "landmarks": ext.overlay_landmarks,
            "feature_dim": int(ext.features.shape[0]),
            "presence": {
                "left_hand": ext.left_hand_present,
                "right_hand": ext.right_hand_present,
                "pose": ext.pose_present,
            },
            "latency_ms": {
                "decode": round((t_decode - t0) * 1000, 2),
                "extract": round((t_extract - t_decode) * 1000, 2),
                "inference": 0.0,
            },
            "is_mock": False,
        }

    should_infer = session.sequence_buffer.push(ext.features)
    infer_ms = 0.0
    status = "buffering"

    if should_infer:
        pred = registry.continuous.predict(session.sequence_buffer.get_sequence())
        infer_ms = pred.latency_ms
        if pred.is_available:
            session.provisional_glosses = pred.glosses
            session.last_continuous_confidence = pred.confidence
            if not pred.glosses:
                status = "unknown_sign"
            elif pred.confidence is not None and pred.confidence < 0.45:
                status = "low_confidence"
            else:
                status = "recognising"

    state = session.compose_state_payload()
    warning = None
    if status == "low_confidence":
        warning = (
            "Low continuous recognition confidence (<45%). Sign clearly with both hands "
            "visible and review provisional glosses before committing."
        )
    elif status == "unknown_sign":
        warning = (
            "No supported continuous sign matched yet. Continue signing or switch to "
            "Fingerspelling for unsupported words."
        )
    return {
        "type": "recognition_update",
        "mode": "continuous",
        "status": status,
        "warning": warning,
        "provisional_glosses": state["provisional_glosses"],
        "committed_glosses": state["committed_glosses"],
        "committed_tokens": state["committed_tokens"],
        "translated_text": state["translated_text"],
        "confidence": session.last_continuous_confidence,
        "landmarks": ext.overlay_landmarks,
        "detected_hands": int(ext.left_hand_present) + int(ext.right_hand_present),
        "presence": {
            "left_hand": ext.left_hand_present,
            "right_hand": ext.right_hand_present,
            "pose": ext.pose_present,
        },
        "latency_ms": {
            "decode": round((t_decode - t0) * 1000, 2),
            "extract": round((t_extract - t_decode) * 1000, 2),
            "inference": infer_ms,
        },
        "is_mock": False,
    }


def _process_fingerspelling_frame(
    session: RecognitionSession,
    registry: ModelRegistry,
    jpeg_bytes: bytes,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rgb = decode_jpeg_frame(jpeg_bytes, max_bytes=settings.max_frame_bytes)
    t_decode = time.perf_counter()

    extractor = session.get_hand_extractor()
    if not extractor.is_available:
        return {
            "type": "letter_prediction",
            "mode": "fingerspelling",
            "status": "extractor_unavailable",
            "warning": extractor.init_error or "MediaPipe Hand Landmarker unavailable.",
            "requires_confirmation": False,
            "is_mock": False,
        }

    ext = extractor.extract(rgb)
    t_extract = time.perf_counter()

    if not ext.any_hand_present:
        return {
            "type": "letter_prediction",
            "mode": "fingerspelling",
            "status": "no_hands_detected",
            "warning": "No hand detected. Place signing hand clearly in frame.",
            "requires_confirmation": False,
            "landmarks": ext.overlay_landmarks,
            "detected_hands": 0,
            "presence": {"left_hand": False, "right_hand": False},
            "latency_ms": {
                "decode": round((t_decode - t0) * 1000, 2),
                "extract": round((t_extract - t_decode) * 1000, 2),
                "inference": 0.0,
            },
            "is_mock": False,
        }

    if registry.primary_rf.status.value != "ready":
        return {
            "type": "letter_prediction",
            "mode": "fingerspelling",
            "status": "model_unavailable",
            "warning": registry.primary_rf.detail,
            "requires_confirmation": False,
            "landmarks": ext.overlay_landmarks,
            "feature_dim": int(ext.features.shape[0]),
            "presence": {
                "left_hand": ext.left_hand_present,
                "right_hand": ext.right_hand_present,
            },
            "latency_ms": {
                "decode": round((t_decode - t0) * 1000, 2),
                "extract": round((t_extract - t_decode) * 1000, 2),
                "inference": 0.0,
            },
            "is_mock": False,
        }

    # Documented temporal probability averaging every 3rd frame
    if not session.probability_buffer.should_evaluate_frame():
        return {
            "type": "letter_prediction",
            "mode": "fingerspelling",
            "status": "sampling",
            "requires_confirmation": session.pending_prediction is not None,
            "landmarks": ext.overlay_landmarks,
            "detected_hands": int(ext.left_hand_present) + int(ext.right_hand_present),
            "presence": {
                "left_hand": ext.left_hand_present,
                "right_hand": ext.right_hand_present,
            },
            "latency_ms": {
                "decode": round((t_decode - t0) * 1000, 2),
                "extract": round((t_extract - t_decode) * 1000, 2),
                "inference": 0.0,
            },
            "is_mock": False,
        }

    t_inf0 = time.perf_counter()
    primary_probs = registry.primary_rf.predict_proba_dict(ext.features)
    if not primary_probs:
        return {
            "type": "letter_prediction",
            "mode": "fingerspelling",
            "status": "model_unavailable",
            "warning": registry.primary_rf.detail,
            "requires_confirmation": False,
            "is_mock": False,
        }

    routed = registry.specialist_router.refine(ext.features, primary_probs)
    averaged = session.probability_buffer.push_probabilities(
        routed.probabilities, routed_specialist=routed.routed_specialist
    )
    t_inf1 = time.perf_counter()
    session.pending_prediction = averaged

    return {
        "type": "letter_prediction",
        "mode": "fingerspelling",
        "status": "low_confidence" if averaged.is_low_confidence else "awaiting_confirmation",
        "prediction_id": averaged.prediction_id,
        "letter": averaged.letter,
        "confidence": averaged.confidence,
        "is_low_confidence": averaged.is_low_confidence,
        "routed_specialist": averaged.routed_specialist,
        "specialist_status": registry.specialist_router.status.value,
        "top_candidates": averaged.top_candidates,
        "requires_confirmation": True,
        "landmarks": ext.overlay_landmarks,
        "detected_hands": int(ext.left_hand_present) + int(ext.right_hand_present),
        "presence": {
            "left_hand": ext.left_hand_present,
            "right_hand": ext.right_hand_present,
        },
        "latency_ms": {
            "decode": round((t_decode - t0) * 1000, 2),
            "extract": round((t_extract - t_decode) * 1000, 2),
            "inference": round((t_inf1 - t_inf0) * 1000, 2),
        },
        "is_mock": False,
    }


@ws_router.websocket("/ws/recognition")
async def recognition_websocket(websocket: WebSocket) -> None:
    if not _origin_allowed(websocket):
        await websocket.close(code=1008, reason="Origin not allowed.")
        return

    await websocket.accept()
    registry: ModelRegistry = websocket.app.state.registry
    active_sessions: dict = websocket.app.state.active_sessions

    session = RecognitionSession(settings=settings, translator=registry.translator)
    active_sessions[session.session_id] = session
    frame_queue: asyncio.Queue[Tuple[int, float, bytes]] = asyncio.Queue(
        maxsize=settings.ws_frame_queue_size
    )

    await websocket.send_json(
        {
            "type": "session_ready",
            **session.compose_state_payload(),
            "models": registry.get_models_status().model_dump(),
        }
    )

    async def frame_worker() -> None:
        while True:
            seq, ts_ms, jpeg_bytes = await frame_queue.get()
            try:
                if not session.active:
                    continue
                if session.mode == RecognitionMode.CONTINUOUS:
                    result = await asyncio.to_thread(
                        _process_continuous_frame, session, registry, jpeg_bytes
                    )
                else:
                    result = await asyncio.to_thread(
                        _process_fingerspelling_frame, session, registry, jpeg_bytes
                    )
                session.frames_processed += 1
                result["frame_seq"] = seq
                result["client_timestamp_ms"] = ts_ms
                result["server_timestamp_ms"] = round(time.time() * 1000.0, 2)
                result["telemetry"] = session.compose_state_payload()["telemetry"]
                await websocket.send_json(result)
            except FrameDecodeError as exc:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "invalid_frame",
                        "message": str(exc),
                        "frame_seq": seq,
                    }
                )
            except Exception as exc:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "processing_error",
                        "message": f"Recognition processing error: {exc}",
                        "frame_seq": seq,
                    }
                )
            finally:
                frame_queue.task_done()

    worker_task = asyncio.create_task(frame_worker())

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    raw = json.loads(message["text"])
                    ctrl = WSControlMessage.model_validate(raw)
                except (json.JSONDecodeError, ValidationError) as exc:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "invalid_control_message",
                            "message": f"Invalid JSON control payload: {exc}",
                        }
                    )
                    continue

                if ctrl.type == "start":
                    if ctrl.mode is not None:
                        session.set_mode(ctrl.mode)
                    session.active = True
                elif ctrl.type == "stop":
                    session.active = False
                elif ctrl.type == "set_mode" and ctrl.mode is not None:
                    session.set_mode(ctrl.mode)
                elif ctrl.type == "confirm_letter":
                    session.confirm_letter(ctrl.prediction_id)
                elif ctrl.type == "reject_letter":
                    session.reject_letter()
                elif ctrl.type == "backspace":
                    session.backspace()
                elif ctrl.type == "clear_word":
                    session.clear_word()
                elif ctrl.type == "insert_space":
                    session.complete_word()
                elif ctrl.type == "complete_word":
                    session.complete_word()
                elif ctrl.type == "complete_sentence":
                    session.complete_sentence()
                elif ctrl.type == "undo":
                    session.undo_last_token()
                elif ctrl.type == "clear_message":
                    session.clear_message()
                elif ctrl.type == "reset":
                    session.clear_message()

                await websocket.send_json(
                    {
                        "type": "state_update",
                        "event": ctrl.type,
                        **session.compose_state_payload(),
                    }
                )

            elif message.get("bytes") is not None:
                payload = message["bytes"]
                if len(payload) > settings.max_frame_bytes + 64:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "frame_too_large",
                            "message": "Incoming binary frame exceeds size limit.",
                        }
                    )
                    continue
                try:
                    seq, ts_ms, jpeg_bytes = unpack_binary_frame(payload)
                except ValueError as exc:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "invalid_binary_frame",
                            "message": str(exc),
                        }
                    )
                    continue

                session.frames_received += 1
                if not session.active:
                    continue

                # Bounded queue with drop-oldest backpressure policy
                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()
                        frame_queue.task_done()
                        session.frames_dropped += 1
                    except asyncio.QueueEmpty:
                        pass
                try:
                    frame_queue.put_nowait((seq, ts_ms, jpeg_bytes))
                except asyncio.QueueFull:
                    session.frames_dropped += 1

    except WebSocketDisconnect:
        pass
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
        session.close()
        active_sessions.pop(session.session_id, None)
