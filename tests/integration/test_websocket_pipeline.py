"""WebSocket and end-to-end recognition pipeline integration tests."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.main import create_app  # noqa: E402
from app.recognition.continuous.inference import ContinuousRecognizer  # noqa: E402
from app.recognition.continuous.model import BiGRUCTCModel  # noqa: E402
from app.recognition.fingerspelling.classifier import FingerspellingPrimaryClassifier  # noqa: E402
from app.schemas.messages import FRAME_HEADER_FORMAT  # noqa: E402


def _make_framed_jpeg(seq: int, timestamp_ms: float = 100.0) -> bytes:
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return struct.pack(FRAME_HEADER_FORMAT, seq, timestamp_ms) + buf.tobytes()


def test_websocket_lifecycle_isolation_and_error_handling():
    app = create_app()
    with TestClient(app) as client:
        with client.websocket_connect("/ws/recognition") as ws1, client.websocket_connect("/ws/recognition") as ws2:
            ready1 = ws1.receive_json()
            ready2 = ws2.receive_json()
            assert ready1["type"] == "session_ready"
            assert ready2["type"] == "session_ready"
            assert ready1["session_id"] != ready2["session_id"]

            # Malformed JSON must not crash server
            ws1.send_text("{bad-json")
            err = ws1.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_control_message"

            # Invalid binary frame rejected cleanly
            ws1.send_bytes(b"short")
            err_bin = ws1.receive_json()
            assert err_bin["type"] == "error"
            assert err_bin["code"] == "invalid_binary_frame"

            # Start continuous recognition on ws1 and send valid binary JPEG
            ws1.send_text(json.dumps({"type": "start", "mode": "continuous"}))
            st1 = ws1.receive_json()
            assert st1["type"] == "state_update"
            assert st1["active"] is True

            ws1.send_bytes(_make_framed_jpeg(1))
            rec = ws1.receive_json()
            assert rec["type"] == "recognition_update"
            assert rec["is_mock"] is False

            # Switch ws1 to fingerspelling without affecting ws2
            ws1.send_text(json.dumps({"type": "set_mode", "mode": "fingerspelling"}))
            st_fs = ws1.receive_json()
            assert st_fs["mode"] == "fingerspelling"

            ws2.send_text(json.dumps({"type": "stop"}))
            st2 = ws2.receive_json()
            assert st2["mode"] == "continuous"
            assert st2["active"] is False

        # Sessions cleaned up on disconnect
        assert len(app.state.active_sessions) == 0


def test_end_to_end_pipeline_with_temporary_fixture_weights(tmp_path: Path):
    """Verify full BiGRU+CTC and RF inference path using temporary test-only weights."""
    model_path = tmp_path / "bigru_ctc.pth"
    vocab_path = tmp_path / "vocab.json"
    id_to_gloss = {0: "<BLANK>", 1: "HELLO", 2: "WORLD"}
    model = BiGRUCTCModel(input_dim=228, hidden_dim=32, num_layers=1, num_classes=3, dropout=0.0)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "input_dim": 228,
                "hidden_dim": 32,
                "num_layers": 1,
                "num_classes": 3,
                "dropout": 0.0,
                "blank_index": 0,
            },
            "id_to_gloss": id_to_gloss,
        },
        model_path,
    )
    vocab_path.write_text(json.dumps({"blank_index": 0, "id_to_gloss": id_to_gloss}), encoding="utf-8")

    recognizer = ContinuousRecognizer(model_path, vocab_path)
    assert recognizer.status.value == "ready"
    pred = recognizer.predict(np.zeros((16, 228), dtype=np.float32))
    assert pred.is_available is True

    rf_path = tmp_path / "rf.joblib"
    meta_path = tmp_path / "meta.json"
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 128)).astype(np.float32)
    y = np.array(["A"] * 10 + ["B"] * 10)
    rf = RandomForestClassifier(n_estimators=10, random_state=1).fit(X, y)
    joblib.dump({"model": rf, "classes": ["A", "B"]}, rf_path)
    meta_path.write_text(json.dumps({"classes": ["A", "B"]}), encoding="utf-8")

    primary = FingerspellingPrimaryClassifier(rf_path, meta_path)
    assert primary.status.value == "ready"
    probs = primary.predict_proba_dict(X[0])
    assert set(probs.keys()) == {"A", "B"}
