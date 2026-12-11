"""Backend unit and contract tests for ISL Translator."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.main import app  # noqa: E402
from app.recognition.continuous.ctc_decoder import (  # noqa: E402
    ctc_greedy_decode,
    decode_gloss_sequence,
)
from app.recognition.continuous.sequence_buffer import SequenceBuffer  # noqa: E402
from app.recognition.fingerspelling.probability_buffer import (  # noqa: E402
    TemporalProbabilityBuffer,
)
from app.recognition.fingerspelling.specialist_router import (  # noqa: E402
    AdaptiveSpecialistRouter,
)
from app.config import Settings  # noqa: E402
from app.schemas.messages import RecognitionMode, unpack_binary_frame  # noqa: E402
from app.sessions.session_manager import RecognitionSession  # noqa: E402
from app.translation.nlp_translator import LightweightNLPTranslator  # noqa: E402
from app.vision.frame_decoder import FrameDecodeError, decode_jpeg_frame  # noqa: E402
from app.vision.normalisation import (  # noqa: E402
    CONTINUOUS_FEATURE_DIM,
    FINGERSPELLING_FEATURE_DIM,
    normalise_hands_frame,
    normalise_holistic_frame,
)


def test_rest_endpoints_report_real_status():
    from app.config import settings

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        models = client.get("/api/models/status")
        assert models.status_code == 200
        body = models.json()
        expected_cont = "ready" if settings.continuous_model_path.exists() else "unavailable"
        expected_fs = "ready" if settings.fingerspelling_rf_path.exists() else "unavailable"
        assert body["continuous_model"]["status"] == expected_cont
        assert body["fingerspelling_primary"]["status"] == expected_fs
        assert body["nlp_module"]["status"] == "ready"

        vocab = client.get("/api/vocabulary")
        assert vocab.status_code == 200
        v_body = vocab.json()
        if expected_cont == "ready":
            assert len(v_body["continuous"]["labels"]) > 0
        else:
            assert v_body["continuous"]["labels"] == []
        if expected_fs == "ready":
            assert len(v_body["fingerspelling"]["labels"]) == 26
        else:
            assert v_body["fingerspelling"]["labels"] == []

        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        assert cfg.json()["continuous"]["feature_dim"] == 228
        assert cfg.json()["fingerspelling"]["feature_dim"] == 128

        # Verified A-Z media endpoint & path traversal guard
        alpha_ok = client.get("/api/media/alphabet/A")
        if (PROJECT_ROOT / "data/raw/realsign_isl/Letters/A.jpg").exists():
            assert alpha_ok.status_code == 200
        alpha_bad = client.get("/api/media/alphabet/12")
        assert alpha_bad.status_code == 400
        sent_bad = client.get("/api/media/sentence?id=../../etc/passwd")
        assert sent_bad.status_code == 404


def test_frame_decoding_valid_and_invalid():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    rgb = decode_jpeg_frame(buf.tobytes())
    assert rgb.shape == (120, 160, 3)

    with pytest.raises(FrameDecodeError):
        decode_jpeg_frame(b"not-a-jpeg")

    with pytest.raises(FrameDecodeError):
        decode_jpeg_frame(buf.tobytes(), max_bytes=10)

    with pytest.raises(ValueError):
        unpack_binary_frame(buf.tobytes())  # raw JPEG without 12B header rejected


def test_228d_holistic_normalisation_and_missing_landmarks():
    lh = np.ones((21, 3), dtype=np.float32) * 0.4
    rh = np.ones((21, 3), dtype=np.float32) * 0.6
    pose = np.zeros((33, 3), dtype=np.float32)
    pose[11] = [0.3, 0.5, 0.0]
    pose[12] = [0.7, 0.5, 0.0]

    vec = normalise_holistic_frame(lh, rh, pose)
    assert vec.shape == (CONTINUOUS_FEATURE_DIM,)
    assert vec[225] == 1.0
    assert vec[226] == 1.0
    assert vec[227] == 1.0
    # Midpoint is (0.5, 0.5, 0.0) and span is 0.4 -> pose[11].x = (0.3-0.5)/0.4 = -0.5
    assert np.isclose(vec[126 + 11 * 3], -0.5, atol=1e-4)

    # Missing left hand -> zero padded and flag=0
    vec_missing = normalise_holistic_frame(None, rh, pose)
    assert vec_missing.shape == (228,)
    assert np.allclose(vec_missing[0:63], 0.0)
    assert vec_missing[225] == 0.0
    assert vec_missing[226] == 1.0


def test_128d_hand_normalisation_and_missing_hand():
    rh = np.zeros((21, 3), dtype=np.float32)
    rh[0] = [0.5, 0.5, 0.1]
    rh[9] = [0.7, 0.5, 0.2]
    vec = normalise_hands_frame(None, rh)
    assert vec.shape == (FINGERSPELLING_FEATURE_DIM,)
    assert np.allclose(vec[0:63], 0.0)
    assert vec[126] == 0.0
    assert vec[127] == 1.0
    # Wrist is at origin after normalisation
    assert np.allclose(vec[63:66], 0.0)


def test_sequence_buffer_and_ctc_decoding():
    buf = SequenceBuffer(max_length=256, inference_interval=4, min_frames_for_inference=4)
    triggers = [buf.push(np.zeros(228, dtype=np.float32)) for _ in range(8)]
    assert triggers == [False, False, False, True, False, False, False, True]
    assert buf.get_sequence().shape == (8, 228)

    # CTC: [0, 1, 1, 0, 1, 2, 2, 0, 2] -> [1, 1, 2, 2] (blank-separated repeats preserved!)
    decoded = ctc_greedy_decode([0, 1, 1, 0, 1, 2, 2, 0, 2], blank_index=0)
    assert decoded == [1, 1, 2, 2]

    log_probs = np.full((5, 4), -10.0, dtype=np.float32)
    for t, cls in enumerate([1, 0, 1, 2, 2]):
        log_probs[t, cls] = -0.1
    glosses, conf = decode_gloss_sequence(
        log_probs, {0: "<BLANK>", 1: "I", 2: "WATER", 3: "WANT"}, blank_index=0
    )
    assert glosses == ["I", "I", "WATER"]
    assert conf > 0.8


def test_specialist_routing_and_temporal_averaging(tmp_path: Path):
    spec_dir = tmp_path / "specialists"
    spec_dir.mkdir()
    meta = tmp_path / "meta.json"
    meta.write_text('{"specialist_groups": {"specialist_1_mn": ["M", "N"]}}', encoding="utf-8")

    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 128)).astype(np.float32)
    y = np.array(["M"] * 15 + ["N"] * 15)
    X[:15, 0] += 2.0
    X[15:, 0] -= 2.0
    svm = SVC(probability=True, random_state=7).fit(X, y)
    joblib.dump({"model": svm, "classes": ["M", "N"]}, spec_dir / "specialist_1_mn.joblib")

    router = AdaptiveSpecialistRouter(spec_dir, meta)
    assert router.status.value == "ready"
    routed = router.refine(X[0], {"M": 0.42, "N": 0.40, "A": 0.18})
    assert routed.routed_specialist == "specialist_1_mn"
    assert routed.letter in {"M", "N"}

    # Temporal probability averaging every 3rd frame
    pbuf = TemporalProbabilityBuffer(sample_stride=3, avg_window=2, confidence_threshold=0.55)
    assert [pbuf.should_evaluate_frame() for _ in range(6)] == [False, False, True, False, False, True]
    res1 = pbuf.push_probabilities({"A": 0.8, "B": 0.2})
    res2 = pbuf.push_probabilities({"A": 0.7, "B": 0.3})
    assert res1.letter == "A"
    assert res2.letter == "A"
    assert np.isclose(res2.confidence, 0.75, atol=1e-4)


def test_session_letter_confirmation_repeated_letters_and_mode_switch():
    session = RecognitionSession(settings=Settings(), translator=LightweightNLPTranslator())
    session.provisional_glosses = ["I", "WANT"]
    session.complete_sentence()
    assert [t.value for t in session.committed_tokens] == ["I", "WANT"]

    # Switch to fingerspelling without losing committed tokens
    session.set_mode(RecognitionMode.FINGERSPELLING)
    assert [t.value for t in session.committed_tokens] == ["I", "WANT"]

    for ch in ["A", "P", "P", "L", "E"]:
        res = session.probability_buffer.push_probabilities({ch: 0.95, "Z": 0.05})
        session.pending_prediction = res
        assert session.confirm_letter(res.prediction_id)

    assert session.confirmed_letters == ["A", "P", "P", "L", "E"]
    assert session.complete_word() == "APPLE"
    payload = session.compose_state_payload()
    assert payload["committed_glosses"] == ["I", "WANT", "APPLE"]
    assert "apple" in payload["translated_text"].lower()


def test_lightweight_nlp_preserves_meaning_negation_and_questions():
    nlp = LightweightNLPTranslator()
    assert nlp.translate(["I", "WATER", "WANT"]).translated_text == "I want water."
    assert nlp.translate(["I", "GO", "NOT"]).translated_text == "I do not go."
    assert nlp.translate(["YOUR", "NAME", "WHAT"]).translated_text == "Your name what?"
    assert nlp.translate(["HELLO", "RUSHITA"]).translated_text == "Hello rushita."
