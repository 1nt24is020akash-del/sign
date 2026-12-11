"""Reproducible evaluation script for continuous BiGRU+CTC recognition (WER, accuracy, latency)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.recognition.continuous.inference import ContinuousRecognizer  # noqa: E402


def compute_edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Levenshtein edit distance on gloss token sequences."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BiGRU+CTC model on NPZ sequences.")
    parser.add_argument("--npz-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "models/continuous/bigru_ctc.pth")
    parser.add_argument("--vocab-path", type=Path, default=PROJECT_ROOT / "models/metadata/continuous_vocab.json")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "models/metadata/continuous_eval.json")
    parser.add_argument("--split", choices=["test", "all"], default="test")
    args = parser.parse_args()

    recognizer = ContinuousRecognizer(args.model_path, args.vocab_path)
    if recognizer.status.value != "ready":
        raise RuntimeError(recognizer.detail)

    files = sorted(args.npz_dir.glob("*.npz"))
    if args.split == "test" and args.vocab_path.exists():
        vocab_meta = json.loads(args.vocab_path.read_text(encoding="utf-8"))
        test_files = vocab_meta.get("test_files") or []
        if test_files:
            test_names = {Path(p).name for p in test_files}
            files = [p for p in files if p.name in test_names]
    if not files:
        raise FileNotFoundError(f"No NPZ files found in {args.npz_dir}")

    total_edits = 0
    total_ref_words = 0
    exact_matches = 0
    latencies: List[float] = []
    hand_presence_rates: List[float] = []
    pose_presence_rates: List[float] = []
    signers = set()

    for path in files:
        data = np.load(path, allow_pickle=True)
        feat = np.asarray(data["features"], dtype=np.float32)
        ref = [str(t).strip() for t in data["gloss_tokens"].tolist() if str(t).strip()]
        if "signer_id" in data:
            signers.add(str(data["signer_id"].item()))

        hand_rate = float(np.mean((feat[:, 225] > 0.5) | (feat[:, 226] > 0.5)))
        pose_rate = float(np.mean(feat[:, 227] > 0.5))
        hand_presence_rates.append(hand_rate)
        pose_presence_rates.append(pose_rate)

        pred = recognizer.predict(feat)
        latencies.append(pred.latency_ms)
        total_edits += compute_edit_distance(ref, pred.glosses)
        total_ref_words += len(ref)
        if pred.glosses == ref:
            exact_matches += 1

    wer = total_edits / max(1, total_ref_words)
    report = {
        "samples_evaluated": len(files),
        "wer": round(wer, 4),
        "sentence_accuracy": round(exact_matches / len(files), 4),
        "mean_inference_latency_ms": round(float(np.mean(latencies)), 2),
        "mean_hand_detection_rate": round(float(np.mean(hand_presence_rates)), 4),
        "mean_pose_detection_rate": round(float(np.mean(pose_presence_rates)), 4),
        "unique_signers_in_eval": sorted(signers),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
