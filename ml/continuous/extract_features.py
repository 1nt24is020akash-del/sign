"""Offline 228-D MediaPipe Holistic feature extraction and audit for ISL-CSLTR."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
import app  # noqa: E402, F401

from app.vision.holistic_extractor import HolisticExtractor  # noqa: E402
from app.vision.normalisation import CONTINUOUS_FEATURE_DIM  # noqa: E402

_WORKER_EXTRACTOR: HolisticExtractor | None = None


def _init_worker() -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = HolisticExtractor(static_image_mode=False)


def parse_annotations(annotation_file: Path) -> List[Dict[str, str]]:
    """Load ISL-CSLTR video-to-gloss/sentence mappings from CSV or JSON."""
    if not annotation_file.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    if annotation_file.suffix.lower() == ".json":
        data = json.loads(annotation_file.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON annotation file must contain a list of records.")
        return [dict(item) for item in data]

    records: List[Dict[str, str]] = []
    with annotation_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append({k.strip(): (v or "").strip() for k, v in row.items()})
    return records


def extract_video_sequence(
    video_path: Path,
    extractor: HolisticExtractor,
    max_seq_len: int = 256,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract 228-D Holistic sequence from video using identical live normalisation."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    features_list: List[np.ndarray] = []
    timestamps_ms: List[float] = []
    hand_detected_frames = 0
    pose_detected_frames = 0

    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if len(features_list) >= max_seq_len:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = extractor.extract(rgb)
        if res.error:
            cap.release()
            raise RuntimeError(res.error)
        features_list.append(res.features)
        timestamps_ms.append((frame_idx / fps) * 1000.0)
        if res.any_hand_present:
            hand_detected_frames += 1
        if res.pose_present:
            pose_detected_frames += 1
        frame_idx += 1

    cap.release()
    if not features_list:
        seq = np.zeros((0, CONTINUOUS_FEATURE_DIM), dtype=np.float32)
        ts = np.zeros((0,), dtype=np.float32)
    else:
        seq = np.stack(features_list, axis=0).astype(np.float32)
        ts = np.asarray(timestamps_ms, dtype=np.float32)

    stats = {
        "raw_frames": total_raw_frames,
        "extracted_frames": int(seq.shape[0]),
        "truncated": total_raw_frames > max_seq_len,
        "hand_detected_frames": hand_detected_frames,
        "pose_detected_frames": pose_detected_frames,
    }
    return seq, ts, stats


def _process_video_task(task: Tuple[int, str, str, str, str, str, int]) -> dict:
    idx, video_path_str, out_file_str, rel_video, gloss_raw, signer_id, max_seq_len = task
    assert _WORKER_EXTRACTOR is not None
    video_path = Path(video_path_str)
    if not video_path.exists():
        return {"status": "missing", "rel_video": rel_video}
    try:
        seq, ts, stats = extract_video_sequence(
            video_path, _WORKER_EXTRACTOR, max_seq_len=max_seq_len
        )
        if seq.shape[0] == 0:
            return {"status": "failed", "rel_video": rel_video, "error": "0 frames"}
        gloss_tokens = [
            tok.strip().upper()
            for tok in gloss_raw.replace(",", " ").split()
            if tok.strip()
        ]
        np.savez_compressed(
            out_file_str,
            features=seq,
            timestamps_ms=ts,
            length=np.int32(seq.shape[0]),
            gloss_tokens=np.array(gloss_tokens, dtype=object),
            sentence=np.array(gloss_raw),
            signer_id=np.array(signer_id),
            video_name=np.array(rel_video),
        )
        return {
            "status": "ok",
            "rel_video": rel_video,
            "sentence": gloss_raw,
            "signer_id": signer_id,
            "truncated": stats["truncated"],
            "extracted_frames": stats["extracted_frames"],
            "hand_detected_frames": stats["hand_detected_frames"],
            "pose_detected_frames": stats["pose_detected_frames"],
        }
    except Exception as exc:
        return {"status": "failed", "rel_video": rel_video, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 228-D ISL-CSLTR NPZ sequences.")
    parser.add_argument("--videos-dir", type=Path, required=True, help="Directory of ISL-CSLTR videos.")
    parser.add_argument("--annotations", type=Path, required=True, help="CSV/JSON mapping file.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/isl_csltr_npz")
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    records = parse_annotations(args.annotations)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for idx, rec in enumerate(records):
        rel_video = rec.get("video_path") or rec.get("filename") or rec.get("video") or ""
        gloss_raw = rec.get("glosses") or rec.get("sentence") or rec.get("label") or ""
        signer_id = rec.get("signer_id") or rec.get("signer") or "unknown"
        if not rel_video or not gloss_raw:
            continue
        out_file = args.output_dir / f"sample_{idx:05d}.npz"
        tasks.append(
            (
                idx,
                str(args.videos_dir / rel_video),
                str(out_file),
                rel_video,
                gloss_raw,
                signer_id,
                args.max_seq_len,
            )
        )

    audit = {
        "annotation_records": len(records),
        "processed_videos": 0,
        "missing_videos": [],
        "failed_videos": [],
        "truncated_videos": 0,
        "total_frames": 0,
        "hand_detected_frames": 0,
        "pose_detected_frames": 0,
        "unique_sentences": set(),
        "signer_ids": set(),
    }

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            for i, res in enumerate(pool.map(_process_video_task, tasks, chunksize=4), start=1):
                if res["status"] == "missing":
                    audit["missing_videos"].append(res["rel_video"])
                elif res["status"] == "failed":
                    audit["failed_videos"].append(f"{res['rel_video']}: {res.get('error')}")
                else:
                    audit["processed_videos"] += 1
                    audit["total_frames"] += res["extracted_frames"]
                    audit["hand_detected_frames"] += res["hand_detected_frames"]
                    audit["pose_detected_frames"] += res["pose_detected_frames"]
                    if res["truncated"]:
                        audit["truncated_videos"] += 1
                    audit["unique_sentences"].add(res["sentence"])
                    if res["signer_id"] != "unknown":
                        audit["signer_ids"].add(res["signer_id"])
                if i % 50 == 0 or i == len(tasks):
                    print(f"[ISL-CSLTR] {i}/{len(tasks)} videos processed (ok={audit['processed_videos']})", flush=True)
    else:
        _init_worker()
        try:
            for i, t in enumerate(tasks, start=1):
                res = _process_video_task(t)
                if res["status"] == "missing":
                    audit["missing_videos"].append(res["rel_video"])
                elif res["status"] == "failed":
                    audit["failed_videos"].append(f"{res['rel_video']}: {res.get('error')}")
                else:
                    audit["processed_videos"] += 1
                    audit["total_frames"] += res["extracted_frames"]
                    audit["hand_detected_frames"] += res["hand_detected_frames"]
                    audit["pose_detected_frames"] += res["pose_detected_frames"]
                    if res["truncated"]:
                        audit["truncated_videos"] += 1
                    audit["unique_sentences"].add(res["sentence"])
                    if res["signer_id"] != "unknown":
                        audit["signer_ids"].add(res["signer_id"])
                if i % 50 == 0 or i == len(tasks):
                    print(f"[ISL-CSLTR] {i}/{len(tasks)} videos processed (ok={audit['processed_videos']})", flush=True)
        finally:
            if _WORKER_EXTRACTOR is not None:
                _WORKER_EXTRACTOR.close()

    audit_summary = {
        **audit,
        "unique_sentence_count": len(audit["unique_sentences"]),
        "unique_sentences": sorted(audit["unique_sentences"]),
        "signer_count": len(audit["signer_ids"]),
        "signer_ids": sorted(audit["signer_ids"]),
        "feature_dim": CONTINUOUS_FEATURE_DIM,
        "max_seq_len": args.max_seq_len,
    }
    audit_path = args.output_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print(f"Extraction finished. Audit written to {audit_path}", flush=True)


if __name__ == "__main__":
    main()
