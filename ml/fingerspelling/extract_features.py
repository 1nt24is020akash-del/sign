"""Offline 128-D MediaPipe Hand Landmarker extraction & train-only augmentation for RealSign ISL."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.vision.hand_extractor import HandExtractor  # noqa: E402
from app.vision.normalisation import FINGERSPELLING_FEATURE_DIM  # noqa: E402

_WORKER_EXTRACTOR: HandExtractor | None = None


def _init_worker() -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = HandExtractor(static_image_mode=True)


def _process_image_task(item: Tuple[str, str]) -> Tuple[str, np.ndarray | None]:
    img_path_str, label = item
    assert _WORKER_EXTRACTOR is not None
    bgr = cv2.imread(img_path_str)
    if bgr is None:
        return label, None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = _WORKER_EXTRACTOR.extract(rgb)
    if not res.any_hand_present:
        return label, None
    return label, res.features


def augment_128d_sample(
    vec: np.ndarray,
    rng: np.random.Generator,
    allow_mirror: bool = True,
) -> np.ndarray:
    """Apply rotation, Gaussian noise, and optional horizontal mirroring to a 128-D vector."""
    out = vec.copy()
    angle = rng.uniform(-10.0, 10.0) * (np.pi / 180.0)
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    for offset in (0, 63):
        present = out[126 + (0 if offset == 0 else 1)] > 0.5
        if not present:
            continue
        pts = out[offset : offset + 63].reshape(21, 3)
        x_new = pts[:, 0] * cos_a - pts[:, 1] * sin_a
        y_new = pts[:, 0] * sin_a + pts[:, 1] * cos_a
        pts[:, 0] = x_new
        pts[:, 1] = y_new
        pts += rng.normal(0.0, 0.01, size=pts.shape).astype(np.float32)
        out[offset : offset + 63] = pts.reshape(-1)

    if allow_mirror and rng.random() < 0.5:
        lh = out[0:63].reshape(21, 3).copy()
        rh = out[63:126].reshape(21, 3).copy()
        lh[:, 0] *= -1.0
        rh[:, 0] *= -1.0
        out[0:63] = rh.reshape(-1)
        out[63:126] = lh.reshape(-1)
        out[126], out[127] = out[127], out[126]

    return out.astype(np.float32)


def _collect_split_items(split_dir: Path) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        label = class_dir.name.strip().upper()
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                items.append((str(img_path), label))
    return items


def _extract_items(items: List[Tuple[str, str]], workers: int, split_name: str = "split") -> Tuple[np.ndarray, np.ndarray, int]:
    features: List[np.ndarray] = []
    labels: List[str] = []
    failed = 0
    total = len(items)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            for idx, (label, vec) in enumerate(pool.map(_process_image_task, items, chunksize=64), start=1):
                if vec is None:
                    failed += 1
                else:
                    features.append(vec)
                    labels.append(label)
                if idx % 1000 == 0 or idx == total:
                    print(f"[{split_name}] {idx}/{total} processed (ok={len(features)}, failed={failed})", flush=True)
    else:
        extractor = HandExtractor(static_image_mode=True)
        if not extractor.is_available:
            raise RuntimeError(f"HandExtractor unavailable: {extractor.init_error}")
        try:
            for idx, (path_str, label) in enumerate(items, start=1):
                bgr = cv2.imread(path_str)
                if bgr is None:
                    failed += 1
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = extractor.extract(rgb)
                if not res.any_hand_present:
                    failed += 1
                    continue
                features.append(res.features)
                labels.append(label)
                if idx % 1000 == 0 or idx == total:
                    print(f"[{split_name}] {idx}/{total} processed (ok={len(features)}, failed={failed})", flush=True)
        finally:
            extractor.close()

    if not features:
        return np.zeros((0, FINGERSPELLING_FEATURE_DIM), dtype=np.float32), np.asarray([]), failed
    return np.stack(features, axis=0).astype(np.float32), np.asarray(labels), failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 128-D RealSign ISL features.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Root folder of RealSign ISL.")
    parser.add_argument("--output-npz", type=Path, default=PROJECT_ROOT / "data/processed/realsign_128d.npz")
    parser.add_argument("--allow-mirror", action="store_true", default=True, help="Enable mirroring augmentation on train split only.")
    parser.add_argument("--no-mirror", action="store_false", dest="allow_mirror")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    has_presplit = all((args.dataset_dir / name).is_dir() for name in ("Training", "Validation", "Testing"))

    if has_presplit:
        train_items = _collect_split_items(args.dataset_dir / "Training")
        val_items = _collect_split_items(args.dataset_dir / "Validation")
        test_items = _collect_split_items(args.dataset_dir / "Testing")

        print(f"Extracting pre-split RealSign ISL: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}...", flush=True)
        X_train_base, y_train_base, train_fail = _extract_items(train_items, args.workers, "Training")
        X_val, y_val, val_fail = _extract_items(val_items, args.workers, "Validation")
        X_test, y_test, test_fail = _extract_items(test_items, args.workers, "Testing")

        total_images = len(train_items) + len(val_items) + len(test_items)
        failed_detections = train_fail + val_fail + test_fail
        extracted_samples = len(X_train_base) + len(X_val) + len(X_test)
    else:
        all_items = _collect_split_items(args.dataset_dir)
        X, y, failed_detections = _extract_items(all_items, args.workers)
        total_images = len(all_items)
        extracted_samples = len(X)
        indices = np.arange(len(X))
        rng.shuffle(indices)
        n_test = max(1, int(0.15 * len(X)))
        n_val = max(1, int(0.15 * len(X)))
        X_test, y_test = X[indices[:n_test]], y[indices[:n_test]]
        X_val, y_val = X[indices[n_test : n_test + n_val]], y[indices[n_test : n_test + n_val]]
        X_train_base, y_train_base = X[indices[n_test + n_val :]], y[indices[n_test + n_val :]]
        train_fail = val_fail = test_fail = 0

    aug_X = [augment_128d_sample(vec, rng, allow_mirror=args.allow_mirror) for vec in X_train_base]
    X_train = np.concatenate([X_train_base, np.stack(aug_X, axis=0)], axis=0)
    y_train = np.concatenate([y_train_base, y_train_base], axis=0)

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        total_images=np.int32(total_images),
        extracted_samples=np.int32(extracted_samples),
        failed_detections=np.int32(failed_detections),
        test_total_images=np.int32(len(test_items) if has_presplit else len(X_test)),
        test_failed_detections=np.int32(test_fail if has_presplit else 0),
    )

    audit: Dict[str, object] = {
        "presplit_used": has_presplit,
        "total_images": total_images,
        "extracted_samples": int(extracted_samples),
        "failed_detections": int(failed_detections),
        "train_extracted": int(len(X_train_base)),
        "train_failed": int(train_fail),
        "train_after_augmentation": int(len(X_train)),
        "val_extracted": int(len(X_val)),
        "val_failed": int(val_fail),
        "test_extracted": int(len(X_test)),
        "test_failed": int(test_fail),
        "mirror_augmentation_enabled": bool(args.allow_mirror),
    }
    audit_path = args.output_npz.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
