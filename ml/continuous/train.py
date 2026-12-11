"""Training script for BiGRU+CTC continuous ISL recognition on 228-D NPZ sequences."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
import app  # noqa: E402, F401  # registers Windows venv DLL directory before torch

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from app.recognition.continuous.model import BiGRUCTCModel  # noqa: E402
from app.vision.normalisation import CONTINUOUS_FEATURE_DIM  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_sequence(feat: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Apply training-only speed perturbation and landmark jitter preserving zero-padding."""
    t_len = feat.shape[0]
    if t_len > max(8, target_len + 4) and rng.random() < 0.7:
        rate = float(rng.uniform(0.85, 1.15))
        new_len = max(target_len, min(256, int(round(t_len * rate))))
        if new_len != t_len:
            idx = np.linspace(0, t_len - 1, new_len).round().astype(np.int64)
            feat = feat[idx]

    out = feat.copy()
    scale = float(rng.uniform(0.93, 1.07))
    shift_x = float(rng.uniform(-0.03, 0.03))
    shift_y = float(rng.uniform(-0.03, 0.03))

    # Apply jitter only to present components so absent hands stay strictly 0.0
    lh_mask = out[:, 225:226] > 0.5
    rh_mask = out[:, 226:227] > 0.5
    pose_mask = out[:, 227:228] > 0.5
    for start, end, mask in ((0, 63, lh_mask), (63, 126, rh_mask), (126, 225, pose_mask)):
        if np.any(mask):
            block = out[:, start:end].reshape(-1, (end - start) // 3, 3)
            block[mask[:, 0]] *= scale
            block[mask[:, 0], :, 0] += shift_x
            block[mask[:, 0], :, 1] += shift_y
            block[mask[:, 0]] += rng.normal(0.0, 0.015, size=block[mask[:, 0]].shape).astype(np.float32)
            out[:, start:end] = block.reshape(-1, end - start)

    return out.astype(np.float32)


class ISLContinuousDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[np.ndarray, List[int], str]],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        feat, target_ids, signer = self.samples[idx]
        if self.augment:
            feat = _augment_sequence(feat, len(target_ids), self.rng)
        return (
            torch.from_numpy(feat).float(),
            torch.tensor(target_ids, dtype=torch.long),
            signer,
        )


def collate_ctc_batch(batch):
    seqs, targets, _signers = zip(*batch)
    input_lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    target_lengths = torch.tensor([t.shape[0] for t in targets], dtype=torch.long)
    max_len = int(input_lengths.max().item())

    padded = torch.zeros((len(seqs), max_len, CONTINUOUS_FEATURE_DIM), dtype=torch.float32)
    for idx, seq in enumerate(seqs):
        padded[idx, : seq.shape[0]] = seq

    concat_targets = torch.cat(targets, dim=0)
    return padded, input_lengths, concat_targets, target_lengths


def load_npz_sequences(npz_dir: Path) -> Tuple[List[dict], Dict[str, int]]:
    files = sorted(p for p in npz_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz sequence files found in {npz_dir}")

    raw_items: List[dict] = []
    vocab_tokens = set()
    for path in files:
        data = np.load(path, allow_pickle=True)
        feat = np.asarray(data["features"], dtype=np.float32)
        if feat.ndim != 2 or feat.shape[1] != CONTINUOUS_FEATURE_DIM:
            raise ValueError(
                f"{path.name} has shape {feat.shape}; expected [T, {CONTINUOUS_FEATURE_DIM}]."
            )
        tokens = [str(t).strip() for t in data["gloss_tokens"].tolist() if str(t).strip()]
        if not tokens or feat.shape[0] < len(tokens):
            continue
        signer = str(data["signer_id"].item()) if "signer_id" in data else "unknown"
        sentence = str(data["sentence"].item()) if "sentence" in data else " ".join(tokens)
        raw_items.append(
            {
                "path": str(path),
                "features": feat,
                "tokens": tokens,
                "signer": signer,
                "sentence": sentence,
            }
        )
        vocab_tokens.update(tokens)

    gloss_to_id = {"<BLANK>": 0}
    for idx, token in enumerate(sorted(vocab_tokens), start=1):
        gloss_to_id[token] = idx
    return raw_items, gloss_to_id


def split_dataset(
    items: List[dict], gloss_to_id: Dict[str, int], seed: int
) -> Tuple[
    List[Tuple[np.ndarray, List[int], str]],
    List[Tuple[np.ndarray, List[int], str]],
    List[Tuple[np.ndarray, List[int], str]],
    bool,
    List[str],
]:
    encoded_with_path = [
        (item["features"], [gloss_to_id[t] for t in item["tokens"]], item["signer"], item["sentence"], item["path"])
        for item in items
    ]
    signers = sorted({item["signer"] for item in items if item["signer"] != "unknown"})
    rng = random.Random(seed)

    if len(signers) >= 3:
        rng.shuffle(signers)
        n_test = max(1, int(0.15 * len(signers)))
        n_val = max(1, int(0.15 * len(signers)))
        test_signers = set(signers[:n_test])
        val_signers = set(signers[n_test : n_test + n_val])
        train = [s[:3] for s in encoded_with_path if s[2] not in test_signers and s[2] not in val_signers]
        val = [s[:3] for s in encoded_with_path if s[2] in val_signers]
        test = [s[:3] for s in encoded_with_path if s[2] in test_signers]
        test_paths = [s[4] for s in encoded_with_path if s[2] in test_signers]
        return train, val, test, True, test_paths

    print(
        "WARNING: Signer identities unavailable or <3 signers; "
        "signer-independent evaluation cannot be verified. Using sentence-stratified deterministic split."
    )
    by_sentence: Dict[str, List[tuple]] = {}
    for entry in encoded_with_path:
        by_sentence.setdefault(entry[3], []).append(entry)

    train, val, test, test_paths = [], [], [], []
    for _sent, group in sorted(by_sentence.items()):
        rng.shuffle(group)
        if len(group) >= 4:
            test.append(group[0][:3])
            test_paths.append(group[0][4])
            val.append(group[1][:3])
            train.extend(x[:3] for x in group[2:])
        elif len(group) == 3:
            test.append(group[0][:3])
            test_paths.append(group[0][4])
            val.append(group[1][:3])
            train.append(group[2][:3])
        elif len(group) == 2:
            val.append(group[0][:3])
            train.append(group[1][:3])
        else:
            train.append(group[0][:3])
    return train, val, test, False, test_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiGRU+CTC on 228-D ISL-CSLTR NPZ files.")
    parser.add_argument("--npz-dir", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, default=PROJECT_ROOT / "models/continuous/bigru_ctc.pth")
    parser.add_argument("--output-vocab", type=Path, default=PROJECT_ROOT / "models/metadata/continuous_vocab.json")
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--use-input-norm", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items, gloss_to_id = load_npz_sequences(args.npz_dir)
    if len(items) < 3:
        raise RuntimeError(f"Need at least 3 valid sequences to train/val/test, found {len(items)}.")

    train_s, val_s, test_s, signer_independent, test_paths = split_dataset(items, gloss_to_id, args.seed)
    train_loader = DataLoader(
        ISLContinuousDataset(train_s, augment=True, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_ctc_batch,
    )
    val_loader = DataLoader(
        ISLContinuousDataset(val_s, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_ctc_batch,
    )

    num_classes = len(gloss_to_id)
    model = BiGRUCTCModel(
        input_dim=CONTINUOUS_FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=num_classes,
        dropout=args.dropout,
        use_input_norm=args.use_input_norm,
    ).to(device)

    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-4
    )

    best_val_loss = float("inf")
    patience_left = args.patience
    id_to_gloss = {v: k for k, v in gloss_to_id.items()}

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.output_vocab.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: List[float] = []
        for padded, in_lens, targets, tgt_lens in train_loader:
            padded = padded.to(device)
            log_probs = model(padded, in_lens).transpose(0, 1)
            loss = ctc_loss(log_probs, targets.to(device), in_lens, tgt_lens)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses: List[float] = []
        with torch.inference_mode():
            for padded, in_lens, targets, tgt_lens in val_loader:
                padded = padded.to(device)
                log_probs = model(padded, in_lens).transpose(0, 1)
                loss = ctc_loss(log_probs, targets.to(device), in_lens, tgt_lens)
                val_losses.append(float(loss.item()))

        mean_train = float(np.mean(train_losses)) if train_losses else 0.0
        mean_val = float(np.mean(val_losses)) if val_losses else 0.0
        scheduler.step(mean_val)
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d} | train_ctc={mean_train:.4f} | val_ctc={mean_val:.4f} | lr={cur_lr:.5f}", flush=True)

        if mean_val < best_val_loss:
            best_val_loss = mean_val
            patience_left = args.patience
            checkpoint = {
                "state_dict": model.state_dict(),
                "config": {
                    "input_dim": CONTINUOUS_FEATURE_DIM,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "num_classes": num_classes,
                    "dropout": args.dropout,
                    "use_input_norm": args.use_input_norm,
                    "blank_index": 0,
                },
                "id_to_gloss": id_to_gloss,
                "signer_independent_split": signer_independent,
            }
            torch.save(checkpoint, args.output_model)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    vocab_payload = {
        "blank_index": 0,
        "id_to_gloss": id_to_gloss,
        "signer_independent_split": signer_independent,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "test_samples": len(test_s),
        "test_files": test_paths,
    }
    args.output_vocab.write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")
    print(f"Saved best BiGRU+CTC checkpoint to {args.output_model}")


if __name__ == "__main__":
    main()
