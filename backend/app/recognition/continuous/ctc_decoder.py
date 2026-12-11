"""CTC greedy decoder with proper blank removal and repeated-token rules."""

from __future__ import annotations

from typing import Dict, List, Sequence


def ctc_greedy_decode(
    token_ids: Sequence[int],
    blank_index: int = 0,
    valid_length: int | None = None,
) -> List[int]:
    """Collapse consecutive duplicates and remove blanks while preserving blank-separated repeats."""
    limit = len(token_ids) if valid_length is None else min(len(token_ids), valid_length)
    decoded: List[int] = []
    prev_token: int | None = None

    for idx in range(limit):
        token = int(token_ids[idx])
        if token == blank_index:
            prev_token = None
            continue
        if token != prev_token:
            decoded.append(token)
        prev_token = token
    return decoded


def decode_gloss_sequence(
    log_probs: "np.ndarray | torch.Tensor",
    id_to_gloss: Dict[int, str],
    blank_index: int = 0,
    valid_length: int | None = None,
) -> tuple[List[str], float]:
    """Decode [T, C] log-probabilities into a gloss sequence and mean frame confidence."""
    import numpy as np

    arr = log_probs.detach().cpu().numpy() if hasattr(log_probs, "detach") else np.asarray(log_probs)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return [], 0.0

    limit = arr.shape[0] if valid_length is None else min(arr.shape[0], valid_length)
    if limit <= 0:
        return [], 0.0

    sliced = arr[:limit]
    best_ids = np.argmax(sliced, axis=-1)
    best_probs = np.exp(np.max(sliced, axis=-1))

    token_ids = ctc_greedy_decode(best_ids.tolist(), blank_index=blank_index, valid_length=limit)
    glosses = [id_to_gloss[tid] for tid in token_ids if tid in id_to_gloss and id_to_gloss[tid]]

    non_blank_mask = best_ids != blank_index
    if np.any(non_blank_mask):
        confidence = float(np.mean(best_probs[non_blank_mask]))
    else:
        confidence = float(np.mean(best_probs))
    return glosses, round(confidence, 4)
