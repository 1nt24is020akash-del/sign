# System Architecture

## Overview

The **Real-Time Indian Sign Language Translator** combines a React + Vite accessibility frontend with a modular FastAPI + OpenCV + MediaPipe + PyTorch + Scikit-learn backend communicating over REST and binary WebSockets.

## Binary WebSocket Frame Protocol (`/ws/recognition`)

Each captured camera frame (`640×480` unmirrored JPEG) is prefixed with a 12-byte big-endian header (`>Id`):

| Bytes | Type | Description |
|-------|------|-------------|
| `0..3` | `uint32` | Monotonic client frame sequence number |
| `4..11` | `float64` | Client capture timestamp (`performance.now()`) in ms |
| `12..N` | `bytes` | JPEG image payload (`<= MAX_FRAME_BYTES`) |

Sessions maintain an `asyncio.Queue(maxsize=WS_FRAME_QUEUE_SIZE)` with drop-oldest backpressure and offload OpenCV decoding, MediaPipe landmark extraction, and model inference via `asyncio.to_thread`.

## Dual Modular Recognition Pipelines

1. **Continuous Sign Recognition (`228-D -> BiGRU + CTC`)**
   - MediaPipe Holistic extracts 21 left-hand + 21 right-hand + 33 pose `(x, y, z)` landmarks and 3 presence flags (`[left_hand, right_hand, pose]`).
   - Shoulder-centred normalisation translates landmarks by the midpoint of pose shoulders `11` and `12` and scales by 2D shoulder span.
   - Sequences up to `256` frames are evaluated by a bidirectional PyTorch GRU + linear classifier + `log_softmax` and decoded via CTC greedy decoding (`blank_index = 0`).
2. **Adaptive Fingerspelling Fallback (`128-D -> Random Forest + 7 Specialists`)**
   - User-selected fallback extracts 21 left-hand + 21 right-hand `(x, y, z)` landmarks and 2 hand presence flags (`128` floats).
   - Wrist/scale/depth normalisation centres each hand on wrist index `0` and scales by max XY wrist-to-landmark distance.
   - A 300-tree balanced Random Forest produces base probabilities; ambiguous predictions route selectively to up to 7 RF/SVM specialists, averaged temporally every 3rd frame (`sample_stride=3`), and require explicit user confirmation before appending to the active word.
