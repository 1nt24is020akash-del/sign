# Dataset & Model Requirements

This repository does **not** fabricate datasets, pretrained checkpoints, or synthetic accuracy metrics.

## Expected Datasets

1. **ISL-CSLTR (Continuous Sign Recognition)**
   - Reported poster figures: 687 mapped videos across 101 sentence labels (original corpus reported as 700 videos / 100 sentences).
   - Obtain from the official dataset authors/repository under academic license and place raw videos under `data/raw/isl_csltr/` and mappings under `data/annotations/`.
   - Extract 228-D sequences and generate a dataset audit:
     ```bash
     python ml/continuous/extract_features.py --videos-dir data/raw/isl_csltr --annotations data/annotations/isl_csltr.csv
     ```
   - Train & evaluate BiGRU + CTC:
     ```bash
     python ml/continuous/train.py --npz-dir data/processed/isl_csltr_npz
     python ml/continuous/evaluate.py --npz-dir data/processed/isl_csltr_npz
     ```

2. **RealSign ISL (Fingerspelling Fallback)**
   - Reported poster figures: 25,977 images across 26 classes (`A`–`Z`), 15,598 extracted training samples, 31,196 augmented training samples.
   - Obtain RealSign ISL from its authorised release and place class folders `A/`–`Z/` under `data/raw/realsign_isl/`.
   - Extract 128-D split-safe features (augmentation applied strictly to train split):
     ```bash
     python ml/fingerspelling/extract_features.py --dataset-dir data/raw/realsign_isl
     ```
   - Train primary Random Forest, 7 specialists, and evaluate:
     ```bash
     python ml/fingerspelling/train.py --data-npz data/processed/realsign_128d.npz
     python ml/fingerspelling/train_specialists.py --data-npz data/processed/realsign_128d.npz
     python ml/fingerspelling/evaluate.py --data-npz data/processed/realsign_128d.npz
     ```

## Expected Model Artifacts (`models/manifest.json`)

- `models/mediapipe/holistic_landmarker.task` — MediaPipe Holistic Landmarker bundle
- `models/mediapipe/hand_landmarker.task` — MediaPipe Hand Landmarker bundle
- `models/continuous/bigru_ctc.pth` + `models/metadata/continuous_vocab.json`
- `models/fingerspelling/rf_primary.joblib` + `models/metadata/fingerspelling_metadata.json`
- `models/fingerspelling/specialists/*.joblib` (7 specialist classifiers)

When trained weights are absent, `/api/models/status` reports `unavailable` (or `degraded` if only primary RF is loaded) and live recognition never displays fabricated predictions.
