# Two-Stage CCTV Traffic Accident Detection Pipeline (Thailand LHT)

Streamlined, zero-leakage, two-stage CCTV accident detection and classification pipeline engineered for **Thailand Left-Hand Traffic (LHT)** with PDPA privacy sanitization, cryptographic provenance verification, and hardened webhook + SMTP/TLS email alerting.

## Architecture & Model Locations (`models/`)

All models live in one consolidated directory (`models -> models.nosync` to avoid iCloud upload of `.pt` weights):

```text
models/
├── base/yolo26m.pt                       # Pretrained COCO YOLO26m base weights
├── stage1/yolo26m_best.pt                # Trained 6-class Stage 1 detector (LHT zero-flip)
└── stage2/
    ├── efficientnet_b7_fold{0,1,2}.pt    # Fold-matched teacher + Meta-Stacker member
    ├── shufflenet_v2_dml_fold{0,1,2}.pt  # Cross-Model DML + Dual-Teacher polished student
    ├── nasnetalarge_dml_fold{0,1,2}.pt   # Cross-Model DML peer
    └── meta_stacker.json                 # Nested-CV 3-architecture ensemble weights & thresholds
```

## Bare-Minimum Codebase Structure (13 modules in `src/`, 4 suites in `tests/`)

| Package | Modules | Responsibility |
| :--- | :--- | :--- |
| `src/common/` | `config.py`, `security.py`, `provenance.py` | Constants/YAML/audit logger, SSRF/HMAC/SMTP/0600 security guards, SHA-256 provenance & pixel/flip visual leakage audit |
| `src/cleaning/` | `clean_and_split.py`, `build_datasets.py` | Video integrity, visual QA, PDPA blur, flip-aware dedup, visual near-dup video-ID clustering, YOLO label validation, leak-free Stage 1 + Stage 2 dataset builder |
| `src/training/` | `stage1_yolo.py`, `stage2_models.py`, `stage2_train.py` | Stage 1 YOLO26m trainer (`fliplr=0.0, flipud=0.0`), Stage 2 backbones/LHT transforms/Focal+LogitAdjusted losses/EMA/calibration, unified 3-fold EffNet-B7 + Cross-Model DML + Nested-CV Meta-Stacker |
| `src/inference/` | `tracker_roi.py`, `alerts.py`, `pipeline.py` | IoU tracker, 4 Thailand LHT ROI rules, hardened rate-limited webhook & STARTTLS/SMTPS email alerting, real-time 2-stage video/RTSP inference CLI |
| `src/evaluation/` | `evaluate.py`, `presentation_viz.py` | Held-out Stage 1 + Stage 2 + zero-leakage test evaluation, confusion matrix & F1 curve plots, 300-DPI professor presentation figures & HTML deck |

## How to Run End-to-End

Activate the virtual environment first:

```bash
source .venv/bin/activate
```

### 1. Rebuild Zero-Leakage Splits & Datasets
Clusters visually near-duplicate frames (normal + horizontal flip) into shared `video_id` groups before group-stratified splitting, then rebuilds `data/stage1_yolo/` and `data/stage2_crops/`:

```bash
python -m src.cleaning.build_datasets
```

### 2. Retrain Stage 1 (YOLO26m 6-Class Detector)
Enforces `fliplr=0.0, flipud=0.0` (Thailand LHT) and exports `models/stage1/yolo26m_best.pt`:

```bash
python -m src.training.stage1_yolo --epochs 10 --imgsz 640 --batch 8
```

### 3. Retrain Stage 2 (3-Fold EffNet-B7 + Cross-Model DML + Nested-CV Meta-Stacker)
Trains fold-matched `EfficientNet-B7` → online bidirectional DML `ShuffleNetV2 x2.0 ↔ NASNet-A` + EffNet KD + dual-teacher ShuffleNet polish → strict per-fold calibrated Nested-CV Meta-Stacker into `models/stage2/`:

```bash
python -m src.training.stage2_train --effnet-epochs 8 --dml-epochs 5 --polish-epochs 3 --batch-size 32
```

### 4. Evaluate, Build Presentation Figures & Verify Provenance

```bash
python -m src.evaluation.evaluate
python -m src.evaluation.presentation_viz
python -m src.common.provenance --build
python -m src.common.provenance --verify
```

### 5. Run Real-Time Inference (with Optional Email & Webhook Alerts)

```bash
export CCTV_SMTP_PASSWORD="your-gmail-app-password"
python -m src.inference.pipeline \
  --source path/to/cctv.mp4 \
  --camera-id cam_bkk_01 \
  --smtp-host smtp.gmail.com \
  --smtp-port 587 \
  --smtp-user yourname@gmail.com \
  --email-to ops@example.com
```

### 6. Run Automated Tests

```bash
pytest -q
```

## Where to Check Results
- **Evaluation Summary**: `logs/evaluation_report.md` and `logs/evaluation_report.json`
- **Confusion Matrix & F1 Curve**: `logs/stage2_confusion_matrix.png`, `logs/stage2_f1_curve.png`
- **Professor Presentation Deck**: `logs/presentation_figures/presentation_dashboard.html` (plus 300-DPI PNG/PDF figures)
- **Dataset Split & Leakage Audit**: `logs/dataset_split_report.json` and `logs/data_provenance_registry.json`
- **Live Alerts & Snapshots**: `logs/alerts.jsonl`, `logs/alert_snapshots/` (owner-only `0600`), dead-letter queues `logs/alerts*_dead_letter.jsonl`

> Previous pre-rewrite full codebase snapshot is safely preserved in git tag `archive-v6-full`.
