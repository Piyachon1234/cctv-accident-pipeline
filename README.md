# CCTV Road Accident Detection, Collision Subtype Classification & Alert Pipeline

Two-stage cascaded deep learning pipeline for automated CCTV road accident detection, collision subtype classification, and location/time-aware email alerting tailored to Thailand Left-Hand Traffic (LHT) roadways.

## System Architecture

```text
CCTV Frame / Video / RTSP
   │
   ▼
Stage 1: YOLO26m (train_yolo.py)
   │  1-class accident localization (640×640, LHT zero-flip, val-optimal conf=0.35)
   ├──► +20% padded ROI crop ──► Stage 2A: Binary Verifier (ShuffleNetV2 x2.0)
   │                               0_normal vs 1_accident (high-precision false-alarm gate)
   │                               │ (if confirmed >= threshold)
   └──► Full uncropped frame ──────┴──► Stage 2B: 4-Class Subtype Classifier (ShuffleNetV2 x2.0)
                                           0_normal / 1_rear_end / 2_t_bone / 3_sideswipe
                                           (full-frame domain parity, pure argmax)
                                           │ (single image or N consecutive video frames)
                                           ▼
                                        Alert Engine (detect.py + alert.py + cameras.json)
                                           • Annotated evidence snapshot + ASCII footer bar
                                           • Thai UTF-8 SMTP TLS email (WHAT / WHERE / WHEN)
                                           • Asia/Bangkok (UTC+7 BE + ISO-8601) & Google Maps GPS
                                           • Per-camera cooldown (isolated from --dry-run) + 0600 JSONL log
```

## Repository Structure

```text
cctv-accident-pipeline/
├── train_yolo.py         # Stage 1: Prepare zero-leakage YOLO dataset + train/eval YOLO26m
├── train_classifier.py   # Stage 2A (binary) & 2B (multiclass): ShuffleNetV2 / EfficientNet-B7 / NASNet-A
├── detect.py             # End-to-end inference (image / dir / video / RTSP) + Stage 2A/2B + snapshot + alert
├── alert.py              # Thai UTF-8 SMTP TLS alert engine, cameras.json GPS resolver, UTC+7, cooldown, JSONL
├── cameras.json          # CCTV camera registry (location, road, province, GPS lat/lon)
├── requirements.txt      # Reproducible Python dependency bounds (incl. tzdata & pytest)
├── .env.example          # Safe SMTP / recipient template (copy to .env; never commit .env)
├── .gitignore            # Excludes .env, data/, models/, *.pt, results/, runs/
└── tests/
    └── test_system.py    # Fast CPU-only pytest suite covering data splits, inference, alerting & security
```

Runtime directories (`data/`, `models/`, `results/`) are intentionally gitignored and created automatically when running the scripts.

## Setup & Installation

Tested on **Python 3.13.7** (macOS Apple Silicon MPS / CPU; cross-platform safe on Linux/Windows via `tzdata` and fixed `UTC+7` fallback).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Configure SMTP alert credentials (for live email sending; not required for --dry-run)
cp .env.example .env
chmod 600 .env
# Edit .env with your SMTP_USER, SMTP_PASSWORD (App Password), and ALERT_EMAIL
```

## Usage (CLI Commands)

### 1. Stage 1 — Train / Evaluate YOLO26m (`train_yolo.py`)
```bash
# Train & evaluate on held-out Test split (saves models/yolo26m_best.pt & results/yolo_metrics.json)
.venv/bin/python train_yolo.py --epochs 8 --imgsz 640 --batch 16

# Evaluate existing checkpoint only
.venv/bin/python train_yolo.py --eval-only --batch 16
```

### 2. Stage 2A & 2B — Train / Evaluate Classifiers (`train_classifier.py`)
```bash
# Stage 2A: 2-class Binary Verifier (writes models/*_best.pt & results/classifier_metrics.json)
.venv/bin/python train_classifier.py --dataset binary --epochs 5 --batch-size 32

# Stage 2B: 4-class Collision Subtype Classifier (writes models/multiclass/*_best.pt & results/classifier_multiclass_metrics.json)
.venv/bin/python train_classifier.py --dataset multiclass --epochs 5 --batch-size 32

# Evaluate existing checkpoints on CPU/MPS without retraining
.venv/bin/python train_classifier.py --dataset binary --eval-only
.venv/bin/python train_classifier.py --dataset multiclass --eval-only --models-dir models/multiclass
```

### 3. End-to-End Detection & Alerting (`detect.py`)
```bash
# Dry-run on a single image, folder, video (.mp4), or webcam (0) with Stage 1 + 2A + 2B
.venv/bin/python detect.py \
  --source path/to/frame_or_video.mp4 \
  --camera cam_01 \
  --yolo-conf 0.35 \
  --confirm-frames 3 \
  --dry-run

# Disable Stage 2B subtype model (run Stage 1 + Stage 2A only)
.venv/bin/python detect.py --source path/to/image.jpg --camera cam_01 --subtype-cls none --dry-run
```
- Override location safely: passing `--location "<Custom Place>"` without `--lat/--lon` clears the default camera's GPS coordinates so mismatched coordinates are never attached.
- Live alerting: omit `--dry-run` and pass `--email <recipient>` (or set `ALERT_EMAIL` in `.env`). Transient SMTP/network errors are logged and never crash live video/RTSP loops.

### 4. Standalone Email Alert Test (`alert.py`)
```bash
.venv/bin/python alert.py \
  --to safety-ops@example.com \
  --camera cam_01 \
  --type "ชนท้าย (Rear-End)" \
  --confidence 0.95 \
  --stage1-conf 0.72 \
  --dry-run
```

### 5. Automated Test Suite (`pytest`)
```bash
.venv/bin/pytest -v tests/test_system.py
```

## Anti-Leakage & Evaluation Protocol (0/0/0)

Every dataset split enforces a **3-layer within-dataset zero-leakage guard** plus **cross-stage alignment**:
1. **Video/Clip Grouping (`shared_video_ids = 0`)**: Frames from the same `video_id` are never split across `train`/`val`/`test`.
2. **Exact Deduplication (`shared_md5 = 0`)**: Byte-identical images are removed prior to splitting.
3. **Perceptual Near-Duplicate Clustering (`cross_split_dhash_le_6 = 0`)**: 64-bit `dHash` (`9×8` grayscale, Hamming distance `<= 6`) clusters visually near-identical frames together with a percolation guard to prevent transitive mega-clusters.
4. **Cross-Stage Zero-Leakage (`yolo_dataset` ↔ `cls_dataset` = `0/0/0`)**: `train_classifier.py --dataset binary` pins every cluster/video matching `data/yolo_dataset` to the exact same `train`/`val`/`test` partition and verifies zero cross-stage leakage (`cross_stage_audit` in `data/cls_dataset/split_summary.json`).
5. **Strict Val-Only Tuning & LHT Preservation**: Confidence thresholds (`yolo_conf=0.35`, binary `best_threshold`) and best checkpoints are selected strictly on `val`; horizontal/vertical flips (`fliplr=0.0, flipud=0.0`) are disabled to preserve Left-Hand Traffic geometry.

## Benchmark Summary (Held-Out Test Splits, 0/0/0 Within & Cross-Stage Verified)

Full IEEE-grade technical evaluation tables, curves, stratified validity analysis, and statistical tests are archived in `results/is_statistical_audit.json` and `results/evaluation_technique.pdf` (6-page A4 report).

### Stage 1 & Stage 2 Model Comparison

| Stage | Model (Input / Params / GFLOPs) | Key Held-Out Test Metrics (Video-Block 95% CI) | Artifact JSON |
| --- | --- | --- | --- |
| **Stage 1** | **YOLO26m** (`640×640`, `21.77M`, `74.33 GFLOPs`, `conf=0.35`) | `n=993` (`374` vids): `mAP@0.5 = 0.6982`, `mAP@0.5:0.95 = 0.3882`, `P = 0.6836`, `R = 0.6632`, `F1 = 0.6732` | `results/yolo_metrics.json` |
| **Stage 2A** | **ShuffleNetV2 x2.0** *(Active, `224×224`, `5.35M`, `1.16 GFLOPs`, `thr=0.76`)* | `n=1,507` (`382` vids, Cross-Stage `0/0/0`): `Acc = 97.94% [96.70–98.91%]`, `F1 = 96.76%`, `MCC = 0.9527`, `Spec = 99.12%`, `AUC = 0.9930`, `ECE15 = 0.0341`, `Brier = 0.0176`, **`FAR = 0.88%`** *(lowest)* | `results/classifier_metrics.json` |
| **Stage 2A** | EfficientNet-B7 (`224×224`, `63.79M`, `10.34 GFLOPs`, `thr=0.53`) | `Acc = 98.01% [96.97–98.92%]`, `F1 = 96.89%`, `MCC = 0.9543`, `AUC = 0.9918`, `ECE15 = 0.0361`, `FAR = 1.27%` *(McNemar vs ShuffleNetV2 `p_holm = 1.000`, ns)* | `results/classifier_metrics.json` |
| **Stage 2A** | NASNet-A-Large (`224×224`, `84.73M`, `20.56 GFLOPs`, `thr=0.64`) | `Acc = 97.48% [96.46–98.32%]`, `F1 = 96.05%`, `MCC = 0.9421`, `AUC = 0.9947`, `ECE15 = 0.0367`, `FAR = 1.47%` *(McNemar vs ShuffleNetV2 `p_holm = 0.768`, ns)* | `results/classifier_metrics.json` |
| **Stage 2B** | **ShuffleNetV2 x2.0** *(Active, 4-Class Pure `argmax`, Full-Frame)* | `n=401` (`62` clips / `108` segs): **Frame `Acc = 64.59% [57.00–72.23%]`**, **`Macro-F1 = 0.5319`**, **`MCC = 0.4862`**, **`FAR = 10.53%`**, **`ECE15 = 0.1044`**, Clip 4c `58.06%`, **Seg 4c `75.93%` / 3c `80.56%`**, **Rear vs Lateral `85.65%`** (`n=230`) — **wins `p_holm = 0.001275 < 0.01`** | `results/classifier_multiclass_metrics.json` |
| **Stage 2B** | EfficientNet-B7 (4-Class Pure `argmax`) | Frame `Acc = 56.86%`, `Macro-F1 = 0.4525`, `MCC = 0.3617`, `FAR = 11.11%`, Clip 4c `43.55%`, Seg 4c `64.81%` / 3c `69.44%`, Rear vs Lateral `86.09%` | `results/classifier_multiclass_metrics.json` |
| **Stage 2B** | NASNet-A-Large (4-Class Pure `argmax`) | Frame `Acc = 55.86%`, `Macro-F1 = 0.4709`, `MCC = 0.3520`, `FAR = 20.47%`, Clip 4c `50.00%`, Seg 4c `63.89%` / 3c `69.44%`, Rear vs Lateral `78.70%` | `results/classifier_multiclass_metrics.json` |

### Synchronized Batch=1 Streaming Latency (Apple M4 MPS & CPU)

| Pipeline Path (Active ShuffleNetV2 x2.0) | Batch=1 Streaming MPS (`torch.mps.synchronize()`, `n=60`) | Batched MPS Throughput (`b=16/32`) | Batch=1 CPU (`8 threads`, `960×720`) |
| --- | --- | --- | --- |
| **Stage 1 Only (YOLO26m — Normal Traffic >95%)** | **`37.10 ms`** (`p50=36.86`, `p95=39.48`, **`27.0 FPS`**) | `2.68 ms` (`373.4 FPS`, `b=16`) | `91.67 ms` (`10.91 FPS`) |
| **Stage 1 + Stage 2A (Binary Gate)** | **`43.91 ms`** (`p95=47.09`, **`22.8 FPS`**) *(vs EffNet `82.68 ms`, NASNet `104.97 ms`)* | `5.24 ms` (`190.8 FPS`) | `137.10 ms` (`7.29 FPS`) |
| **Full 3-Stage (YOLO26m + 2A + 2B Subtype)** | **`56.04 ms`** (`p95=60.56`, **`17.8 FPS`**) *(vs EffNet `128.15 ms`, NASNet `176.19 ms`)* | `7.39 ms` (`135.3 FPS`) | `182.82 ms` (`5.47 FPS`) |

### True Zero-Cross-Stage-Leakage End-to-End Ablation (`n=993` Unseen Test Frames, `Stage 2A thr=0.76`)

| YOLO Conf | Stage 1 Only (`P / R / F1 / FAR / FP`) | Stage 1 + Stage 2A (`P / R / F1 / FAR / FP`) | FP Filtered / TP Lost | FAR Reduction | MCC (`S1 -> S1+2A`) |
| --- | --- | --- | --- | --- | --- |
| `0.20` | `96.74% / 93.91% / 95.30% / 2.55% (14)` | `97.62% / 92.55% / 95.02% / 1.82% (10)` | `-4 / -6` | **`-28.6%`** | `0.9165 -> 0.9129` |
| `0.25` | `96.68% / 92.10% / 94.34% / 2.55% (14)` | `97.57% / 90.74% / 94.04% / 1.82% (10)` | `-4 / -6` | **`-28.6%`** | `0.9005 -> 0.8972` |
| `0.35` *(Val-Opt)* | `97.06% / 81.94% / 88.86% / 2.00% (11)` | `97.83% / 81.26% / 88.78% / 1.45% (8)` | `-3 / -3` | **`-27.5%`** | `0.8201 -> 0.8214` |
| `0.40` *(Strict)* | `97.37% / 75.17% / 84.84% / 1.64% (9)` | **`97.94%` / `74.94%` / `84.91%` / `1.27%` (7)** | `-2 / -1` | **`-22.6%`** | `0.7692 -> 0.7723` |

- **Thailand Zero-Shot Cross-Domain (`51` accident + `5` normal `normal_01..05.jpg`, `Stage 2A thr=0.76`)**: `3/51 (5.88%, Wilson CI [2.0%, 15.9%])` at `conf=0.40/0.35`, `6/51 (11.76%)` at `conf=0.25`, `9/51 (17.65%)` at `conf=0.15`, with **`0/5 (0.0%, Wilson CI [0.0%, 43.5%])`** false alarms on normal Thai roadways across all thresholds. Live `thai_cm_03` (`thai_scene_03.jpg`) verification: Stage 1 `43.19%`, Stage 2A `99.14%`, Stage 2B `ชนท้าย (Rear-End)`.

## Dataset Provenance & Backbone Citations

Raw corpora stored locally under `data/raw/` (excluded from git; obtain under each dataset's respective license):
- **`bmd45_normal_cctv`**: Normal traffic CCTV frames (`0_normal` negative corpus).
- **`hf_cctv_accidents`**: Hugging Face CCTV road accident frames with YOLO bounding-box annotations.
- **`hf_hien_accidents`**: Hugging Face road accident detection frames with YOLO bounding-box annotations.
- **`sherlockab_cctv`**: Balanced CCTV accident/normal frames for binary evaluation.
- **`caviar_nexar_multiclass`**: Multi-class road collision clips (`0_normal`, `1_rear_end`, `2_t_bone`, `3_sideswipe`) for Stage 2B subtype classification.

Key model architectures cited in this work:
- **YOLO26**: Ultralytics YOLO framework (`ultralytics`).
- **ShuffleNetV2**: N. Ma, X. Zhang, H.-T. Zheng, and J. Sun, *"ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design,"* ECCV 2018.
- **EfficientNet**: M. Tan and Q. V. Le, *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,"* ICML 2019.
- **NASNet**: B. Zoph, V. Vasudevan, J. Shlens, and Q. V. Le, *"Learning Transferable Architectures for Scalable Image Recognition,"* CVPR 2018.

## CCTV Privacy, Security & PDPA Notice

Deploying automated CCTV analytics involves personal data (vehicle license plates, faces, camera GPS metadata, and operator emails) governed by **Thailand's Personal Data Protection Act B.E. 2562 (PDPA)** and institutional ethics guidelines:
- **Transport & Secret Hygiene**: `alert.py` enforces verified TLS (`ssl.create_default_context()`), strips C0/DEL control characters against email header injection, restricts `results/alerts_log.jsonl` to `0600` permissions (best-effort), keeps `.env` untracked, and never logs SMTP passwords.
- **Anonymization & Retention**: Current evidence snapshots (`results/alert_snapshots/`) are unblurred full/annotated CCTV frames intended for authorized emergency-response review. Before sharing snapshots externally or publishing datasets/figures, operators MUST enable automated face and license-plate redaction/blurring, enforce strict retention/deletion windows on snapshots and JSONL logs, and maintain human-in-the-loop verification prior to dispatch.
