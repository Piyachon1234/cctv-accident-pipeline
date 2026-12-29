# CCTV Road Accident Detection, Collision Subtype Classification & Alert Pipeline

Two-stage cascaded deep learning pipeline for automated CCTV road accident detection, collision subtype classification, and location/time-aware email alerting tailored to Thailand Left-Hand Traffic (LHT) roadways, with **Guo et al. (ICML 2017)** out-of-fold (OOF) temperature-scaled probability calibration.

## System Architecture

```text
CCTV Frame / Video / RTSP
   │
   ▼
Stage 1: YOLO26m (train_yolo26m.py)
   │  1-class accident localization (640×640, 10 ep, LHT zero-flip, val-optimal conf=0.35)
   ├──► +20% padded ROI crop ──► Stage 2A: Binary Verifier (ShuffleNetV2 x2.0)
   │                               0_normal vs 1_accident (5-Fold CV + Full-Dev Refit, OOF_thr=0.51, T*=0.618)
   │                               │ (if calibrated P(accident) >= 0.51)
   └──► Full uncropped frame ──────┴──► Stage 2B: 4-Class Subtype Classifier (ShuffleNetV2 x2.0)
                                           0_normal / 1_rear_end / 2_t_bone / 3_sideswipe
                                           (5-Fold CV + Full-Dev Refit, full-frame parity, pure argmax, T*=1.504)
                                           │ (single image or N consecutive video frames)
                                           ▼
                                        Alert Engine (detect.py + alert.py + cameras.json)
                                           • Annotated evidence snapshot + ASCII footer bar
                                           • Thai UTF-8 SMTP TLS email (WHAT / WHERE / WHEN)
                                           • Asia/Bangkok (UTC+7 BE + ISO-8601) & Google Maps GPS
                                           • Per-camera cooldown (isolated from --dry-run) + 0600 JSONL log
```

## Repository Structure

Compact modular codebase: **`1,151` core Python lines across 7 files** (`+ 9` lines `.env.example` = **`1,160` lines total**; plus `cameras.json` `37` lines and `requirements.txt` `12` lines).

```text
cctv-accident-pipeline/
├── train_yolo26m.py          # (127 lines) Stage 1: Prepare 0/0/0 YOLO dataset + train/eval YOLO26m
├── train_shufflenet_v2.py    # ( 21 lines) Stage 2A/2B Active Winner: ShuffleNetV2 x2.0 CLI runner
├── train_efficientnet_b7.py  # ( 21 lines) Stage 2A/2B Baseline: EfficientNet-B7 CLI runner
├── train_nasnet_a_large.py   # ( 19 lines) Stage 2A/2B Baseline: NASNet-A-Large CLI runner
├── classifier_core.py        # (650 lines) Shared Stage 2 engine: 3-Layer 0/0/0, 5-Fold CV, OOF Calibration
├── detect.py                 # (187 lines) End-to-end inference: Stage 1 + 2A + 2B + evidence snapshot + alert
├── alert.py                  # (126 lines) Alert engine: Thai UTF-8 SMTP TLS, GPS resolver, UTC+7 BE/ISO, 0600 JSONL
├── cameras.json              # ( 37 lines) CCTV camera registry (5 cameras: location, road, province, GPS lat/lon)
├── requirements.txt          # ( 12 lines) Reproducible Python dependency bounds (incl. tzdata)
├── .env.example              # (  9 lines) Safe SMTP / recipient template (copy to .env; never commit .env)
└── .gitignore                # Excludes .env, data/, models/, *.pt, results/, runs/
```

Runtime directories (`data/`, `models/`, `results/`) are intentionally gitignored and created automatically when running the scripts.

## Setup & Installation

Tested on **Python 3.13.7** (macOS Apple Silicon M4 MPS / CPU; cross-platform safe on Linux/Windows via `tzdata` and fixed `UTC+7` fallback).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Configure SMTP alert credentials (for live email sending; not required for --dry-run)
cp .env.example .env
chmod 600 .env
# Edit .env with your SMTP_USER, SMTP_PASSWORD (App Password), and ALERT_EMAIL
```

## Usage (CLI Commands)

### 1. Stage 1 — Train / Evaluate YOLO26m (`train_yolo26m.py`)
```bash
# Train & evaluate on held-out Test split (saves models/yolo26m_best.pt & results/yolo_metrics.json)
.venv/bin/python train_yolo26m.py --epochs 10 --close-mosaic 2 --warmup-epochs 1.0 --imgsz 640 --batch 8

# Evaluate existing checkpoint only
.venv/bin/python train_yolo26m.py --eval-only --batch 8
```

### 2. Stage 2A & 2B — Train, Calibrate & Evaluate Classifiers (Per-Model & All-3 Comparison)
```bash
# Train/evaluate a single model directly via its per-model script (Stage 2A binary or Stage 2B multiclass)
.venv/bin/python train_shufflenet_v2.py --dataset binary --cv-folds 5 --epochs 5 --batch-size 32
.venv/bin/python train_efficientnet_b7.py --dataset binary --cv-folds 5 --epochs 5 --batch-size 32
.venv/bin/python train_nasnet_a_large.py --dataset binary --cv-folds 5 --epochs 5 --batch-size 32

# Run all 3 models with 5-Fold StratifiedGroupKFold CV + OOF Temperature Scaling + Full-Dev Refit + statistical tests
# Stage 2A (Binary Verifier): writes models/*_best.pt, results/cv_binary.json, results/classifier_metrics.json
.venv/bin/python classifier_core.py --dataset binary --cv-folds 5 --epochs 5 --batch-size 32

# Stage 2B (4-Class Collision Subtype): writes models/multiclass/*_best.pt, results/cv_multiclass.json, results/classifier_multiclass_metrics.json
.venv/bin/python classifier_core.py --dataset multiclass --cv-folds 5 --epochs 5 --batch-size 32

# Post-hoc Guo et al. (ICML 2017) OOF Temperature Scaling on existing checkpoints without retraining weights
.venv/bin/python classifier_core.py --dataset binary --calibrate-oof
.venv/bin/python classifier_core.py --dataset multiclass --calibrate-oof --models-dir models/multiclass

# Evaluate existing calibrated checkpoints on CPU/MPS without retraining (all 3 models or single per-model script)
.venv/bin/python classifier_core.py --dataset binary --eval-only
.venv/bin/python classifier_core.py --dataset multiclass --eval-only --models-dir models/multiclass
.venv/bin/python train_shufflenet_v2.py --dataset binary --eval-only
```

### 3. End-to-End Detection & Alerting (`detect.py`)
```bash
# Dry-run on a single image, folder, video (.mp4), or webcam (0) with Stage 1 + calibrated Stage 2A + 2B
.venv/bin/python detect.py \
  --source results/thai_curated/thai_scene_04.jpg \
  --camera cam_01 \
  --yolo-conf 0.35 \
  --confirm-frames 3 \
  --email safety-ops@example.com \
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
  --confidence 1.0000 \
  --stage1-conf 0.3981 \
  --dry-run
```

## Anti-Leakage & Evaluation Protocol (0/0/0)

Every dataset split enforces a **3-layer within-dataset zero-leakage guard**, **cross-stage alignment**, and **per-fold 5-fold CV zero-leakage verification**:
1. **Video/Clip Grouping (`shared_video_ids = 0`)**: Frames from the same `video_id` are never split across `train`/`val`/`test` or CV folds.
2. **Exact Deduplication (`shared_md5 = 0`)**: Byte-identical images are removed prior to splitting.
3. **Perceptual Near-Duplicate Clustering (`cross_split_dhash_le_6 = 0`)**: 64-bit `dHash` (`9×8` grayscale, Hamming distance `<= 6`) clusters visually near-identical frames together with a percolation guard to prevent transitive mega-clusters.
4. **Cross-Stage Zero-Leakage (`yolo_dataset` ↔ `cls_dataset` = `0/0/0`)**: `classifier_core.py --dataset binary` (and per-model Stage 2 runners) pins all `2,505` matching clusters to the exact same `train`/`val`/`test` partition as `data/yolo_dataset` (`0` conflicts, `0` cross-stage leaks verified in `data/cls_dataset/split_summary.json`).
5. **Strict Val/OOF-Only Tuning, Post-Hoc Calibration & LHT Preservation**: Stage 1 `yolo_conf = 0.35` is selected strictly on `val` (`n=978`); Stage 2A/2B scalar temperatures (`T*`, Guo et al. ICML 2017), binary decision thresholds (`OOF_thr`), and Full-Dev Refit epoch counts (median best fold epoch) are derived strictly from 5-fold out-of-fold predictions on `dev` without touching the held-out `test` split. Horizontal/vertical flips (`fliplr=0.0, flipud=0.0`) are disabled across all stages to preserve Left-Hand Traffic geometry.

### Stratified Group 5-Fold Cross-Validation Results (Dev Pool, 5/5 Folds 0/0/0 Verified)

Both Stage 2A (`dev = 8,261`, `2,003` clusters) and Stage 2B (`dev = 2,531`, `343` clusters) were evaluated with `StratifiedGroupKFold(n_splits=5)` (`AdamW lr=3e-4, weight_decay=1e-2, batch=32, 5 ep/fold`), followed by **OOF Temperature Scaling** and **Full-Dev Refit** at the median best epoch before one-shot evaluation on the untouched held-out `test` split. Statistical significance across folds uses the **Nadeau-Bengio corrected resampled t-test** (`df = 4`, Holm-Bonferroni `m = 3`) alongside **OOF Exact McNemar** (`m = 3`).

| Stage (Dev Pool) | Model | 5-Fold CV F1 (`mean ± SD`, `95% t-CI`) | 5-Fold CV Acc (`mean ± SD`) | CV FAR (`mean ± SD`) | OOF Thr / `T*` / Refit Ep | Significance vs Active (`ShuffleNetV2`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Stage 2A** (`dev=8,261`, 5/5 `0/0/0`) | **ShuffleNetV2 x2.0** *(Active)* | **`0.9800 ± 0.0073`** `[0.9709–0.9891]` | **`98.70% ± 0.46%`** | **`0.85% ± 0.32%`** | `0.51` / `0.618` / `4 ep` | **Wins 5/5 folds** (`OOF F1 = 0.9802`, `OOF ECE 0.0347 -> 0.0076`) |
| **Stage 2A** (`dev=8,261`) | EfficientNet-B7 | `0.9689 ± 0.0101` `[0.9564–0.9815]` | `97.98% ± 0.64%` | `1.56% ± 0.26%` | `0.66` / `0.696` / `4 ep` | NB `raw p = 0.0375` (`p_holm = 0.0750`); **OOF McNemar `p_holm = 7.0e-6`** |
| **Stage 2A** (`dev=8,261`) | NASNet-A-Large | `0.9583 ± 0.0094` `[0.9466–0.9699]` | `97.29% ± 0.58%` | `2.03% ± 0.21%` | `0.51` / `0.729` / `4 ep` | **NB `p_holm = 0.0044 < 0.01`**; **OOF McNemar `p_holm < 1e-6`** |
| **Stage 2B** (`dev=2,531`, 5/5 `0/0/0`) | **ShuffleNetV2 x2.0** *(Active)* | **`0.5394 ± 0.0284`** `[0.5041–0.5747]` | **`60.98% ± 2.26%`** | `19.56% ± 9.19%` | `argmax` / `1.504` / `3 ep` | **Wins 5/5 folds** (`OOF Macro-F1 = 0.5446`, `OOF ECE 0.0975 -> 0.0331`) |
| **Stage 2B** (`dev=2,531`) | EfficientNet-B7 | `0.4744 ± 0.0304` `[0.4367–0.5121]` | `56.69% ± 2.72%` | `13.91% ± 0.91%` | `argmax` / `1.733` / `3 ep` | **NB `p_holm = 0.0014 < 0.01`** (`t = 10.54`); **OOF McNemar `p_holm = 5.1e-5`** |
| **Stage 2B** (`dev=2,531`) | NASNet-A-Large | `0.4739 ± 0.0276` `[0.4395–0.5082]` | `55.35% ± 1.24%` | `20.70% ± 5.85%` | `argmax` / `1.943` / `3 ep` | **NB `p_holm = 0.0263 < 0.05`** (`t = 4.25`); **OOF McNemar `p_holm < 1e-6`** |

## Benchmark Summary (Untouched Held-Out Test Splits, 0/0/0 Verified, Updated 29/12/2569 / 2026-12-29)

Full IEEE-grade technical evaluation tables, curves, 5-fold CV breakdowns, Guo et al. (ICML 2017) OOF calibration analysis, stratified validity analysis, statistical tests, and real-image visual verification galleries are archived in `results/is_statistical_audit.json`, `results/evaluation_technique.pdf` (6-page A4 IEEE report), and `results/real_image_test_results.pdf` (3-page A4 real-image test gallery).

### Stage 1 & Stage 2 Held-Out Test Comparison (Calibrated Full-Dev Refit Models)

| Stage | Model (Input / Params / GFLOPs / Calibration) | Key Held-Out Test Metrics (Video-Block 95% CI) | Artifact JSON |
| --- | --- | --- | --- |
| **Stage 1** | **YOLO26m** (`640×640`, `21.77M`, `74.33 GFLOPs`, `10 ep, b=8, conf=0.35`) | `n=993` (`374` vids): **`mAP@0.5 = 0.6573`**, `mAP@0.5:0.95 = 0.3795`, `P = 0.6835`, `R = 0.6384`, **`F1 = 0.6602`** *(Val `n=978`: `F1 = 0.6926`, `mAP@0.5 = 0.6924`; batched MPS `2.34 ms / 427.9 FPS`)* | `results/yolo_metrics.json` |
| **Stage 2A** | **ShuffleNetV2 x2.0** *(Active, `224×224`, `5.35M`, `1.16 GFLOPs`, `OOF_thr=0.51`, `T*=0.618`)* | `n=1,507` (`382` vids, Cross-Stage `0/0/0`): **`Acc = 98.21% [96.98–99.20%]`**, **`F1 = 97.18% [95.30–98.75%]`**, **`MCC = 0.9589`**, **`Spec = 99.32%`**, `AUC = 0.9864`, `PR-AUC = 0.9885`, **`ECE15 = 0.0346 -> 0.0075 (-78.3%)`**, **`NLL = 0.0629`**, **`Brier = 0.0141`**, **`FAR = 0.68%`** *(lowest; Clip Acc `94.24%`, Seg Acc `97.84%`, MPS `399.1 FPS`)* | `results/classifier_metrics.json` |
| **Stage 2A** | EfficientNet-B7 (`224×224`, `63.79M`, `10.34 GFLOPs`, `OOF_thr=0.66`, `T*=0.696`) | `Acc = 97.61% [96.48–98.69%]`, `F1 = 96.27%`, `MCC = 0.9452`, `Spec = 98.43%`, `AUC = 0.9933`, `ECE15 = 0.0286 -> 0.0104 (-63.6%)`, `NLL = 0.0892`, `Brier = 0.0209`, `FAR = 1.57%`, Clip Acc `91.62%` *(Clip McNemar vs ShuffleNetV2 `p_holm = 0.0190 < 0.05`)*, MPS `49.4 FPS` | `results/classifier_metrics.json` |
| **Stage 2A** | NASNet-A-Large (`224×224`, `84.73M`, `20.56 GFLOPs`, `OOF_thr=0.51`, `T*=0.729`) | `Acc = 97.01% [95.84–98.04%]`, `F1 = 95.33%`, `MCC = 0.9314`, `Spec = 98.14%`, `AUC = 0.9895`, `ECE15 = 0.0366 -> 0.0181 (-50.5%)`, `NLL = 0.1096`, `Brier = 0.0249`, `FAR = 1.86%` *(Frame McNemar vs ShuffleNetV2 `p_holm = 0.0153 < 0.05`)*, MPS `36.1 FPS` | `results/classifier_metrics.json` |
| **Stage 2B** | **ShuffleNetV2 x2.0** *(Active, 4-Class Pure `argmax`, Full-Frame, `T*=1.504`)* | `n=401` (`62` clips / `108` segs): **Frame `Acc = 65.59% [58.29–73.52%]`**, **`Macro-F1 = 0.5497 [0.4835–0.6161]`**, **`MCC = 0.5060`**, `ECE15 = 0.0898 -> 0.0705 (-21.5%)`, **`NLL = 0.9171`**, `Rear-End F1 = 0.802`, `T-Bone F1 = 0.503`, Clip 4c `54.84%`, **Seg 4c `75.93%` / 3c `81.48%`**, **Rear vs Lateral `86.09%`** (`n=230`), MPS `288.2 FPS` | `results/classifier_multiclass_metrics.json` |
| **Stage 2B** | EfficientNet-B7 (4-Class Pure `argmax`, `T*=1.733`) | Frame `Acc = 62.59% [54.92–70.82%]`, `Macro-F1 = 0.4941`, `MCC = 0.4588`, **`ECE15 = 0.1598 -> 0.0508 (-68.2%)`**, `NLL = 0.9991`, `Rear-End F1 = 0.814`, `T-Bone F1 = 0.274`, Clip 4c `56.45%`, Seg 4c `72.22%` / 3c `75.00%`, Rear vs Lateral `82.17%`, MPS `48.5 FPS` | `results/classifier_multiclass_metrics.json` |
| **Stage 2B** | NASNet-A-Large (4-Class Pure `argmax`, `T*=1.943`) | Frame `Acc = 54.11% [46.37–63.09%]`, `Macro-F1 = 0.4272`, `MCC = 0.3184`, `ECE15 = 0.2272 -> 0.0715 (-68.5%)`, `NLL = 1.0870`, `Rear-End F1 = 0.641`, `T-Bone F1 = 0.236`, Clip 4c `40.32%`, Seg 4c `62.96%` / 3c `65.74%`, Rear vs Lateral `76.09%`, MPS `35.3 FPS` | `results/classifier_multiclass_metrics.json` |

> **Guo et al. (ICML 2017) OOF Calibration Finding**: Across all **6/6** models, post-hoc OOF Temperature Scaling (`--calibrate-oof`) lowers Held-Out Test `ECE-15` by **`-21.5%` to `-78.3%`** and reduces both Test `NLL` (`-3.6%` to `-18.9%`) and `Brier` (`-0.5%` to `-10.7%`) with zero test leakage. Stage 2A learns `T* < 1` (`0.618 / 0.696 / 0.729`) to correct mild `label_smoothing=0.05` underconfidence, whereas Stage 2B exhibits strictly monotonic `T* > 1` (`1.504 -> 1.733 -> 1.943`) across capacity (`5.35M -> 63.80M -> 84.74M` params), directly reproducing Guo et al.'s capacity-overconfidence theorem.

### Synchronized Batch=1 Streaming Latency (Apple M4 MPS & CPU)

| Pipeline Path (Active ShuffleNetV2 x2.0) | Batch=1 Streaming MPS (`torch.mps.synchronize()`, `n=60`) | Batched MPS Throughput (`b=8/32`) | Batch=1 CPU (`8 threads`, `960×720`, `n=10`) |
| --- | --- | --- | --- |
| **Stage 1 Only (YOLO26m — Normal Traffic >95%)** | **`32.15 ms`** (`p50=32.11`, `p95=32.59`, **`31.1 FPS`** *> 30 FPS*) | `2.34 ms` (`427.9 FPS`, `b=8`) | `85.01 ms` (`11.76 FPS`) |
| **Stage 1 + Stage 2A (Binary Gate)** | **`41.23 ms`** (`p95=41.73`, **`24.3 FPS`**) *(vs EffNet `73.71 ms`, NASNet `100.29 ms`)* | `4.85 ms` (`206.2 FPS`; 2A `2.51 ms / 399.1 FPS`) | `132.21 ms` (`7.56 FPS`) |
| **Full 3-Stage (YOLO26m + 2A + 2B Subtype)** | **`52.89 ms`** (`p95=53.45`, **`18.9 FPS`**) *(vs EffNet `116.51 ms`, NASNet `169.37 ms`)* | `8.32 ms` (`120.2 FPS`; 2B `3.47 ms / 288.2 FPS`) | `180.47 ms` (`5.54 FPS`) |

### True Zero-Cross-Stage-Leakage End-to-End Ablation (`n=993` Unseen Test Frames, `Stage 2A OOF_thr=0.51, T*=0.618`)

| YOLO Conf | Stage 1 Only (`P / R / F1 / FAR / FP`) | Stage 1 + Stage 2A (`P / R / F1 / Acc / FAR / FP`) | FP Filtered / TP Lost | FAR Reduction | MCC (`S1 -> S1+2A`) |
| --- | --- | --- | --- | --- | --- |
| `0.20` *(High-R)* | `97.34% / 90.74% / 93.93% / 2.00% (11)` | **`97.80%` / `90.52%` / `94.02%` / `94.86%` / `1.64%` (9)** | `-2 / -1` | **`-18.0%`** | **`0.8950 -> 0.8974`** |
| `0.25` *(Balanced)* | `97.73% / 87.36% / 92.25% / 1.64% (9)` | `98.22% / 87.13% / 92.34% / 93.55% / 1.27% (7)` | `-2 / -1` | **`-22.6%`** | `0.8702 -> 0.8728` |
| `0.30` *(Mid)* | `97.87% / 82.84% / 89.73% / 1.45% (8)` | `98.38% / 82.39% / 89.68% / 91.54% / 1.09% (6)` | `-2 / -2` | **`-24.8%`** | `0.8345 -> 0.8354` |
| `0.35` *(Val-Opt)* | `98.55% / 76.98% / 86.44% / 0.91% (5)` | **`98.84%` / `76.75%` / `86.40%` / `89.22%` / `0.73%` (4)** | `-1 / -1` | **`-19.8%`** | **`0.7936 -> 0.7942`** |
| `0.40` *(Strict)* | `98.72% / 69.75% / 81.75% / 0.73% (4)` | **`99.04%` / `69.53%` / `81.70%` / `86.10%` / `0.55%` (3)** | `-1 / -1` | **`-24.7%`** | **`0.7385 -> 0.7393`** |

- **Thailand Zero-Shot Cross-Domain (`51` accident + `5` normal `normal_01..05.jpg`, `Stage 2A OOF_thr=0.51, T*=0.618`)**: `0/51 (0.00%, Wilson CI [0.00%, 7.00%])` at `conf=0.40` (`thai_scene_04.jpg = 39.81%`), `1/51 (1.96%, Wilson CI [0.35%, 10.30%])` at `conf=0.35 (Val-Opt) / 0.30 / 0.25 / 0.20` (`#04`, Rear:1), and S1 `6/51` -> S1+2A `5/51 (9.80%, Wilson CI [4.26%, 20.97%])` at `conf=0.15 (Sensitive)` (`#03, #04, #07, #08, #25`, Rear:3 / T-Bone:1 / Side:1), with **`0/5 (0.0%, Wilson CI [0.0%, 43.45%])`** false alarms on normal Thai roadways across all thresholds. Live `cam_01` (`thai_scene_04.jpg`, default `conf=0.35`, `29/12/2569 15:01:30 น.`) verification: Stage 1 `39.81%`, Stage 2A calibrated `100.00%` (`99.9980%`, raw `99.88%`), Stage 2B `ชนท้าย (Rear-End)`.

## Dataset Provenance & Peer-Reviewed Citations

Raw corpora stored locally under `data/raw/` (excluded from git; obtain under each dataset's respective license):
- **`bmd45_normal_cctv`**: Normal traffic CCTV frames (`0_normal` negative corpus).
- **`hf_cctv_accidents`**: Hugging Face CCTV road accident frames with YOLO bounding-box annotations.
- **`hf_hien_accidents`**: Hugging Face road accident detection frames with YOLO bounding-box annotations.
- **`sherlockab_cctv`**: Balanced CCTV accident/normal frames for binary evaluation.
- **`caviar_nexar_multiclass`**: Multi-class road collision clips (`0_normal`, `1_rear_end`, `2_t_bone`, `3_sideswipe`) for Stage 2B subtype classification.

Peer-reviewed architectures, statistical tests, calibration & domain references (`[1]`–`[12]`):
1. **YOLO26**: Ultralytics, *"YOLO26 Object Detection Framework,"* 2026 (`ultralytics`).
2. **ShuffleNetV2**: N. Ma, X. Zhang, H.-T. Zheng, and J. Sun, *"ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design,"* Proc. ECCV, pp. 116-131, 2018.
3. **EfficientNet**: M. Tan and Q. V. Le, *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,"* Proc. ICML, pp. 6105-6114, 2019.
4. **NASNet**: B. Zoph, V. Vasudevan, J. Shlens, and Q. V. Le, *"Learning Transferable Architectures for Scalable Image Recognition,"* Proc. CVPR, pp. 8697-8710, 2018.
5. **Holm-Bonferroni**: S. Holm, *"A Simple Sequentially Rejective Multiple Test Procedure,"* Scand. J. Stat., vol. 6, no. 2, pp. 65-70, 1979.
6. **Corrected Resampled t-Test**: C. Nadeau and Y. Bengio, *"Inference for the Generalization Error,"* Machine Learning, vol. 52, no. 3, pp. 239-281, 2003.
7. **Temperature Scaling Calibration**: C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, *"On Calibration of Modern Neural Networks,"* Proc. ICML, pp. 1321-1330, 2017.
8. **Data Leakage & Reproducibility**: S. Kapoor and A. Narayanan, *"Leakage and the Reproducibility Crisis in Machine-Learning-Based Science,"* Patterns, vol. 4, no. 9, p. 100804, 2023.
9. **Perceptual Near-Duplicate Purging**: B. Barz and J. Denzler, *"Do We Train on Test Data? Purging CIFAR of Near-Duplicates,"* J. Imaging, vol. 6, no. 6, p. 41, 2020.
10. **Shortcut Learning**: R. Geirhos et al., *"Shortcut Learning in Deep Neural Networks,"* Nature Machine Intelligence, vol. 2, no. 11, pp. 665-673, 2020.
11. **Vision Traffic Accident Survey**: J. Fang, J. Qiao, J. Xue, and Z. Li, *"Vision-Based Traffic Accident Detection and Anticipation: A Survey,"* IEEE Trans. Circuits Syst. Video Technol., vol. 34, no. 4, pp. 1983-1999, 2024.
12. **Smart City Traffic Accident Detection**: V. Adewopo and N. Elsayed, *"Smart City Transportation: Deep Learning Ensemble Approach for Traffic Accident Detection,"* IEEE Access, vol. 12, pp. 59134-59147, 2024.

## CCTV Privacy, Security & PDPA Notice

Deploying automated CCTV analytics involves personal data (vehicle license plates, faces, camera GPS metadata, and operator emails) governed by **Thailand's Personal Data Protection Act B.E. 2562 (PDPA)** and institutional ethics guidelines:
- **Transport & Secret Hygiene**: `alert.py` enforces verified TLS (`ssl.create_default_context()`), strips C0/DEL control characters against email header injection, restricts `results/alerts_log.jsonl` to `0600` permissions (best-effort), keeps `.env` untracked, and never logs SMTP passwords.
- **Anonymization & Retention**: Current evidence snapshots (`results/alert_snapshots/`) are unblurred full/annotated CCTV frames intended for authorized emergency-response review. Before sharing snapshots externally or publishing datasets/figures, operators MUST enable automated face and license-plate redaction/blurring, enforce strict retention/deletion windows on snapshots and JSONL logs, and maintain human-in-the-loop verification prior to dispatch.
