# Two-Stage CCTV Road Accident Detection, Classification, and Automatic Alert System

End-to-end, reproducible computer vision pipeline for fixed-viewpoint traffic CCTV footage, built for the M.S. in Computer Science (Plan B) research specification at Kasetsart University.

## Architecture Overview

1. **Data Cleaning & QA (`src/cleaning/`)**:
   - Video integrity (`ffprobe` + OpenCV), perceptual hash (`pHash`/`dHash`) cross-dataset deduplication, dashcam (`CCD`) isolation, compilation intro/outro & split-screen filtering, `mpdecimate` / diff frame standardization.
   - KFEAVI Beta-distribution keyframe extraction (5–10 FPS), Laplacian blur & corruption filtering, `day`/`night`/`rain_glare` tagging, occlusion scope filtering (`> 0.70` stress-test isolation), automated Thai face/plate privacy blurring, and static per-camera ROI masking.
   - Strict Stage 1 YOLO schema/bounds/micro-noise/IoU-duplicate validation, orphan removal, verified-negative empty `.txt` creation, leak-free stratified `video_id`/`camera_id` splitting (70/15/15 + held-out Thai Roadway Pool), and `+20%` padded clamped Stage 2 crop generation.
2. **Stage 1 & Stage 2 Training (`src/training/`)**:
   - **Stage 1 (`train_yolo26m.py`)**: `yolo26m.pt`, `freeze=10`, `fliplr=0.0` (Left-Hand Traffic preservation), supporting both `6-class` (`nc: 6`) and clean `accident_impact`-only `single_cls=True` (`nc: 1`) at `640×640` and `1280×1280`.
   - **Stage 2 (`train_classifier.py`)**: Unified factory for **EfficientNet-B7** (`600×600`, ImageNet norm, `features[:7]` frozen, `Dropout(0.5)+Linear(2560, 5)`), **NASNet-A** (`331×331`, TF `[-1, 1]` norm, only `cell_16`, `cell_17`, `last_linear(4032, 5)` trainable), and **ShuffleNetV2 x2.0** (`224×224`, ImageNet norm, `conv1` & `stage2` frozen, `fc=Linear(2048, 5)`), plus Focal Loss, frozen-BN `.eval()`, Temperature Scaling, and per-class threshold tuning.
3. **End-to-End Inference & Alert Engine (`src/inference/`)**:
   - KFEAVI + ROI Mask -> `YOLOv26m` + `ByteTrack` -> `+20%` Stage 2 verification -> Spatiotemporal rules (`1_rear_end`, `2_curve_runoff`, `3_left_turn_merge`, `4_red_light_crash`) -> `M`-of-`N` confirmation -> Debounced JSON + Snapshot + Ring-Buffer Clip + Async Webhook.
4. **Evaluation & Benchmarking (`src/evaluation/benchmark.py`)**:
   - Stage 1 6-class vs `single_cls` (`640`/`1280`), Stage 2 side-by-side (`Accuracy`, per-class `P/R/F1`, `5×5 Confusion Matrix`, `FAR`, `PR-AUC`, `ECE`, `ms/crop`, `FPS`, `Memory MB`), and held-out Thailand cross-domain evaluation (`AUROC` vs `0.959` reference + 95% CI + lighting/occlusion ablations).

See [`docs/ADDED_FACTORS.md`](docs/ADDED_FACTORS.md) for engineering & research factors added beyond the base PDF specification.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run automated verification suite
pytest -v

# Run data cleaning & QA pipeline
python -m src.cleaning.run_cleaning --config configs/cleaning.yaml

# Stage 1 training (6-class and single_cls impact-only)
python -m src.training.train_yolo26m --config configs/train_yolo26m.yaml --imgsz 1280
python -m src.training.train_yolo26m --config configs/train_yolo26m.yaml --single-cls --imgsz 1280

# Stage 2 training
python -m src.training.train_classifier --model all --config configs/train_classifiers.yaml

# End-to-end video inference
python -m src.inference.pipeline --source path/to/cctv.mp4 --camera-id bma_intersection_01 \
    --stage2-ckpt logs/stage2_classifiers/shufflenet_v2_x2_0/shufflenet_v2_x2_0_best.pt
# Signed webhook alerts: set ALERT_WEBHOOK_URL + ALERT_WEBHOOK_SECRET (see docs/SECURITY_AND_ALERTING.md)

# Benchmark report
python -m src.evaluation.benchmark --output-dir logs
```
