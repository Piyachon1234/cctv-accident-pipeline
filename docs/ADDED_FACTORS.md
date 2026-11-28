# Engineering & Research Factors Added Beyond the Base PDF Specification

While implementing every section of the **Two-Stage CCTV Road Accident Detection, Classification, and Automatic Alert System** PDF specification verbatim, we identified and engineered the following critical real-world computer vision, Thailand domain-specific, and thesis-evaluation factors that would otherwise cause silent failures or weak reproducibility:

## 1. Data Integrity & Splitting Pitfalls
1. **Single-Class Dataset Filtering Guard (`data/stage1_yolo_single_cls/` + `configs/accident_data_single_cls.yaml`)**:
   - *Gap in base spec*: Passing Ultralytics `single_cls=True` directly onto the 6-class label directory collapses **all** 6 classes (`car`, `motorcycle`, `heavy_vehicle`, `traffic_light_red`, `traffic_light_green`, `accident_impact`) into class `0`, teaching the detector to treat normal cars as crashes.
   - *Addition*: `build_single_cls_dataset_view()` builds a clean `nc=1` mirror containing **only** class `5` (`accident_impact` remapped to `0`) and explicit empty `.txt` files for normal frames, verified by `validate_dataset_yaml_for_mode()`.
2. **Stratified Group-Aware & Camera-Disjoint Splitting + Real-Only Validation/Test (`src/cleaning/label_validator.py`)**:
   - *Gap*: Pure random group splitting can leave rare classes (`2_curve_runoff` or `3_left_turn_merge`) missing from `val` or `test`, and mixing CARLA 3D synthetic clips from ACCIDENT Benchmark into `val`/`test` inflates metrics. Furthermore, splitting clips from the same static CCTV pole across `train`/`test` leaks background pixels.
   - *Addition*: `group_aware_stratified_split()` stratifies across `accident_class`, supports `split_group_key` (`video_id`, `incident_id`, or `camera_id`), enforces `synthetic_train_only: true`, isolates `thai_cross_domain_test` completely, and verifies zero overlap with `verify_zero_leakage()`.
3. **Temporally-Shifted Cross-Dataset Duplicate Detection (`src/cleaning/video_dedup_audit.py`)**:
   - *Gap*: Overlapping YouTube crash compilations shared by `CADP` and `ACCIDENT` often start 1–3 seconds apart, fooling index-aligned frame hash matching.
   - *Addition*: `_signature_match_ratio()` performs all-pairs sampled pHash + dHash matching with deterministic `dataset_priority` resolution (`thai_cross_domain_test > thai_live_cctv > accident_benchmark > tumtraf_a > cadp`) so real-world incidents never leak across training and held-out test splits.
4. **Canonical Provenance Manifest (`data/cleaned/manifest.jsonl`)**:
   - Tracks `sample_id`, `video_id`, `camera_id`, `source_dataset`, `is_synthetic`, `lighting_weather`, `occlusion_ratio`, `stress_test_occluded`, `accident_class`, `split`, `timestamp_sec`, and `sha256` end-to-end.

## 2. Stage 1 & Stage 2 Training Safeguards
5. **Strict Left-Hand Traffic (LHT) & Orientation Guard (`src/training/train_yolo26m.py`, `src/training/train_classifier.py`)**:
   - Explicitly raises `ValueError` if `fliplr != 0.0`, `flipud != 0.0`, or if `RandomHorizontalFlip` / `RandomVerticalFlip` appears anywhere in Stage 2 transforms, and caps rotation (`degrees <= 5.0`).
6. **Frozen BatchNorm Protection (`set_frozen_batchnorm_eval`)**:
   - Keeps `BatchNorm2d` layers inside frozen backbones (`features[:7]`, `cell_0..15`, `conv1`/`stage2`) in `.eval()` during training so small batch sizes (`batch=8` for EfficientNet-B7 / NASNet-A) do not corrupt pretrained ImageNet running mean/variance.
7. **Train-to-Inference Distribution Alignment (`LetterboxPad` + `SimulatedBoxJitter` + `RandomJpegArtifacts`)**:
   - Stage 2 defaults to aspect-preserving `LetterboxPad` rather than warping vehicles, simulates Stage 1 detector localization shifts (`±8%`) during training so Stage 2 isn't brittle to imperfect YOLO boxes, and injects RTSP JPEG compression noise.
8. **Post-Hoc Calibration & Per-Class Threshold Tuning (`src/training/losses.py`)**:
   - Combines `FocalLoss` + effective-number class weights with `TemperatureScaler` (L-BFGS NLL calibration, tracked via `ECE`) and per-class threshold tuning (`tune_per_class_thresholds`) respecting target normal-traffic false alarm rates.

## 3. Spatiotemporal Inference & Thailand Traffic Domain Factors
9. **Perspective / Scale-Normalized Velocity + Optional Homography (`src/inference/tracker.py`)**:
   - Elevated CCTV cameras have severe foreground-vs-background pixel speed distortion. Speed is normalized by bounding-box scale (`px/s / sqrt(w * h)`) using real timestamp deltas `Δt` (robust to KFEAVI skipped frames) with optional per-camera `homography_matrix` support (`m/s`) in `configs/zones.json`.
10. **Bangkok Stop-and-Go Congestion Guard (`src/inference/roi_rules.py`)**:
    - Heavy Bangkok traffic frequently has overlapping vehicle bounding boxes (`IoU > 0.15`) moving slowly in the same direction. `evaluate_rear_end()` requires `min_pre_impact_speed_norm` prior to deceleration (`drop_ratio >= 0.55`) so creeping queue traffic does not trigger false `1_rear_end` alarms.
11. **Motorcycle Fall Heuristics & Camera Wind Hysteresis (`src/inference/roi_rules.py`)**:
    - Thailand has 52.7% registered motorcycles. `evaluate_curve_runoff()` monitors both `Curve_Boundary_Zone` exits (with `boundary_margin_px` hysteresis against CCTV pole wind sway) and sudden upright-to-horizontal aspect ratio transitions (`class 1: motorcycle`).
12. **Traffic-Light Temporal Smoothing & Approach ROI Filtering (`TrafficLightStateSmoother`)**:
    - Applies sliding-window majority voting over `traffic_light_red` / `traffic_light_green` detections restricted to `traffic_light_roi` (preventing opposite/pedestrian signal confusion) plus a yellow-to-red clearance grace window.
13. **M-of-N Temporal Confirmation & Spatial+Class Cooldown (`src/inference/pipeline.py`, `src/inference/alert_dispatcher.py`)**:
    - Video mode defaults to `2-of-3` frame confirmation to reject transient single-frame glitches while supporting `1-of-1` for single-frame benchmarks (Thai Roadway Pool). Cooldown is scoped to `(camera_id, accident_type, spatial_grid_cell)` and paired with a circular frame ring buffer for pre/post-impact evidence clip export and async webhook delivery with dead-letter fallback.

## 4. Thesis-Grade Benchmarking Metrics (`src/evaluation/benchmark.py`)
14. **Imbalance-Aware & Operational Metrics**:
    - Adds **PR-AUC (Average Precision)** alongside **AUROC** (critical for 23 positives vs 1,222 normals in the Thai Roadway Pool), **95% Bootstrap Confidence Intervals**, **Calibration ECE**, **False Alarms per Camera-Hour (FA/hr)**, **Time-To-Accident (TTA)**, and **Stratified Ablations** across `day` / `night` / `rain_glare` and `occlusion <= 0.70` vs `> 0.70` stress-test subsets.
