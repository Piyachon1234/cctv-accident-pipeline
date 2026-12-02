# Data & Model Provenance Datasheet

End-to-end cryptographic provenance and lineage specification for the **Two-Stage CCTV Road Accident Detection, Classification, and Automatic Alert System** (aligned with W3C PROV and Datasheets for Datasets).

## 1. Lineage Architecture

Every sample, dataset split, configuration, trained checkpoint, and runtime alert is linked through verifiable SHA-256 digests:

```text
Upstream Sources (HF / ACCIDENT Benchmark / TUMTraf-A / CADP / Zenodo)
   │  logs/dataset_acquisition_report.json
   │  logs/pdf_benchmark_acquisition_report.json
   ▼
Data Cleaning, Dedup, LHT Zero-Flip & Privacy Sanitization (src/cleaning/run_cleaning.py)
   │  data/cleaned/manifest.jsonl              (7,188 real frames, per-frame SHA-256)
   │  logs/cleaning_report.json & dropped_samples.csv
   ▼
Leak-Free Stratified Group Splits (video_id disjoint: train / val / test)
   ├── Stage 1 YOLO (6-class & nc=1 single_cls): 4,496 train / 1,077 val / 1,436 test (0 orphans)
   └── Stage 2 Event Crops:
       • V3 Core (+20% pad, real CCTV): 6,776 train / 1,632 val / 2,162 test = 10,570 crops
       • V4 Train-Only Aux: +696 real +40% wide-context crops (train videos only) + 359 CARLA synthetic crops (train only)
       • Ledger: data/cleaned/stage2_crops_provenance.jsonl (11,625 rows, per-crop SHA-256)
   ▼
StratifiedGroupKFold CV Tuning & Retraining (src/training/cv_tune.py)
   │  Each fold embeds `ckpt["provenance"]` = {dataset_digest_sha256, config_sha256, git_commit, cv_fold, zero_leakage_verified}
   ▼
Runtime Inference & Hardened Alerting (src/inference/pipeline.py, alert_dispatcher.py)
   │  Each alert in logs/alerts.jsonl carries `model_provenance` = Stage 1 + Stage 2 checkpoint filenames,
   │  SHA-256 prefixes, and training dataset digest.
```

## 2. Upstream Data Sources

| Source Key | Upstream ID / Repository | Modality | Synthetic | Role in Pipeline | Cleaned Frames (Manifest) |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `bmd45_normal_cctv` | `iisc-aim/BMD-45` (HuggingFace) | Fixed CCTV images | No | Normal traffic negatives | 3,130 |
| `hf_hien_accidents` | `hiennguyen9874/traffic-accident-detection` | Traffic CCTV images | No | Accident & vehicle detection | 2,741 |
| `hf_cctv_accidents` | `justjuu/traffic-accident-cctv-object-detection` | Traffic CCTV images | No | Accident & vehicle detection | 900 |
| `hf_cctv_videos` | `ud-smart-city/car-accident-video` | Traffic CCTV videos | No | KFEAVI video & temporal eval | 247 |
| `sherlockab_cctv` | `sherlockab/accident-detection-from-cctv-footage` | Traffic CCTV images | No | Accident & normal CCTV | 170 |
| `accident_benchmark_synthetic` | `accidentbench/ACCIDENT` (CARLA portal) | CARLA 3D synthetic CCTV | **Yes** | **Strictly train-only** minority augmentation (359 V4 crops) | 0 (train-only aux) |
| `accident_benchmark_real` | `accidentbench/ACCIDENT` (Real-World portal) | Real CCTV clips (20) | No | Strictly held-out PDF evaluation | 0 (eval-only) |
| `tumtraf_a` | `TUMTraf-A (2025)` overhead highway clip | Highway CCTV video | No | Strictly held-out 0% FAR check | 0 (eval-only) |
| `cadp` | `ankitshah009/CarCrash_forecasting_and_detection` | Annotations JSON (226) | No | Reference annotations | 0 |
| `thai_cross_domain_test` | Thai Roadway Surveillance Pool (`Zenodo 20153379`) | Metadata / reference | No | Held-out Thailand cross-domain reference | 0 |

## 3. Verified Integrity & Anti-Leakage Proofs

All proofs are computed programmatically by [`src/common/provenance.py`](../src/common/provenance.py) and persisted in `logs/data_provenance_registry.json`:

1. **Zero Cross-Split Video Leakage**: `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` across `video_id` in both `data/cleaned/manifest.jsonl` (`7,188` frames) and `data/cleaned/stage2_crops_provenance.jsonl` (`11,625` crops).
2. **Zero Synthetic Contamination in Validation or Test**: `is_synthetic == True` count is strictly `0` in `val` and `0` in `test` (all 359 CARLA crops are confined to `train` only).
3. **Zero CV Fold Leakage**: `StratifiedGroupKFold` groups strictly by `video_id`; `ctx40` wider-context real crops are admitted into fold `k`'s training split **only** when their parent `video_id` belongs to fold `k`'s train videos. The held-out `test` split (`2,162` crops, `523` disjoint videos) is never touched during CV tuning, calibration, or threshold fitting.
4. **Thailand Left-Hand Traffic (LHT) Integrity**: `977` horizontal-flip duplicates purged during cleaning; `fliplr=0.0`, `flipud=0.0`, and `affine_degrees <= 5.0` enforced in code.
5. **Stage 1 Image/Label Parity & Conflict Hygiene**: `0` orphan labels, `0` missing labels, and `0` iCloud `* 2` conflict files across `data/stage1_yolo` and `data/stage1_yolo_single_cls` (`4,496 / 1,077 / 1,436`).
6. **Privacy Provenance**: Runtime alert snapshots and evidence clips are privacy-blurred by default (`privacy_blurred`, `privacy_blur_regions` logged per alert) and saved owner-only (`0600`).
7. **Exact SHA-256 & Pixel-Level Visual Near-Duplicate Audit (`audit_cross_split_visual_leakage`)**: Verified `0` exact SHA-256 byte duplicates across splits (`zero_exact_sha256_cross_split_duplicates: true`). In addition, a vectorized `dHash <= 4` + normalized pixel correlation (`corr >= 0.85`, normal & horizontal-flip) audit logs any cross-source visual near-duplicates in `visual_near_dup_audit` so `src/evaluation/strict_clean_eval.py` can report strict-clean held-out test metrics alongside full test metrics. Future `run_cleaning` builds automatically apply `cluster_visually_similar_video_ids()` (Union-Find scene clustering) and stricter `near_dup_corr_threshold = 0.92` dedup prior to splitting.

## 4. Building & Verifying Provenance

```bash
# Rebuild per-crop provenance JSONL and master provenance registry (includes visual near-dup audit)
python -m src.common.provenance --build

# Fast integrity audit (configs, manifest, Stage 1 parity, zero leakage, sampled crop hashes, model SHA-256)
python -m src.common.provenance --verify

# Full cryptographic verification (re-hashes every single crop file on disk)
python -m src.common.provenance --verify --full-hash

# Generate side-by-side Full vs Strict-Clean held-out test report
python -m src.evaluation.strict_clean_eval
```

Exit code is `0` if and only if every integrity and zero-leakage check passes; any tampered file, config edit, synthetic leak, or orphaned label exits non-zero with exact violation details.
