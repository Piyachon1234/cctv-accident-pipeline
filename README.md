# Two-Stage CCTV Traffic Accident Detection Pipeline (Thailand LHT)

Ultra-compact, zero-leakage two-stage CCTV accident detection pipeline (`7` flat Python modules in `src/` + `1` unified test suite) for **Thailand Left-Hand Traffic (LHT)** with PDPA privacy blur, cryptographic provenance, and hardened webhook + SMTP/TLS email alerts.

## Model Locations (`models/` → `models.nosync/`)

```text
models/
├── base/yolo26m.pt                       # Pretrained COCO YOLO26m base weights
├── stage1/yolo26m_best.pt                # Retrained 6-class Stage 1 detector (LHT zero-flip)
└── stage2/
    ├── efficientnet_b7_fold{0,1,2}.pt    # Fold-matched teacher + Meta-Stacker member
    ├── shufflenet_v2_dml_fold{0,1,2}.pt  # Cross-Model DML + Dual-Teacher polished student
    ├── nasnetalarge_dml_fold{0,1,2}.pt   # Cross-Model DML peer
    └── meta_stacker.json                 # Nested-CV 3-architecture ensemble config
```

## Flat 7-Module Codebase (`src/`)

| File | Responsibility |
| :--- | :--- |
| `src/common.py` | Constants, YAML/JSONL I/O, SSRF/HMAC/SMTP/0600 security guards, dHash/pHash, SHA-256 provenance & visual leakage audit |
| `src/data.py` | Video/image QA, PDPA blur, flip-aware dedup, visual near-dup clustering, YOLO label validation & zero-leakage dataset builder |
| `src/models.py` | Stage 1 YOLO26m trainer (`fliplr=0.0, flipud=0.0`), Stage 2 backbones, LHT transforms, Focal/LogitAdjusted losses, EMA & calibration |
| `src/train.py` | Unified Stage 1 + Stage 2 3-fold Cross-Model DML (`EffNet-B7` + `ShuffleNetV2 ↔ NASNet-A`) & Nested-CV Meta-Stacker CLI |
| `src/alerts.py` | Rate-limited `0600` snapshots/JSONL, HMAC-SHA256 webhooks, and STARTTLS/SMTPS email alerting with JPEG attachment |
| `src/infer.py` | IoU tracker, 4 Thailand LHT ROI rules, Stage 1 + Stage 2 ensemble verifier & real-time video/RTSP CLI |
| `src/evaluate.py` | Held-out test evaluation & single multi-page PDF report (`logs/evaluation_report.pdf`: ROC, PR, F1, Calibration, Stage 1) |

## Quick Commands

```bash
source .venv/bin/activate

# 1. Rebuild zero-leakage Stage 1 & Stage 2 splits
python -m src.data

# 2. Retrain Stage 1 and/or Stage 2 (--resume supported for Stage 2)
python -m src.train --stage1 --epochs 10 --device mps
python -m src.train --stage2 --effnet-epochs 8 --dml-epochs 5 --polish-epochs 3 --device mps

# 3. Evaluate on held-out test split & export single PDF report
python -m src.evaluate --device mps
python -m src.evaluate --pdf-only

# 4. Build / verify cryptographic provenance & zero visual leakage
python -m src.common --build
python -m src.common --verify

# 5. Run real-time inference (with optional email alerts)
export CCTV_SMTP_PASSWORD="your-app-password"
python -m src.infer --source video.mp4 --camera-id cam_01 --smtp-host smtp.gmail.com --smtp-user you@gmail.com --email-to ops@example.com

# 6. Run automated tests
pytest -q
```

> Legacy full codebase snapshot is safely preserved in git tag `archive-v6-full`.
