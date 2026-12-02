# Two-Stage CCTV Road Accident Detection, Classification, and Automatic Alert System

End-to-end, reproducible computer vision pipeline for fixed-viewpoint traffic CCTV footage, built for the M.S. in Computer Science (Plan B) research specification at Kasetsart University.

## Architecture Overview

1. **Data Cleaning & QA (`src/cleaning/`)**:
   - Video integrity (`ffprobe` + OpenCV), perceptual hash (`pHash`/`dHash`) cross-dataset deduplication, horizontal-flip duplicate removal (Left-Hand Traffic preservation), dashcam (`CCD`) isolation, compilation intro/outro & split-screen filtering, `mpdecimate` / diff frame standardization.
   - KFEAVI Beta-distribution keyframe extraction (5–10 FPS), Laplacian blur & corruption filtering, `day`/`night`/`rain_glare` tagging, occlusion scope filtering (`> 0.70` stress-test isolation), automated face/license-plate privacy blurring (OpenCV 4/5 compatible), and static per-camera ROI masking.
   - Strict Stage 1 YOLO schema/bounds/micro-noise/IoU-duplicate validation, orphan removal, verified-negative empty `.txt` creation, leak-free stratified `video_id`/`camera_id` splitting (70/15/15 + held-out Thai Roadway Pool), and `+20%` padded clamped Stage 2 crop generation.
2. **Stage 1 & Stage 2 Training + Cross-Validation (`src/training/`)**:
   - **Stage 1 (`train_yolo26m.py`)**: `yolo26m.pt`, `freeze=10`, `fliplr=0.0` (Left-Hand Traffic preservation), supporting both `6-class` (`nc: 6`) and clean `accident_impact`-only `single_cls=True` (`nc: 1`) at `640×640` and `1280×1280`.
   - **Stage 2 (`train_classifier.py`, `cv_tune.py`)**: Unified factory for **EfficientNet-B7** (`600×600`, ImageNet norm), **NASNet-A** (`331×331`, TF `[-1, 1]` norm), and **ShuffleNetV2 x2.0** (`224×224`, ImageNet norm), with Focal Loss / Logit-Adjusted Loss, balanced sampling, Weight EMA, linear warmup, leakage-free `StratifiedGroupKFold` CV tuning & retraining (`V5-CV`), OOF Temperature Scaling & per-class threshold calibration, and LHT-safe TTA.
3. **End-to-End Inference, Security & Alert Engine (`src/inference/`, `src/common/security.py`)**:
   - KFEAVI + Static ROI Mask -> `YOLOv26m` + `ByteTrack` -> `+20%` Stage 2 verification -> Spatiotemporal rules (`1_rear_end`, `2_curve_runoff`, `3_left_turn_merge`, `4_red_light_crash`) -> `M`-of-`N` temporal confirmation -> Debounced JSONL (`fsync` + lock) + Privacy-Blurred Snapshot/Ring-Buffer Clip (`0600` permissions) + Async HMAC-SHA256 Signed HTTPS Webhook (SSRF-guarded) + Dead-Letter Queue + `HealthMonitor`.
4. **Cryptographic Data & Model Provenance (`src/common/provenance.py`)**:
   - W3C PROV-aligned SHA-256 lineage tracking across raw sources, cleaned frames, Stage 1/Stage 2 splits, and model checkpoints, proving zero cross-split `video_id` leakage and zero synthetic leakage into `val`/`test`.
5. **Evaluation & Presentation Visualization (`src/evaluation/`)**:
   - Stage 1/Stage 2/Thai cross-domain benchmarking (`benchmark.py`), annotated JPEG export (`export_detection_jpegs.py`), and 6 publication-grade 300-DPI PNG/PDF figures + self-contained HTML presentation deck (`presentation_viz.py`).

### Additional Documentation
- [`docs/SECURITY_AND_ALERTING.md`](docs/SECURITY_AND_ALERTING.md) — Security controls, HMAC webhook verification, privacy blurring, dead-letter replay, and `HealthMonitor`.
- [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) — W3C PROV schema, integrity proofs, and audit commands.
- [`docs/how_multi_accident_detection_works.md`](docs/how_multi_accident_detection_works.md) — Multi-Scale WBF (`640+1280`) and multi-accident connected-component clustering.
- [`docs/ADDED_FACTORS.md`](docs/ADDED_FACTORS.md) — Engineering & research factors added beyond the base specification.

---

## 1. Setup & Automated Tests (การติดตั้งและรันชุดทดสอบ)

```bash
cd cctv-accident-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# รันชุดทดสอบอัตโนมัติทั้งหมด (Unit + Integration + Security + Provenance)
pytest -v
```

> **Expected result:** ทุกชุดทดสอบต้องผ่านทั้งหมด (`54 passed`)

---

## 2. How to Run Each Pipeline Stage (วิธีการรันแต่ละขั้นตอน)

### A. End-to-End Video Inference & Alerting (รันตรวจจับอุบัติเหตุจากวิดีโอ)

รันตรวจจับจากไฟล์วิดีโอ CCTV พร้อมบันทึกแจ้งเตือน (JSONL), ภาพหลักฐานที่เบลอใบหน้า/ป้ายทะเบียนอัตโนมัติ (PDPA) และคลิปหลักฐาน:

```bash
python -m src.inference.pipeline \
  --source path/to/cctv.mp4 \
  --camera-id bma_intersection_01 \
  --stage1-weights logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt \
  --stage2-model shufflenet_v2_x2_0 \
  --stage2-ckpt logs/stage2_classifiers_v5_cv/shufflenet_v2_x2_0/shufflenet_v2_x2_0_best.pt \
  --save-evidence-clips
```

**ตัวเลือกเพิ่มเติมสำหรับ Inference & Alerting:**
- **ส่งแจ้งเตือนทางอีเมล (SMTP/TLS พร้อมแนบภาพหลักฐานเบลอ PDPA อัตโนมัติ):**
  ```bash
  export ALERT_SMTP_HOST="smtp.gmail.com"          # หรือ smtp.office365.com (port 587)
  export ALERT_SMTP_PORT="587"                     # 587=STARTTLS, 465=SSL
  export ALERT_SMTP_USER="your.email@gmail.com"
  export ALERT_SMTP_PASSWORD="your-app-password"   # แนะนำใช้ Gmail App Password 16 หลัก
  export ALERT_EMAIL_TO="receiver@example.com"     # หลายคนคั่นด้วยเครื่องหมายจุลภาค ,

  # ทดสอบส่งอีเมลตัวอย่างก่อนรันวิดีโอจริง
  python -m src.inference.email_notifier --test

  # รันตรวจจับวิดีโอพร้อมส่งแจ้งเตือนเข้าอีเมลอัตโนมัติ (ใช้ --email-min-severity high เพื่อส่งเฉพาะเหตุการณ์สำคัญ)
  python -m src.inference.pipeline --source path/to/cctv.mp4 \
    --stage1-weights logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt \
    --stage2-ckpt logs/stage2_classifiers_v5_cv/shufflenet_v2_x2_0/shufflenet_v2_x2_0_best.pt \
    --email-min-severity high
  ```
- **ส่ง Webhook แบบเข้ารหัสลายเซ็น HMAC-SHA256 (HTTPS เท่านั้นโดยค่าเริ่มต้น):**
  ```bash
  export ALERT_WEBHOOK_URL="https://alerts.example.com/cctv-hook"
  export ALERT_WEBHOOK_SECRET="your-shared-secret"
  python -m src.inference.pipeline --source path/to/cctv.mp4 \
    --stage1-weights logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt \
    --stage2-ckpt logs/stage2_classifiers_v5_cv/shufflenet_v2_x2_0/shufflenet_v2_x2_0_best.pt
  ```
- **ทดสอบ Webhook บน localhost ชั่วคราว:** เพิ่ม `--allow-insecure-webhook --allow-private-webhook`
- **ปรับเกณฑ์ยืนยันเหตุการณ์:** `--conf-threshold 0.60 --confirm-hits 2 --confirm-window 3`
- **Privacy Blurring:** เปิดใช้งานเป็นค่าเริ่มต้น (ใช้ `--face-model path/to/yunet.onnx` หากต้องการเสริมตัวจับใบหน้า YuNet; ใช้ `--no-privacy-blur` เฉพาะตอนดีบัก)
- **Fail-Closed Safety:** ระบบจะปฏิเสธการรันทันทีหากส่งน้ำหนัก COCO พื้นฐาน `yolo26m.pt` (80 คลาส) หรือไม่ระบุ `--stage2-ckpt`

---

### B. Data Cleaning & QA Pipeline (ทำความสะอาดและเตรียมชุดข้อมูล)

```bash
# รันทำความสะอาด ตรวจสอบซ้ำ แบ่งชุด Train/Val/Test และสร้าง Stage 2 crops
python -m src.cleaning.run_cleaning --config configs/cleaning.yaml

# หากต้องการรัน Auto-labeling (YOLO26m + HSV) และสร้าง Static ROI อัตโนมัติด้วย
python -m src.cleaning.run_cleaning --config configs/cleaning.yaml --auto-label --auto-roi --qa-previews
```

---

### C. Data & Model Provenance (สร้างและตรวจสอบแหล่งที่มาข้อมูล/โมเดล)

```bash
# สร้าง/อัปเดต registry และบันทึก SHA-256 ของภาพครอปทั้งหมด
python -m src.common.provenance --build

# ตรวจสอบ integrity proofs แบบเร็ว (6/6 เงื่อนไข + ไร้รั่วไหลข้ามวิดีโอ)
python -m src.common.provenance --verify

# ตรวจสอบ SHA-256 ระดับไฟล์ทุกไฟล์แบบเต็มรูปแบบ
python -m src.common.provenance --verify --full-hash
```

---

### D. Model Training & CV Tuning (การฝึกสอนโมเดลและปรับจูน Cross-Validation)

```bash
# 1) Stage 1 YOLOv26m: 6-class และ single_cls (เลือก --imgsz 640 หรือ 1280)
python -m src.training.train_yolo26m --config configs/train_yolo26m.yaml --imgsz 640
python -m src.training.train_yolo26m --config configs/train_yolo26m.yaml --single-cls --imgsz 640

# 2) Stage 2 Classifier แบบเดี่ยว (เลือก efficientnet_b7 | nasnetalarge | shufflenet_v2_x2_0 | all)
python -m src.training.train_classifier --model all --config configs/train_classifiers.yaml

# 3) Stage 2 Leakage-Free StratifiedGroupKFold CV Tuning & Retraining (V5-CV)
# บน Apple Silicon แนะนำเพิ่ม --device mps (หรือ cuda บน NVIDIA GPU)
python -m src.training.cv_tune --stage all --device mps \
  --tune-out logs/stage2_cv_tuning_fine \
  --retrain-out logs/stage2_classifiers_v5_cv

# 4) Stage 2 Cross-Architecture Training (V6-CrossModel: Online DML ShuffleNetV2 <-> NASNet-A + EffNet-B7 KD + 3-Arch Meta-Stacking)
python -m src.training.cross_model_train --device mps --no-bf16 \
  --v5-dir logs/stage2_classifiers_v5_cv \
  --output-dir logs/stage2_cross_model_v6
```

> หากมีไฟล์ผลปรับจูน `cv_winning_config.json` อยู่แล้ว สามารถรันเฉพาะขั้นตอน Retrain ได้ด้วย `--stage retrain --config-json logs/stage2_cv_tuning_fine/cv_winning_config.json`

---

### E. Evaluation, Annotated JPEGs & Presentation Figures (ประเมินผลและสร้างกราฟนำเสนอ)

```bash
# 1) รัน Benchmark ประเมินผล Stage 1, Stage 2 และสรุปผลรวม
python -m src.evaluation.benchmark --output-dir logs

# 2) ส่งออกภาพตัวอย่างผลการตรวจจับพร้อมกรอบและประเภทอุบัติเหตุ (JPEG)
python -m src.evaluation.export_detection_jpegs \
  --stage1-weights logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt \
  --output-dir logs/detection_results_jpeg

# 3) สร้างกราฟนำเสนอ 6 รูป (PNG 300 DPI + PDF) และแดชบอร์ด HTML เชิงโต้ตอบ
python -m src.evaluation.presentation_viz --output-dir logs/presentation_figures

# 4) ประเมินผลเทียบ Full Test vs Strict-Clean Test (ตัดเฟรมฉากใกล้เคียง dHash<=4 & corr>=0.85 ออก)
python -m src.evaluation.strict_clean_eval
```

---

## 3. How to Check Results (วิธีตรวจสอบผลลัพธ์)

### ตารางตำแหน่งไฟล์ผลลัพธ์สำคัญ

| สิ่งที่ต้องการตรวจสอบ | ตำแหน่งไฟล์ผลลัพธ์ | สิ่งที่ควรเช็ค / เกณฑ์ผ่าน |
|---|---|---|
| **1. ชุดทดสอบอัตโนมัติ** | รัน `pytest -q` | `54 passed` (0 failed) |
| **2. บันทึกแจ้งเตือน (Alerts)** | `logs/alerts.jsonl` | มี `alert_id`, `severity`, `accident_type`, `confidence`, `privacy_blurred: true`, `model_provenance` |
| **3. ภาพ/คลิปหลักฐานแจ้งเตือน** | `logs/alert_snapshots/` | ไฟล์ `.jpg` / `.mp4` ถูกเบลอใบหน้าและป้ายทะเบียนอัตโนมัติ (สิทธิ์ไฟล์ `0600`) |
| **4. เหตุการณ์ระบบ & Webhook ล้มเหลว** | `logs/system_events.jsonl`<br>`logs/alerts_dead_letter.jsonl` | เช็ค stream stall/recovery และ webhook ที่ส่งไม่สำเร็จเพื่อ replay |
| **5. ผลทำความสะอาดชุดข้อมูล** | `logs/cleaning_report.json`<br>`logs/labeling_audit.json` | จำนวนเฟรมจริงหลังตัดซ้ำ (`7,188`), จำนวน Stage 2 crops (`10,570` V3), `0` orphan labels |
| **6. Data & Model Provenance** | `logs/data_provenance_registry.json`<br>`data/cleaned/stage2_crops_provenance.jsonl` | `all_integrity_proofs_passed: true` (ผ่านครบ 6/6 เงื่อนไข, `0` video leakage) |
| **7. ผล Benchmark Stage 1 & Stage 2** | `logs/benchmark_results.json`<br>`logs/f1_scores_summary.json` | Stage 1 `mAP@0.50`, `FPS`, Stage 2 `Accuracy`, `Macro-F1`, `FAR`, `PR-AUC`, `ECE` |
| **8. ผล CV Tuning & V5-CV Ensemble** | `logs/stage2_classifiers_v5_cv/cv_final_report.json`<br>`logs/stage2_classifiers_v5_cv/ensemble_config.json` | `zero_leakage_verified: true`, ผล OOF และ Held-out Test (`2,162` ครอป) ของแต่ละโมเดลและ 8-Fold Ensemble |
| **9. ผล V6 Cross-Model (DML + 3-Arch)** | `logs/stage2_cross_model_v6/cross_model_report.json`<br>`logs/stage2_cross_model_v6/meta_stacker_config.json` | ผลเทรนไขว้ 3 สถาปัตยกรรม (`DML-ShuffleNetV2`, `DML-NASNet-A`, `EfficientNet-B7`) และ Nested-CV 3-Arch Ensemble (`Acc 90.70%`, `Macro-F1 0.6223`, `FAR 1.38%`) |
| **10. ผล End-to-End & Multi-Accident** | `logs/end_to_end_test_eval.json`<br>`logs/multi_accident_eval.json` | ค่า `AUROC` (เทียบเกณฑ์อ้างอิงไทย `0.959`), `PR-AUC`, `Peak F1`, Multi-accident Recall, `ACCIDENT Benchmark` และ `TUMTraf-A` FAR |
| **11. ภาพตรวจจับ & แดชบอร์ดนำเสนอ** | `logs/presentation_figures/presentation_dashboard.html`<br>`logs/presentation_figures/fig1..fig6.{png,pdf}`<br>`logs/detection_results_jpeg/`<br>`logs/multi_accident_jpegs/` | เปิดดูกราฟทั้ง 6 รูปและภาพตรวจจับพร้อมกรอบอุบัติเหตุ |

---

### คำสั่งเช็คผลลัพธ์แบบรวดเร็ว (Quick Inspection Commands)

#### 1) เช็คสรุปตัวเลขหลักทั้งหมดในคำสั่งเดียว (Provenance + Stage 1 + V5-CV + E2E)
```bash
python -c "
import json
prov = json.load(open('logs/data_provenance_registry.json'))
bench = json.load(open('logs/benchmark_results.json'))
cv = json.load(open('logs/stage2_classifiers_v5_cv/cv_final_report.json'))
multi = json.load(open('logs/multi_accident_eval.json'))

print('Provenance proofs passed:', prov['all_integrity_proofs_passed'], prov['integrity_proofs'])
s1 = bench['stage1'][0]
print(f\"Stage 1 ({s1['mode']}, {s1['imgsz']}px): mAP50={s1['mAP50']:.4f}, P={s1['precision']:.4f}, R={s1['recall']:.4f}, FPS={s1['fps']:.1f}\")
shuf = cv['architectures']['shufflenet_v2_x2_0']['test_single_best_fold']
ens = cv['ensemble']['test_metrics_lht_tta_calibrated']
print(f\"Stage 2 V5-CV ShuffleNetV2 (single): Acc={shuf['accuracy']:.4f}, Macro-F1={shuf['macro_f1']:.4f}, FAR={shuf['false_alarm_rate_normal']:.4f}, ECE={shuf['ece']:.4f}\")
print(f\"Stage 2 V5-CV 8-Fold Ensemble (TTA): Acc={ens['accuracy']:.4f}, Macro-F1={ens['macro_f1']:.4f}, PR-AUC={ens['pr_auc_accident']:.4f}, FAR={ens['false_alarm_rate_normal']:.4f}\")
e2e = multi['e2e_1436_frames_v4']
print(f\"E2E Multi-Scale WBF (1436 frames):   AUROC={e2e['auroc']:.4f}, PR-AUC={e2e['pr_auc']:.4f}, Peak-F1={e2e['peak_f1_entry']['f1']:.4f}\")
"
```

#### 2) เช็คบันทึกแจ้งเตือนล่าสุด (หลังรัน `src.inference.pipeline`)
```bash
# แสดงจำนวนและรายละเอียดแจ้งเตือนล่าสุด 5 รายการ
wc -l logs/alerts.jsonl
tail -n 5 logs/alerts.jsonl | python -m json.tool --json-lines 2>/dev/null || tail -n 5 logs/alerts.jsonl

# ตรวจสอบว่ามี webhook ที่ตกหล่นใน dead-letter queue หรือไม่
[ -f logs/alerts_dead_letter.jsonl ] && wc -l logs/alerts_dead_letter.jsonl || echo "No dead-letter alerts"

# ดูภาพ/คลิปหลักฐานที่บันทึกไว้
ls -lh logs/alert_snapshots/
```

#### 3) เปิดดูกราฟและแดชบอร์ดนำเสนอ (macOS)
```bash
# เปิดแดชบอร์ดสรุปผลแบบโต้ตอบในเบราว์เซอร์ (รวมกราฟความละเอียดสูงทั้ง 6 รูป)
open logs/presentation_figures/presentation_dashboard.html

# เปิดโฟลเดอร์ภาพตัวอย่างผลการตรวจจับ (JPEG)
open logs/detection_results_jpeg/
open logs/multi_accident_jpegs/
```
