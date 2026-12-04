# CCTV Road Accident Detection & Email Alert (Simple Master's IS Version)

โปรเจกต์ฉบับเรียบง่าย แยกการทำงานออกเป็น **3 สคริปต์อิสระ** (ไม่มี pipeline ซับซ้อน) พร้อมคอมเมนต์ภาษาไทยอธิบายตัวแปรทุกจุด เพื่อให้เข้าใจและอธิบายได้ครบทุกบรรทัด

## โครงสร้างไฟล์
```
cctv-accident-pipeline/
├── train_yolo.py         # เตรียมชุดข้อมูล YOLO จาก data/raw + เทรนและทดสอบ YOLO26m (1 คลาส: accident)
├── train_classifier.py   # เตรียมภาพครอป 2 คลาส (0_normal / 1_accident) + เทรนเปรียบเทียบ ShuffleNetV2, EfficientNet-B7, NASNet-A + สร้างรายงาน PDF
├── alert.py              # ระบบแจ้งเตือนทางอีเมล (SMTP/Gmail + แนบภาพหลักฐาน + cooldown + บันทึก log)
├── data/raw/             # ข้อมูลดิบต้นฉบับ
├── models/               # โมเดลที่เทรนเสร็จแล้ว (.pt)
└── results/              # เมตริกการทดสอบ (JSON) และรายงานกราฟสรุป (evaluation_report.pdf)
```

## วิธีใช้งาน

### 1. เทรนและทดสอบ YOLO26m (Stage 1)
```bash
.venv/bin/python train_yolo.py --epochs 8 --imgsz 640 --batch 16
```
- บันทึกโมเดลไว้ที่ `models/yolo26m_best.pt` และผลทดสอบไว้ที่ `results/yolo_metrics.json`

### 2. เทรนและเปรียบเทียบ 3 โมเดลจำแนกภาพ + สร้างรายงาน PDF (Stage 2)
```bash
.venv/bin/python train_classifier.py --epochs 5 --batch-size 32
```
- บันทึกโมเดลไว้ที่ `models/shufflenet_v2_best.pt`, `models/efficientnet_b7_best.pt`, `models/nasnetalarge_best.pt`
- บันทึกผลทดสอบที่ `results/classifier_metrics.json` และรายงานกราฟรวมที่ `results/evaluation_report.pdf`

### 3. ระบบแจ้งเตือนทางอีเมล
ทดสอบแบบจำลอง (ไม่ส่งอีเมลจริง):
```bash
.venv/bin/python alert.py --to you@gmail.com --camera cam_01 --confidence 0.95 --image sample.jpg --dry-run
```
ส่งอีเมลจริงผ่าน Gmail (ใช้ App Password):
```bash
export SMTP_PASSWORD="your-16-char-gmail-app-password"
.venv/bin/python alert.py --to receiver@gmail.com --smtp-user sender@gmail.com --camera cam_01 --confidence 0.95 --image sample.jpg
```
