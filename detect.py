"""สคริปต์ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือนพร้อมสถานที่-เวลา (Main End-to-End Inference Pipeline)

บทบาทในระบบ (Pipeline Role):
    เป็นไฟล์หลัก (Entrypoint) ที่เชื่อมทุกขั้นตอนของระบบตรวจจับอุบัติเหตุทางถนนจากกล้อง CCTV เข้าด้วยกัน
    โดยใช้สถาปัตยกรรมแบบ 2 ขั้นตอน (Two-Stage Cascade) พร้อมโมเดลเสริมแยกประเภทการชน:
      1. **Stage 1 — Object Detection (`YOLO26m`)**:
         สแกนภาพเต็มเฟรมเพื่อหาตำแหน่งกรอบผู้ต้องสงสัย (Bounding Box) ที่อาจเกิดอุบัติเหตุ
         เน้น Recall สูงพอ (ค่าเริ่มต้น `DEFAULT_YOLO_CONF = 0.30`) เพื่อไม่พลาดเหตุจริง
      2. **Stage 2A — Binary Accident Verification (`ShuffleNetV2 x1.0`)**:
         ตัดภาพเฉพาะกรอบที่ Stage 1 พบ + ขยายขอบบริบทรอบจุดชนด้านละ +20% (Context Padding)
         เพื่อยืนยันว่าเป็นอุบัติเหตุจริงหรือไม่ ช่วยกรองผลบวกลวง (False Positive) ออกอย่างมีประสิทธิภาพ
      3. **Stage 2B — 4-Class Collision Subtype Classification (เสริม, อัตโนมัติเมื่อมีไฟล์โมเดล)**:
         เมื่อ Stage 2A ยืนยันว่าเกิดเหตุจริง จะส่ง **ภาพเต็มเฟรม (Full-Frame)** ให้โมเดลจำแนก 4 คลาส
         (`0_normal`, `1_rear_end`, `2_t_bone`, `3_sideswipe`) เพื่อให้ตรงโดเมนชุดข้อมูลฝึก (`cls_multiclass`)
         และเห็นทิศทาง/มุมปะทะของรถทั้งสองคันชัดเจน
      4. **Evidence Generation & Alerting (`alert.py`)**:
         วาดกรอบสีแดง + ป้ายชื่อคลาส + แปะแถบหลักฐานด้านล่าง (Evidence Footer) แล้วบันทึกภาพหลักฐาน
         จากนั้นส่งอีเมลแจ้งเตือนพร้อมพิกัด GPS เวลาประเทศไทย และบันทึกประวัติลงไฟล์ JSONL

อินพุตที่รองรับ (Supported Inputs):
    - ภาพนิ่งเดี่ยว (Single Image: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`)
    - โฟลเดอร์ภาพ (Image Directory: ประมวลผลทุกภาพแบบเรียงลำดับชื่อ)
    - ไฟล์วิดีโอ (`.mp4` ฯลฯ), กล้องเว็บแคม (`0`), หรือสตรีมกล้อง CCTV (`rtsp://...`)

เอาต์พุตหลัก (Outputs):
    - ภาพหลักฐาน `.jpg` พร้อมกรอบสีแดงและแถบข้อมูลด้านล่าง ในโฟลเดอร์ `results/alert_snapshots/` (หรือ `--output-dir`)
    - อีเมลแจ้งเตือนภาษาไทย UTF-8 + ประวัติ `alerts_log.jsonl` (ผ่าน `alert.py`)
    - ค่าคืนกลับแบบ `dict` สรุปสถิติการรัน (โหมด, จำนวนเฟรม/ภาพ, จำนวนที่พบ, จำนวนแจ้งเตือน, เวลาเฉลี่ย ms/FPS)

การออกแบบด้านความปลอดภัยและความเสถียร (Security & Reliability Design):
    - โหลด Checkpoint ของ PyTorch ด้วย `weights_only=True` ป้องกันช่องโหว่การรันโค้ดแฝงผ่าน Pickle
    - อ่าน/เขียนภาพด้วย `np.fromfile` + `cv2.imdecode`/`cv2.imencode` รองรับพาธภาษาไทย/Unicode บนทุก OS
    - ยืนยันหลายเฟรมติดกัน (`confirm_frames`) + เฉลี่ยความน่าจะเป็นข้ามเฟรม + วาดป้ายบนภาพยืนยันใหม่ให้ตรงอีเมล 100%
    - ดัก `smtplib.SMTPException` / `OSError` ไม่ให้สตรีมวิดีโอหรือ RTSP ล่มเมื่อระบบอีเมลขัดข้อง
    - คืนทรัพยากรวิดีโอ/กล้อง (`cap.release()`) เสมอในบล็อก `try ... finally`
"""

# --- นำเข้าไลบรารีมาตรฐาน (Standard Library) ---
import argparse                     # รับอาร์กิวเมนต์จาก Command Line
from collections import Counter   # นับความถี่ชื่อไฟล์ (stem) เพื่อกันชื่อภาพหลักฐานชนกันในโหมดโฟลเดอร์
import os                           # อ่านค่าตัวแปรแวดล้อม (เช่น ALERT_EMAIL จาก .env ที่ alert.py โหลดไว้)
import smtplib                      # จับข้อผิดพลาด smtplib.SMTPException ไม่ให้ระบบตรวจจับสตรีมหยุดกลางคัน
import time                         # จับเวลาความแม่นยำสูง (time.perf_counter) เพื่อคำนวณ ms/เฟรม และ FPS
from datetime import datetime       # สร้างเวลาปัจจุบันในเขตเวลาไทยสำหรับแปะลงแถบหลักฐาน (Evidence Footer)
from pathlib import Path            # จัดการพาธไฟล์และโฟลเดอร์ข้ามแพลตฟอร์ม

# --- นำเข้าไลบรารีประมวลผลภาพและ Deep Learning (Third-Party) ---
import cv2                          # OpenCV: อ่าน/เขียนภาพ-วิดีโอ, วาดกรอบ/แถบหลักฐาน, แปลงช่องสี BGR/RGB
import numpy as np                  # คำนวณเมทริกซ์ภาพ, เฉลี่ยเวกเตอร์ความน่าจะเป็นข้ามเฟรม, ตรวจค่า finite
import torch                        # PyTorch: โหลด Checkpoint อย่างปลอดภัยและรัน Inference โมเดล Stage 2
from PIL import Image               # แปลงภาพเป็น PIL Image เพื่อให้เข้ากับ torchvision transforms ตอนเทรน
from ultralytics import YOLO        # Ultralytics YOLO: โหลดและรันโมเดลตรวจจับวัตถุ Stage 1 (YOLO26m)

# --- นำเข้าโมดูลภายในโปรเจกต์ (Local Modules) ---
# จาก alert.py: เขตเวลาไทย, พาธทะเบียนกล้องเริ่มต้น, ตัวรวมสถานที่/GPS, และฟังก์ชันส่งอีเมลแจ้งเตือน
from alert import BANGKOK_TZ, CAMERAS_PATH, resolve_location_fields, send_email_alert
# จาก train_classifier.py: ตัวสร้างสถาปัตยกรรมโมเดล, Transform ชุดประเมินผล, และตัวเลือกอุปกรณ์ (mps/cuda/cpu)
from train_classifier import build_model, get_transforms, select_device

# --- ค่าคงที่ของพาธโมเดล ค่าเกณฑ์เริ่มต้น และป้ายแสดงผลแต่ละประเภทการชน ---
YOLO_WEIGHTS = Path("models/yolo26m_best.pt")                         # พาธโมเดล Stage 1 (YOLO26m หาตำแหน่งกรอบอุบัติเหตุ)
CLS_WEIGHTS = Path("models/shufflenet_v2_best.pt")                    # พาธโมเดล Stage 2A (ShuffleNetV2 แบบ 2 คลาส ยืนยันอุบัติเหตุ)
SUBTYPE_CLS_WEIGHTS = Path("models/multiclass/shufflenet_v2_best.pt") # พาธโมเดล Stage 2B เสริม (4 คลาส แยกประเภทการชน 3 แบบ)
SNAPSHOT_DIR = Path("results/alert_snapshots")                        # โฟลเดอร์เริ่มต้นเก็บภาพหลักฐานที่แปะกรอบและแถบข้อมูลแล้ว
DEFAULT_YOLO_CONF = 0.30                                              # เกณฑ์ conf เริ่มต้น Stage 1 จากผลชุด Val (yolo_metrics.json) เน้น Recall สูงแล้วให้ Stage 2A กรองซ้ำ
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}               # นามสกุลไฟล์ภาพที่รองรับ (ใช้แยกโหมดภาพนิ่งออกจากโหมดวิดีโอ)
# ป้ายข้อความภาษาอังกฤษ (ASCII ล้วน) สำหรับวาดบนกรอบภาพและแถบ Footer เพราะฟอนต์ Hershey ของ OpenCV ไม่รองรับอักษรไทย
BOX_LABELS = {"1_rear_end": "REAR-END", "2_t_bone": "T-BONE", "3_sideswipe": "SIDESWIPE", "1_accident": "ACCIDENT"}
# ป้ายข้อความภาษาไทยพร้อมศัพท์อังกฤษ สำหรับแสดงในหัวข้อ/เนื้อหาอีเมล UTF-8 และข้อความ Log หน้าจอ
EMAIL_LABELS = {
    "1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)",
    "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)",
}


def default_cls_conf(classes: list[str]) -> float:
    """คืนค่าเกณฑ์ความมั่นใจ (Confidence Threshold) เริ่มต้นของโมเดล Stage 2 เมื่อไม่มี `best_threshold`

    เหตุผลในการออกแบบ:
        - โมเดลหลายคลาส (`> 2` คลาส เช่น 4 คลาส): ใช้ `0.60` เพราะมวลความน่าจะเป็นกระจายไปหลายคลาสการชน
        - โมเดล 2 คลาส (Binary: ปกติ vs อุบัติเหตุ): ใช้ `0.70` เพื่อความเข้มงวดและลด False Positive

    พารามิเตอร์ (Args):
        classes: รายชื่อคลาสทั้งหมดของโมเดล Stage 2

    ค่าที่คืนกลับ (Returns):
        float: ค่าเกณฑ์ความมั่นใจเริ่มต้น (`0.60` หรือ `0.70`)
    """
    return 0.60 if len(classes) > 2 else 0.70


def _validate_conf(name: str, value: float | None) -> float | None:
    """ตรวจสอบว่าค่าเกณฑ์ความมั่นใจ (`yolo_conf` / `cls_conf`) อยู่ในช่วง `[0.0, 1.0]` และไม่ใช่ `NaN`/`Inf`

    พารามิเตอร์ (Args):
        name: ชื่อพารามิเตอร์ (ใช้อ้างอิงในข้อความ Error)
        value: ค่าที่ต้องการตรวจสอบ (อนุญาต `None` เพื่อใช้ค่าเริ่มต้นอัตโนมัติ)

    ค่าที่คืนกลับ (Returns):
        float | None: ค่าความมั่นใจแบบ `float` ที่ผ่านการตรวจสอบ หรือ `None`

    ข้อยกเว้น (Raises):
        ValueError: เมื่อค่าเป็น `NaN`, `Inf` หรืออยู่นอกช่วง `[0.0, 1.0]`
    """
    if value is None:
        return None
    val = float(value)
    # ตรวจทั้ง isfinite (กัน NaN/Inf) และช่วงค่าที่ถูกต้องของความน่าจะเป็น [0.0, 1.0]
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} ต้องอยู่ในช่วง 0.0 ถึง 1.0 (ได้รับ {value!r})")
    return val


def _draw_bbox_pill(canvas: np.ndarray, box: tuple[int, int, int, int], box_tag: str, prob: float) -> None:
    """วาดกรอบสี่เหลี่ยมสีแดงพร้อมป้ายแคปซูล (Pill Label) พื้นแดงตัวอักษรขาวลงบนภาพโดยตรง (In-Place)

    เหตุผลในการแยกเป็นฟังก์ชันย่อย:
        ใช้ซ้ำได้ทั้งในโหมดภาพนิ่ง (วาดทันทีจากผลของเฟรมเดี่ยว) และโหมดวิดีโอ
        (วาดซ้ำบนเฟรมยืนยันด้วยค่า `avg_tag` และ `avg_prob` ที่เฉลี่ยข้ามหลายเฟรม เพื่อให้กรอบตรงกับอีเมล 100%)

    พารามิเตอร์ (Args):
        canvas: ภาพ BGR เป้าหมายที่จะถูกวาดทับ
        box: พิกัดกรอบ `(x1, y1, x2, y2)` ในหน่วยพิกเซล
        box_tag: ป้ายประเภทการชน (จะถูกกรองเป็น ASCII อัตโนมัติ)
        prob: ค่าความมั่นใจของอุบัติเหตุ (0.0-1.0) สำหรับแสดงเป็นเปอร์เซ็นต์
    """
    _, img_w = canvas.shape[:2]
    x1, y1, x2, y2 = box
    # 1) วาดกรอบสี่เหลี่ยมรอบจุดเกิดเหตุด้วยสีแดงสด (BGR = 0, 0, 255) ความหนาเส้น 3 พิกเซล
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
    # 2) เตรียมข้อความป้ายแบบ ASCII ล้วน (เช่น "REAR-END 94.2%") และวัดขนาดจริงเป็นพิกเซล
    lbl = f"{_ascii_safe(box_tag, 'ACCIDENT')} {float(prob):.1%}"
    (lw, lh), base = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    # 3) ปรับตำแหน่งป้าย (Clamp) ไม่ให้หลุดขอบซ้าย-ขวา-บนของภาพแม้กรอบอุบัติเหตุจะชิดขอบเฟรม
    lx1, ly2 = max(0, min(x1, img_w - lw - 10)), max(lh + base + 8, y1)
    # 4) วาดพื้นหลังป้ายสีแดงเข้มแบบทึบ (thickness=-1) เพื่อให้อ่านตัวอักษรชัดเจนบนทุกพื้นหลังถนน
    cv2.rectangle(canvas, (lx1, ly2 - lh - base - 8), (min(img_w, lx1 + lw + 10), ly2), (0, 0, 220), -1)
    # 5) พิมพ์ข้อความสีขาวด้วย cv2.LINE_AA (Anti-Aliasing) ให้ขอบตัวอักษรคมชัดไม่หยัก
    cv2.putText(canvas, lbl, (lx1 + 5, ly2 - base - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)


def _unique_snap_tag(img_file: Path, stem_counts: Counter, used_tags: set[str]) -> str:
    """สร้างชื่อท้ายไฟล์ภาพหลักฐานแบบไม่ชนกัน (Collision-Free Tag) สำหรับโหมดโฟลเดอร์ภาพ

    ปัญหาที่ฟังก์ชันนี้ป้องกัน:
        หากในโฟลเดอร์มีไฟล์ชื่อต้นเหมือนกันแต่ต่างนามสกุล (เช่น `crash.jpg` กับ `crash.png`)
        การตั้งชื่อ Snapshot จาก `img_file.stem` ตรงๆ จะทำให้ภาพหลังเขียนทับภาพแรก
        จึงตรวจสอบจาก `stem_counts` แล้วต่อท้ายนามสกุล (เช่น `crash_jpg`, `crash_png`)
        และเติมเลข `_2`, `_3` หากชื่อยังซ้ำกับรายการใน `used_tags`

    พารามิเตอร์ (Args):
        img_file: พาธไฟล์ภาพต้นทาง
        stem_counts: ตัวนับความถี่ชื่อไฟล์ (ตัวพิมพ์เล็ก) ของทุกภาพในโฟลเดอร์
        used_tags: เซตเก็บชื่อท้ายที่ถูกใช้งานไปแล้วในรอบการรันนี้ (อัปเดตแบบ In-Place)

    ค่าที่คืนกลับ (Returns):
        str: ชื่อท้ายไฟล์ที่รับประกันว่าไม่ซ้ำกับภาพก่อนหน้า
    """
    # ถ้าชื่อต้น (stem) ซ้ำกันมากกว่า 1 ไฟล์ในโฟลเดอร์ ให้ผนวกนามสกุลต่อท้ายเพื่อแยกความแตกต่าง
    base = f"{img_file.stem}_{img_file.suffix.lstrip('.').lower()}" if stem_counts[img_file.stem.lower()] > 1 else img_file.stem
    tag, idx = base, 2
    # หากยังชนกับชื่อที่สร้างไปก่อนหน้า (เช่น มีไฟล์ชื่อ "x_jpg.jpg" อยู่แล้ว) ให้เติมลำดับ _2, _3 ไปเรื่อยๆ
    while tag.lower() in used_tags:
        tag = f"{base}_{idx}"
        idx += 1
    used_tags.add(tag.lower())
    return tag


def read_image_bgr(path: str | Path) -> np.ndarray | None:
    """อ่านไฟล์ภาพเป็นอาเรย์สี BGR ด้วย `np.fromfile` + `cv2.imdecode` เพื่อรองรับพาธภาษาไทย/Unicode บนทุก OS

    เหตุผลที่ไม่ใช้ `cv2.imread()` โดยตรง:
        OpenCV C++ I/O (`cv2.imread`) มีปัญหาอ่านไฟล์ที่มีชื่อหรือโฟลเดอร์ภาษาไทย/Unicode ไม่ได้บน Windows
        การอ่านไบต์ผ่าน NumPy แล้วถอดรหัสในหน่วยความจำด้วย `cv2.imdecode` แก้ปัญหานี้ได้ 100% ข้ามแพลตฟอร์ม

    พารามิเตอร์ (Args):
        path: พาธไฟล์ภาพต้นทาง

    ค่าที่คืนกลับ (Returns):
        np.ndarray | None: ภาพ BGR 3 ช่องสี หรือ `None` หากไม่พบไฟล์/ไฟล์ว่าง/ถอดรหัสไม่ได้
    """
    p = Path(path)
    # อ่านข้อมูลดิบเป็นไบต์ (uint8) หากเป็นไฟล์จริง มิฉะนั้นคืนอาเรย์ว่าง
    data = np.fromfile(str(p), dtype=np.uint8) if p.is_file() else np.empty(0, dtype=np.uint8)
    # ถอดรหัสไบต์ภาพเป็น BGR 3 ช่องสี (cv2.IMREAD_COLOR)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def write_image_bgr(path: str | Path, image_bgr: np.ndarray) -> bool:
    """บันทึกภาพ BGR ลงดิสก์ด้วย `cv2.imencode` + `Path.write_bytes` เพื่อรองรับพาธภาษาไทย/Unicode บนทุก OS

    เหตุผลที่ไม่ใช้ `cv2.imwrite()` โดยตรง:
        เช่นเดียวกับ `cv2.imread`, `cv2.imwrite` อาจบันทึกไม่สำเร็จเมื่อพาธมีอักษร Unicode
        วิธีนี้เข้ารหัสภาพในหน่วยความจำก่อน แล้วใช้ `pathlib` ของ Python เขียนลงดิสก์อย่างปลอดภัย

    พารามิเตอร์ (Args):
        path: พาธปลายทางที่ต้องการบันทึก (สร้างโฟลเดอร์แม่อัตโนมัติหากยังไม่มี)
        image_bgr: อาเรย์ภาพ BGR ที่ต้องการบันทึก

    ค่าที่คืนกลับ (Returns):
        bool: `True` เมื่อเข้ารหัสและบันทึกสำเร็จ, `False` หากภาพว่างหรือเข้ารหัสล้มเหลว
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return False
    p = Path(path)
    # เข้ารหัสภาพตามนามสกุลไฟล์ปลายทาง (หากไม่มีนามสกุลให้ใช้ ".jpg" เป็นค่าเริ่มต้น)
    ok, buf = cv2.imencode(p.suffix or ".jpg", image_bgr)
    if ok:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(buf.tobytes())
    return bool(ok)


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """ปรับรูปแบบช่องสีของภาพให้เป็น BGR 3 ช่อง `(H, W, 3)` เสมอ

    หน้าที่หลัก:
        รองรับภาพจากกล้องอินฟราเรด/กลางคืนที่เป็นขาวดำ 2 มิติ (`ndim == 2`)
        หรือภาพ PNG ที่มีช่องโปร่งใส 4 ช่อง BGRA (`shape[2] == 4`)
        เพื่อป้องกันข้อผิดพลาดมิติไม่ตรงกันตอนวาดกรอบสีหรือต่อแถบหลักฐานด้วย `np.vstack`

    พารามิเตอร์ (Args):
        frame: ภาพนำเข้า (2D Grayscale, 3D BGR, หรือ 3D BGRA)

    ค่าที่คืนกลับ (Returns):
        np.ndarray: ภาพ BGR 3 ช่องสี
    """
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def format_video_timecode(frame_index: int, fps: float) -> str:
    """แปลงหมายเลขเฟรมและอัตราเฟรม (FPS) เป็นรหัสเวลาวิดีโอรูปแบบ `mm:ss.ss`

    พารามิเตอร์ (Args):
        frame_index: หมายเลขเฟรมปัจจุบัน (เริ่มนับจาก 1)
        fps: อัตราเฟรมต่อวินาทีของวิดีโอ (หากอ่านไม่ได้/เป็น 0/NaN จะใช้ค่าสำรอง `30.0`)

    ค่าที่คืนกลับ (Returns):
        str: ข้อความรหัสเวลา เช่น `"00:12.40"`
    """
    # ป้องกันกรณีเมตาดาตาวิดีโอหรือสตรีม RTSP คืนค่า FPS เป็น 0, ติดลบ หรือ NaN
    safe_fps = float(fps) if (fps and np.isfinite(fps) and fps > 0) else 30.0
    # แปลงเป็นเซนติวินาที (1/100 วินาที) ก่อนใช้ divmod(..., 6000) เพื่อปัดเศษได้แม่นยำไม่เกิดค่าผิดเช่น "00:60.00"
    mins, cs = divmod(max(0, int(round((max(0, int(frame_index)) / safe_fps) * 100.0))), 6000)
    return f"{mins:02d}:{cs / 100.0:05.2f}"


def _ascii_safe(text: str, fallback: str = "CCTV") -> str:
    """กรองให้เหลือเฉพาะอักขระ ASCII ที่พิมพ์ได้ (`0x20` ถึง `0x7E`) สำหรับใช้กับ `cv2.putText`

    เหตุผล:
        ฟอนต์ในตัวของ OpenCV (`FONT_HERSHEY_SIMPLEX`) ไม่รองรับภาษาไทย/Unicode
        หากส่งข้อความภาษาไทยเข้าไปตรงๆ จะแสดงเป็นเครื่องหมาย `????`
        ฟังก์ชันนี้จึงตัดอักขระที่ไม่ใช่ ASCII ออก และคืนค่า `fallback` หากไม่เหลือตัวอักษร

    พารามิเตอร์ (Args):
        text: ข้อความดิบ
        fallback: ข้อความสำรองกรณีตัดแล้วไม่เหลืออักขระใดเลย

    ค่าที่คืนกลับ (Returns):
        str: ข้อความ ASCII ที่ปลอดภัยสำหรับ OpenCV
    """
    return "".join(ch for ch in str(text) if 32 <= ord(ch) < 127).strip() or fallback


def add_evidence_footer(
    frame_bgr: np.ndarray, camera_id: str, box_tag: str, confidence: float,
    lat: float | None = None, lon: float | None = None, timestamp_ict: str | None = None,
    video_timecode: str | None = None, frame_index: int | None = None,
) -> np.ndarray:
    """สร้างและต่อแถบหลักฐานสีเข้ม (Adaptive Evidence Footer Bar) ไว้ด้านล่างภาพหลักฐาน

    เหตุผลในการออกแบบ:
        1. ใช้ `np.vstack` ต่อแถบไว้ "ด้านล่างนอกเฟรม" แทนการพิมพ์ทับลงบนภาพ เพื่อไม่ให้ข้อความบังรถหรือจุดเกิดเหตุ
        2. ใช้ข้อความ ASCII ล้วน (รหัสกล้อง, เวลา ICT, พิกัด GPS, ประเภทการชน + %, และ Timecode/Frame#)
           เพื่อให้คมชัดอ่านง่ายบนทุกเครื่องโดยไม่ต้องพึ่งไฟล์ฟอนต์ภายนอก
        3. **Adaptive Layout & Width Guard**: คำนวณขนาดตัวอักษรตามความกว้างภาพอัตโนมัติ
           หากภาพแคบจนเกินขอบ จะย่อฟอนต์ก่อน และหากยังเล็กเกินไปจะแบ่งเป็น 2 บรรทัดพร้อมวนตรวจความกว้างจริงอีกไม่เกิน 4 รอบ

    พารามิเตอร์ (Args):
        frame_bgr: ภาพเฟรมหลักฐาน (หลังวาดกรอบแดงแล้ว)
        camera_id: รหัสกล้อง CCTV
        box_tag: ป้ายประเภทการชนแบบ ASCII (เช่น `"REAR-END"`)
        confidence: ความมั่นใจ Stage 2 (0.0-1.0)
        lat, lon: พิกัด GPS (แสดงเฉพาะเมื่อทั้งคู่ครบและ finite)
        timestamp_ict: เวลาประเทศไทยแบบ ASCII (หากเป็น `None` จะใช้เวลาปัจจุบัน `ICT`)
        video_timecode, frame_index: รหัสเวลาและหมายเลขเฟรม (แนบเฉพาะโหมดวิดีโอ/สตรีม)

    ค่าที่คืนกลับ (Returns):
        np.ndarray: ภาพใหม่ที่ต่อแถบหลักฐานด้านล่างเรียบร้อยแล้ว
    """
    frame_bgr = _ensure_bgr(frame_bgr)
    _, img_w = frame_bgr.shape[:2]

    # 1) ประกอบรายการชิ้นส่วนข้อมูลที่จะแสดงในแถบหลักฐาน (คั่นด้วย " | ")
    ts_text = _ascii_safe(timestamp_ict or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"), "ICT")
    parts = [f"CAM: {_ascii_safe(camera_id, 'CCTV')}", ts_text]
    if lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon):
        parts.append(f"GPS: {float(lat):.4f},{float(lon):.4f}")
    parts.append(f"{_ascii_safe(box_tag, 'ACCIDENT')} {float(confidence):.1%}")
    vid_tag = " ".join(p for p in (f"T={_ascii_safe(video_timecode, '00:00.00')}" if video_timecode else "", f"F#{int(frame_index)}" if frame_index is not None else "") if p)
    if vid_tag:
        parts.append(vid_tag)

    # 2) คำนวณระยะขอบซ้าย-ขวา (pad_x) พื้นที่สูงสุดที่พิมพ์ได้ (max_w) และสเกลฟอนต์ตั้งต้นตามความกว้างภาพ
    font, pad_x = cv2.FONT_HERSHEY_SIMPLEX, max(10, int(round(img_w * 0.015)))
    max_w = max(80, img_w - 2 * pad_x)
    lines = [" | ".join(parts)]
    scale = max(0.42, min(0.75, img_w / 1450.0))
    thick = 2 if scale >= 0.58 else 1
    (tw, th), base = cv2.getTextSize(lines[0], font, scale, thick)

    # 3) Adaptive Width Guard: ย่อฟอนต์หรือแบ่ง 2 บรรทัดอัตโนมัติเมื่อภาพแคบ พร้อมตรวจความกว้างจริงไม่ให้ข้อความหลุดขอบ
    if tw > max_w:
        fit = scale * (max_w / max(1, tw))
        if fit >= 0.36:
            # ถ้าย่อสเกลแล้วยังอ่านชัดเจน (>= 0.36) ให้คงไว้เป็น 1 บรรทัด
            scale, thick = fit, (2 if fit >= 0.58 else 1)
        else:
            # ถ้าย่อ 1 บรรทัดแล้วตัวเล็กเกินไป ให้แบ่งครึ่งรายการเป็น 2 บรรทัดแทน
            mid = max(1, len(parts) // 2)
            lines = [" | ".join(parts[:mid]), " | ".join(parts[mid:])]
            widest = max(cv2.getTextSize(ln, font, 0.38, 1)[0][0] for ln in lines)
            scale, thick = max(0.28, min(0.45, 0.38 * (max_w / max(1, widest)))), 1
        # วนปรับละเอียดสูงสุด 4 รอบ (คูณ 0.97 เผื่อความคลาดเคลื่อนการวัดความกว้างของฟอนต์ OpenCV) จนกว่าจะพอดี max_w
        for _ in range(4):
            cur_w = max(cv2.getTextSize(ln, font, scale, thick)[0][0] for ln in lines)
            if cur_w <= max_w or scale <= 0.25:
                break
            scale = max(0.25, scale * (max_w / cur_w) * 0.97)
            thick = 2 if (len(lines) == 1 and scale >= 0.58) else 1
        (_, th), base = cv2.getTextSize(lines[0], font, scale, thick)

    # 4) สร้างแถบพื้นหลังสีเทาเข้ม (BGR = 24, 28, 36) สูงพอดีกับจำนวนบรรทัดและระยะห่าง
    gap = max(8, int(round(th * 0.65)))
    bar_h = max(36, 2 * max(10, gap) + len(lines) * th + (len(lines) - 1) * gap + base)
    bar = np.full((bar_h, img_w, 3), (24, 28, 36), dtype=np.uint8)
    cv2.rectangle(bar, (0, 0), (img_w, 2), (0, 0, 220), -1)  # เส้นขอบสีแดงหนา 3 px คั่นระหว่างเฟรมกล้องกับแถบหลักฐาน
    # จัดกึ่งกลางข้อความในแนวตั้งแล้วพิมพ์ทีละบรรทัดด้วยสีขาวนวล (245, 245, 245)
    y = (bar_h - (len(lines) * th + (len(lines) - 1) * gap)) // 2 + th
    for ln in lines:
        cv2.putText(bar, ln, (pad_x, y), font, scale, (245, 245, 245), thick, cv2.LINE_AA)
        y += th + gap
    # ต่อแถบหลักฐานไว้ใต้เฟรมเดิมในแนวตั้ง (Vertical Stack)
    return np.vstack([frame_bgr, bar])


def load_classifier(ckpt_path: Path, device: str):
    """โหลดโมเดลจำแนกภาพ Stage 2 จากไฟล์ Checkpoint `.pt` อย่างปลอดภัย พร้อม Transform รายชื่อคลาส และ `best_threshold`

    จุดสำคัญด้านความปลอดภัยและประสิทธิภาพ:
        - ใช้ `weights_only=True` เพื่อป้องกันช่องโหว่ Arbitrary Code Execution จากไฟล์ Pickle ที่อาจถูกดัดแปลง
        - โหลดลง `"cpu"` ก่อนแล้วค่อย `.to(device)` เพื่อให้ย้ายไฟล์โมเดลที่เทรนบน CUDA/MPS ข้ามเครื่องได้โดยไม่ติด Error
        - เรียก `build_model(..., pretrained=False)` เพราะจะโหลด `state_dict` ที่เทรนเองทับทันที (ไม่ต้องโหลด ImageNet ซ้ำ)
        - ตั้งค่า `.eval()` เพื่อปิด Dropout และล็อกค่าสถิติ BatchNorm ให้ผลทำนายคงที่

    พารามิเตอร์ (Args):
        ckpt_path: พาธไฟล์ Checkpoint `.pt`
        device: ชื่ออุปกรณ์เป้าหมาย (`"mps"`, `"cuda"`, หรือ `"cpu"`)

    ค่าที่คืนกลับ (Returns):
        tuple: `(model, eval_transform, classes, best_threshold)`
    """
    if not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2: {ckpt_path}")
    # โหลด Checkpoint อย่างปลอดภัยด้วย weights_only=True (อนุญาตเฉพาะ tensor และโครงสร้างข้อมูลพื้นฐาน)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_name, classes = str(ckpt["model_name"]), list(ckpt["classes"])
    if len(classes) < 2:
        raise ValueError(f"โมเดล Stage 2 ต้องมีอย่างน้อย 2 คลาส (พบ {classes})")
    # ดึงค่า best_threshold ที่จูนไว้จากชุด Validation ตอนเทรน (หาก checkpoint รุ่นเก่าไม่มีให้เป็น None)
    best_th = float(ckpt["best_threshold"]) if ckpt.get("best_threshold") is not None else None
    # สร้างโครงข่ายสถาปัตยกรรมตามชื่อโมเดล แล้วใส่น้ำหนักที่ฝึกเสร็จแล้วเข้าไป
    model = build_model(model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), get_transforms(model_name, is_train=False), classes, best_th


def _unpack_classifier(loaded) -> tuple:
    """ปรับรูปผลคืนค่าจาก `load_classifier` ให้เป็น tuple 4 ตัวเสมอ (Backward Compatibility)

    หน้าที่หลัก:
        รองรับทั้งผลลัพธ์รุ่นใหม่แบบ 4 ค่า `(model, tf, classes, best_th)`
        และกรณีชุดทดสอบ (Unit Test / Mock) รุ่นเดิมที่คืนค่าเพียง 3 ค่า `(model, tf, classes)`
    """
    return loaded if len(loaded) == 4 else (*loaded, None)


def _peek_checkpoint_classes(path: Path) -> list[str] | None:
    """ตรวจสอบรายชื่อคลาสจากไฟล์ Checkpoint `.pt` เบื้องต้นโดยยังไม่สร้างตัวโมเดลเต็ม

    พารามิเตอร์ (Args):
        path: พาธไฟล์ Checkpoint ที่ต้องการตรวจ

    ค่าที่คืนกลับ (Returns):
        list[str] | None: รายชื่อคลาสหากอ่านได้สำเร็จ หรือ `None` หากไฟล์ไม่ใช่ checkpoint ที่สมบูรณ์
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("classes"), (list, tuple)):
            return list(ckpt["classes"])
    except Exception:
        return None
    return None


def _resolve_subtype_path(subtype_cls_weights: str | Path | None, primary_classes: list[str]) -> Path | None:
    """ตัดสินใจเปิด/ปิด และตรวจสอบความถูกต้องของพาธโมเดล Stage 2B (4-Class Collision Subtype)

    เงื่อนไขการทำงาน:
        1. **ผู้ใช้ระบุ `--subtype-cls` มาเอง**:
           - หากเป็นค่าว่าง หรือ `"none"` / `"off"` / `"false"` -> ปิด Stage 2B (`return None`)
           - หากระบุพาธไฟล์ -> ตรวจว่าไฟล์มีอยู่จริง และต้องมีคลาส **มากกว่า 2 คลาส (`> 2`)** เพื่อกันเผลอใส่โมเดล Binary ซ้ำ
        2. **ผู้ใช้ไม่ได้ระบุ (`None`) — โหมดอัตโนมัติ**:
           - เปิดใช้งานอัตโนมัติเฉพาะเมื่อ Stage 2A เป็นโมเดล 2 คลาส (Binary) และพบไฟล์ `SUBTYPE_CLS_WEIGHTS` ที่มี `> 2` คลาส
           - หาก Stage 2A เป็นโมเดลหลายคลาสอยู่แล้ว (`len(primary_classes) > 2`) จะไม่โหลด Stage 2B ซ้ำซ้อน

    พารามิเตอร์ (Args):
        subtype_cls_weights: ค่าพารามิเตอร์ `--subtype-cls` จากผู้ใช้ (หรือ `None`)
        primary_classes: รายชื่อคลาสของโมเดล Stage 2A หลัก

    ค่าที่คืนกลับ (Returns):
        Path | None: พาธไฟล์โมเดล Stage 2B ที่พร้อมโหลด หรือ `None` เมื่อไม่ใช้งาน Stage 2B
    """
    if subtype_cls_weights is not None:
        raw = str(subtype_cls_weights).strip()
        # อนุญาตให้ผู้ใช้สั่งปิด Stage 2B ได้ชัดเจนด้วยค่า none / off / false หรือสตริงว่าง
        if not raw or raw.lower() in {"none", "off", "false"}:
            return None
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2B (Subtype): {path}")
        # ตรวจสอบ Guard: โมเดล Subtype ต้องแยกประเภทการชนได้จริง (มีมากกว่า 2 คลาส)
        sub_classes = _peek_checkpoint_classes(path)
        if sub_classes is not None and len(sub_classes) <= 2:
            raise ValueError(f"โมเดล Stage 2B (Subtype) ต้องมีมากกว่า 2 คลาส (พบ {sub_classes})")
        return path
    # โหมดอัตโนมัติ: เปิด Stage 2B เฉพาะเมื่อโมเดลหลักเป็น Binary (2 คลาส) และไฟล์ multiclass ปลายทางพร้อมใช้งาน
    if len(primary_classes) == 2 and SUBTYPE_CLS_WEIGHTS.is_file():
        sub_classes = _peek_checkpoint_classes(SUBTYPE_CLS_WEIGHTS)
        return SUBTYPE_CLS_WEIGHTS if (sub_classes is None or len(sub_classes) > 2) else None
    return None


def summarize_probs(probs: np.ndarray, classes: list[str]) -> tuple[float, str, float]:
    """สรุปเวกเตอร์ความน่าจะเป็น Softmax เป็นผลลัพธ์ที่ใช้งานได้ทันที

    โครงสร้างคลาสของโปรเจกต์ (Class Indexing Convention):
        - Index `0` คือคลาสปกติ (`0_normal`) เสมอ
        - Index `1:` คือคลาสอุบัติเหตุทั้งหมด (เช่น `["1_accident"]` สำหรับ Binary หรือ `["1_rear_end", "2_t_bone", "3_sideswipe"]` สำหรับ Multiclass)
        ดังนั้น:
        - โอกาสรวมในการเกิดอุบัติเหตุ = `1.0 - probs[0]` (เท่ากับผลรวมความน่าจะเป็นของคลาสอุบัติเหตุทุกคลาส)
        - คลาสการชนที่เด่นที่สุด = คลาสในกลุ่ม `probs[1:]` ที่มีค่าสูงสุด (`argmax`)

    พารามิเตอร์ (Args):
        probs: เวกเตอร์ Softmax 1 มิติความยาวเท่ากับจำนวนคลาส
        classes: รายชื่อคลาสตามลำดับ index

    ค่าที่คืนกลับ (Returns):
        tuple[float, str, float]: `(โอกาสรวมเกิดอุบัติเหตุ, ชื่อคลาสการชนเด่นสุด, ความมั่นใจเฉพาะคลาสนั้น)`
    """
    idx = int(np.argmax(probs[1:]))
    return float(1.0 - probs[0]), classes[1 + idx], float(probs[1 + idx])


@torch.no_grad()
def predict_crop_probs(crop_bgr, cls_model, cls_tf, device: str) -> np.ndarray:
    """คำนวณเวกเตอร์ความน่าจะเป็น Softmax ของภาพ 1 ภาพด้วยโมเดล Stage 2 (ปิด Autograd เพื่อความเร็ว)

    ขั้นตอนการแปลงข้อมูล (Preprocessing -> Inference):
        1. แปลงสีจาก BGR (OpenCV) เป็น RGB (PIL/PyTorch)
        2. ผ่าน `cls_tf` (Resize 224x224 -> ToTensor -> Normalize ด้วยค่าเฉลี่ย/SD ของ ImageNet)
        3. เพิ่มมิติ Batch (`unsqueeze(0)`) เป็นรูปทรง `(1, 3, H, W)` และย้ายเข้า `device`
        4. รันโมเดลได้ Logits -> แปลงเป็นความน่าจะเป็นด้วย `torch.softmax(..., dim=1)` -> คืนเป็น NumPy array บน CPU

    พารามิเตอร์ (Args):
        crop_bgr: ภาพ BGR (ภาพครอปสำหรับ Stage 2A หรือภาพเต็มเฟรมสำหรับ Stage 2B)
        cls_model: โมเดล PyTorch ที่อยู่ในโหมด `.eval()`
        cls_tf: ฟังก์ชัน Transform ชุดประเมินผล
        device: อุปกรณ์ประมวลผล (`"mps"`, `"cuda"`, `"cpu"`)

    ค่าที่คืนกลับ (Returns):
        np.ndarray: เวกเตอร์ความน่าจะเป็น Softmax ความยาว `num_classes`
    """
    tensor = cls_tf(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
    return torch.softmax(cls_model(tensor), dim=1)[0].cpu().numpy()


@torch.no_grad()
def classify_crop(crop_bgr, cls_model, cls_tf, classes: list[str], device: str) -> tuple[float, str, float]:
    """ฟังก์ชันอำนวยความสะดวก: จำแนกภาพครอป 1 ภาพและสรุปผลเป็น `(acc_prob, pred_cls, cls_prob)` ในคำสั่งเดียว"""
    return summarize_probs(predict_crop_probs(crop_bgr, cls_model, cls_tf, device), classes)


@torch.no_grad()
def check_frame(
    frame_bgr, yolo_model, cls_model, cls_tf, classes: list[str], device: str,
    yolo_conf: float = DEFAULT_YOLO_CONF, cls_conf: float | None = None, return_probs: bool = False,
    subtype_model=None, subtype_tf=None, subtype_classes: list[str] | None = None, return_details: bool = False,
):
    """วิเคราะห์ภาพ 1 เฟรมเต็มระบบแบบ Cascade: Stage 1 (YOLO) -> Stage 2A (+20% Crop) -> Stage 2B (Full-Frame Subtype)

    ลำดับการทำงานภายใน 1 เฟรม:
        1. ตรวจสอบค่า `yolo_conf`/`cls_conf` และรับมือกรณีเฟรมว่าง/เสียหายอย่างปลอดภัย
        2. **Stage 1 (`YOLO26m`)**: ตรวจหากรอบผู้ต้องสงสัยทั้งหมดที่ผ่านเกณฑ์ `yolo_conf`
        3. วนตรวจสอบทีละกรอบ:
           - ตัดภาพบริเวณกรอบพร้อม **ขยายขอบบริบทเพิ่มด้านละ +20% (Context Padding)**
             เพื่อให้ Stage 2A เห็นสภาพแวดล้อมรอบจุดปะทะตรงกับโดเมนข้อมูลที่ฝึก (และข้ามครอปที่เล็กกว่า 16x16 px)
           - **Stage 2A (Binary Verifier)**: คำนวณ `acc_prob` หากต่ำกว่า `threshold` ถือเป็น False Positive แล้วข้ามทันที
           - **Stage 2B (Full-Frame 4-Class Subtype)**: หากเปิดใช้งานและผ่าน Stage 2A แล้ว
             จะส่ง **ภาพเต็มเฟรม (`frame_bgr`)** ให้ Stage 2B แยกประเภทการชน (`REAR-END`/`T-BONE`/`SIDESWIPE`)
             โดยแคชผลไว้ใน `sub_probs_frame` เพื่อรัน Stage 2B **ไม่เกิน 1 ครั้งต่อเฟรม** แม้มีหลายกรอบ
           - เก็บสถิติของกรอบที่มั่นใจสูงสุด และวาดกรอบสีแดง + ป้ายชื่อลงบนภาพ `annotated`

    พารามิเตอร์ (Args):
        frame_bgr: ภาพนำเข้า 1 เฟรม (BGR)
        yolo_model: โมเดล Stage 1 (YOLO)
        cls_model, cls_tf, classes: โมเดล Transform และรายชื่อคลาสของ Stage 2A
        device: อุปกรณ์ประมวลผล
        yolo_conf: เกณฑ์ความมั่นใจ Stage 1 (ค่าเริ่มต้น `DEFAULT_YOLO_CONF`)
        cls_conf: เกณฑ์ความมั่นใจ Stage 2A (หาก `None` ใช้ `default_cls_conf(classes)`)
        return_probs: คืนเวกเตอร์ Softmax แนบท้าย tuple (สำหรับความเข้ากันได้เดิม)
        subtype_model, subtype_tf, subtype_classes: โมเดล Transform และรายชื่อคลาสของ Stage 2B (ไม่บังคับ)
        return_details: หาก `True` คืน `dict` ข้อมูลละเอียดครบทุกฟิลด์ (ใช้โดย `run_detect`)

    ค่าที่คืนกลับ (Returns):
        dict | tuple:
            - เมื่อ `return_details=True`: dict ที่มี `found`, `prob`, `cls_key`, `box_tag`, `label`, `annotated`,
              `boxes`, `probs`, `subtype_probs`, `stage1_conf`
            - มิฉะนั้น: `(found, best_prob, email_label, annotated)` (หรือเพิ่ม `best_probs` เมื่อ `return_probs=True`)
    """
    # 1) ตรวจสอบช่วงค่าความมั่นใจและจัดการกรณีเฟรมว่าง/ผิดรูป (Early Return อย่างปลอดภัย)
    yolo_conf = _validate_conf("yolo_conf", yolo_conf)
    cls_conf = _validate_conf("cls_conf", cls_conf)
    default_cls = classes[1] if len(classes) == 2 else "1_accident"
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 2:
        email_label = EMAIL_LABELS.get(default_cls, default_cls)
        box_tag = _ascii_safe(BOX_LABELS.get(default_cls, default_cls.upper()), "ACCIDENT")
        if return_details:
            return {
                "found": False, "prob": 0.0, "cls_key": default_cls, "box_tag": box_tag, "label": email_label,
                "annotated": frame_bgr, "boxes": [], "probs": None, "subtype_probs": None, "stage1_conf": None,
            }
        res = (False, 0.0, email_label, frame_bgr)
        return (*res, None) if return_probs else res

    # 2) เตรียมภาพ BGR, คัดลอกภาพสำหรับวาดกรอบ (ไม่แก้ภาพต้นฉบับ), และรัน Stage 1 (YOLO)
    frame_bgr = _ensure_bgr(frame_bgr)
    img_h, img_w = frame_bgr.shape[:2]
    annotated = frame_bgr.copy()
    threshold = default_cls_conf(classes) if cls_conf is None else cls_conf
    results = yolo_model.predict(frame_bgr, conf=yolo_conf, device=device, verbose=False)

    # ตัวแปรสะสมผลลัพธ์ที่ดีที่สุดภายในเฟรมนี้ (sub_probs_frame ทำหน้าที่แคชผล Stage 2B ต่อเฟรม)
    found, best_prob, best_cls = False, 0.0, default_cls
    best_probs = best_sub_probs = best_s1_conf = sub_probs_frame = None
    matched_boxes: list[tuple[int, int, int, int]] = []

    # 3) วนตรวจสอบทุกกรอบ Bounding Box ที่ Stage 1 ตรวจพบ
    for box in (results[0].boxes if (results and results[0].boxes is not None) else ()):
        # แปลงพิกัดกรอบเป็นจำนวนเต็มและจำกัดขอบเขตให้อยู่ภายในขนาดภาพ
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        # ดึงค่าความมั่นใจของ Stage 1 สำหรับแนบรายงานในอีเมลและ Audit Log
        raw_conf = getattr(box, "conf", None)
        yolo_box_conf = float(raw_conf[0]) if (raw_conf is not None and len(raw_conf) > 0) else None

        # ตัดภาพเฉพาะจุดชนพร้อมขยายขอบบริบทเพิ่มด้านละ 20% ให้ Stage 2A ตรวจสอบ (ตรงโดเมนชุดเทรนครอป)
        cx1, cy1 = max(0, int(x1 - 0.20 * bw)), max(0, int(y1 - 0.20 * bh))
        cx2, cy2 = min(img_w, int(x2 + 0.20 * bw)), min(img_h, int(y2 + 0.20 * bh))
        crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
        # ข้ามภาพครอปที่เล็กกว่า 16x16 พิกเซล เพราะรายละเอียดน้อยเกินไปและมักเป็นสัญญาณรบกวน
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16:
            continue

        # 4) Stage 2A: ยืนยันอุบัติเหตุบนภาพครอป (+20% context) หากต่ำกว่าเกณฑ์ถือว่า False Positive ให้ข้าม
        probs = predict_crop_probs(crop_bgr, cls_model, cls_tf, device)
        acc_prob, pred_cls, _ = summarize_probs(probs, classes)
        if acc_prob < threshold:
            continue

        # ผ่านเกณฑ์ยืนยันแล้ว -> บันทึกกรอบนี้เข้ากลุ่มอุบัติเหตุที่ยืนยันแล้ว
        found, sub_probs = True, None
        matched_boxes.append((x1, y1, x2, y2))
        # 5) Stage 2B: ส่งภาพเต็มเฟรม (frame_bgr) ให้ Stage 2B เพื่อให้ตรงโดเมน full-frame ของชุดเทรน cls_multiclass
        #    และคำนวณเพียงครั้งเดียวต่อเฟรม (แคชใน sub_probs_frame) เพื่อประหยัดเวลาเมื่อมีหลายกรอบในเฟรมเดียวกัน
        if subtype_model is not None and subtype_tf is not None and subtype_classes and len(subtype_classes) >= 2:
            if sub_probs_frame is None:
                sub_probs_frame = predict_crop_probs(frame_bgr, subtype_model, subtype_tf, device)
            sub_probs = sub_probs_frame
            # ใช้ชื่อประเภทการชน (เช่น 1_rear_end, 2_t_bone, 3_sideswipe) แทนป้าย Binary ทั่วไป
            _, pred_cls, _ = summarize_probs(sub_probs, subtype_classes)

        # อัปเดตผลลัพธ์หลักของเฟรมโดยเลือกกรอบที่ Stage 2A มีความมั่นใจสูงสุด
        if best_probs is None or acc_prob > best_prob:
            best_prob, best_cls, best_probs, best_sub_probs, best_s1_conf = acc_prob, pred_cls, probs, sub_probs, yolo_box_conf

        # วาดกรอบแดง + ป้ายชื่อคลาสและเปอร์เซ็นต์ลงบนภาพ annotated
        _draw_bbox_pill(annotated, (x1, y1, x2, y2), BOX_LABELS.get(pred_cls, pred_cls.upper()), acc_prob)

    # 6) แปลงรหัสคลาสที่เด่นสุดเป็นป้ายภาษาไทย (อีเมล) และป้าย ASCII (แถบหลักฐาน) แล้วคืนผลตามรูปแบบที่ขอ
    email_label = EMAIL_LABELS.get(best_cls, best_cls)
    box_tag = _ascii_safe(BOX_LABELS.get(best_cls, best_cls.upper()), "ACCIDENT")
    if return_details:
        return {
            "found": found, "prob": best_prob, "cls_key": best_cls, "box_tag": box_tag, "label": email_label,
            "annotated": annotated, "boxes": matched_boxes, "probs": best_probs, "subtype_probs": best_sub_probs, "stage1_conf": best_s1_conf,
        }
    res = (found, best_prob, email_label, annotated)
    return (*res, best_probs) if return_probs else res


def run_detect(
    source: str, email_to: str | None = None, camera_id: str = "cam_01",
    yolo_weights: Path | None = None, cls_weights: Path | None = None,
    yolo_conf: float = DEFAULT_YOLO_CONF, cls_conf: float | None = None, confirm_frames: int = 3,
    cooldown_sec: float = 15.0, smtp_user: str | None = None, use_ssl: bool = False,
    dry_run: bool = False, device: str | None = None, output_dir: Path | None = None,
    subtype_cls_weights: str | Path | None = None, location: str | None = None,
    lat: float | None = None, lon: float | None = None,
    cameras_path: str | Path = CAMERAS_PATH, log_path: str | Path | None = None,
) -> dict:
    """ฟังก์ชันควบคุมหลักของไปป์ไลน์ทั้งหมด: โหลดโมเดล ตรวจจับ แปะแถบหลักฐาน และส่งอีเมลแจ้งเตือน

    รองรับ 3 โหมดการทำงานอัตโนมัติตามชนิดของ `source`:
        1. **โหมดภาพนิ่งเดี่ยว (`mode="image"`)**: ตรวจ 1 ภาพ บันทึก Snapshot และแจ้งเตือนทันทีเมื่อพบเหตุ
        2. **โหมดโฟลเดอร์ภาพ (`mode="directory"`)**: วนตรวจทุกภาพในโฟลเดอร์ (ข้ามภาพที่เสียได้ไม่ล่ม, กันชื่อไฟล์ซ้ำ)
        3. **โหมดวิดีโอ/เว็บแคม/RTSP (`mode="video"`)**: อ่านทีละเฟรมพร้อมยืนยันหลายเฟรมติดกัน (`confirm_frames`),
           เฉลี่ยความน่าจะเป็นข้ามเฟรม, วาดป้ายบนภาพยืนยันใหม่ให้ตรงค่าเฉลี่ย, และคืนกล้องใน `try/finally`

    พารามิเตอร์สำคัญ (Args):
        source: พาธไฟล์ภาพ, โฟลเดอร์ภาพ, วิดีโอ `.mp4`, เลขเว็บแคม (`"0"`), หรือ URL สตรีม (`"rtsp://..."`)
        email_to: อีเมลผู้รับแจ้งเตือน (หาก `None` จะบันทึกเฉพาะภาพหลักฐานโดยไม่ส่งอีเมล)
        camera_id: รหัสกล้อง CCTV (ใช้ค้นหาพิกัดจาก `cameras.json` และคุม Cooldown)
        yolo_weights, cls_weights, subtype_cls_weights: พาธไฟล์โมเดล Stage 1, 2A และ 2B
        yolo_conf, cls_conf: ค่าเกณฑ์ความมั่นใจ Stage 1 และ Stage 2A
        confirm_frames: จำนวนเฟรมติดกันที่ต้องพบอุบัติเหตุก่อนยืนยันแจ้งเตือนในโหมดวิดีโอ (ค่าเริ่มต้น `3`)
        cooldown_sec: ระยะเวลารอขั้นต่ำก่อนแจ้งเตือนซ้ำสำหรับกล้องเดิม (วินาที)
        smtp_user, use_ssl, dry_run: การตั้งค่าส่งอีเมล SMTP และโหมดทดสอบ
        device: อุปกรณ์ประมวลผล (`"mps"`, `"cuda"`, `"cpu"`, หรือ `None` เพื่อเลือกอัตโนมัติ)
        output_dir, log_path: โฟลเดอร์เก็บภาพหลักฐานและพาธไฟล์ Log JSONL
        location, lat, lon, cameras_path: ข้อมูลสถานที่ พิกัด GPS และไฟล์ทะเบียนกล้อง

    ค่าที่คืนกลับ (Returns):
        dict: สรุปผลการรัน (`mode`, `processed`, `detections`, `alerts`, `cls_conf`, `subtype_enabled`, `avg_ms`, `fps`)
    """
    # --- ขั้นตอนที่ 1: ตรวจสอบความถูกต้องของอินพุตและไฟล์โมเดลทั้งหมดก่อนเริ่มโหลด ---
    yolo_conf = _validate_conf("yolo_conf", yolo_conf)
    cls_conf = _validate_conf("cls_conf", cls_conf)
    yolo_path = YOLO_WEIGHTS if yolo_weights is None else Path(yolo_weights)
    cls_path = CLS_WEIGHTS if cls_weights is None else Path(cls_weights)
    snap_dir = SNAPSHOT_DIR if output_dir is None else Path(output_dir)
    source_str = str(source)
    confirm_n, src_path = max(1, int(confirm_frames)), Path(source_str)
    # แยกแยะสตรีม (เลขกล้องเว็บแคม เช่น "0" หรือ URL ที่มี "://" เช่น rtsp://, http://) ออกจากไฟล์ในเครื่อง
    is_stream = source_str.isdigit() or "://" in source_str
    if not is_stream and not src_path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์หรือโฟลเดอร์อินพุต: {source_str}")
    for path, name in ((yolo_path, "Stage 1 (YOLO)"), (cls_path, "Stage 2 (Classifier)")):
        if not path.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล {name}: {path}")

    # --- ขั้นตอนที่ 2: เลือกอุปกรณ์และโหลดโมเดล Stage 1 + Stage 2A (+ Stage 2B เสริม) ---
    dev = select_device(device)
    yolo_model = YOLO(str(yolo_path))
    cls_model, cls_tf, classes, ckpt_th = _unpack_classifier(load_classifier(cls_path, dev))
    # ลำดับความสำคัญของเกณฑ์ Stage 2A: ค่า --cls-conf จากผู้ใช้ > best_threshold ในไฟล์ .pt > ค่าเริ่มต้น (0.60/0.70)
    threshold = _validate_conf("cls_conf", cls_conf if cls_conf is not None else (ckpt_th if ckpt_th is not None else default_cls_conf(classes)))

    # ตรวจสอบและโหลดโมเดล Stage 2B (แยกประเภทการชน 4 คลาส) หากเปิดใช้งาน
    sub_path = _resolve_subtype_path(subtype_cls_weights, classes)
    sub_model, sub_tf, sub_classes = _unpack_classifier(load_classifier(sub_path, dev))[:3] if sub_path else (None, None, None)
    # ตรวจซ้ำหลังโหลด (รองรับกรณีทดสอบที่ mock load_classifier) เพื่อให้มั่นใจว่า Stage 2B มีมากกว่า 2 คลาสจริง
    if sub_classes is not None and len(sub_classes) <= 2:
        raise ValueError(f"โมเดล Stage 2B (Subtype) ต้องมีมากกว่า 2 คลาส (พบ {sub_classes})")

    # ดึงข้อมูลสถานที่/พิกัดกล้องล่วงหน้า 1 ครั้ง และสร้างชื่อรหัสกล้องที่ปลอดภัยสำหรับตั้งชื่อไฟล์ (กันอักขระต้องห้ามและ "..")
    res_loc, res_lat, res_lon, _ = resolve_location_fields(camera_id, location, lat, lon, cameras_path)
    safe_cam = "".join("_" if (ord(c) < 32 or ord(c) == 127 or c in '<>:"/\\|?*') else c for c in str(camera_id)).replace("..", "_").strip(". ") or "cam"
    snap_dir.mkdir(parents=True, exist_ok=True)

    # --- ฟังก์ชันย่อยภายใน: ห่อการวิเคราะห์ 1 เฟรม และการบันทึกหลักฐาน + แจ้งเตือน ---
    def _inspect(frame):
        """ตัวห่อเรียก `check_frame(..., return_details=True)` ด้วยโมเดลและค่าตั้งต้นที่โหลดไว้แล้ว"""
        return check_frame(
            frame, yolo_model, cls_model, cls_tf, classes, dev, yolo_conf, threshold,
            subtype_model=sub_model, subtype_tf=sub_tf, subtype_classes=sub_classes, return_details=True,
        )

    def _trigger(frame_img, prob: float, acc_type: str, box_tag: str, tag: str, tc: str | None = None, f_idx: int | None = None, s1: float | None = None) -> bool:
        """แปะแถบหลักฐาน บันทึกภาพ Snapshot และส่งอีเมลแจ้งเตือน (พร้อมกันพังเมื่อ SMTP ล่ม และคืนสถานะส่งจริง)

        ค่าที่คืนกลับ (Returns):
            bool: `True` เฉพาะเมื่อ `send_email_alert` ส่ง (หรือจำลองส่งใน dry-run) สำเร็จจริง
                  (`False` หากไม่ระบุอีเมล, ติด Cooldown, หรือเกิดข้อผิดพลาด SMTP) เพื่อให้นับตัวเลข `alerts_sent` แม่นยำ
        """
        # 1) แปะแถบหลักฐานด้านล่าง (Evidence Footer) และบันทึกภาพ Snapshot ลงโฟลเดอร์ปลายทาง
        ts_ict = datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT")
        snap_path = snap_dir / f"{safe_cam}_{tag}.jpg"
        write_image_bgr(snap_path, add_evidence_footer(frame_img, camera_id, box_tag, prob, res_lat, res_lon, ts_ict, tc, f_idx))
        print(f"[ตรวจพบอุบัติเหตุ!] ประเภท: {acc_type} | ความมั่นใจ {prob:.2%}{f' | สถานที่: {res_loc}' if res_loc else ''} | บันทึกภาพที่ {snap_path}")
        if not email_to:
            return False
        # 2) ส่งอีเมลแจ้งเตือนผ่าน alert.py โดยหุ้ม try/except เพื่อความต่อเนื่องของระบบตรวจจับวิดีโอ/RTSP
        try:
            return bool(send_email_alert(
                to_email=email_to, accident_type=acc_type, confidence=prob, camera_id=camera_id,
                image_path=snap_path, smtp_user=smtp_user, use_ssl=use_ssl, cooldown_sec=cooldown_sec,
                dry_run=dry_run, log_path=log_path, location=res_loc, lat=res_lat, lon=res_lon,
                cameras_path=cameras_path, video_timecode=tc, frame_index=f_idx, stage1_conf=s1,
            ))
        except (smtplib.SMTPException, OSError) as exc:
            # ดักข้อผิดพลาด SMTP/เครือข่ายไม่ให้ระบบตรวจจับวิดีโอ/RTSP สะดุดกลางคัน (Fault Survival)
            print(f"[คำเตือน] ส่งอีเมลแจ้งเตือนไม่สำเร็จ ({type(exc).__name__}: {exc}) — ทำงานตรวจจับต่อ")
            return False

    # --- กรณีที่ 1-2: โหมดภาพนิ่งเดี่ยว (Image) หรือ โฟลเดอร์ภาพ (Directory) ---
    # รองรับพาธภาษาไทย และใช้ _unique_snap_tag ป้องกันชื่อภาพหลักฐานชนกัน
    if not is_stream and (src_path.is_dir() or (src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS)):
        is_dir = src_path.is_dir()
        # รวบรวมไฟล์ภาพที่รองรับแบบเรียงลำดับชื่อ (deterministic order)
        files = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if is_dir else [src_path]
        if not files:
            raise FileNotFoundError(f"ไม่พบไฟล์ภาพในโฟลเดอร์: {src_path}")
        # เตรียมตัวนับ stem เพื่อป้องกันการบันทึกภาพหลักฐานทับกันเมื่อมีไฟล์ชื่อต้นซ้ำ
        stem_counts, used_tags = Counter(p.stem.lower() for p in files), set()
        detected = alerts_sent = inspected = 0
        t0 = time.perf_counter()
        for img_file in files:
            frame = read_image_bgr(img_file)
            if frame is None:
                # หากเป็นโหมดภาพเดี่ยวและอ่านไม่ได้ให้แจ้ง Error ทันที แต่ถ้าเป็นโหมดโฟลเดอร์ให้ข้ามไฟล์เสียไปตรวจไฟล์ถัดไป
                if not is_dir:
                    raise FileNotFoundError(f"ไม่สามารถอ่านไฟล์ภาพได้: {img_file}")
                print(f"[ข้าม] ไม่สามารถอ่านไฟล์ภาพได้: {img_file.name}")
                continue
            inspected += 1
            info = _inspect(frame)
            if info["found"]:
                detected += 1
                tag = _unique_snap_tag(img_file, stem_counts, used_tags)
                # เพิ่ม alerts_sent เฉพาะเมื่อ _trigger คืน True (ส่งจริงสำเร็จ ไม่ติด cooldown/error)
                if _trigger(info["annotated"], info["prob"], info["label"], info["box_tag"], tag, s1=info["stage1_conf"]):
                    alerts_sent += 1
            else:
                print(f"[ปกติ] ไม่พบอุบัติเหตุในภาพ {img_file.name}")
        # คำนวณเวลาเฉลี่ยต่อภาพ (ms) และความเร็วประมวลผล (FPS)
        elapsed = max(1e-9, time.perf_counter() - t0)
        avg_ms = (elapsed * 1000.0 / inspected) if inspected > 0 else 0.0
        avg_fps = (inspected / elapsed) if inspected > 0 else 0.0
        if is_dir:
            count_lbl = f"{inspected}/{len(files)}" if inspected != len(files) else str(inspected)
            print(f"ประมวลผลโฟลเดอร์เสร็จสิ้น: {count_lbl} ภาพ | พบอุบัติเหตุ {detected} ภาพ | แจ้งเตือน {alerts_sent} ครั้ง | เฉลี่ย {avg_ms:.1f} ms/ภาพ ({avg_fps:.1f} FPS)")
        else:
            print(f"ประมวลผลภาพเสร็จสิ้น: 1 ภาพ | พบอุบัติเหตุ {detected} | แจ้งเตือน {alerts_sent} | ใช้เวลา {avg_ms:.1f} ms ({avg_fps:.1f} FPS)")
        return {
            "mode": "directory" if is_dir else "image", "processed": inspected, "detections": detected,
            "alerts": alerts_sent, "cls_conf": threshold, "subtype_enabled": sub_model is not None,
            "avg_ms": round(avg_ms, 2), "fps": round(avg_fps, 2),
        }

    # --- กรณีที่ 3: โหมดวิดีโอ / กล้องเว็บแคม / สตรีม RTSP ---
    # ใช้กลไกยืนยัน N เฟรมติดกัน (Temporal Confirmation) + เฉลี่ยความน่าจะเป็นข้ามเฟรม + วาดป้ายใหม่ให้ตรงผลเฉลี่ย
    cap = cv2.VideoCapture(int(source_str) if source_str.isdigit() else source_str)
    frame_idx = streak = detections = alerts_sent = 0
    # บัฟเฟอร์สะสมความน่าจะเป็นระหว่างช่วง streak เพื่อนำมาเฉลี่ยเมื่อครบ confirm_n เฟรม
    s_probs, s_sub, s_s1 = [], [], []
    t0 = time.perf_counter()
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"ไม่สามารถเปิดวิดีโอได้: {source_str}")
        # อ่าน FPS จากเมตาดาตาวิดีโอเพื่อคำนวณ Timecode (มีค่าสำรอง 30.0 หากอ่านไม่ได้)
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if (raw_fps and np.isfinite(raw_fps) and raw_fps > 0) else 30.0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            frame_idx += 1
            info = _inspect(frame)
            if info["found"] and info["probs"] is not None:
                detections += 1
                streak += 1
                # เก็บเวกเตอร์ความน่าจะเป็นของแต่ละเฟรมในช่วง confirm_n เฟรมแรกของเหตุการณ์
                if len(s_probs) < confirm_n:
                    s_probs.append(info["probs"])
                    if info["subtype_probs"] is not None:
                        s_sub.append(info["subtype_probs"])
                    if info["stage1_conf"] is not None:
                        s_s1.append(info["stage1_conf"])
                # ยิงแจ้งเตือนทันทีเมื่อครบจำนวนเฟรมยืนยันติดกันพอดี (streak == confirm_n) เพื่อส่งครั้งเดียวต่อเหตุต่อเนื่อง
                if streak == confirm_n:
                    # เฉลี่ยเวกเตอร์ Softmax ข้ามเฟรม (Temporal Probability Averaging) ลดความผันผวนของเฟรมเดี่ยว
                    avg_prob, avg_cls, _ = summarize_probs(np.mean(s_probs, axis=0), classes)
                    if sub_classes and s_sub:
                        # หากเปิด Stage 2B ให้เฉลี่ยเวกเตอร์ 4 คลาสข้ามเฟรมเพื่อให้ประเภทการชนนิ่งที่สุด
                        _, avg_cls, _ = summarize_probs(np.mean(s_sub, axis=0), sub_classes)
                    avg_tag = _ascii_safe(BOX_LABELS.get(avg_cls, avg_cls.upper()), "ACCIDENT")
                    # วาดกรอบแดงและป้ายชื่อบนภาพยืนยันใหม่จาก frame ดิบด้วย avg_cls/avg_prob
                    # เพื่อให้ตัวเลขและชื่อประเภทการชนบนกรอบภาพ แถบหลักฐานด้านล่าง และในอีเมลตรงกัน 100%
                    if info.get("boxes"):
                        snap_frame = frame.copy()
                        for b in info["boxes"]:
                            _draw_bbox_pill(snap_frame, b, avg_tag, avg_prob)
                    else:
                        snap_frame = info["annotated"]
                    if _trigger(
                        snap_frame, avg_prob, EMAIL_LABELS.get(avg_cls, avg_cls), avg_tag,
                        f"frame{frame_idx:05d}", format_video_timecode(frame_idx, fps), frame_idx,
                        float(np.mean(s_s1)) if s_s1 else None,
                    ):
                        alerts_sent += 1
            else:
                # หากมีเฟรมปกติคั่น ให้รีเซ็ต streak และบัฟเฟอร์ทั้งหมด เพื่อพร้อมตรวจจับเหตุการณ์ครั้งถัดไป
                streak, s_probs, s_sub, s_s1 = 0, [], [], []
    finally:
        # รับประกันการคืนทรัพยากรกล้อง/ไฟล์วิดีโอทุกครั้งแม้เกิด Exception หรือผู้ใช้กด Ctrl+C
        cap.release()

    # คำนวณและแสดงสถิติความเร็วเฉลี่ยของวิดีโอ (ms/เฟรม และ FPS)
    elapsed = max(1e-9, time.perf_counter() - t0)
    avg_ms = (elapsed * 1000.0 / frame_idx) if frame_idx > 0 else 0.0
    avg_fps = (frame_idx / elapsed) if frame_idx > 0 else 0.0
    print(f"ประมวลผลวิดีโอเสร็จสิ้น: {frame_idx} เฟรม | แจ้งเตือน {alerts_sent} ครั้ง | เฉลี่ย {avg_ms:.1f} ms/เฟรม ({avg_fps:.1f} FPS)")
    return {
        "mode": "video", "processed": frame_idx, "detections": detections, "alerts": alerts_sent,
        "cls_conf": threshold, "subtype_enabled": sub_model is not None,
        "avg_ms": round(avg_ms, 2), "fps": round(avg_fps, 2),
    }


# --- ส่วนรับคำสั่ง Command Line Interface (CLI Entry Point) ---
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือนพร้อมสถานที่-เวลา")
    # กลุ่มที่ 1: แหล่งข้อมูลนำเข้าและข้อมูลกล้อง/สถานที่
    p.add_argument("--source", required=True, help="ไฟล์ภาพ โฟลเดอร์ภาพ วิดีโอ (.mp4) หรือ 0 สำหรับเว็บแคม")
    p.add_argument("--email", dest="email_to", default=os.environ.get("ALERT_EMAIL") or None, help="อีเมลผู้รับ (อ่านจาก .env อัตโนมัติ)")
    p.add_argument("--camera", dest="camera_id", default="cam_01", help="รหัสกล้อง CCTV (ดึงพิกัดจาก cameras.json)")
    p.add_argument("--location", default=None, help="ระบุชื่อสถานที่เอง")
    p.add_argument("--lat", type=float, default=None, help="ละติจูด GPS")
    p.add_argument("--lon", type=float, default=None, help="ลองจิจูด GPS")
    p.add_argument("--cameras", dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธไฟล์ cameras.json")
    # กลุ่มที่ 2: พาธโมเดล AI และค่าเกณฑ์ความมั่นใจ (Stage 1 / Stage 2A / Stage 2B)
    p.add_argument("--yolo", dest="yolo_weights", type=Path, default=YOLO_WEIGHTS, help="โมเดล Stage 1 (.pt)")
    p.add_argument("--cls", dest="cls_weights", type=Path, default=CLS_WEIGHTS, help="โมเดล Stage 2A (.pt)")
    p.add_argument("--subtype-cls", dest="subtype_cls_weights", default=None, help="โมเดล Stage 2B (อัตโนมัติถ้ามี multiclass หรือใส่ none เพื่อปิด)")
    p.add_argument("--yolo-conf", type=float, default=DEFAULT_YOLO_CONF, help="เกณฑ์ความมั่นใจ Stage 1 YOLO (0.0-1.0, ค่าเริ่มต้น 0.35 จาก Val)")
    p.add_argument("--cls-conf", type=float, default=None, help="เกณฑ์ความมั่นใจ Stage 2 (อัตโนมัติ: best_threshold หรือ 0.60/0.70)")
    # กลุ่มที่ 3: การยืนยันข้ามเฟรม ระยะ Cooldown ไฟล์เอาต์พุต และตัวเลือก SMTP/โหมดทดสอบ/อุปกรณ์
    p.add_argument("--confirm-frames", type=int, default=3, help="จำนวนเฟรมติดกันที่ต้องยืนยันก่อนแจ้งเตือน (วิดีโอ)")
    p.add_argument("--cooldown", dest="cooldown_sec", type=float, default=15.0, help="เวลารอขั้นต่ำก่อนส่งซ้ำ (วินาที)")
    p.add_argument("--output-dir", type=Path, default=None, help="โฟลเดอร์เก็บภาพหลักฐาน")
    p.add_argument("--log-path", type=Path, default=None, help="พาธไฟล์ log ประวัติแจ้งเตือน")
    p.add_argument("--smtp-user", default=None, help="อีเมลผู้ส่ง SMTP")
    p.add_argument("--ssl", dest="use_ssl", action="store_true", help="ใช้ SMTPS (พอร์ต 465)")
    p.add_argument("--dry-run", action="store_true", help="โหมดทดสอบ (จำลองส่งเมล ไม่ต่อ SMTP จริง)")
    p.add_argument("--device", default=None, help="อุปกรณ์ประมวลผล เช่น mps, cuda, cpu")
    args = p.parse_args()
    # หากเปิดโหมด --dry-run แต่ไม่ได้ระบุ --email (และไม่มี ALERT_EMAIL ใน .env) ให้ใส่อีเมลจำลองอัตโนมัติเพื่อแสดงตัวอย่างเมล
    if not args.email_to and args.dry_run:
        args.email_to = "dry-run@example.com"
    run_detect(**vars(args))
