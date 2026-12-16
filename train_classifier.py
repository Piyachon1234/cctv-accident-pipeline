"""สคริปต์เตรียมข้อมูล เทรน และเปรียบเทียบ 3 โมเดลจำแนกอุบัติเหตุ (ShuffleNetV2, EfficientNet-B7, NASNet-A-Large)

บทบาทในสถาปัตยกรรมระบบตรวจจับอุบัติเหตุ 2 ขั้นตอน (2-Stage CCTV Accident Pipeline):
    สคริปต์นี้เป็นแกนกลาง (Core Engine) ของทั้ง Stage 2A, Stage 2B และชุดเครื่องมือป้องกันข้อมูลรั่วไหล (Single Source of Truth)
    ที่ `train_yolo.py` นำเข้าไปใช้งานร่วมกันด้วย โดยรองรับการทดลองเปรียบเทียบ 3 สถาปัตยกรรม CNN ได้แก่:
      1) `ShuffleNetV2 x2.0`   : โมเดลน้ำหนักเบาความเร็วสูง (Edge / Real-Time CCTV)
      2) `EfficientNet-B7`     : โมเดลขนาดใหญ่สมดุลความแม่นยำและประสิทธิภาพ (Compound Scaling)
      3) `NASNet-A-Large`      : โมเดลที่ออกแบบด้วย Neural Architecture Search (เปรียบเทียบมาตรฐานวิชาการ)

    และรองรับ 2 ชุดข้อมูลหลักของ Stage 2:
      - Stage 2A — Binary Verifier (`--dataset binary`, 2 คลาส: `0_normal`, `1_accident`):
        ใช้ภาพตัดเฉพาะกรอบ (Crop) จากกรอบ YOLO + ยึด split ให้ตรงกับ Stage 1 YOLO แบบ 0/0/0 (Cross-Stage Pinning)
        ทำหน้าที่กรองสัญญาณเตือนลวง (False Alarm Reduction) หลัง Stage 1 YOLO และใช้การจูน threshold บน `1 - P(normal)`
      - Stage 2B — Multiclass Collision Subtype (`--dataset multiclass`, 4 คลาส: `0_normal`, `1_rear_end`,
        `2_t_bone`, `3_sideswipe`): ใช้ข้อมูลจาก CAViAR + Nexar จำแนกประเภทการชนด้วย Pure Argmax เสมอ

อินพุตหลัก (Inputs):
    - ข้อมูลดิบ 4 คลาส: `data/raw/caviar_nexar_multiclass/metadata.jsonl`
    - ข้อมูลดิบ 2 คลาส: `data/raw/*/metadata.jsonl` (ยกเว้น `caviar_nexar_multiclass`) และชุดอ้างอิง `data/yolo_dataset`

เอาต์พุตหลัก (Outputs):
    - ชุดข้อมูลที่ผ่านตรวจ 0/0/0 Leakage: `data/cls_multiclass/` และ `data/cls_dataset/` (พร้อม `split_summary.json`)
    - ไฟล์ checkpoint โมเดลที่ดีที่สุด: `models/{model}_best.pt` (2 คลาส) และ `models/multiclass/{model}_best.pt` (4 คลาส)
    - รายงานผล Cross-Validation ฉบับเต็ม + OOF: `results/cv_{dataset}.json`, `results/cv_{dataset}_oof.npz`
    - รายงานผล Held-Out Test + สถิติ IEEE (Bootstrap CI, Block Bootstrap CI, Exact McNemar, Nadeau-Bengio, Holm-Bonferroni):
      `results/classifier{suffix}_metrics.json`, `results/classifier{suffix}_predictions.npz`
    - ไฟล์สถานะชั่วคราวสำหรับสานต่อราย fold (Atomic Resume): `results/cv_{dataset}_partial.json`, `results/cv_{dataset}_oof_partial.npz`

โหมดการใช้งานหลัก (CLI Modes):
    - `--dataset {multiclass,binary}` : เลือกชุดข้อมูล 4 คลาส (Stage 2B) หรือ 2 คลาส (Stage 2A)
    - `--cv-folds 5` (ค่าเริ่มต้น)     : รัน Stratified Group 5-Fold CV บน dev pool (train+val) + OOF + Refit + Held-Out Test
    - `--cv-folds 0`                  : รันโหมดแบ่ง train/val/test เดี่ยวแบบดั้งเดิม
    - `--prepare-only`                : เตรียมชุดข้อมูลและตรวจสอบ 0/0/0 อย่างเดียว (ยังไม่เทรน)
    - `--eval-only`                   : โหลดไฟล์ `.pt` ที่มีอยู่มาวัดผลบนชุด Held-Out Test พร้อมคำนวณ Bootstrap CI & McNemar
    - `--rebuild`                     : บังคับสร้างชุดข้อมูลใหม่ทับของเดิม
    - `--no-resume`                   : ล้างไฟล์ `*_partial.*` และเริ่มรอบ CV ใหม่ตั้งแต่ fold 1
    - `--limit-per-class N`           : จำกัดภาพต่อคลาสสำหรับทำ smoke test รวดเร็วบน CPU (0 = ใช้ข้อมูลทั้งหมด)
"""

# --- นำเข้าไลบรารีมาตรฐานของ Python ---
import argparse                          # แยกพารามิเตอร์จากบรรทัดคำสั่ง (CLI)
import gc                                # เรียก Garbage Collector คืนหน่วยความจำหลังจบแต่ละโมเดล/fold
import hashlib                           # คำนวณ Exact MD5 (กันภาพซ้ำเป๊ะ) และ SHA-256 (fingerprint ของ dev pool)
import json                              # อ่าน/เขียนไฟล์ JSON (metadata.jsonl, split_summary.json, รายงานผลลัพธ์)
import math                              # คำนวณฟังก์ชันคณิตศาสตร์ขั้นสูง (lgamma, comb, exp, sqrt, isfinite) สำหรับสถิติแบบไม่พึ่ง scipy
import os                                # ใช้ os.replace() สำหรับการเขียนไฟล์แบบ Atomic
import random                            # ล็อก random seed และสุ่มสลับลำดับคลัสเตอร์
import re                                # Regular Expression สำหรับตัดส่วนท้ายชื่อไฟล์ครอป (_a0/_n1/_full)
import shutil                            # คัดลอกไฟล์ภาพและล้างโฟลเดอร์ชุดข้อมูลเดิม
import time                              # จับเวลาการเทรนและการทำ Inference (time.perf_counter) อย่างแม่นยำ
from collections import Counter, defaultdict # นับความถี่คลาส/คลัสเตอร์ และจัดกลุ่มข้อมูลด้วย dict
from pathlib import Path                 # จัดการพาธไฟล์และโฟลเดอร์

# --- นำเข้าไลบรารีประมวลผลภาพ โมเดล Deep Learning และสถิติ/ML ---
import cv2                               # อ่าน/ย่อ/แปลงภาพเป็นระดับสีเทา (dHash) และตัดครอป/บันทึก JPEG รองรับพาธ Unicode
import numpy as np                       # คำนวณเมทริกซ์ความน่าจะเป็น, vectorized XOR/Popcount, Bootstrap และเมตริก
import timm                              # PyTorch Image Models สำหรับโหลด NASNet-A-Large (ไม่มีใน torchvision)
import torch                             # เฟรมเวิร์ก Deep Learning หลัก (รองรับ CUDA, Apple MPS, CPU)
import torch.nn as nn                    # ชั้นโครงข่ายประสาทเทียม (Linear, Dropout, CrossEntropyLoss, BatchNorm)
from sklearn.metrics import (
    accuracy_score,                      # ความแม่นยำรวม (Overall Accuracy)
    average_precision_score,             # พื้นที่ใต้กราฟ Precision-Recall (PR-AUC) สำคัญมากเมื่อคลาสไม่สมดุล
    balanced_accuracy_score,             # ค่าเฉลี่ย Recall ทุกคลาส (Balanced Accuracy)
    confusion_matrix,                    # เมทริกซ์ความสับสน (Confusion Matrix)
    f1_score,                            # ค่า F1 (Binary F1 / Macro-F1 / Weighted-F1)
    matthews_corrcoef,                   # สัมประสิทธิ์สหสัมพันธ์แมทธิวส์ (MCC) ทนต่อ Class Imbalance สูงสุด
    precision_score,                     # ความแม่นยำรายคลาส/รวม (Precision)
    recall_score,                        # ความครอบคลุมรายคลาส/รวม (Recall / Sensitivity)
    roc_auc_score,                       # พื้นที่ใต้กราฟ ROC (ROC-AUC) วัดความสามารถแยกแยะทุก threshold
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold # แบ่งกลุ่มไม่ให้ video/cluster เดียวกันแยกข้ามชุด
from torch.utils.data import DataLoader, Dataset, Subset # จัดชุดข้อมูลแบบ Batch และอ้างอิง Subset โดยไม่คัดลอกไฟล์
from torchvision import datasets, models, transforms     # ImageFolder, โมเดล Pretrained และชุดแปลงภาพ (Augmentation)

# ==============================================================================
# ส่วนที่ 0: ค่าคงที่และคอนฟิกหลักของโครงการ (Global Constants & Configuration)
# ==============================================================================
RAW_DIR = Path("data/raw")                                # โฟลเดอร์รวมข้อมูลดิบต้นทางทั้งหมด
MULTICLASS_RAW = RAW_DIR / "caviar_nexar_multiclass"      # ข้อมูลดิบ 4 คลาส (CAViAR + Nexar) สำหรับ Stage 2B
CLS_DIR = Path("data/cls_multiclass")                     # ชุดข้อมูล 4 คลาส (0_normal..3_sideswipe) ที่แบ่ง train/val/test แล้ว
BINARY_CLS_DIR = Path("data/cls_dataset")                 # ชุดข้อมูล 2 คลาส (0_normal, 1_accident) ที่ยึด split ตรงกับ Stage 1 YOLO
MODELS_DIR = Path("models")                               # โฟลเดอร์เก็บไฟล์ .pt ของโมเดล 2 คลาส (Stage 2A Verifier)
MULTICLASS_MODELS_DIR = Path("models/multiclass")         # โฟลเดอร์เก็บไฟล์ .pt ของโมเดล 4 คลาส (Stage 2B Subtype)
RESULTS_DIR = Path("results")                             # โฟลเดอร์กลางสำหรับเก็บไฟล์ผลประเมิน JSON/NPZ ทั้งหมด

# รายชื่อคีย์มาตรฐานของทั้ง 3 สถาปัตยกรรมที่นำมาเปรียบเทียบในงานวิจัย
ALL_MODELS = ("shufflenet_v2", "efficientnet_b7", "nasnetalarge")
# ชื่อทางการของแต่ละสถาปัตยกรรมสำหรับแสดงผลใน log และตารางรายงาน
MODEL_DISPLAY = {"shufflenet_v2": "ShuffleNetV2", "efficientnet_b7": "EfficientNet-B7", "nasnetalarge": "NASNet-A-Large"}
# ชื่อคลาสภาษาไทยควบคู่ภาษาอังกฤษสำหรับรายงานผลและแจ้งเตือน
COLLISION_LABELS_TH = {
    "0_normal": "ปกติ (Normal)", "1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)",
    "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)",
}
# ค่า Mean และ Std สำหรับ Normalize พิกเซลภาพให้ตรงกับสูตร Pretraining ของแต่ละสถาปัตยกรรม:
#   - ShuffleNetV2 & EfficientNet-B7 (torchvision): ใช้ค่าสถิติมาตรฐาน ImageNet mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)
#   - NASNet-A-Large (timm / Inception family): ใช้ mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5) เพื่อแปลงพิกเซล [0,1] เป็น [-1,1]
NORM_STATS = {
    "shufflenet_v2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "efficientnet_b7": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "nasnetalarge": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}
# ค่าพารามิเตอร์กลางด้านความสามารถในการทำซ้ำและการตรวจสอบเชิงสถิติ:
#   - SEED = 42              : ล็อกการสุ่มทุกจุดให้ผลการแบ่งชุดข้อมูล/เทรน/Bootstrap ทำซ้ำได้ 100%
#   - DHASH_THRESHOLD = 6    : เกณฑ์ระยะ Hamming <= 6 บิต (จาก 64 บิต หรือคล้ายกัน >= 90.6%) ของ Perceptual dHash
#                              ซึ่งเพียงพอสำหรับจับเฟรมต่อเนื่อง/ภาพครอปหรือบีบอัดซ้ำ แต่ไม่หลวมจนรวมภาพต่างเหตุการณ์มั่ว
#   - BOOTSTRAP_SAMPLES = 1000 : จำนวนรอบสุ่มซ้ำแบบ Bootstrap (B=1000) ตามมาตรฐานงานวิจัย IEEE สำหรับคำนวณ 95% CI
SEED, DHASH_THRESHOLD, BOOTSTRAP_SAMPLES = 42, 6, 1000
# ตาราง Lookup Table (LUT) ขนาด 256 ช่อง เก็บจำนวนบิตที่เป็น '1' ของเลขไบต์ 0..255
# ช่วยให้คำนวณ Hamming Distance ของ 64-bit dHash (8 ไบต์) แบบ Vectorized บน NumPy ได้เร็วกว่า loop Python นับร้อยเท่า
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # ตาราง Popcount สำหรับ Hamming Distance
# นิพจน์จับส่วนท้ายชื่อไฟล์ครอปในชุด 2 คลาส เช่น _a0, _a1 (ครอปอุบัติเหตุ), _n0, _n1 (ครอปรถปกติ), _full (เต็มเฟรม)
# ใช้ตัดส่วนท้ายออกเพื่อย้อนกลับไปหา sample_id ต้นฉบับและ map เป็น true video_id ได้อย่างแม่นยำ
_CROP_SUFFIX_RE = re.compile(r"_(?:[an][01]|full)$")  # ส่วนท้ายไฟล์ครอปชุด 2 คลาสสำหรับดึง sample_id เดิม


# ==============================================================================
# ส่วนที่ 1: การล็อก Seed, เลือกอุปกรณ์, การจัดการ BatchNorm และจัดการภาพครอป
# ==============================================================================

def seed_everything(seed: int = SEED) -> None:
    """กำหนดค่า random seed ให้ทุกไลบรารี (Python, NumPy, PyTorch CPU/CUDA/MPS)

    หน้าที่หลัก (Purpose):
        รับประกันความสามารถในการทำซ้ำผลการทดลอง (Reproducibility) โดยตั้ง seed ให้ตรงกันทุกส่วน
        สำหรับ CUDA จะเปิด `cudnn.deterministic=True` แต่สำหรับ Apple MPS จะไม่บังคับ `use_deterministic_algorithms`
        เพื่อหลีกเลี่ยงการที่ PyTorch ถอยกลับไปรันบน CPU (CPU Fallback) ซึ่งจะทำให้เทรนช้าลงมาก

    พารามิเตอร์ (Inputs):
        seed (int): ค่าจำนวนเต็มสำหรับตั้งต้นตัวสุ่ม (ค่าเริ่มต้น `SEED = 42`)

    ค่าที่คืนกลับ (Returns):
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(preferred: str | None = None) -> str:
    """เลือกอุปกรณ์ประมวลผลอัตโนมัติตามลำดับความเร็ว: CUDA -> Apple MPS -> CPU

    หน้าที่หลัก (Purpose):
        ให้โค้ดรันได้แบบพกพาทั้งบนเครื่อง NVIDIA GPU (`cuda`), Apple Silicon M-series (`mps`) และเครื่องทั่วไป (`cpu`)
        โดยยังเปิดโอกาสให้ผู้ใช้ระบุอุปกรณ์เองผ่าน `--device` ได้

    พารามิเตอร์ (Inputs):
        preferred (str | None): ชื่ออุปกรณ์ที่ผู้ใช้ต้องการเจาะจง หากเป็น `None` จะตรวจจับอัตโนมัติ

    ค่าที่คืนกลับ (Returns):
        str: ชื่ออุปกรณ์ที่จะส่งเข้า `.to(device)` เช่น `"cuda"`, `"mps"` หรือ `"cpu"`
    """
    return preferred or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


def _clear_device_cache(dev: str) -> None:
    """ล้างหน่วยความจำแคชของ GPU (MPS/CUDA) หลังจบแต่ละโมเดลหรือแต่ละ fold

    หน้าที่หลัก (Purpose):
        ป้องกันปัญหาหน่วยความจำเต็ม (Out-of-Memory: OOM) บน Apple M4 16GB Unified Memory หรือการ์ดจอ VRAM จำกัด
        เมื่อมีการเทรนโมเดลใหญ่หลายตัวต่อกัน (เช่น EfficientNet-B7 -> NASNet-A-Large ข้าม 5 Folds)

    พารามิเตอร์ (Inputs):
        dev (str): อุปกรณ์ที่ใช้งานอยู่ (`"mps"`, `"cuda"`, `"cpu"`)

    ค่าที่คืนกลับ (Returns):
        None
    """
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()


def freeze_batchnorm(model: nn.Module) -> None:
    """บังคับให้ชั้น BatchNorm ที่ถูกแช่แข็ง (Frozen) คงอยู่ในโหมด `eval()` ระหว่างการเทรน

    หน้าที่หลัก (Purpose):
        เมื่อเรียก `model.train()` PyTorch จะสลับทุกเลเยอร์รวมถึง `BatchNorm2d` เป็นโหมดฝึก ทำให้ค่าเฉลี่ย/ความแปรปรวนสะสม
        (`running_mean`, `running_var`) ที่เรียนรู้มาจาก ImageNet ถูกอัปเดตเพี้ยน (Statistic Drift) แม้จะตั้ง `requires_grad=False` แล้วก็ตาม
        ฟังก์ชันนี้จึงตรวจหาเฉพาะชั้น `_BatchNorm` ที่พารามิเตอร์ทั้งหมดถูกแช่แข็งไว้ แล้วสลับกลับเป็น `.eval()` ทันทีในทุก epoch

    พารามิเตอร์ (Inputs):
        model (nn.Module): โมเดล PyTorch ที่เพิ่งถูกเรียก `model.train()`

    ค่าที่คืนกลับ (Returns):
        None
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters(recurse=False)):
            m.eval()


def crop_yolo_box(image_bgr: np.ndarray, xc: float, yc: float, w: float, h: float, pad: float = 0.20) -> np.ndarray | None:
    """ตัดภาพเฉพาะกรอบ YOLO พร้อมขยายขอบรอบนอก (Context Padding) ออกไปด้านละ 20%

    หน้าที่หลัก (Purpose):
        แปลงพิกัดกรอบมาตรฐาน YOLO แบบสัดส่วน `[0, 1]` `(xc, yc, w, h)` เป็นพิกัดพิกเซลจริงแล้วตัดภาพ
        เหตุผลที่ขยายขอบ `pad=0.20` ด้านละ 20%: เพื่อให้ Stage 2 Classifier เห็นบริบทรอบจุดชน (เช่น ทิศทางรถ
        เลนถนน เศษชิ้นส่วน หรือรถคันคู่กรณี) แทนที่จะเห็นแค่ตัวถังรถแบบคับแคบ และคัดทิ้งกรอบที่เล็กกว่า 32x32 พิกเซล
        เพราะรายละเอียดน้อยเกินไปจนทำให้โมเดลจำแนกผิดพลาด

    พารามิเตอร์ (Inputs):
        image_bgr (np.ndarray): ภาพเต็มเฟรมรูปแบบ BGR จาก OpenCV
        xc (float): พิกัดแกน X จุดกึ่งกลางกรอบ (normalized 0..1)
        yc (float): พิกัดแกน Y จุดกึ่งกลางกรอบ (normalized 0..1)
        w (float): ความกว้างกรอบ (normalized 0..1)
        h (float): ความสูงกรอบ (normalized 0..1)
        pad (float): สัดส่วนขยายขอบรอบกรอบเพิ่มเติม (ค่าเริ่มต้น `0.20` = ขยายด้านละ 20% ของขนาดกรอบ)

    ค่าที่คืนกลับ (Returns):
        np.ndarray | None: ภาพครอป BGR หรือ `None` หากภาพต้นทางว่างหรือขนาดครอปเล็กกว่า 32x32 พิกเซล
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    ih, iw = image_bgr.shape[:2]
    # แปลงขนาดและจุดศูนย์กลางจากสัดส่วน normalized เป็นพิกเซลจริง
    bw, bh, cx, cy = w * iw, h * ih, xc * iw, yc * ih
    # คำนวณมุมซ้ายบน (x1, y1) และขวาล่าง (x2, y2) พร้อมบวกขอบ pad และจำกัดไม่ให้เกินขอบภาพจริง
    x1, y1 = max(0, int(cx - bw * (0.5 + pad))), max(0, int(cy - bh * (0.5 + pad)))
    x2, y2 = min(iw, int(cx + bw * (0.5 + pad))), min(ih, int(cy + bh * (0.5 + pad)))
    # กรองทิ้งกรอบที่เล็กเกิน 32x32 พิกเซล (คุณภาพต่ำเกินกว่าจะจำแนกได้)
    return None if (x2 - x1 < 32 or y2 - y1 < 32) else image_bgr[y1:y2, x1:x2]


def _write_jpg(path: Path, image_bgr: np.ndarray) -> bool:
    """บันทึกภาพ BGR เป็นไฟล์ `.jpg` ผ่าน `cv2.imencode` + `Path.write_bytes` เพื่อรองรับพาธภาษาไทย/Unicode

    หน้าที่หลัก (Purpose):
        `cv2.imwrite()` บนบางระบบปฏิบัติการมีปัญหากับพาธที่มีอักขระ Unicode/ภาษาไทย การเข้ารหัสในหน่วยความจำด้วย
        `cv2.imencode(".jpg", ...)` แล้วเขียนไบต์ผ่าน `pathlib.Path.write_bytes()` จึงปลอดภัยและพกพาได้ 100%

    พารามิเตอร์ (Inputs):
        path (Path): พาธไฟล์ `.jpg` ปลายทาง
        image_bgr (np.ndarray): อาร์เรย์ภาพ BGR ที่ต้องการบันทึก

    ค่าที่คืนกลับ (Returns):
        bool: `True` หากเข้ารหัสและบันทึกสำเร็จ, `False` หากล้มเหลว
    """
    ok, buf = cv2.imencode(".jpg", image_bgr)
    if ok:
        path.write_bytes(buf.tobytes())
    return bool(ok)


# ==============================================================================
# ส่วนที่ 2: ลายนิ้วมือภาพ (MD5 + 64-bit dHash), Union-Find และกันข้อมูลรั่ว 3 ชั้น
# ==============================================================================

def compute_dhash_from_gray(gray: np.ndarray) -> np.uint64:
    """คำนวณ 64-bit Difference Hash (dHash) จากภาพระดับสีเทา (Grayscale)

    หน้าที่หลัก (Purpose):
        สร้างลายนิ้วมือเชิงการรับรู้ (Perceptual Fingerprint) ขนาด 64 บิต ที่ทนทานต่อการย่อขยาย
        การปรับความสว่างเล็กน้อย และการบีบอัด JPEG เพื่อใช้ตรวจจับเฟรมใกล้เคียง/ภาพซ้ำข้ามชุดข้อมูล
        หลักการทำงาน:
          1) ย่อภาพเป็นขนาด กว้าง 9 x สูง 8 พิกเซล ด้วย `INTER_AREA` (ลด aliasing เวลาหดภาพได้ดีที่สุด)
          2) เปรียบเทียบความสว่างของพิกเซลขวาเทียบกับซ้ายที่ติดกันในแต่ละแถว (`r[:, 1:] > r[:, :-1]`)
             ได้ตารางบิต 8x8 = 64 บิต (จับรูปแบบความชันแสง gradient แนวนอนของโครงสร้างภาพ)
          3) แพ็ก 64 บิตเป็นจำนวนเต็มไม่คิดเครื่องหมาย `np.uint64` แบบ Big-Endian

    พารามิเตอร์ (Inputs):
        gray (np.ndarray): ภาพระดับสีเทา 2 มิติ (H x W)

    ค่าที่คืนกลับ (Returns):
        np.uint64: ค่า 64-bit dHash ของภาพ
    """
    r = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.uint64(int.from_bytes(np.packbits((r[:, 1:] > r[:, :-1]).flatten().astype(np.uint8)).tobytes(), "big"))


def compute_md5_and_dhash(image_path: Path) -> tuple[str, np.uint64] | None:
    """อ่านไฟล์ภาพจากดิสก์เพียงครั้งเดียว (Single-Pass I/O) เพื่อคำนวณทั้ง Exact MD5 และ 64-bit dHash

    หน้าที่หลัก (Purpose):
        ลดภาระการอ่านดิสก์ลงครึ่งหนึ่งเมื่อต้องสแกนภาพหลายพันไฟล์ โดยอ่านไบต์ดิบครั้งเดียวแล้วใช้คำนวณ:
          - Exact MD5 (`hashlib.md5`) เพื่อจับไฟล์ที่ไบต์เหมือนกัน 100%
          - ถอดรหัสเป็นภาพสีเทาในหน่วยความจำด้วย `cv2.imdecode` แล้วคำนวณ 64-bit dHash เพื่อจับภาพใกล้เคียงซ้ำ

    พารามิเตอร์ (Inputs):
        image_path (Path): พาธของไฟล์ภาพบนดิสก์

    ค่าที่คืนกลับ (Returns):
        tuple[str, np.uint64] | None: คู่ `(md5_hex, dhash_uint64)` หรือ `None` หากไฟล์ไม่พบ/เสียหาย
    """
    if not image_path.is_file():
        return None
    raw = image_path.read_bytes()
    gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if raw else None
    return None if gray is None else (hashlib.md5(raw).hexdigest(), compute_dhash_from_gray(gray))


def _dhash_hits(ha: np.ndarray, hb: np.ndarray, threshold: int, chunk: int, upper_tri: bool) -> list[tuple[int, int]]:
    """ค้นหาคู่ดัชนีภาพทั้งหมดที่มีระยะ Hamming ของ 64-bit dHash <= `threshold` ด้วย Vectorized XOR + Popcount LUT

    หน้าที่หลัก (Purpose):
        คำนวณระยะ Hamming ระหว่างอาร์เรย์แฮชสองชุด (`ha` ขนาด `na` และ `hb` ขนาด `nb`) อย่างรวดเร็วและประหยัด RAM:
          1) แปลงมุมมองหน่วยความจำ `uint64` เป็นเมทริกซ์ไบต์ `uint8` ขนาด `(N, 8)` โดยไม่ต้องคัดลอกข้อมูล
          2) แบ่งคำนวณเป็นบล็อกย่อยขนาด `chunk x chunk` (ค่าเริ่มต้น 1024) เพื่อควบคุม Peak RAM ให้คงที่
          3) ใช้ Broadcasting XOR (`ba[:, None, :] ^ bb[None, :, :]`) หาบิตที่ต่างกันในแต่ละไบต์
             แล้วเปิดตาราง `_POPCOUNT_LUT[...]` รวมจำนวนบิตต่างทั้ง 8 ไบต์ (`sum(axis=2)`) ได้ระยะ Hamming 0..64
          4) หากเปรียบเทียบในชุดเดียวกัน (`upper_tri=True`) จะตรวจเฉพาะสามเหลี่ยมบน (`i < j`) ไม่นับซ้ำและไม่เทียบตัวเอง

    พารามิเตอร์ (Inputs):
        ha (np.ndarray): อาร์เรย์ 64-bit dHash ชุด A (`uint64`)
        hb (np.ndarray): อาร์เรย์ 64-bit dHash ชุด B (`uint64`)
        threshold (int): เกณฑ์ระยะ Hamming สูงสุดที่ถือว่าซ้ำ/ใกล้เคียง (เช่น 6 บิต)
        chunk (int): ขนาดก้อน (block size) สำหรับแบ่งคำนวณเพื่อคุมหน่วยความจำ
        upper_tri (bool): `True` เมื่อเทียบภายในชุดเดียวกัน (คืนเฉพาะ `i < j`), `False` เมื่อเทียบข้ามชุด

    ค่าที่คืนกลับ (Returns):
        list[tuple[int, int]]: รายการคู่ดัชนี `(idx_a, idx_b)` ที่ผ่านเกณฑ์ `hamming_dist <= threshold`
    """
    na, nb = len(ha), len(hb)
    if not na or not nb or (upper_tri and na < 2):
        return []
    # มองอาร์เรย์ uint64 เป็นไบต์เรียงติดกันขนาด (N, 8) เพื่อใช้ตาราง _POPCOUNT_LUT (256 ช่อง) ได้โดยตรง
    ba = np.ascontiguousarray(ha, dtype=np.uint64).view(np.uint8).reshape(na, 8)
    bb = np.ascontiguousarray(hb, dtype=np.uint64).view(np.uint8).reshape(nb, 8)
    hits: list[tuple[int, int]] = []
    for i in range(0, na, chunk):
        # หากเป็นโหมด upper_tri ให้เริ่ม j ที่ i เพื่อตัดครึ่งล่างที่ซ้ำซ้อนออกทั้งหมด
        for j in range(i if upper_tri else 0, nb, chunk):
            # คำนวณระยะ Hamming ของทุกคู่ในบล็อกด้วย XOR + Popcount LUT ทีละ 8 ไบต์แล้วรวมกัน
            dist = _POPCOUNT_LUT[ba[i : i + chunk, None, :] ^ bb[None, j : j + chunk, :]].sum(axis=2)
            # บนบล็อกแนวทแยง (i == j) ของโหมด upper_tri ใช้ np.triu(..., k=1) เพื่อตัดแนวทแยง (เทียบตัวเอง) ออก
            rs, cs = np.where(np.triu(dist <= threshold, k=1) if (upper_tri and i == j) else (dist <= threshold))
            if len(rs):
                hits.extend(zip((rs + i).tolist(), (cs + j).tolist()))
    return hits


def find_cross_dhash_pairs(hashes_a: np.ndarray, hashes_b: np.ndarray, threshold: int = DHASH_THRESHOLD, chunk: int = 1024) -> list[tuple[int, int]]:
    """ค้นหาคู่ภาพที่คล้ายกัน (`dHash Hamming <= threshold`) ข้ามสองชุดข้อมูลที่แตกต่างกัน

    หน้าที่หลัก (Purpose):
        ตัวห่อหุ้ม (Wrapper) ของ `_dhash_hits(..., upper_tri=False)` สำหรับตรวจการรั่วไหลข้าม split
        (เช่น `train` vs `test`) หรือข้าม Stage (`YOLO` vs `Binary CLS`)

    พารามิเตอร์ (Inputs):
        hashes_a (np.ndarray): อาร์เรย์ dHash ของชุดข้อมูล A
        hashes_b (np.ndarray): อาร์เรย์ dHash ของชุดข้อมูล B
        threshold (int): เกณฑ์ระยะ Hamming สูงสุด (ค่าเริ่มต้น `6`)
        chunk (int): ขนาดก้อนคำนวณ (ค่าเริ่มต้น `1024`)

    ค่าที่คืนกลับ (Returns):
        list[tuple[int, int]]: รายการคู่ดัชนี `(idx_a, idx_b)` ที่คล้ายกันข้ามชุด
    """
    return _dhash_hits(hashes_a, hashes_b, threshold, chunk, upper_tri=False)


def find_dhash_pairs(hashes: np.ndarray, threshold: int = DHASH_THRESHOLD, chunk: int = 1024) -> list[tuple[int, int]]:
    """ค้นหาคู่ภาพที่คล้ายกัน (`dHash Hamming <= threshold`) ภายในชุดข้อมูลเดียวกัน (คืนเฉพาะ `i < j`)

    หน้าที่หลัก (Purpose):
        ตัวห่อหุ้ม (Wrapper) ของ `_dhash_hits(..., upper_tri=True)` เพื่อสร้างเส้นเชื่อม (Edges)
        ระหว่างเฟรมที่คล้ายกันภายในชุดเดียวกันก่อนส่งเข้าอัลกอริทึม Union-Find

    พารามิเตอร์ (Inputs):
        hashes (np.ndarray): อาร์เรย์ dHash ของภาพทั้งหมดในชุด
        threshold (int): เกณฑ์ระยะ Hamming สูงสุด (ค่าเริ่มต้น `6`)
        chunk (int): ขนาดก้อนคำนวณ (ค่าเริ่มต้น `1024`)

    ค่าที่คืนกลับ (Returns):
        list[tuple[int, int]]: รายการคู่ดัชนี `(i, j)` โดยที่ `i < j` ซึ่งมีระยะ Hamming <= `threshold`
    """
    return _dhash_hits(hashes, hashes, threshold, chunk, upper_tri=True)


def _union_find_components(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """หาองค์ประกอบเชื่อมต่อของกราฟ (Connected Components) ด้วยโครงสร้างข้อมูล Union-Find (Path Compression)

    หน้าที่หลัก (Purpose):
        รวมกลุ่มโหนดภาพ `0..n-1` ที่เชื่อมโยงกันด้วย `video_id` เดียวกัน หรือ `dHash <= 6` แบบถ่ายทอด (Transitive Closure)
        เช่น หากเฟรม A คล้าย B และ B คล้าย C ทั้ง A, B, C จะถูกรวมเป็นราก (Root) เดียวกัน ทำให้มั่นใจว่า
        เวลาแบ่งชุดข้อมูล เฟรมที่เชื่อมถึงกันทั้งหมดจะไปด้วยกันทั้งกลุ่ม ไม่มีทางแตกข้าม `train/val/test`
        ใช้ Path Halving ใน `find()` และชี้รากใหญ่ไปหารากเล็ก (`min(ra, rb)`) เพื่อให้ผลลัพธ์กำหนดแน่นอน (Deterministic)

    พารามิเตอร์ (Inputs):
        n (int): จำนวนโหนด (จำนวนภาพทั้งหมด)
        edges (list[tuple[int, int]]): รายการเส้นเชื่อม `(a, b)` ระหว่างดัชนีภาพที่ต้องอยู่กลุ่มเดียวกัน

    ค่าที่คืนกลับ (Returns):
        list[int]: รายการรากตัวแทน (Canonical Root ID) ของแต่ละโหนด `0..n-1`
    """
    parent = list(range(n))

    def find(x: int) -> int:
        """ค้นหารากของโหนด `x` พร้อมบีบอัดเส้นทางแบบ Path Halving เพื่อความเร็วเกือบ O(1)"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # เชื่อมทุกคู่โหนดที่มีขอบเชื่อมกัน โดยกำหนดให้รากที่มีดัชนีน้อยกว่าเป็นตัวแทนกลุ่มเสมอ
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(n)]


def cluster_zero_leakage_records(records: list[dict], threshold: int = DHASH_THRESHOLD) -> tuple[list[dict], dict]:
    """จัดกลุ่มภาพเป็น `cluster_id` ด้วย `video_id` + `dHash <= 6` พร้อมกลไก Percolation Guard กันกลุ่มยักษ์

    หน้าที่หลัก (Purpose):
        เป็นหัวใจของ **การป้องกันข้อมูลรั่วชั้นที่ 2 (Group/Perceptual Clustering)**:
          1) เชื่อมภาพทั้งหมดที่มี `video_id` เดียวกันเข้าด้วยกัน และเชื่อมคู่ภาพที่มี `dHash <= threshold` เข้าด้วยกัน
             แล้วหา Connected Components ด้วย Union-Find
          2) **Percolation Guard (ป้องกันปรากฏการณ์กลุ่มยักษ์รวมกัน)**:
             ในข้อมูลดิบจากหลายแหล่ง บางครั้งมีภาพนิ่ง/ภาพซ้ำเพียงไม่กี่เฟรมไปพาดเชื่อมหลาย `video_id` แบบลูกโซ่
             จนเกิดคลัสเตอร์ยักษ์ขนาด > 35% ของข้อมูลทั้งหมด ซึ่งจะทำให้ไม่สามารถแบ่ง 70/15/15 ได้สมดุล
             หากตรวจพบคลัสเตอร์ใหญ่ > 35% (เมื่อ `n >= 20`) กลไกนี้จะจัดกลุ่มเฉพาะเส้นเชื่อม `dHash` ล้วนก่อน
             แล้วในแต่ละกลุ่มภาพใกล้เคียงจะเลือกเก็บเฉพาะ `video_id` หลักตัวเดียว (ที่พบมากสุด tie-break ด้วยชื่อน้อยสุด)
             ตัดภาพซ้ำข้าม `video_id` ออก จากนั้นรัน Union-Find ใหม่จนได้คลัสเตอร์ที่สะอาดและสมดุล

    พารามิเตอร์ (Inputs):
        records (list[dict]): รายการเรคคอร์ดภาพที่มีคีย์ `"video_id"` และ `"dhash"`
        threshold (int): เกณฑ์ระยะ Hamming ของ 64-bit dHash (ค่าเริ่มต้น `6`)

    ค่าที่คืนกลับ (Returns):
        tuple[list[dict], dict]:
            - รายการเรคคอร์ดที่เติมฟิลด์ `"cluster_id"` แล้ว (และอาจถูกตัดภาพซ้ำข้าม `video_id` ออกหาก Guard ทำงาน)
            - พจนานุกรมสถิติคลัสเตอร์สำหรับบันทึกใน `leakage_audit`
    """

    def _run_uf(recs: list[dict]):
        """รัน Union-Find โดยผสานเส้นเชื่อมจาก `video_id` เดียวกัน และเส้นเชื่อมจาก `dHash <= threshold`"""
        dpairs = find_dhash_pairs(np.array([r["dhash"] for r in recs], dtype=np.uint64), threshold=threshold)
        first, vedges = {}, []
        for idx, rec in enumerate(recs):
            vid = rec["video_id"]
            if vid in first:
                vedges.append((first[vid], idx))
            else:
                first[vid] = idx
        return _union_find_components(len(recs), vedges + dpairs), dpairs

    # รอบแรก: ผสานทั้ง video_id และ dHash<=threshold เข้าด้วยกันแล้วนับขนาดแต่ละคลัสเตอร์
    roots, dhash_pairs = _run_uf(records)
    comp_sizes = Counter(roots)
    percolation_guard, near_dup_removed = False, 0

    # หากภาพซ้ำข้ามแหล่งเชื่อม synthetic video_id เป็นกลุ่มยักษ์ (>35%) ให้คงเฉพาะ video_id หลักต่อกลุ่มภาพใกล้เคียง
    if len(records) >= 20 and (max(comp_sizes.values()) / len(records)) > 0.35:
        percolation_guard = True
        # จัดกลุ่มย่อยด้วย dHash ล้วน (ไม่รวมเส้น video_id) เพื่อแยกจุดที่ภาพซ้ำข้าม video_id เป็นสะพานเชื่อม
        by_pure: dict[int, list[int]] = defaultdict(list)
        for idx, root in enumerate(_union_find_components(len(records), dhash_pairs)):
            by_pure[root].append(idx)
        kept: list[int] = []
        for idxs in by_pure.values():
            # ในแต่ละกลุ่มภาพคล้ายกัน เลือกเก็บเฉพาะ video_id หลัก (จำนวนมากสุด; หากเท่ากันเลือกชื่อแรกตามตัวอักษร)
            vc = Counter(records[i]["video_id"] for i in idxs)
            canon = min(vc, key=lambda v: (-vc[v], v))
            kept.extend(i for i in idxs if records[i]["video_id"] == canon)
        near_dup_removed = len(records) - len(kept)
        records = [records[i] for i in sorted(kept)]
        # คำนวณ Union-Find อีกรอบหลังตัดภาพสะพานออก เพื่อให้ cluster_id สะอาดสมบูรณ์
        roots, _ = _run_uf(records)
        comp_sizes = Counter(roots)

    # ติดป้าย cluster_id รูปแบบ cl_000000 ให้ทุกเรคคอร์ดเพื่อนำไปใช้เป็นตัวแปร groups ในขั้นตอนแบ่งชุดข้อมูล
    for rec, root in zip(records, roots):
        rec["cluster_id"] = f"cl_{root:06d}"
    return records, {
        "dhash_threshold": threshold, "dhash_method": "64bit_9x8_gray_inter_area",
        "percolation_guard_triggered": percolation_guard, "near_dup_cross_vid_removed": near_dup_removed,
        "final_clusters": len(comp_sizes), "largest_cluster_size": max(comp_sizes.values()) if comp_sizes else 0,
    }


def load_dedup_records(meta_files: list[Path], keep_tags: set[str] | None = None) -> tuple[list[dict], int, int]:
    """ชั้นที่ 1: โหลดรายการภาพจาก `metadata.jsonl` ตัดภาพซ้ำเป๊ะด้วย Exact MD5 และคำนวณ 64-bit dHash

    หน้าที่หลัก (Purpose):
        เป็นด่านแรกของการป้องกันข้อมูลรั่วไหล (**Layer 1 — Exact Duplicate Removal**):
        อ่านไฟล์เมตาดาต้าทุกแหล่ง คัดกรองเฉพาะแท็กเฟรมที่กำหนด (ถ้ามี เช่น `c04..c08` สำหรับช่วงชน)
        อ่านไฟล์ภาพแต่ละไฟล์ครั้งเดียวเพื่อคำนวณ MD5 และ dHash หากพบค่า MD5 ซ้ำกับภาพที่เคยโหลดแล้วจะคัดทิ้งทันที
        ไม่ให้ภาพซ้ำเป๊ะหลุดไปอยู่คนละ split

    พารามิเตอร์ (Inputs):
        meta_files (list[Path]): รายการพาธไฟล์ `metadata.jsonl` จากแหล่งข้อมูลดิบต่างๆ
        keep_tags (set[str] | None): ชุดคำลงท้าย `sample_id` ที่อนุญาต (เช่น `{"c04", ..., "pre01"}`); `None` = รับทั้งหมด

    ค่าที่คืนกลับ (Returns):
        tuple[list[dict], int, int]: `(รายการเรคคอร์ดที่ไม่ซ้ำ MD5, จำนวนภาพดิบที่โหลดได้ทั้งหมด, จำนวนภาพซ้ำ MD5 ที่คัดทิ้ง)`
    """
    records, seen_md5, raw_loaded, md5_dups = [], set(), 0, 0
    for meta_file in meta_files:
        if not meta_file.is_file():
            continue
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            # คัดกรองเฉพาะแท็กเฟรมที่ต้องการ (เช่น ในชุด 4 คลาสเลือกเฟรมช่วงชน c04-c08 และช่วงปกติ n00-n04/pre00-pre01)
            if keep_tags is not None and item.get("sample_id", "").split("_")[-1] not in keep_tags:
                continue
            img_path = Path(item["image_path"])
            fp = compute_md5_and_dhash(img_path)
            if fp is None:
                continue
            raw_loaded += 1
            # ตรวจสอบ Exact MD5: หากเคยเห็นไบต์ชุดนี้แล้วให้นับเป็นภาพซ้ำและข้ามทันที
            if fp[0] in seen_md5:
                md5_dups += 1
                continue
            seen_md5.add(fp[0])
            records.append({
                "sample_id": item["sample_id"],
                "video_id": item.get("video_id", item["sample_id"]),
                "image_path": img_path,
                "label_path": Path(item["label_path"]) if item.get("label_path") else None,
                "collision_class": item.get("collision_class"),
                "is_accident": item.get("accident_class", "0_normal_traffic") != "0_normal_traffic",
                "md5": fp[0],
                "dhash": fp[1],
            })
    return records, raw_loaded, md5_dups


def group_split_70_15_15(records: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """แบ่งชุดข้อมูลระดับ `cluster_id` เป็น `train 70% / val 15% / test 15%` ด้วย `GroupShuffleSplit`

    หน้าที่หลัก (Purpose):
        รับประกันว่าทุกภาพที่อยู่ใน `cluster_id` เดียวกัน (วิดีโอเดียวกันหรือภาพคล้าย `dHash <= 6`) จะถูกส่งไปยัง
        split เดียวกันทั้งก้อน โดยแบ่ง 2 ขั้น:
          - ขั้นที่ 1: แยก `train` 70% ออกจากก้อนพัก `tmp` 30% (`test_size=0.30`)
          - ขั้นที่ 2: แบ่งครึ่งก้อน `tmp` เป็น `val` 15% และ `test` 15% (`test_size=0.50`)

    พารามิเตอร์ (Inputs):
        records (list[dict]): รายการเรคคอร์ดที่ผ่าน `cluster_zero_leakage_records` และมี `"cluster_id"` แล้ว
        seed (int): ค่า random seed (ค่าเริ่มต้น `42`)

    ค่าที่คืนกลับ (Returns):
        dict[str, list[dict]]: พจนานุกรม `{"train": [...], "val": [...], "test": [...]}`
    """
    groups = [r["cluster_id"] for r in records]
    if len(set(groups)) < 3:
        raise ValueError(f"จำนวนกลุ่มคลัสเตอร์ไม่เพียงพอสำหรับแบ่ง train/val/test (พบ {len(set(groups))} กลุ่ม ต้องมีอย่างน้อย 3)")
    # ขั้นที่ 1: แยก train (70%) vs temp (30%) โดยไม่แยก cluster_id เดียวกัน
    tr_i, tmp_i = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(records, groups=groups))
    tmp = [records[i] for i in tmp_i]
    # ขั้นที่ 2: แบ่งครึ่ง temp (30%) เป็น val (15%) และ test (15%) โดยไม่แยก cluster_id เดียวกัน
    va_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed).split(tmp, groups=[r["cluster_id"] for r in tmp]))
    return {"train": [records[i] for i in tr_i], "val": [tmp[i] for i in va_i], "test": [tmp[i] for i in te_i]}


# ==============================================================================
# ส่วนที่ 3: การตรวจสอบหลังแบ่งชุดข้อมูล (Post-Split Audit) และ Cross-Stage Pinning
# ==============================================================================

def _check_split_pairs(split_rows: dict[str, list[tuple[str, str, np.uint64]]], threshold: int) -> dict:
    """ตรวจสอบการรั่วไหลข้ามทุกคู่ชุดข้อมูล (`train vs val`, `train vs test`, `val vs test`) ครบ 3 ชั้น

    หน้าที่หลัก (Purpose):
        วัดจำนวนการซ้อนทับระหว่างทุกคู่ split บน 3 มิติพร้อมกัน:
          1) `shared_video_ids`      : จำนวน `video_id` ที่ซ้ำกันข้าม split
          2) `shared_md5`            : จำนวนภาพที่ไบต์เหมือนกันเป๊ะข้าม split
          3) `cross_split_dhash_le_6`: จำนวนคู่ภาพที่ใกล้เคียงกัน (`dHash Hamming <= threshold`) ข้าม split
        จะถือว่าผ่านมาตรฐาน Zero-Leakage (`zero_leakage_verified = True`) ก็ต่อเมื่อผลรวมทั้ง 3 มิติเป็น 0/0/0 เท่านั้น

    พารามิเตอร์ (Inputs):
        split_rows (dict): `{"train": [(vid, md5, dhash), ...], "val": [...], "test": [...]}`
        threshold (int): เกณฑ์ระยะ Hamming ของ 64-bit dHash

    ค่าที่คืนกลับ (Returns):
        dict: รายงานการซ้อนทับรายคู่, ผลรวมทั้ง 3 มิติ และธง `zero_leakage_verified`
    """
    pairs, t_vid, t_md5, t_dh = {}, 0, 0, 0
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        n_vid = len({r[0] for r in split_rows[s1]} & {r[0] for r in split_rows[s2]})
        n_md5 = len({r[1] for r in split_rows[s1]} & {r[1] for r in split_rows[s2]})
        h1, h2 = np.array([r[2] for r in split_rows[s1]], dtype=np.uint64), np.array([r[2] for r in split_rows[s2]], dtype=np.uint64)
        n_dh = len(find_cross_dhash_pairs(h1, h2, threshold=threshold))
        pairs[f"{s1}_vs_{s2}"] = {"shared_video_ids": n_vid, "shared_md5": n_md5, "cross_split_dhash_le_6": n_dh}
        t_vid, t_md5, t_dh = t_vid + n_vid, t_md5 + n_md5, t_dh + n_dh
    return {
        "pairs": pairs, "total_shared_video_ids": t_vid, "total_shared_md5": t_md5,
        "total_cross_split_dhash_le_6": t_dh, "zero_leakage_verified": (t_vid == 0 and t_md5 == 0 and t_dh == 0),
    }


def audit_and_clean_cls_splits(
    data_dir: Path, file_to_vid: dict[Path, str], threshold: int = DHASH_THRESHOLD, remove_collisions: bool = False
) -> tuple[dict, int]:
    """ชั้นที่ 3: สแกนไฟล์ภาพจริงบนดิสก์ (และลบภาพครอปที่บังเอิญซ้ำข้าม split หากเปิด `remove_collisions`) ยืนยัน 0/0/0

    หน้าที่หลัก (Purpose):
        หลังตัดภาพครอปลงดิสก์ บางครั้งภาพครอปรถจากคนละเหตุการณ์อาจมีพื้นหลังเรียบคล้ายกันจนค่า dHash ชนกัน <= 6
        หากเปิด `remove_collisions=True` (ใช้กับชุด 2 คลาสที่เป็นภาพครอป) ระบบจะลบเฉพาะไฟล์ฝั่ง `train`/`val`
        ที่ชนกับ `test`/`val` ตามลำดับความสำคัญ (`train` vs `test` -> `val` vs `test` -> `train` vs `val`)
        โดย **ไม่แตะต้องชุด Test** เพื่อรักษาความบริสุทธิ์ของ Held-Out Test จากนั้นสแกนซ้ำและยืนยัน 0/0/0

    พารามิเตอร์ (Inputs):
        data_dir (Path): โฟลเดอร์ชุดข้อมูลที่มี `train/`, `val/`, `test/`
        file_to_vid (dict[Path, str]): ตารางแมปพาธไฟล์ภาพ -> `video_id` จริง
        threshold (int): เกณฑ์ระยะ Hamming ของ dHash (ค่าเริ่มต้น `6`)
        remove_collisions (bool): `True` เพื่อลบภาพครอปฝั่ง train/val ที่ชนข้าม split อัตโนมัติ

    ค่าที่คืนกลับ (Returns):
        tuple[dict, int]: `(รายงานผลการตรวจ 0/0/0 พร้อมจำนวนไฟล์ที่ลบ, จำนวนภาพครอปที่ถูกลบ)`
    """

    def _scan():
        """สแกนไฟล์ `.jpg` ทั้งหมดบนดิสก์ใน `train/val/test` และคำนวณ `(path, vid, md5, dhash)`"""
        return {
            sp: [(p, file_to_vid.get(p, p.stem.rsplit("_", 1)[0]), fp[0], fp[1])
                 for p in sorted((data_dir / sp).rglob("*.jpg")) if (fp := compute_md5_and_dhash(p)) is not None]
            for sp in ("train", "val", "test")
        }

    scanned, removed = _scan(), 0
    if remove_collisions:
        # ลบภาพครอปฝั่ง train/val ที่ซ้ำ MD5 หรือ dHash<=6 กับชุด test/val เพื่อคงความบริสุทธิ์ของชุด test
        to_del: set[Path] = set()
        for src_sp, ref_sp in (("train", "test"), ("val", "test"), ("train", "val")):
            src = [r for r in scanned[src_sp] if r[0] not in to_del]
            ref = [r for r in scanned[ref_sp] if r[0] not in to_del]
            if not src or not ref:
                continue
            # คัดออกกรณี MD5 ซ้ำเป๊ะก่อน แล้วค่อยเช็ก dHash<=threshold บนภาพที่เหลือ
            ref_md5 = {r[2] for r in ref}
            to_del.update(r[0] for r in src if r[2] in ref_md5)
            src = [r for r in src if r[0] not in to_del]
            if src:
                sh, rh = np.array([r[3] for r in src], dtype=np.uint64), np.array([r[3] for r in ref], dtype=np.uint64)
                to_del.update(src[si][0] for si, _ in find_cross_dhash_pairs(sh, rh, threshold=threshold))
        for p in sorted(to_del):
            if p.exists():
                p.unlink()
                removed += 1
        if removed:
            # สแกนไฟล์ที่เหลือจริงบนดิสก์ใหม่เพื่อยืนยันหลังลบ
            scanned = _scan()

    # ตรวจสอบ 0/0/0 ขั้นสุดท้ายบนไฟล์จริงที่เหลืออยู่ หากไม่ผ่านให้หยุดทันที (Fail-Fast)
    audit = _check_split_pairs({sp: [(r[1], r[2], r[3]) for r in rows] for sp, rows in scanned.items()}, threshold)
    audit["crop_collisions_removed"] = removed
    if not audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้ามชุดข้อมูลใน {data_dir}: {json.dumps(audit, ensure_ascii=False)}")
    return audit, removed


def _summary_verified(path: Path) -> bool:
    """ตรวจสอบว่าไฟล์ `split_summary.json` มีอยู่และผ่านการยืนยัน Zero-Leakage ครบถ้วนแล้วหรือไม่

    หน้าที่หลัก (Purpose):
        ใช้ตัดสินใจว่าสามารถข้ามขั้นตอนเตรียมชุดข้อมูลได้หรือไม่ (Caching) โดยต้องผ่านทั้ง:
          - `leakage_audit.zero_leakage_verified == True` (ไม่มีการรั่วภายในชุดข้อมูล)
          - `cross_stage_audit.zero_cross_stage_leakage == True` (กรณีชุด 2 คลาสที่มีการตรวจข้าม Stage กับ YOLO)

    พารามิเตอร์ (Inputs):
        path (Path): พาธไฟล์ `split_summary.json`

    ค่าที่คืนกลับ (Returns):
        bool: `True` หากยืนยัน Zero-Leakage สมบูรณ์แล้ว, `False` หากไฟล์หาย/เสียหรือไม่ผ่านเงื่อนไข
    """
    try:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        within_ok = bool(data.get("leakage_audit", {}).get("zero_leakage_verified"))
        cross = data.get("cross_stage_audit")
        return within_ok and (True if cross is None else bool(cross.get("zero_cross_stage_leakage")))
    except (json.JSONDecodeError, OSError):
        return False


def _load_sample_to_vid(data_dir: Path | None) -> dict[str, str]:
    """โหลดตารางแมป `sample_id / file_stem -> video_id` จริงจาก `split_summary.json`

    หน้าที่หลัก (Purpose):
        ช่วยให้ขั้นตอนประเมินผลระดับวิดีโอ (`video_level`), Block Bootstrap CI และ Stratified Group K-Fold CV
        รู้ `video_id` ที่แท้จริงของทุกไฟล์ภาพโดยไม่ต้องเดาจากชื่อไฟล์อย่างเดียว

    พารามิเตอร์ (Inputs):
        data_dir (Path | None): โฟลเดอร์ชุดข้อมูลที่มี `split_summary.json`

    ค่าที่คืนกลับ (Returns):
        dict[str, str]: ตารางแมปชื่อไฟล์ (stem) -> `video_id` หรือ `{}` หากไม่พบไฟล์
    """
    if data_dir is None:
        return {}
    sf = Path(data_dir) / "split_summary.json"
    if not sf.is_file():
        return {}
    try:
        raw = json.loads(sf.read_text(encoding="utf-8")).get("sample_to_vid")
        return dict(raw) if isinstance(raw, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _resolve_video_id(spath: str | Path, sample_to_vid: dict[str, str] | None = None) -> str:
    """หา `video_id` ที่แท้จริงของไฟล์ภาพ 1 ไฟล์อย่างแม่นยำ (รองรับทั้งไฟล์เต็มเฟรมและไฟล์ครอป)

    หน้าที่หลัก (Purpose):
        ค้นหาตามลำดับความแม่นยำ 3 ขั้น:
          1) หาชื่อไฟล์ (`stem`) ตรงๆ ในตาราง `sample_to_vid`
          2) ตัดส่วนท้ายครอป (`_a0`, `_n1`, `_full`) ด้วย `_CROP_SUFFIX_RE` แล้วค้นหาใน `sample_to_vid`
          3) กรณีไม่มีตารางแมป ให้ตัดส่วนท้ายหลัง `_` ตัวสุดท้าย (เช่น `_c04`, `_pre00`) เป็น fallback

    พารามิเตอร์ (Inputs):
        spath (str | Path): พาธของไฟล์ภาพ
        sample_to_vid (dict[str, str] | None): ตารางแมปจาก `split_summary.json`

    ค่าที่คืนกลับ (Returns):
        str: รหัสวิดีโอ (`video_id`) ของภาพนั้น
    """
    stem = Path(spath).stem
    if sample_to_vid:
        if stem in sample_to_vid:
            return sample_to_vid[stem]
        base = _CROP_SUFFIX_RE.sub("", stem)
        if base in sample_to_vid:
            return sample_to_vid[base]
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def _load_yolo_split_reference(
    yolo_dir: Path, raw_dir: Path
) -> tuple[dict[str, str], dict[str, list[tuple[str, str, np.uint64]]]]:
    """โหลดตาราง `vid_to_split` และลายนิ้วมือ `(vid, md5, dhash)` ของชุดข้อมูล Stage 1 YOLO เพื่ออ้างอิงข้าม Stage

    หน้าที่หลัก (Purpose):
        ในสถาปัตยกรรม 2 ขั้นตอน (Stage 1 YOLO -> Stage 2A Binary Verifier) ทั้งสองสเตจใช้ข้อมูลดิบจากแหล่งใกล้เคียงกัน
        หากต่างคนต่างสุ่มแบ่ง 70/15/15 อาจเกิด **Cross-Stage Leakage** (เช่น วิดีโอที่อยู่ใน Test ของ YOLO หลุดไปอยู่ใน
        Train ของ Binary Classifier ทำให้ผลประเมิน End-to-End Pipeline สูงเกินจริง)
        ฟังก์ชันนี้จึงโหลดรายการ split และลายนิ้วมือของทุกภาพใน `data/yolo_dataset` ออกมาเป็นฐานอ้างอิงให้ Stage 2A ยึดตาม

    พารามิเตอร์ (Inputs):
        yolo_dir (Path): โฟลเดอร์ชุดข้อมูล Stage 1 (`data/yolo_dataset`)
        raw_dir (Path): โฟลเดอร์ข้อมูลดิบต้นทาง (ใช้ fallback หา `sample_to_vid` หาก summary เดิมไม่มี)

    ค่าที่คืนกลับ (Returns):
        tuple[dict[str, str], dict[str, list[tuple[str, str, np.uint64]]]]:
            - `vid_to_split`: ตารางแมป `video_id -> "train"|"val"|"test"` ของชุด YOLO
            - `yolo_rows`: ลายนิ้วมือ `(vid, md5, dhash)` แยกตาม split ของภาพทั้งหมดในชุด YOLO
    """
    if not (yolo_dir / "images" / "test").is_dir():
        return {}, {}
    summary_file = yolo_dir / "split_summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    vid_to_split: dict[str, str] = dict(summary.get("vid_to_split", {}))
    sample_to_vid: dict[str, str] = dict(summary.get("sample_to_vid", {}))
    # กรณี split_summary.json รุ่นเก่าไม่มี sample_to_vid ให้ย้อนไปอ่านจาก metadata.jsonl ใน data/raw/
    if not sample_to_vid and raw_dir.is_dir():
        for d in sorted(raw_dir.iterdir()):
            mf = d / "metadata.jsonl"
            if d.is_dir() and d.name != "caviar_nexar_multiclass" and mf.is_file():
                for ln in mf.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        item = json.loads(ln)
                        sample_to_vid[item["sample_id"]] = item.get("video_id", item["sample_id"])

    # สแกนไฟล์ภาพจริงใน images/{train,val,test} ของชุด YOLO เพื่อสร้างลายนิ้วมืออ้างอิงครบทั้ง 3 ชั้น
    yolo_rows: dict[str, list[tuple[str, str, np.uint64]]] = {}
    for sp in ("train", "val", "test"):
        rows: list[tuple[str, str, np.uint64]] = []
        for p in sorted((yolo_dir / "images" / sp).glob("*.jpg")):
            fp = compute_md5_and_dhash(p)
            if fp is None:
                continue
            vid = sample_to_vid.get(p.stem, p.stem)
            vid_to_split.setdefault(vid, sp)
            rows.append((vid, fp[0], fp[1]))
        yolo_rows[sp] = rows
    return vid_to_split, yolo_rows


def _pair_overlap(
    rows_a: list[tuple[str, str, np.uint64]], rows_b: list[tuple[str, str, np.uint64]], threshold: int = DHASH_THRESHOLD
) -> dict:
    """คำนวณจำนวนการซ้อนทับระหว่างสองชุดรายการ `(vid, md5, dhash)` ครบทั้ง 3 ชั้น

    หน้าที่หลัก (Purpose):
        ฟังก์ชันย่อยสำหรับเปรียบเทียบชุดข้อมูล 2 ก้อนใดๆ (ใช้ทั้งในการตรวจ Cross-Stage Leakage และตรวจแต่ละ fold ของ CV)

    พารามิเตอร์ (Inputs):
        rows_a (list): รายการ `(video_id, md5, dhash)` ของชุด A
        rows_b (list): รายการ `(video_id, md5, dhash)` ของชุด B
        threshold (int): เกณฑ์ระยะ Hamming ของ dHash (ค่าเริ่มต้น `6`)

    ค่าที่คืนกลับ (Returns):
        dict: `{"shared_video_ids": ..., "shared_md5": ..., "cross_split_dhash_le_6": ...}`
    """
    n_vid = len({r[0] for r in rows_a} & {r[0] for r in rows_b})
    n_md5 = len({r[1] for r in rows_a} & {r[1] for r in rows_b})
    ha = np.array([r[2] for r in rows_a], dtype=np.uint64)
    hb = np.array([r[2] for r in rows_b], dtype=np.uint64)
    n_dh = len(find_cross_dhash_pairs(ha, hb, threshold=threshold))
    return {"shared_video_ids": n_vid, "shared_md5": n_md5, "cross_split_dhash_le_6": n_dh}


def _audit_cross_stage_leakage(
    cls_rows: dict[str, list[tuple[str, str, np.uint64]]],
    yolo_rows: dict[str, list[tuple[str, str, np.uint64]]],
    threshold: int = DHASH_THRESHOLD,
) -> dict:
    """ตรวจสอบการรั่วไหลข้ามสเตจ (Cross-Stage Leakage: Stage 1 YOLO <-> Stage 2A Binary CLS) ทั้งสองทิศทาง

    หน้าที่หลัก (Purpose):
        ตรวจ 4 คู่สำคัญที่ห้ามซ้อนทับกันโดยเด็ดขาด:
          1) `yolo_test_vs_cls_train_val` : ห้ามภาพ Test ของ YOLO ไปโผล่ใน Train/Val ของ Binary CLS
          2) `cls_test_vs_yolo_train_val` : ห้ามภาพ Test ของ Binary CLS ไปโผล่ใน Train/Val ของ YOLO
          3) `yolo_val_vs_cls_train`      : ห้ามภาพ Val ของ YOLO ไปโผล่ใน Train ของ Binary CLS
          4) `cls_val_vs_yolo_train`      : ห้ามภาพ Val ของ Binary CLS ไปโผล่ใน Train ของ YOLO
        ทุกคู่ต้องเป็น 0/0/0 ทั้ง `video_id`, `MD5` และ `dHash <= 6`

    พารามิเตอร์ (Inputs):
        cls_rows (dict): ลายนิ้วมือของชุดข้อมูล 2 คลาสแยกตาม `train/val/test`
        yolo_rows (dict): ลายนิ้วมือของชุดข้อมูล YOLO แยกตาม `train/val/test`
        threshold (int): เกณฑ์ระยะ Hamming ของ dHash (ค่าเริ่มต้น `6`)

    ค่าที่คืนกลับ (Returns):
        dict: ผลการตรวจทั้ง 4 คู่ พร้อมธง `zero_cross_stage_leakage`
    """
    checks = {
        "yolo_test_vs_cls_train_val": _pair_overlap(yolo_rows["test"], cls_rows["train"] + cls_rows["val"], threshold),
        "cls_test_vs_yolo_train_val": _pair_overlap(cls_rows["test"], yolo_rows["train"] + yolo_rows["val"], threshold),
        "yolo_val_vs_cls_train": _pair_overlap(yolo_rows["val"], cls_rows["train"], threshold),
        "cls_val_vs_yolo_train": _pair_overlap(cls_rows["val"], yolo_rows["train"], threshold),
    }
    zero_ok = all(v == 0 for pair in checks.values() for v in pair.values())
    return {**checks, "zero_cross_stage_leakage": zero_ok}


def _pin_and_split_binary_records(
    records: list[dict],
    yolo_v2sp: dict[str, str],
    yolo_rows: dict[str, list[tuple[str, str, np.uint64]]],
    seed: int,
    threshold: int = DHASH_THRESHOLD,
) -> tuple[dict[str, list[dict]], dict]:
    """กลไก Cross-Stage Split Pinning: ยึดคลัสเตอร์ที่ตรงกับชุด YOLO ให้อยู่ split เดียวกัน แล้วแบ่งเฉพาะกลุ่มที่เหลือ 70/15/15

    หน้าที่หลัก (Purpose):
        รับประกันว่า Stage 1 (YOLO) และ Stage 2A (Binary Classifier) มีขอบเขต `train/val/test` สอดคล้องกัน 0/0/0:
          1) ตรวจหาว่าแต่ละภาพในชุด 2 คลาสไปตรงกับ split ใดของ YOLO บ้าง (ทั้งจาก `video_id`, `MD5` และ `dHash <= 6`)
          2) รวมผลการจับคู่ขึ้นไประดับ `cluster_id`:
             - หากคลัสเตอร์จับคู่ได้กับ **1 split เท่านั้น** -> ปักหมุด (Pin) คลัสเตอร์นั้นลง split เดียวกับ YOLO ทันที
             - หากคลัสเตอร์พาดข้าม **>1 split ของ YOLO** (Conflict) -> คัดทิ้งคลัสเตอร์นั้นเพื่อไม่ให้เกิดการรั่วข้าม Stage
             - หากคลัสเตอร์ไม่ซ้ำกับ YOLO เลย (**Unpinned**) -> นำกลุ่มนี้ไปแบ่ง 70/15/15 ด้วย `group_split_70_15_15`

    พารามิเตอร์ (Inputs):
        records (list[dict]): รายการภาพ 2 คลาสที่ผ่าน `cluster_zero_leakage_records` แล้ว
        yolo_v2sp (dict[str, str]): ตาราง `video_id -> split` จาก Stage 1 YOLO
        yolo_rows (dict): ลายนิ้วมือ `(vid, md5, dhash)` ของชุด YOLO แยกตาม split
        seed (int): ค่า random seed สำหรับแบ่งคลัสเตอร์ที่ไม่ได้ถูกปักหมุด
        threshold (int): เกณฑ์ระยะ Hamming ของ dHash (ค่าเริ่มต้น `6`)

    ค่าที่คืนกลับ (Returns):
        tuple[dict[str, list[dict]], dict]: `(split_map ของชุด 2 คลาส, สถิติการปักหมุด pinned/unpinned/conflicts)`
    """
    # หากยังไม่มีชุดข้อมูล YOLO ให้อ้างอิง ให้ถอยกลับไปใช้การแบ่ง 70/15/15 ตามปกติ
    if not yolo_rows:
        return group_split_70_15_15(records, seed=seed), {"aligned_to_yolo": False}

    # ขั้นที่ 1: ตรวจสอบระดับภาพว่าภาพใดตรงกับ split ใดของ YOLO บ้าง (ครบทั้ง 3 มิติ: video_id, MD5, dHash<=6)
    by_cl: dict[str, list[dict]] = defaultdict(list)
    rec_h = np.array([r["dhash"] for r in records], dtype=np.uint64)
    rec_matches: list[set[str]] = [set() for _ in records]
    for sp in ("train", "val", "test"):
        sp_md5 = {r[1] for r in yolo_rows[sp]}
        sp_h = np.array([r[2] for r in yolo_rows[sp]], dtype=np.uint64)
        for i, rec in enumerate(records):
            if yolo_v2sp.get(rec["video_id"]) == sp or rec["md5"] in sp_md5:
                rec_matches[i].add(sp)
        for ri, _ in find_cross_dhash_pairs(rec_h, sp_h, threshold=threshold):
            rec_matches[ri].add(sp)

    # ขั้นที่ 2: รวบผลการจับคู่ขึ้นไประดับคลัสเตอร์ (cluster_id) เพื่อไม่ให้คลัสเตอร์เดียวกันแตกแยก
    cl_matches: dict[str, set[str]] = defaultdict(set)
    for rec, mset in zip(records, rec_matches):
        by_cl[rec["cluster_id"]].append(rec)
        cl_matches[rec["cluster_id"]].update(mset)

    # ขั้นที่ 3: จัดสรรคลัสเตอร์เป็น 3 กรณี: ปักหมุด (len==1), ตัดทิ้งเพราะขัดแย้ง (len>1), หรือแบ่งใหม่ (len==0)
    split_map: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    unpinned: list[dict] = []
    pinned_cnt, conflict_cnt = 0, 0
    for cid in sorted(by_cl):
        ms = cl_matches[cid]
        if len(ms) == 1:
            split_map[next(iter(ms))].extend(by_cl[cid])
            pinned_cnt += 1
        elif len(ms) > 1:
            conflict_cnt += 1  # ตัดคลัสเตอร์ที่พาดข้ามหลาย split ของ YOLO ออกเพื่อไม่ให้รั่วข้าม Stage
        else:
            unpinned.extend(by_cl[cid])

    # ขั้นที่ 4: แบ่งคลัสเตอร์อิสระที่ไม่ได้ซ้ำกับ YOLO ด้วย 70/15/15 แล้วนำมารวมเข้า split_map
    unpinned_clusters = len({r["cluster_id"] for r in unpinned})
    if unpinned_clusters >= 3:
        extra = group_split_70_15_15(unpinned, seed=seed)
        for sp in ("train", "val", "test"):
            split_map[sp].extend(extra[sp])
    elif unpinned:
        split_map["train"].extend(unpinned)

    return split_map, {
        "aligned_to_yolo": True, "pinned_clusters": pinned_cnt,
        "unpinned_clusters": unpinned_clusters, "multi_split_conflicts_removed": conflict_cnt,
    }


# ==============================================================================
# ส่วนที่ 4: การเตรียมชุดข้อมูล 4 คลาส (Stage 2B) และชุดข้อมูล 2 คลาส (Stage 2A)
# ==============================================================================

def prepare_multiclass_dataset(rebuild: bool = False, seed: int = SEED) -> Path:
    """สร้างชุดภาพจำแนก 4 ประเภทการชน (`data/cls_multiclass`) แบบ Stratified Cluster Split + กันข้อมูลรั่ว 3 ชั้น

    หน้าที่หลัก (Purpose):
        เตรียมข้อมูลสำหรับ **Stage 2B (4-Class Collision Subtype Classifier)** จากแหล่งข้อมูล `CAViAR + Nexar`
        ครบ 4 คลาส (`0_normal`, `1_rear_end`, `2_t_bone`, `3_sideswipe`) โดยผ่านขั้นตอนป้องกันการรั่วไหล 3 ชั้น:
          - ชั้นที่ 1: คัดเฉพาะแท็กเฟรมช่วงชนและช่วงปกติ (`c04..c08`, `n00..n04`, `pre00..pre01`) และตัดภาพซ้ำเป๊ะด้วย MD5
          - ชั้นที่ 2: ผสาน `video_id` + `dHash <= 6` ด้วย Union-Find เป็น `cluster_id` แล้วแบ่งแบบ
            **Stratified Cluster Split 70/15/15** แยกตามคลาสหลักของแต่ละคลัสเตอร์ (ถ้าคลัสเตอร์ใดใหญ่เกิน 5% ของข้อมูลทั้งหมด
            จะส่งเข้า `train` เพื่อไม่ให้สัดส่วน `val/test` บวมผิดเพี้ยนจาก 15%)
          - ชั้นที่ 3: คัดลอกไฟล์ลงโครงสร้าง `ImageFolder` แล้วตรวจ Post-Split Audit บนไฟล์จริงยืนยัน 0/0/0

    พารามิเตอร์ (Inputs):
        rebuild (bool): `True` เพื่อสร้างใหม่ทับของเดิม, `False` เพื่อข้ามหากผ่าน audit แล้ว
        seed (int): ค่า random seed (ค่าเริ่มต้น `42`)

    ค่าที่คืนกลับ (Returns):
        Path: พาธของโฟลเดอร์ `data/cls_multiclass`
    """
    # ตรวจสอบแคช: หากมี split_summary.json ที่ผ่านการยืนยัน 0/0/0 แล้วให้ข้ามทันที
    done_flag = CLS_DIR / "split_summary.json"
    if not rebuild and _summary_verified(done_flag):
        print(f"พบชุดข้อมูลจำแนกหลายคลาสที่ตรวจสอบการรั่วแล้วที่ {CLS_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return CLS_DIR
    meta_file = MULTICLASS_RAW / "metadata.jsonl"
    if not meta_file.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลดิบหลายคลาส: {meta_file}")

    # ชั้นที่ 1: เลือกเฉพาะเฟรมที่สื่อถึงเหตุการณ์ชัดเจน (c04-c08 ช่วงชน, n00-n04 ปกติ, pre00-pre01 ก่อนชน) และตัดซ้ำ MD5
    keep_tags = {"c04", "c05", "c06", "c07", "c08", "n00", "n01", "n02", "n03", "n04", "pre00", "pre01"}
    records, raw_loaded, md5_dups = load_dedup_records([meta_file], keep_tags=keep_tags)
    if not records:
        raise FileNotFoundError(f"ไม่พบไฟล์ภาพที่ใช้ได้สำหรับชุดข้อมูลหลายคลาสใน {MULTICLASS_RAW}")

    # ชั้นที่ 2: รวม video_id + dHash<=6 เป็น cluster_id แล้วแบ่ง Stratified Cluster Split 70/15/15
    class_list = sorted({r["collision_class"] for r in records})
    records, cluster_stats = cluster_zero_leakage_records(records, threshold=DHASH_THRESHOLD)
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_cluster[rec["cluster_id"]].append(rec)

    # จัดประเภทคลาสหลักของแต่ละคลัสเตอร์ (ให้ความสำคัญคลาสอุบัติเหตุก่อน 0_normal เพื่อให้ทุกประเภทการชนมีครบใน val/test)
    split_clusters: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    by_primary: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(by_cluster):
        recs = by_cluster[cid]
        if len(records) >= 100 and len(recs) > 0.05 * len(records):
            split_clusters["train"].append(cid)  # คลัสเตอร์ใหญ่ (>5%) ลง train เพื่อคงสัดส่วน val/test ~15%
            continue
        non_norm = Counter(r["collision_class"] for r in recs if r["collision_class"] != "0_normal")
        by_primary[min(non_norm, key=lambda c: (-non_norm[c], c)) if non_norm else "0_normal"].append(cid)

    # สุ่มสับเปลี่ยนคลัสเตอร์ภายในแต่ละคลาสหลักแล้วแบ่ง 70/15/15 เพื่อคงสัดส่วนคลาส (Stratification)
    rng = random.Random(seed)
    for primary in sorted(by_primary):
        clist = sorted(by_primary[primary])
        rng.shuffle(clist)
        n = len(clist)
        n_val = max(1, int(round(n * 0.15))) if n >= 3 else 0
        n_train = max(1, min(int(round(n * 0.70)), n - n_val - 1)) if n >= 3 else max(1, int(round(n * 0.70)))
        split_clusters["train"].extend(clist[:n_train])
        split_clusters["val"].extend(clist[n_train : n_train + n_val])
        split_clusters["test"].extend(clist[n_train + n_val :])

    # ล้างโครงสร้างโฟลเดอร์เดิมแล้วสร้างโฟลเดอร์แบบ ImageFolder (train|val|test / class_name)
    for sp in ("train", "val", "test"):
        shutil.rmtree(CLS_DIR / sp, ignore_errors=True)
        for c in class_list:
            (CLS_DIR / sp / c).mkdir(parents=True, exist_ok=True)

    # คัดลอกไฟล์ภาพจริงลงแต่ละ split พร้อมบันทึกตาราง file_to_vid และนับจำนวนภาพ/วิดีโอต่อ split
    counts = {s: {c: 0 for c in class_list} for s in ("train", "val", "test")}
    vid_sets: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    file_to_vid: dict[Path, str] = {}
    for sp, clist in split_clusters.items():
        for cid in clist:
            for item in by_cluster[cid]:
                dst = CLS_DIR / sp / item["collision_class"] / f"{item['sample_id']}.jpg"
                shutil.copy2(item["image_path"], dst)
                file_to_vid[dst] = item["video_id"]
                vid_sets[sp].add(item["video_id"])
                counts[sp][item["collision_class"]] += 1

    # ชั้นที่ 3: ตรวจสอบการรั่วไหลหลังคัดลอกลงดิสก์ (ต้องเป็น 0/0/0) แล้วเขียน split_summary.json
    post_audit, _ = audit_and_clean_cls_splits(CLS_DIR, file_to_vid, threshold=DHASH_THRESHOLD, remove_collisions=False)
    summary = {
        "seed": seed, "classes": class_list,
        "videos_per_split": {s: len(v) for s, v in vid_sets.items()},
        "clusters_per_split": {s: len(c) for s, c in split_clusters.items()},
        "images_per_split": counts,
        "leakage_audit": {"raw_records_loaded": raw_loaded, "md5_duplicates_removed": md5_dups, **cluster_stats, **post_audit},
        "sample_to_vid": {p.stem: vid for p, vid in file_to_vid.items() if p.exists()},
    }
    done_flag.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"เตรียมชุดข้อมูลหลายคลาสเสร็จสิ้น (0/0/0 Leakage Verified): {json.dumps(counts, ensure_ascii=False)}")
    return CLS_DIR


def prepare_binary_dataset(rebuild: bool = False, seed: int = SEED, yolo_dir: Path | None = None) -> Path:
    """สร้างชุดภาพจำแนก 2 คลาส (`data/cls_dataset`) แบบยึด split ตรงกับ Stage 1 YOLO และกันข้อมูลรั่ว 4 ชั้น

    หน้าที่หลัก (Purpose):
        เตรียมภาพครอป (Crops) สำหรับ **Stage 2A (Binary Accident Verifier: `0_normal` vs `1_accident`)**
        โดยมีระบบป้องกันการรั่วไหลสูงสุดถึง **4 ชั้น**:
          - ชั้นที่ 1: โหลดข้อมูลดิบทุกแหล่ง (ยกเว้น `caviar_nexar_multiclass`) และตัดภาพซ้ำเป๊ะด้วย Exact MD5
          - ชั้นที่ 2: จัดคลัสเตอร์ `video_id + dHash <= 6` แล้วใช้ `_pin_and_split_binary_records` ยึดทุกคลัสเตอร์ที่ตรงกับ
            Stage 1 YOLO ให้อยู่ split เดียวกัน (0/0/0 Cross-Stage Alignment) พร้อมตรวจ `raw_audit` ก่อนเริ่มครอป
          - การตัดครอป: ตัดเฉพาะกรอบอุบัติเหตุ (คลาส 5 -> `1_accident`, สูงสุด 2 กรอบ/เฟรม) และกรอบยานพาหนะปกติ
            (คลาส 0/1/2 เรียงจากพื้นที่กรอบใหญ่สุด -> `0_normal`, สูงสุด 2 กรอบ/เฟรม) ขยายขอบ 20% หากไม่มีกรอบใช้ภาพเต็มเฟรม
          - ชั้นที่ 3: ลบภาพครอปฝั่ง train/val ที่บังเอิญซ้ำ MD5/dHash<=6 ข้าม split ภายในชุด 2 คลาส (`remove_collisions=True`)
          - ชั้นที่ 4 (Cross-Stage Crop Audit): ตรวจภาพครอปบนดิสก์เทียบกับ split อื่นของชุด YOLO แล้วลบภาพครอปที่บังเอิญชน
            จากนั้นยืนยัน `_audit_cross_stage_leakage` ต้องเป็น 0/0/0 ทั้งสองทิศทาง

    พารามิเตอร์ (Inputs):
        rebuild (bool): `True` เพื่อสร้างใหม่ทับของเดิม, `False` เพื่อข้ามหากผ่าน audit แล้ว
        seed (int): ค่า random seed (ค่าเริ่มต้น `42`)
        yolo_dir (Path | None): พาธชุดข้อมูล Stage 1 YOLO สำหรับยึด split (ถ้า `None` ใช้ `data/yolo_dataset`)

    ค่าที่คืนกลับ (Returns):
        Path: พาธของโฟลเดอร์ `data/cls_dataset`
    """
    # ตรวจสอบแคช: หากผ่านทั้ง within-stage และ cross-stage 0/0/0 แล้วให้ข้ามทันที
    done_flag = BINARY_CLS_DIR / "split_summary.json"
    if not rebuild and _summary_verified(done_flag):
        print(f"พบชุดข้อมูล 2 คลาสที่ตรวจสอบการรั่วแล้วที่ {BINARY_CLS_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return BINARY_CLS_DIR
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ข้อมูลดิบ: {RAW_DIR}")

    # ชั้นที่ 1: รวบรวม metadata.jsonl ของทุกแหล่งที่ไม่ใช่ชุด 4 คลาส และตัดซ้ำด้วย Exact MD5
    meta_files = [d / "metadata.jsonl" for d in sorted(RAW_DIR.iterdir()) if d.is_dir() and d.name != "caviar_nexar_multiclass"]
    records, raw_loaded, md5_dups = load_dedup_records(meta_files)
    if not records:
        raise FileNotFoundError(f"ไม่พบข้อมูลภาพดิบสำหรับชุดข้อมูล 2 คลาสใน {RAW_DIR}")

    # ชั้นที่ 2: จัดกลุ่ม cluster_id แล้ว Pin ทุกคลัสเตอร์ที่ตรงกับชุด YOLO ให้ลง split เดียวกัน (แบ่งเฉพาะกลุ่มนอก YOLO 70/15/15)
    records, cluster_stats = cluster_zero_leakage_records(records, threshold=DHASH_THRESHOLD)
    ref_yolo = Path(yolo_dir) if yolo_dir is not None else (BINARY_CLS_DIR.parent / "yolo_dataset")
    yolo_v2sp, yolo_rows = _load_yolo_split_reference(ref_yolo, RAW_DIR)
    split_map, align_info = _pin_and_split_binary_records(records, yolo_v2sp, yolo_rows, seed=seed, threshold=DHASH_THRESHOLD)
    # ตรวจระดับภาพเต็มเฟรมก่อนเริ่มตัดครอป เพื่อให้มั่นใจว่าต้นน้ำไม่รั่ว
    raw_audit = _check_split_pairs(
        {sp: [(r["video_id"], r["md5"], r["dhash"]) for r in items] for sp, items in split_map.items()}, DHASH_THRESHOLD
    )
    if not raw_audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลภาพดิบรั่วข้าม split ในชุด 2 คลาส: {raw_audit}")

    # ล้างโฟลเดอร์เดิมแล้วสร้างโครงสร้าง ImageFolder (0_normal / 1_accident) ของทั้ง 3 split
    for sp in ("train", "val", "test"):
        shutil.rmtree(BINARY_CLS_DIR / sp, ignore_errors=True)
        for c in ("0_normal", "1_accident"):
            (BINARY_CLS_DIR / sp / c).mkdir(parents=True, exist_ok=True)

    # ตัดภาพครอปจากกรอบ YOLO (อุบัติเหตุ = คลาส 5, รถปกติ = คลาส 0/1/2 เรียงตามขนาดกรอบใหญ่สุด เก็บสูงสุด 2 ครอปต่อเฟรม)
    file_to_vid: dict[Path, str] = {}
    for sp, items in split_map.items():
        for item in items:
            # อ่านภาพด้วย np.fromfile + cv2.imdecode เพื่อรองรับพาธ Unicode/ภาษาไทย
            raw_buf = np.fromfile(str(item["image_path"]), dtype=np.uint8)
            img = cv2.imdecode(raw_buf, cv2.IMREAD_COLOR) if raw_buf.size else None
            if img is None:
                continue
            boxes = []
            if item["label_path"] and item["label_path"].exists():
                for ln in item["label_path"].read_text(encoding="utf-8").splitlines():
                    p = ln.strip().split()
                    if len(p) == 5:
                        boxes.append((int(float(p[0])), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
            is_acc = item["is_accident"]
            cls_dir = BINARY_CLS_DIR / sp / ("1_accident" if is_acc else "0_normal")
            sel = [b for b in boxes if b[0] == 5] if is_acc else sorted((b for b in boxes if b[0] in (0, 1, 2)), key=lambda b: -(b[3] * b[4]))
            if sel:
                for idx, (_, xc, yc, w, h) in enumerate(sel[:2]):
                    crop = crop_yolo_box(img, xc, yc, w, h)
                    dst = cls_dir / f"{item['sample_id']}_{'a' if is_acc else 'n'}{idx}.jpg"
                    if crop is not None and _write_jpg(dst, crop):
                        file_to_vid[dst] = item["video_id"]
            else:
                # หากเฟรมนั้นไม่มีกรอบป้ายกำกับ ให้บันทึกภาพเต็มเฟรมลงท้ายด้วย _full.jpg แทน
                dst = cls_dir / f"{item['sample_id']}_full.jpg"
                if _write_jpg(dst, img):
                    file_to_vid[dst] = item["video_id"]

    # ชั้นที่ 3: ลบภาพครอปที่ซ้ำข้าม split ภายในชุด 2 คลาส (MD5/dHash<=6) และยืนยัน 0/0/0 บนดิสก์
    post_audit, _ = audit_and_clean_cls_splits(BINARY_CLS_DIR, file_to_vid, threshold=DHASH_THRESHOLD, remove_collisions=True)

    # ชั้นที่ 4 (Cross-Stage Audit): ลบภาพครอปที่บังเอิญชน MD5/dHash<=6 กับ split อื่นของ YOLO แล้วยืนยัน 0/0/0 ทั้งสองทิศทาง
    cross_stage_audit = None
    if yolo_rows:
        def _scan_cls_disk():
            """สแกนไฟล์ครอปจริงบนดิสก์ของชุด 2 คลาสทั้งหมดเพื่อเทียบกับชุด YOLO"""
            return {
                sp: [(p, file_to_vid.get(p, _resolve_video_id(p)), fp[0], fp[1])
                     for p in sorted((BINARY_CLS_DIR / sp).rglob("*.jpg")) if (fp := compute_md5_and_dhash(p)) is not None]
                for sp in ("train", "val", "test")
            }

        cls_disk = _scan_cls_disk()
        cross_del: set[Path] = set()
        # ตรวจแต่ละ split ของ Binary CLS เทียบกับอีก 2 split ที่เหลือของ YOLO เพื่อกำจัด crop ที่บังเอิญคล้ายกัน
        for sp in ("train", "val", "test"):
            other_y = [r for osp, rows in yolo_rows.items() if osp != sp for r in rows]
            if not cls_disk[sp] or not other_y:
                continue
            y_md5 = {r[1] for r in other_y}
            y_h = np.array([r[2] for r in other_y], dtype=np.uint64)
            cross_del.update(r[0] for r in cls_disk[sp] if r[2] in y_md5)
            rem = [r for r in cls_disk[sp] if r[0] not in cross_del]
            if rem:
                rh = np.array([r[3] for r in rem], dtype=np.uint64)
                cross_del.update(rem[ci][0] for ci, _ in find_cross_dhash_pairs(rh, y_h, threshold=DHASH_THRESHOLD))
        cross_removed = 0
        for p in sorted(cross_del):
            if p.exists():
                p.unlink()
                cross_removed += 1
        if cross_removed:
            cls_disk = _scan_cls_disk()
        cross_stage_audit = {
            **align_info,
            "cross_stage_crop_collisions_removed": cross_removed,
            **_audit_cross_stage_leakage({sp: [(r[1], r[2], r[3]) for r in rows] for sp, rows in cls_disk.items()}, yolo_rows, DHASH_THRESHOLD),
        }
        if not cross_stage_audit["zero_cross_stage_leakage"]:
            raise RuntimeError(f"พบข้อมูลรั่วไหลข้าม Stage (YOLO <-> Binary CLS): {json.dumps(cross_stage_audit, ensure_ascii=False)}")

    # สรุปจำนวนไฟล์/วิดีโอจริงหลังคัดกรองครบทุกชั้น และบันทึก split_summary.json
    counts = {sp: {c: len(list((BINARY_CLS_DIR / sp / c).glob("*.jpg"))) for c in ("0_normal", "1_accident")} for sp in ("train", "val", "test")}
    surviving_s2v = {p.stem: vid for p, vid in file_to_vid.items() if p.exists()}
    vids_per_split = {sp: len({file_to_vid[p] for p in (BINARY_CLS_DIR / sp).rglob("*.jpg") if p in file_to_vid}) for sp in ("train", "val", "test")}
    summary = {
        **counts, "seed": seed, "classes": ["0_normal", "1_accident"],
        "videos_per_split": vids_per_split,
        "clusters_per_split": {s: len({r["cluster_id"] for r in items}) for s, items in split_map.items()},
        "leakage_audit": {"raw_records_loaded": raw_loaded, "md5_duplicates_removed": md5_dups, "raw_split_pairs": raw_audit["pairs"], **cluster_stats, **post_audit},
        **({"cross_stage_audit": cross_stage_audit} if cross_stage_audit is not None else {}),
        "sample_to_vid": surviving_s2v,
    }
    done_flag.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"เตรียมชุดข้อมูล 2 คลาสเสร็จสิ้น (0/0/0 Leakage Verified): {json.dumps(counts, ensure_ascii=False)} | removed={post_audit['crop_collisions_removed']}")
    return BINARY_CLS_DIR


# ==============================================================================
# ส่วนที่ 5: การแปลงภาพ (Transforms), สร้างโมเดล (Transfer Learning) และ Atomic I/O
# ==============================================================================

def get_transforms(model_name: str, is_train: bool) -> transforms.Compose:
    """สร้างชุดแปลงภาพอินพุตขนาด 224x224 เฉพาะของแต่ละโมเดล (LHT Zero-Flip)

    หน้าที่หลัก (Purpose):
        เตรียมพิกเซลก่อนเข้าโครงข่าย CNN โดยควบคุมตัวแปรให้ทุกโมเดลรับภาพขนาดเท่ากัน (`224x224`)
        และ normalize ด้วย `NORM_STATS[model_name]` ให้ตรงกับพรีเทรนของสถาปัตยกรรมนั้นๆ:
          - โหมดฝึก (`is_train=True`): เพิ่ม `RandomAffine` (หมุน +/-5 องศา, เลื่อน +/-5%, ซูม 0.92-1.08x)
            และ `ColorJitter` (จำลองสภาพแสง/กลางวัน-กลางคืนของกล้อง CCTV)
          - **ข้อห้ามสำคัญ**: ไม่ใส่ `RandomHorizontalFlip` เพื่อคงบริบทการจราจรวิ่งชิดซ้ายของไทย (Left-Hand Traffic: LHT)
            และทิศทางมุมชนที่สมจริง
          - โหมดประเมิน (`is_train=False`): ย่อเป็น 224x224 -> Tensor -> Normalize เท่านั้น

    พารามิเตอร์ (Inputs):
        model_name (str): ชื่อคีย์โมเดล (`"shufflenet_v2"`, `"efficientnet_b7"`, `"nasnetalarge"`)
        is_train (bool): `True` สำหรับชุดฝึก (เปิด Augmentation), `False` สำหรับชุด Val/Test

    ค่าที่คืนกลับ (Returns):
        transforms.Compose: ไปป์ไลน์แปลงภาพของ torchvision
    """
    mean, std = NORM_STATS[model_name]
    aug = [transforms.RandomAffine(5, translate=(0.05, 0.05), scale=(0.92, 1.08)), transforms.ColorJitter(0.25, 0.25, 0.20)] if is_train else []
    return transforms.Compose([transforms.Resize((224, 224)), *aug, transforms.ToTensor(), transforms.Normalize(mean, std)])


def build_model(model_name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """สร้างสถาปัตยกรรม CNN พร้อมกลยุทธ์ Transfer Learning (แช่แข็งเลเยอร์ต้นๆ + Dropout 0.4)

    หน้าที่หลัก (Purpose):
        โหลดโมเดลที่ผ่าน Pretraining บน ImageNet แล้วใช้ **Partial Fine-Tuning** คือแช่แข็ง (Freeze) เลเยอร์ต้นๆ
        ที่สกัดขอบ/พื้นผิวพื้นฐานไว้ (ลดโอกาส Overfitting บนชุดข้อมูล CCTV ขนาดกลาง และประหยัดเวลา/RAM)
        แล้วปลดล็อก (Unfreeze) เฉพาะบล็อกระดับสูง (High-Level Semantic Layers) และหัวจำแนกใหม่ที่ใส่ `Dropout(0.4)`
        เท่ากันทั้ง 3 สถาปัตยกรรมเพื่อควบคุมตัวแปรเปรียบเทียบอย่างยุติธรรม:
          - `shufflenet_v2`  : ปลดล็อก `stage3`, `stage4`, `conv5` + หัวใหม่ `Dropout(0.4) -> Linear`
          - `efficientnet_b7`: ปลดล็อก `features[7:]` (บล็อกท้ายสุด) + หัวใหม่ `Dropout(0.4) -> Linear`
          - `nasnetalarge`   : โหลดผ่าน `timm` (`drop_rate=0.4`) และปลดล็อก `cell_16`, `cell_17`, `last_linear`, `head`

    พารามิเตอร์ (Inputs):
        model_name (str): ชื่อคีย์สถาปัตยกรรมใน `ALL_MODELS`
        num_classes (int): จำนวนคลาสเอาต์พุต (`2` สำหรับ Binary Stage 2A, `4` สำหรับ Multiclass Stage 2B)
        pretrained (bool): `True` เพื่อโหลดน้ำหนัก ImageNet (ใช้ตอนเทรน), `False` ตอนโหลด checkpoint เพื่อประเมิน

    ค่าที่คืนกลับ (Returns):
        nn.Module: โมเดล PyTorch ที่ตั้งค่า `requires_grad` และหัว Classification พร้อมใช้งานแล้ว
    """
    if model_name == "shufflenet_v2":
        model = models.shufflenet_v2_x2_0(weights=models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None)
        # แช่แข็งทุกพารามิเตอร์ก่อน แล้วปลดล็อกเฉพาะ stage3, stage4, conv5 เพื่อปรับฟีเจอร์ระดับสูงเข้ากับภาพ CCTV
        for p in model.parameters():
            p.requires_grad = False
        for layer in (model.stage3, model.stage4, model.conv5):
            for p in layer.parameters():
                p.requires_grad = True
        model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, num_classes))
        return model
    if model_name == "efficientnet_b7":
        model = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)
        # แช่แข็ง backbone ส่วนต้น แล้วปลดล็อกเฉพาะ 2 บล็อกท้าย (features[7:]) และหัว classifier ใหม่
        for p in model.parameters():
            p.requires_grad = False
        for layer in list(model.features)[7:]:
            for p in layer.parameters():
                p.requires_grad = True
        model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.classifier[1].in_features, num_classes))
        return model
    if model_name == "nasnetalarge":
        # ใช้ timm โหลด NASNet-A-Large พร้อม drop_rate=0.4 แล้วปลดล็อกเฉพาะ 2 Normal Cell สุดท้าย (cell_16, cell_17) และหัวจำแนก
        model = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=0.4)
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("cell_16", "cell_17", "last_linear", "head"))
        return model
    raise ValueError(f"ไม่รองรับโมเดลชื่อ: {model_name}")


class IndexedImageDataset(Dataset):
    """Dataset แบบอ้างอิงรายการ `(image_path, label)` โดยตรง (Zero-Copy) รองรับ transform แยก train/eval

    หน้าที่หลัก (Purpose):
        ในโหมด Stratified Group K-Fold CV ต้องรวมภาพจากโฟลเดอร์ `train/` และ `val/` เป็น dev pool เดียวกัน
        แล้วแบ่ง fold แบบ dynamic ในหน่วยความจำ คลาสนี้ช่วยให้สร้าง Dataset จากรายการพาธได้ทันทีโดยไม่ต้อง
        คัดลอกไฟล์ภาพบนดิสก์ซ้ำ และสามารถผูก `transform` ชุดฝึกกับชุดประเมินแยกกันได้อย่างอิสระ
    """

    def __init__(self, samples: list[tuple[str, int]], classes: list[str], transform=None):
        """กำหนดรายการตัวอย่างภาพ, ป้ายกำกับคลาส, รายชื่อคลาส และชุดแปลงภาพ

        พารามิเตอร์ (Inputs):
            samples (list[tuple[str, int]]): รายการ `(พาธไฟล์ภาพ, ดัชนีคลาส 0..C-1)`
            classes (list[str]): รายชื่อคลาสเรียงตามลำดับดัชนี
            transform: ไปป์ไลน์แปลงภาพจาก `get_transforms()` (หรือ `None`)
        """
        self.samples = list(samples)
        self.targets = [int(y) for _, y in self.samples]
        self.classes = list(classes)
        self.transform = transform

    def __len__(self) -> int:
        """คืนค่าจำนวนภาพทั้งหมดในชุดข้อมูล"""
        return len(self.samples)

    def __getitem__(self, idx: int):
        """โหลดภาพที่ดัชนี `idx` ด้วย `default_loader` (PIL RGB), ประยุกต์ transform และคืนค่า `(image_tensor, label)`"""
        path, target = self.samples[idx]
        img = datasets.folder.default_loader(path)
        return (self.transform(img) if self.transform is not None else img), target


def _extract_dataset_samples(ds) -> list[tuple[str, int]] | None:
    """ดึงรายการ `(image_path, label)` ตามลำดับจริงจาก `ImageFolder`, `IndexedImageDataset` หรือ `Subset`

    หน้าที่หลัก (Purpose):
        เมื่อใช้ `torch.utils.data.Subset` ครอบ Dataset (เช่น ในแต่ละ fold ของ CV) อ็อบเจกต์ `Subset`
        ไม่มีแอตทริบิวต์ `.samples` โดยตรง ฟังก์ชันนี้จึงแกะชั้น `Subset` แบบเรียกซ้ำ (Recursive)
        เพื่อให้ `evaluate_loader()` สามารถจับคู่คำทำนายกลับไปยังชื่อไฟล์และ `video_id` จริงได้อย่างแม่นยำ

    พารามิเตอร์ (Inputs):
        ds: อ็อบเจกต์ PyTorch Dataset (อาจเป็น `Subset` ซ้อนหลายชั้น, `ImageFolder` หรือ `IndexedImageDataset`)

    ค่าที่คืนกลับ (Returns):
        list[tuple[str, int]] | None: รายการ `(path, label)` ตามลำดับที่ DataLoader อ่าน หรือ `None` หากดึงไม่ได้
    """
    if ds is None:
        return None
    if isinstance(ds, Subset):
        base = _extract_dataset_samples(ds.dataset)
        return [base[i] for i in ds.indices] if base is not None else None
    return list(ds.samples) if hasattr(ds, "samples") else None


def _atomic_write_json(path: Path, payload: dict) -> None:
    """เขียนไฟล์ JSON แบบอะตอมิก (Atomic Write: เขียนไฟล์ `.tmp` -> `os.replace`) พร้อมปฏิเสธ `NaN/Infinity`

    หน้าที่หลัก (Purpose):
        ป้องกันไฟล์ผลลัพธ์หรือไฟล์สถานะ CV (`*_partial.json`) เสียหายครึ่งๆ กลางๆ หากเครื่องดับหรือผู้ใช้กด Ctrl+C
        ระหว่างเขียนไฟล์ โดยเขียนลงไฟล์ชั่วคราวก่อนแล้วสลับชื่อแบบ atomic ด้วย `os.replace()` และตั้ง
        `allow_nan=False` เพื่อรับประกันว่าไฟล์ JSON ถูกต้องตามมาตรฐาน RFC 8259 (ไม่มีค่า NaN/Inf หลุดลงรายงาน)

    พารามิเตอร์ (Inputs):
        path (Path): พาธไฟล์ JSON ปลายทาง
        payload (dict): ข้อมูลพจนานุกรมที่ต้องการบันทึก

    ค่าที่คืนกลับ (Returns):
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_savez(path: Path, **arrays) -> None:
    """บันทึกไฟล์ NumPy `.npz` แบบบีบอัดและอะตอมิก (`.tmp.npz` -> `os.replace`)

    หน้าที่หลัก (Purpose):
        ป้องกันไฟล์เมทริกซ์ความน่าจะเป็น OOF/Test (`.npz`) เสียหายระหว่างบันทึก โดยตั้งชื่อชั่วคราวให้ลงท้าย
        `.tmp.npz` (เพราะ `np.savez_compressed` จะแอบต่อ `.npz` เพิ่มเองหากชื่อไม่ลงท้ายด้วย `.npz`)
        แล้วค่อยย้ายทับปลายทางด้วย `os.replace()`

    พารามิเตอร์ (Inputs):
        path (Path): พาธไฟล์ `.npz` ปลายทาง
        **arrays: คู่ชื่อคีย์และอาร์เรย์ NumPy ที่ต้องการจัดเก็บ

    ค่าที่คืนกลับ (Returns):
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _subsample_per_class(samples: list[tuple[str, int]], nc: int, limit_per_class: int) -> list[tuple[str, int]]:
    """ลดจำนวนตัวอย่างต่อคลาสแบบสุ่มระยะห่างคงที่ (`np.linspace`) สำหรับ Smoke Test บน CPU

    หน้าที่หลัก (Purpose):
        เมื่อต้องการทดสอบการทำงานครบวงจรอย่างรวดเร็ว (`--limit-per-class N`) จะไม่ตัดเอาแค่ `N` ภาพแรก
        (ซึ่งอาจมาจากวิดีโอเดียวทั้งหมด) แต่เลือกกระจายระยะห่างเท่าๆ กันด้วย `np.linspace` ตลอดช่วงดัชนีของแต่ละคลาส
        เพื่อคงความหลากหลายของวิดีโอให้ยังแบ่ง `StratifiedGroupKFold` ได้ครบทุก fold (เมื่อ `limit_per_class <= 0` คืนทั้งหมด)

    พารามิเตอร์ (Inputs):
        samples (list[tuple[str, int]]): รายการ `(path, label)` ทั้งหมด
        nc (int): จำนวนคลาสทั้งหมด
        limit_per_class (int): จำนวนภาพสูงสุดต่อคลาส (`0` = ไม่จำกัด)

    ค่าที่คืนกลับ (Returns):
        list[tuple[str, int]]: รายการตัวอย่างที่ผ่านการเลือก (เรียงตามดัชนีเดิม)
    """
    if limit_per_class <= 0:
        return list(samples)
    by_cls: dict[int, list[int]] = defaultdict(list)
    for i, (_, y) in enumerate(samples):
        by_cls[int(y)].append(i)
    picked: list[int] = []
    for c in range(nc):
        idxs = by_cls.get(c, [])
        if len(idxs) <= limit_per_class:
            picked.extend(idxs)
        else:
            pos = np.linspace(0, len(idxs) - 1, limit_per_class, dtype=int)
            picked.extend(idxs[p] for p in pos)
    return [samples[i] for i in sorted(picked)]


def _load_dev_and_test_samples(data_dir: Path, limit_per_class: int = 0) -> tuple[list[str], list[tuple[str, int]], list[tuple[str, int]]]:
    """โหลดชุดพัฒนา `dev pool` (`train + val` รวมกัน) และชุด `held-out test` แยกขาดจากกันอย่างเด็ดขาด

    หน้าที่หลัก (Purpose):
        ในโหมด Stratified Group K-Fold CV จะนำ `train` และ `val` มารวมเป็น `dev_samples` (85% ของข้อมูลทั้งหมด)
        เพื่อแบ่ง K Folds และทำ Model Selection / Threshold Tuning ส่วนโฟลเดอร์ `test/` (15%) จะถูกแยกเก็บไว้ต่างหาก
        ไม่แตะต้องระหว่าง CV เลย และนำมาประเมินเพียงครั้งเดียวหลัง Refit (Strict Held-Out Test Protocol)

    พารามิเตอร์ (Inputs):
        data_dir (Path): โฟลเดอร์ชุดข้อมูลที่มี `train/`, `val/`, `test/`
        limit_per_class (int): จำนวนจำกัดต่อคลาสสำหรับ smoke test (`0` = ทั้งหมด)

    ค่าที่คืนกลับ (Returns):
        tuple[list[str], list[tuple[str, int]], list[tuple[str, int]]]: `(รายชื่อคลาส, dev_samples, test_samples)`
    """
    tr_ds = datasets.ImageFolder(data_dir / "train")
    va_ds = datasets.ImageFolder(data_dir / "val")
    te_ds = datasets.ImageFolder(data_dir / "test")
    if not (tr_ds.classes == va_ds.classes == te_ds.classes):
        raise ValueError(f"รายชื่อคลาสไม่ตรงกันระหว่าง train/val/test: {tr_ds.classes} / {va_ds.classes} / {te_ds.classes}")
    classes = list(tr_ds.classes)
    dev_samples = _subsample_per_class(list(tr_ds.samples) + list(va_ds.samples), len(classes), limit_per_class)
    test_samples = _subsample_per_class(list(te_ds.samples), len(classes), limit_per_class)
    return classes, dev_samples, test_samples


# ==============================================================================
# ส่วนที่ 6: กฎการตัดสินใจ, การจูน Threshold (เฉพาะ 2 คลาส) และการวัด Calibration
# ==============================================================================

def predict_from_probs(y_prob: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """แปลงเมทริกซ์ความน่าจะเป็น Softmax `(N, C)` เป็นป้ายคลาสทำนาย

    หน้าที่หลัก (Purpose):
        รองรับกฎการตัดสินใจ 2 แบบตามบทบาทของโมเดล:
          1) `threshold is None` (Pure Argmax — ใช้เป็นมาตรฐานบังคับสำหรับ **4 คลาส Stage 2B**):
             เลือกคลาสที่มีความน่าจะเป็นสูงสุดตรงๆ (`np.argmax(y_prob, axis=1)`) เพราะการบีบ threshold ฝั่ง binary
             อาจทำลายความสมดุล Macro-F1 ของคลาสการชนย่อย
          2) `threshold is not None` (ใช้สำหรับ **2 คลาส Stage 2A Binary Verifier**):
             คำนวณความน่าจะเป็นอุบัติเหตุ `acc_prob = 1.0 - P(0_normal)` แล้วเทียบกับเกณฑ์ `threshold`
             (สำหรับ 2 คลาส `1 - P(normal) == P(1_accident)`) หาก >= threshold ทำนายเป็นอุบัติเหตุ

    พารามิเตอร์ (Inputs):
        y_prob (np.ndarray): เมทริกซ์ความน่าจะเป็น Softmax ขนาด `(N, C)` โดยคอลัมน์ 0 คือ `0_normal`
        threshold (float | None): เกณฑ์ความมั่นใจอุบัติเหตุ หรือ `None` เพื่อใช้ Pure Argmax

    ค่าที่คืนกลับ (Returns):
        np.ndarray: อาร์เรย์ 1 มิติขนาด `(N,)` เก็บดัชนีคลาสที่ทำนาย (`int`)
    """
    if threshold is None:
        return np.argmax(y_prob, axis=1)
    acc_prob = 1.0 - y_prob[:, 0]
    if y_prob.shape[1] == 2:
        return (acc_prob >= float(threshold)).astype(int)
    return np.where(acc_prob >= float(threshold), 1 + np.argmax(y_prob[:, 1:], axis=1), 0).astype(int)


def tune_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """จูนหาเกณฑ์ความมั่นใจอุบัติเหตุที่ดีที่สุด (`0.25..0.85` ทีละ 0.01) บนชุด Val หรือ OOF ของงาน 2 คลาส

    หน้าที่หลัก (Purpose):
        ในงานคัดกรองสัญญาณเตือนลวง (Stage 2A Binary Verifier) ค่าเริ่มต้น 0.50 อาจไม่ใช่จุดที่สมดุลระหว่าง
        Recall และ False Alarm Rate (FAR) ดีที่สุด ฟังก์ชันนี้จึงกวาดค่า threshold 61 จุด (`0.25..0.85`) บนชุด
        Validation หรือ Pooled Out-of-Fold (OOF) เท่านั้น (ไม่แตะต้อง Test) โดยใช้ลำดับเกณฑ์ตัดสิน (Tie-Breaking):
          1) เลือกค่าที่ให้ **Binary F1 สูงสุด**
          2) หาก F1 เท่ากัน (ต่างกัน <= 1e-12) เลือกค่าที่ให้ **False Alarm Rate (FAR) ต่ำกว่า** (ลดแจ้งเตือนลวงบน CCTV)
          3) หากยังเท่ากันอีก เลือกค่าที่ **ใกล้ 0.50 มากที่สุด** เพื่อความเป็นกลางเชิงสถิติ

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริงของชุด Val หรือ OOF
        y_prob (np.ndarray): เมทริกซ์ความน่าจะเป็น Softmax ของชุด Val หรือ OOF

    ค่าที่คืนกลับ (Returns):
        tuple[float, float]: `(best_threshold ปัด 4 ตำแหน่ง, best_binary_f1 ปัด 4 ตำแหน่ง)`
    """
    if len(y_true) == 0:
        return 0.50, 0.0
    yt_bin, acc_prob = (y_true > 0).astype(int), 1.0 - y_prob[:, 0]
    nm = yt_bin == 0
    best_thr, best_f1, best_far = 0.50, -1.0, 2.0
    for thr in np.linspace(0.25, 0.85, 61):
        yp = (acc_prob >= thr).astype(int)
        score = float(f1_score(yt_bin, yp, zero_division=0))
        far = float(np.mean(yp[nm] == 1)) if np.any(nm) else 0.0
        # ลำดับการตัดสิน: F1 สูงกว่า > FAR ต่ำกว่า > ใกล้ 0.50 มากกว่า
        better_f1 = score > best_f1 + 1e-12
        tie_f1 = abs(score - best_f1) <= 1e-12
        better_far = tie_f1 and far < best_far - 1e-12
        tie_far = tie_f1 and abs(far - best_far) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)
        if better_f1 or better_far or tie_far:
            best_f1, best_far, best_thr = score, far, float(thr)
    return round(best_thr, 4), round(best_f1, 4)


def _compute_ece(confs: np.ndarray, accs: np.ndarray, n_bins: int = 15) -> float:
    """คำนวณ Expected Calibration Error (ECE-15) เพื่อวัดความน่าเชื่อถือของค่าความมั่นใจ (Probability Calibration)

    หน้าที่หลัก (Purpose):
        โมเดลที่แม่นยำอาจมีความมั่นใจเกินจริง (Overconfident) ซึ่งอันตรายเมื่อนำไปตั้งเกณฑ์แจ้งเตือนเหตุฉุกเฉิน
        ECE แบ่งช่วงความมั่นใจ `[0, 1]` เป็น `n_bins = 15` ช่วงเท่ากัน แล้วคำนวณค่าเฉลี่ยถ่วงน้ำหนักของส่วนต่าง
        `|ความแม่นยำจริงในช่อง - ความมั่นใจเฉลี่ยในช่อง|` ยิ่งเข้าใกล้ 0 แสดงว่าความน่าจะเป็นของโมเดลยิ่งน่าเชื่อถือ

    พารามิเตอร์ (Inputs):
        confs (np.ndarray): ค่าความมั่นใจที่โมเดลทำนาย (`[0, 1]`)
        accs (np.ndarray): ตัวบ่งชี้ความถูกต้อง (`1.0` ถูก / `0.0` ผิด หรือป้าย binary สำหรับงาน 2 คลาส)
        n_bins (int): จำนวนช่วงแบ่ง (ค่าเริ่มต้น `15` ตามมาตรฐาน Guo et al., ICML 2017)

    ค่าที่คืนกลับ (Returns):
        float: ค่า ECE-15 ในช่วง `[0.0, 1.0]` (ยิ่งต่ำยิ่งดี)
    """
    confs = np.clip(np.asarray(confs, dtype=np.float64), 0.0, 1.0)
    accs = np.asarray(accs, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # ช่องแรกปิดซ้าย [0, edge1] เพื่อรวมค่า 0.0; ช่องถัดไปเปิดซ้ายปิดขวา (lo, hi]
        m = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return float(ece)


# ==============================================================================
# ส่วนที่ 7: การทดสอบนัยสำคัญทางสถิติและช่วงความเชื่อมั่นมาตรฐาน IEEE (Pure Python/NumPy)
# ==============================================================================

def _holm_bonferroni(raw_pvals: dict[str, float]) -> dict[str, float]:
    """ปรับค่า p-value สำหรับการทดสอบหลายคู่พร้อมกันด้วยวิธี Holm-Bonferroni Step-Down Correction

    หน้าที่หลัก (Purpose):
        เมื่อเปรียบเทียบ 3 โมเดลแบบจับคู่ครบทุกคู่ (`m = 3` คู่: ShuffleNet vs EffNet, ShuffleNet vs NASNet,
        EffNet vs NASNet) หากไม่ปรับแก้จะเกิดปัญหา Family-Wise Error Rate (FWER) บวม (โอกาสสรุปผิดว่าต่างกันทั้งที่ไม่ต่าง)
        วิธี Holm-Bonferroni เรียงค่า `p` ดิบจากน้อยไปมากแล้วคูณด้วย `(m - rank)` พร้อมบังคับให้ค่าไม่ลดลง (`running_max`)
        และคงค่าความแม่นยำแบบไม่ปัดเศษก่อนเทียบเกณฑ์ 0.05 / 0.01 (มีอำนาจทดสอบสูงกว่า Bonferroni แบบเดิม)

    พารามิเตอร์ (Inputs):
        raw_pvals (dict[str, float]): พจนานุกรม `{ชื่อคู่เปรียบเทียบ: ค่า p-value ดิบยังไม่ปัดเศษ}`

    ค่าที่คืนกลับ (Returns):
        dict[str, float]: พจนานุกรม `{ชื่อคู่เปรียบเทียบ: ค่า p_holm ที่ปรับแก้แล้วในช่วง [0, 1]}`
    """
    m = len(raw_pvals)
    if m == 0:
        return {}
    # เรียงจาก p น้อยสุดไปมากสุด (tie-break ด้วยชื่อคีย์เพื่อความแน่นอน)
    ordered = sorted(raw_pvals.items(), key=lambda kv: (kv[1], kv[0]))
    adjusted, running_max = {}, 0.0
    for rank, (key, pv) in enumerate(ordered):
        # สูตร Holm step-down: p_adj(i) = max(p_adj(i-1), min(1, (m - i) * p_raw(i)))
        running_max = max(running_max, min(1.0, (m - rank) * float(pv)))
        adjusted[key] = float(running_max)
    return adjusted


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-15) -> float:
    """คำนวณเศษส่วนต่อเนื่อง (Continued Fraction) ของ Incomplete Beta ด้วย Modified Lentz's Algorithm

    หน้าที่หลัก (Purpose):
        ใช้เป็นแกนคำนวณฟังก์ชัน `Regularized Incomplete Beta I_x(a, b)` ระดับความแม่นยำ `float64` (15 หลัก)
        ด้วย Pure Python `math` โดยไม่ต้องพึ่งพาไลบรารี `scipy` เพิ่มเติม (ลด dependency แต่ได้ความแม่นยำเทียบเท่า
        Numerical Recipes / `scipy.special.betainc`)

    พารามิเตอร์ (Inputs):
        a (float): พารามิเตอร์รูปร่างตัวที่ 1 ของฟังก์ชัน Beta (> 0)
        b (float): พารามิเตอร์รูปร่างตัวที่ 2 ของฟังก์ชัน Beta (> 0)
        x (float): จุดประเมินในช่วง `(0, 1)`
        max_iter (int): จำนวนรอบวนสูงสุดของ Lentz (ค่าเริ่มต้น 200)
        eps (float): เกณฑ์การลู่เข้า (ค่าเริ่มต้น `3e-15` ใกล้เคียง machine epsilon ของ float64)

    ค่าที่คืนกลับ (Returns):
        float: ค่าเศษส่วนต่อเนื่องที่ลู่เข้าแล้วสำหรับคูณใน `_reg_inc_beta()`
    """
    fpmin = 1e-300  # ค่าต่ำสุดกันหารด้วยศูนย์ใน Modified Lentz's Algorithm
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (fpmin if abs(d) < fpmin else d)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # วนคำนวณพจน์คู่ (even step) และพจน์คี่ (odd step) ของเศษส่วนต่อเนื่องในรอบเดียวกัน
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (fpmin if abs(d) < fpmin else d)
            c = 1.0 + aa / c
            c = fpmin if abs(c) < fpmin else c
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """คำนวณฟังก์ชัน Regularized Incomplete Beta `I_x(a, b)` ด้วยความแม่นยำระดับ float64

    หน้าที่หลัก (Purpose):
        คำนวณค่าตัวคูณหน้า `bt` ในลอการิทึมด้วย `math.lgamma` เพื่อป้องกัน overflow แล้วใช้เอกลักษณ์สมมาตร
        `I_x(a, b) = 1 - I_{1-x}(b, a)` เมื่อ `x >= (a+1)/(a+b+2)` เพื่อให้เศษส่วนต่อเนื่อง `_betacf`
        ลู่เข้าอย่างรวดเร็วทุกช่วงของ `x` (เป็นพื้นฐานของ Student-t CDF ใน `student_t_two_sided_p`)

    พารามิเตอร์ (Inputs):
        a (float): พารามิเตอร์รูปร่าง `a > 0`
        b (float): พารามิเตอร์รูปร่าง `b > 0`
        x (float): จุดประเมินในช่วง `[0, 1]`

    ค่าที่คืนกลับ (Returns):
        float: ค่า `I_x(a, b)` ในช่วง `[0.0, 1.0]`
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # คำนวณหน้าพจน์ x^a (1-x)^b / B(a, b) ใน log-space เพื่อป้องกันเลขล้น (Overflow)
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return float(min(1.0, max(0.0, bt * _betacf(a, b, x) / a)))
    return float(min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b)))


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """คำนวณค่า Two-Sided p-value แม่นตรงของการแจกแจง Student-t

    หน้าที่หลัก (Purpose):
        ใช้เอกลักษณ์ทางสถิติแม่นตรง `P(|T_df| >= |t|) = I_{df / (df + t^2)}(df/2, 1/2)`
        สำหรับคำนวณ p-value ของ Nadeau-Bengio Corrected Resampled t-Test ที่มี `df = K - 1` (เช่น `df = 4` ใน 5-Fold CV)

    พารามิเตอร์ (Inputs):
        t_stat (float): ค่าสถิติทดสอบ t
        df (int): องศาอิสระ (Degrees of Freedom >= 1)

    ค่าที่คืนกลับ (Returns):
        float: ค่า two-sided p-value ในช่วง `[0.0, 1.0]`
    """
    if df < 1:
        raise ValueError(f"degrees of freedom (df) ต้อง >= 1 (ได้รับ {df})")
    if math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = float(df) / (float(df) + float(t_stat) * float(t_stat))
    return _reg_inc_beta(0.5 * float(df), 0.5, x)


def student_t_critical(alpha: float = 0.05, df: int = 4) -> float:
    """คำนวณค่าวิกฤตสองหาง `t_{1 - alpha/2, df}` ด้วยวิธี Bisection Search บน `student_t_two_sided_p`

    หน้าที่หลัก (Purpose):
        ใช้หาค่า `t_crit` สำหรับสร้างช่วงความเชื่อมั่น 95% Student-t CI ของผล K-Fold CV
        (เช่น สำหรับ 5-Fold CV ที่ `df = 4, alpha = 0.05` จะได้ `t_crit ≈ 2.7764` ซึ่งแม่นกว่าและรอบคอบกว่าการใช้ z=1.96
        เพราะจำนวน fold น้อย) ใช้การขยายขอบบนแบบทวีคูณแล้วแบ่งครึ่งช่วง 70 รอบจนได้ความแม่นยำเต็ม float64

    พารามิเตอร์ (Inputs):
        alpha (float): ระดับนัยสำคัญสองหาง (ค่าเริ่มต้น `0.05` สำหรับ 95% CI)
        df (int): องศาอิสระ `K - 1` (ค่าเริ่มต้น `4` สำหรับ 5-Fold CV)

    ค่าที่คืนกลับ (Returns):
        float: ค่าวิกฤต `t_{1 - alpha/2, df}`
    """
    if df < 1 or not (0.0 < alpha < 1.0):
        raise ValueError(f"ค่า df ({df}) ต้อง >= 1 และ alpha ({alpha}) ต้องอยู่ในช่วง (0, 1)")
    lo, hi = 0.0, 1.0
    # ขยายขอบบน hi เป็นสองเท่าจนกว่าพื้นที่สองหางจะน้อยกว่า alpha
    while student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    # แบ่งครึ่งช่วง (Binary Search) 70 รอบเพื่อหาจุดที่ two-sided p == alpha แม่นยำเกิน 15 หลัก
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def nadeau_bengio_test(scores_a: list[float], scores_b: list[float], fold_val_train_ratios: list[float]) -> dict:
    """ทดสอบความแตกต่างของสองโมเดลข้าม K-Fold ด้วย Nadeau & Bengio (2003) Corrected Resampled t-Test

    หน้าที่หลัก (Purpose):
        ใน K-Fold Cross-Validation ชุดฝึกของแต่ละ fold ซ้อนทับกันถึง `(K-2)/(K-1)` (เช่น 75% ใน 5-Fold CV)
        หากใช้ Paired t-Test แบบปกติ (ตัวหาร `1/K * s^2`) จะประเมินความแปรปรวนต่ำเกินจริงและเกิด Type I Error สูง
        สูตร **Nadeau & Bengio (2003)** แก้ไขความแปรปรวนโดยเพิ่มพจน์สัดส่วนข้อมูล `n_val / n_train`:
            `var_corrected = (1/K + mean(n_val / n_train)) * var(diffs, ddof=1)`
            `t = mean(diffs) / sqrt(var_corrected)` เทียบกับการแจกแจง `Student-t` ที่ `df = K - 1`

    พารามิเตอร์ (Inputs):
        scores_a (list[float]): คะแนนของโมเดล A ในแต่ละ fold (ความยาว K)
        scores_b (list[float]): คะแนนของโมเดล B ในแต่ละ fold (ความยาว K)
        fold_val_train_ratios (list[float]): อัตราส่วน `n_val / n_train` ของแต่ละ fold (ความยาว K)

    ค่าที่คืนกลับ (Returns):
        dict: ค่าเฉลี่ยผลต่าง, ผลต่างราย fold, ความแปรปรวนและ SE ที่แก้แล้ว, ค่า t, df, p-value และ `_p_raw`
    """
    da = np.asarray(scores_a, dtype=np.float64)
    db = np.asarray(scores_b, dtype=np.float64)
    if len(da) != len(db) or len(da) != len(fold_val_train_ratios):
        raise ValueError("ความยาว scores_a, scores_b และ fold_val_train_ratios ต้องเท่ากัน")
    k = len(da)
    diffs = da - db
    mean_d = float(np.mean(diffs)) if k > 0 else 0.0
    ratio = float(np.mean(fold_val_train_ratios)) if k > 0 else 0.0
    if k < 2:
        return {
            "mean_diff": round(mean_d, 4), "fold_diffs": [round(float(x), 4) for x in diffs],
            "std_diff": 0.0, "var_corrected": 0.0, "se_corrected": 0.0, "n_val_over_n_train": round(ratio, 6),
            "t_stat": 0.0, "df": 0, "p_value": 1.0, "significant_005": False, "_p_raw": 1.0,
        }
    df = k - 1
    var_d = float(np.var(diffs, ddof=1))
    std_d = math.sqrt(max(0.0, var_d))
    # สูตรความแปรปรวนที่แก้การซ้อนทับของ training folds ตาม Nadeau & Bengio (2003)
    var_corr = (1.0 / k + ratio) * var_d
    se_corr = math.sqrt(max(0.0, var_corr))
    if se_corr <= 1e-15:
        # กรณีผลต่างทุก fold เท่ากันเป๊ะ: ถ้าต่างกัน 0 -> p=1.0; ถ้าต่างกันคงที่ไม่เป็น 0 -> p=0.0 (t เป็นอนันต์)
        t_stat, p_raw = (0.0, 1.0) if abs(mean_d) <= 1e-15 else (None, 0.0)
    else:
        t_stat = mean_d / se_corr
        p_raw = student_t_two_sided_p(t_stat, df)
    return {
        "mean_diff": round(mean_d, 4),
        "fold_diffs": [round(float(x), 4) for x in diffs],
        "std_diff": round(std_d, 6),
        "var_corrected": round(var_corr, 8),
        "se_corrected": round(se_corr, 6),
        "n_val_over_n_train": round(ratio, 6),
        "t_stat": round(float(t_stat), 6) if t_stat is not None else None,
        "df": int(df),
        "p_value": round(float(p_raw), 6),
        "significant_005": bool(p_raw < 0.05),
        "_p_raw": float(p_raw),
    }


def compute_pairwise_nadeau_bengio(
    model_fold_metrics: dict[str, list[dict]], fold_val_train_ratios: list[float],
    metric_key: str = "f1", model_names: tuple[str, ...] = ALL_MODELS,
) -> dict:
    """รัน Nadeau-Bengio Corrected Resampled t-Test ครบทุกคู่โมเดล พร้อมปรับค่า p-value แบบ Holm-Bonferroni (`m=3`)

    หน้าที่หลัก (Purpose):
        จับคู่เปรียบเทียบทุกคู่ `(ma, mb)` ของโมเดลที่เทรนครบ K folds บนเมตริก `metric_key` ที่เลือก
        (เช่น `f1`, `accuracy`, `mcc`, `roc_auc`, `false_alarm_rate`) แล้วนำค่า `_p_raw` ที่ยังไม่ปัดเศษ
        ไปปรับด้วย `_holm_bonferroni` เพื่อรายงานทั้ง `p_value` ดิบและ `p_holm` ที่ควบคุม FWER ที่ระดับ 0.05 และ 0.01

    พารามิเตอร์ (Inputs):
        model_fold_metrics (dict): `{model_name: [val_metrics_fold_1, ..., val_metrics_fold_K]}`
        fold_val_train_ratios (list[float]): อัตราส่วน `n_val / n_train` ของแต่ละ fold
        metric_key (str): ชื่อเมตริกที่จะนำมาเปรียบเทียบ (ค่าเริ่มต้น `"f1"`)
        model_names (tuple[str, ...]): รายชื่อโมเดลที่ต้องการจับคู่

    ค่าที่คืนกลับ (Returns):
        dict: ผลทดสอบของทุกคู่ `"{ma}_vs_{mb}"` พร้อม `p_holm`, `significant_holm_0_05`, `significant_holm_0_01`
    """
    k = len(fold_val_train_ratios)
    avail = [m for m in model_names if m in model_fold_metrics and len(model_fold_metrics[m]) == k]
    out, raw_p = {}, {}
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            ma, mb = avail[i], avail[j]
            sa = [float(fm[metric_key]) for fm in model_fold_metrics[ma]]
            sb = [float(fm[metric_key]) for fm in model_fold_metrics[mb]]
            res = nadeau_bengio_test(sa, sb, fold_val_train_ratios)
            key = f"{ma}_vs_{mb}"
            raw_p[key] = res.pop("_p_raw")
            out[key] = res
    # ปรับ p-value ทุกคู่ด้วย Holm-Bonferroni บนค่าดิบที่ไม่ปัดเศษ
    holm = _holm_bonferroni(raw_p)
    for key, res in out.items():
        p_h = holm[key]
        res.update({
            "p_holm": round(float(p_h), 6),
            "significant_holm_0_05": bool(p_h < 0.05),
            "significant_holm_0_01": bool(p_h < 0.01),
        })
    return out


def summarize_cv_folds(fold_metrics_list: list[dict], best_epochs: list[int]) -> dict:
    """สรุปค่าเฉลี่ย (`mean`), ส่วนเบี่ยงเบนมาตรฐาน (`std, ddof=1`) และ 95% Student-t CI ข้าม K Folds พร้อมคำนวณ `refit_epochs`

    หน้าที่หลัก (Purpose):
        รวมผลประเมินของโมเดล 1 ตัวจากทั้ง K folds สำหรับเมตริกหลัก 11 ตัว (Accuracy, F1, Macro-F1, MCC, ROC-AUC,
        PR-AUC, FAR, Specificity, Balanced Accuracy, ECE-15, Brier Score) โดยคำนวณช่วงเชื่อมั่นแม่นตรง
        `mean ± t_{0.975, K-1} * std / sqrt(K)` และคำนวณ `refit_epochs = round(median(best_epochs))`
        เพื่อนำไปใช้เป็นจำนวนรอบเทรนตอน Refit บน dev pool เต็มโดยไม่แอบดูชุด Test

    พารามิเตอร์ (Inputs):
        fold_metrics_list (list[dict]): รายการพจนานุกรม `val_metrics` ของทั้ง K folds
        best_epochs (list[int]): รายการหมายเลข epoch ที่ได้ `val_f1` ดีที่สุดของแต่ละ fold

    ค่าที่คืนกลับ (Returns):
        dict: สรุปค่าสถิติ CV ครบทุกเมตริก พร้อม `best_epochs`, `median_best_epoch` และ `refit_epochs`
    """
    k = len(fold_metrics_list)
    t_crit = student_t_critical(0.05, df=k - 1) if k >= 2 else 0.0
    metric_keys = (
        "accuracy", "f1", "macro_f1", "mcc", "roc_auc", "pr_auc",
        "false_alarm_rate", "specificity", "balanced_accuracy", "ece_15", "brier_score",
    )
    summary: dict = {"n_folds": int(k), "t_crit_95": round(float(t_crit), 4)}
    for mk in metric_keys:
        vals = np.array([float(fm[mk]) for fm in fold_metrics_list], dtype=np.float64)
        mean_v = float(np.mean(vals)) if k > 0 else 0.0
        std_v = float(np.std(vals, ddof=1)) if k >= 2 else 0.0
        half = t_crit * std_v / math.sqrt(k) if k >= 2 else 0.0
        summary[mk] = {
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "ci_95": [round(mean_v - half, 4), round(mean_v + half, 4)],
            "per_fold": [round(float(v), 4) for v in vals],
        }
    summary["far"] = dict(summary["false_alarm_rate"])  # ชื่อสั้นอ้างอิงตรงกับตาราง IEEE
    # ใช้ค่ามัธยฐาน (Median) ของ best_epochs ข้ามทุก fold เพื่อกัน outlier แล้วปัดเป็นจำนวนเต็มสำหรับขั้นตอน Refit
    med_ep = float(np.median(best_epochs)) if best_epochs else 1.0
    summary["best_epochs"] = [int(e) for e in best_epochs]
    summary["median_best_epoch"] = round(med_ep, 2)
    summary["refit_epochs"] = max(1, int(round(med_ep)))
    return summary


def _summarize_bootstrap(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, index_iter, n_resamples: int, seed: int, extra: dict | None = None
) -> dict:
    """คำนวณช่วงความเชื่อมั่นแบบ Percentile 95% CI (`[2.5%, 97.5%]`) ของ 5 เมตริกหลักจากตัวสร้างดัชนี Bootstrap

    หน้าที่หลัก (Purpose):
        แกนคำนวณร่วมของทั้ง Frame-Level IID Bootstrap และ Video-Level Block Bootstrap โดยรับตัวสร้างลำดับดัชนี
        `index_iter` (จำนวน `B=1000` รอบ) แล้วคำนวณการกระจายของ Accuracy, F1 (Binary F1 หรือ Macro-F1),
        ROC-AUC, FAR และ MCC พร้อมป้องกันกรณีรอบสุ่มบางรอบมีเพียงคลาสเดียว

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริง
        y_pred (np.ndarray): ป้ายคลาสที่โมเดลทำนาย
        y_prob (np.ndarray): เมทริกซ์ความน่าจะเป็น Softmax
        index_iter: Iterator ที่คืนอาร์เรย์ดัชนีสุ่มแต่ละรอบของ Bootstrap
        n_resamples (int): จำนวนรอบสุ่มซ้ำ `B` (ค่าเริ่มต้น 1000)
        seed (int): ค่า seed ที่ใช้สุ่ม
        extra (dict | None): ฟิลด์เพิ่มเติม เช่น `{"n_blocks": nb}` สำหรับ Block Bootstrap

    ค่าที่คืนกลับ (Returns):
        dict: ช่วง 95% CI (`[lo, hi]`) ของ `accuracy`, `f1`, `roc_auc`, `false_alarm_rate`, `mcc`
    """
    is_bin = y_prob.shape[1] == 2
    yt_bin, yp_bin, yp_acc = (y_true > 0).astype(int), (y_pred > 0).astype(int), 1.0 - y_prob[:, 0]
    accs, f1s, aucs, fars, mccs = [], [], [], [], []
    for idx in index_iter:
        yt, yp, ytb, ypb, ypa = y_true[idx], y_pred[idx], yt_bin[idx], yp_bin[idx], yp_acc[idx]
        accs.append(float(np.mean(yt == yp)))
        f1s.append(float(f1_score(yt, yp, pos_label=1, zero_division=0) if is_bin else f1_score(yt, yp, average="macro", zero_division=0)))
        if np.any(ytb == 0) and np.any(ytb == 1):
            aucs.append(float(roc_auc_score(ytb, ypa)))
        nm = yt == 0
        if np.any(nm):
            fars.append(float(np.mean(ypb[nm] == 1)))
        if len(np.unique(yt)) > 1:
            mccs.append(float(matthews_corrcoef(yt, yp)) if len(np.unique(yp)) > 1 else 0.0)
    ci = lambda vs: [round(float(x), 4) for x in np.percentile(vs, [2.5, 97.5])] if vs else [0.0, 0.0]
    return {
        "n_resamples": int(n_resamples), **(extra or {}), "seed": int(seed),
        "accuracy": ci(accs), "f1": ci(f1s), "roc_auc": ci(aucs), "false_alarm_rate": ci(fars), "mcc": ci(mccs),
    }


def compute_bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float | None = None, n_resamples: int = BOOTSTRAP_SAMPLES, seed: int = SEED
) -> dict:
    """คำนวณ Frame-Level IID Bootstrap 95% CI (สุ่มระดับเฟรมแบบใส่คืน `B=1000`, `seed=42`)

    หน้าที่หลัก (Purpose):
        ประเมินความไม่แน่นอนของเมตริกบนชุด Test โดยสมมติว่าแต่ละเฟรมเป็นอิสระต่อกัน (IID)
        เหมาะสำหรับรายงานเทียบคู่กับ Block Bootstrap CI เพื่อให้เห็นทั้งความแปรปรวนระดับเฟรมและระดับวิดีโอ

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริงชุด Test
        y_prob (np.ndarray): เมทริกซ์ความน่าจะเป็นชุด Test
        threshold (float | None): เกณฑ์ความมั่นใจ (ใช้เฉพาะ 2 คลาส; 4 คลาสบังคับ `None` = Pure Argmax)
        n_resamples (int): จำนวนรอบสุ่มซ้ำ (ค่าเริ่มต้น 1000)
        seed (int): ค่า random seed (ค่าเริ่มต้น 42)

    ค่าที่คืนกลับ (Returns):
        dict: ช่วง 95% CI ระดับเฟรมของ 5 เมตริกหลัก
    """
    n = len(y_true)
    if n == 0:
        return {"n_resamples": int(n_resamples), "seed": int(seed), "accuracy": [0.0, 0.0], "f1": [0.0, 0.0], "roc_auc": [0.0, 0.0], "false_alarm_rate": [0.0, 0.0], "mcc": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    eff_thr = threshold if y_prob.shape[1] == 2 else None
    y_pred = predict_from_probs(y_prob, threshold=eff_thr)
    return _summarize_bootstrap(y_true, y_pred, y_prob, (rng.integers(0, n, size=n) for _ in range(n_resamples)), n_resamples, seed)


def compute_block_bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, group_ids: list[str] | np.ndarray,
    threshold: float | None = None, n_resamples: int = BOOTSTRAP_SAMPLES, seed: int = SEED,
) -> dict:
    """คำนวณ Cluster/Video-Level Block Bootstrap 95% CI (สุ่มระดับ `video_id` ทั้งบล็อก `B=1000`, `seed=42`)

    หน้าที่หลัก (Purpose):
        เนื่องจากเฟรมจากคลิป CCTV เดียวกันมีสหสัมพันธ์ทางเวลาสูง (Temporal Autocorrelation) การสุ่มระดับเฟรมแบบ IID
        มักทำให้ช่วงความเชื่อมั่นแคบเกินจริง (Underestimate Variance) วิธี **Cluster/Block Bootstrap** จึงจัดเฟรมทั้งหมด
        ของแต่ละ `video_id` เป็น 1 บล็อก แล้วสุ่มบล็อกแบบใส่คืนจำนวน `nb` บล็อกเท่าเดิมในแต่ละรอบ
        จึงให้ช่วงความเชื่อมั่น 95% CI ที่เที่ยงตรงและรัดกุมตามหลักสถิติวิดีโอมากกว่า

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริงชุด Test
        y_prob (np.ndarray): เมทริกซ์ความน่าจะเป็นชุด Test
        group_ids (list[str] | np.ndarray): รายการ `video_id` ของแต่ละตัวอย่างในชุด Test
        threshold (float | None): เกณฑ์ความมั่นใจ (ใช้เฉพาะ 2 คลาส)
        n_resamples (int): จำนวนรอบสุ่มซ้ำ (ค่าเริ่มต้น 1000)
        seed (int): ค่า random seed (ค่าเริ่มต้น 42)

    ค่าที่คืนกลับ (Returns):
        dict: ช่วง 95% CI ระดับบล็อกวิดีโอพร้อมจำนวนบล็อก `n_blocks`
    """
    n = len(y_true)
    if n == 0 or len(group_ids) != n:
        return {"n_resamples": int(n_resamples), "n_blocks": 0, "seed": int(seed), "accuracy": [0.0, 0.0], "f1": [0.0, 0.0], "roc_auc": [0.0, 0.0], "false_alarm_rate": [0.0, 0.0], "mcc": [0.0, 0.0]}
    # จัดกลุ่มดัชนีเฟรมตาม video_id (เรียงคีย์เพื่อความกำหนดแน่นอน)
    by_grp: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(group_ids):
        by_grp[str(g)].append(i)
    blocks = [np.asarray(idxs, dtype=np.int64) for _, idxs in sorted(by_grp.items())]
    nb, rng = len(blocks), np.random.default_rng(seed)
    eff_thr = threshold if y_prob.shape[1] == 2 else None
    y_pred = predict_from_probs(y_prob, threshold=eff_thr)
    # สุ่มเลือก nb บล็อกแบบใส่คืนแล้วต่อดัชนีของทุกเฟรมในบล็อกที่เลือกเป็นชุดทดสอบจำลอง
    gen = (np.concatenate([blocks[k] for k in rng.integers(0, nb, size=nb)]) for _ in range(n_resamples))
    return _summarize_bootstrap(y_true, y_pred, y_prob, gen, n_resamples, seed, extra={"n_blocks": int(nb)})


def _exact_mcnemar_raw(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[int, int, int, float]:
    """คำนวณคู่ทำนายต่างกัน `(n10, n01, n_disc)` และค่า Exact Two-Sided Binomial McNemar p-value แบบไม่ปัดเศษ

    หน้าที่หลัก (Purpose):
        ทดสอบว่าโมเดล A และ B มีอัตราความผิดพลาดแตกต่างกันอย่างมีนัยสำคัญหรือไม่บนตัวอย่างชุดเดียวกัน:
          - `n10`: จำนวนตัวอย่างที่ A ทายถูก แต่ B ทายผิด
          - `n01`: จำนวนตัวอย่างที่ A ทายผิด แต่ B ทายถูก
          - ภายใต้สมมติฐานว่าง `H0` (`n10 ~ Binomial(n_disc, p=0.5)`) คำนวณ Exact Two-Sided p-value = `2 * P(X <= min(n10, n01))`
          - เมื่อ `n_disc <= 1000` คำนวณตรงด้วย `math.comb / 2^n` (Exact integer arithmetic)
          - เมื่อ `n_disc > 1000` สลับไปคำนวณใน log-space ด้วย `math.lgamma` + Log-Sum-Exp เพื่อป้องกัน float overflow

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริง
        pred_a (np.ndarray): คำทำนายของโมเดล A
        pred_b (np.ndarray): คำทำนายของโมเดล B

    ค่าที่คืนกลับ (Returns):
        tuple[int, int, int, float]: `(n10, n01, n_disc, raw_two_sided_p_value)`
    """
    ca, cb = (pred_a == y_true), (pred_b == y_true)
    n10, n01 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n_disc = n10 + n01
    if n_disc == 0:
        return n10, n01, n_disc, 1.0
    k = min(n10, n01)
    if n_disc <= 1000:
        # ใช้จำนวนเต็มแม่นตรงของ Python (Arbitrary-Precision) เมื่อ n_disc <= 1000
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / float(1 << n_disc)
    else:
        # ใช้ log-gamma + Log-Sum-Exp trick เพื่อป้องกัน Overflow เมื่อ n_disc ใหญ่มาก
        lh = -n_disc * math.log(2.0)
        lt = [math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + lh for i in range(k + 1)]
        ml = max(lt)
        tail = math.exp(ml) * sum(math.exp(t - ml) for t in lt)
    return n10, n01, n_disc, float(min(1.0, 2.0 * tail))


def exact_mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """ทดสอบความแตกต่างเชิงสถิติแบบจับคู่ Exact Two-Sided McNemar's Test สำหรับโมเดล 1 คู่

    หน้าที่หลัก (Purpose):
        ตัวห่อหุ้มของ `_exact_mcnemar_raw()` ที่จัดรูปแบบผลลัพธ์เป็นพจนานุกรมพร้อมปัดเศษ `p_value` 6 ตำแหน่ง
        และธง `significant_005`

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริง
        pred_a (np.ndarray): คำทำนายของโมเดล A
        pred_b (np.ndarray): คำทำนายของโมเดล B

    ค่าที่คืนกลับ (Returns):
        dict: `{"n10", "n01", "discordant", "p_value", "significant_005"}`
    """
    n10, n01, n_disc, p_val = _exact_mcnemar_raw(y_true, pred_a, pred_b)
    return {"n10": n10, "n01": n01, "discordant": n_disc, "p_value": round(p_val, 6), "significant_005": bool(p_val < 0.05)}


def compute_pairwise_mcnemar(saved_preds: dict, model_names: tuple[str, ...] = ALL_MODELS) -> dict:
    """คำนวณ Exact McNemar's Test ครบทุกคู่โมเดล พร้อมปรับค่า Holm-Bonferroni บนค่า p ดิบที่ไม่ปัดเศษ

    หน้าที่หลัก (Purpose):
        เปรียบเทียบคำทำนายแบบจับคู่ (Paired Test) ครบทุกคู่ใน `model_names` (ใช้ทั้งกับชุด OOF และ Held-Out Test)
        โดยกรณีงานหลายคลาส (`max(y_true) > 1`) จะทดสอบเพิ่มเติมในมุม **Binary Gate** (แยกปกติ vs อุบัติเหตุทุกประเภทรวมกัน)
        พร้อมปรับแก้ความผิดพลาดหลายคู่ด้วย `_holm_bonferroni` ทั้ง 2 มิติ (`p_holm` และ `binary_gate_p_holm`)

    พารามิเตอร์ (Inputs):
        saved_preds (dict): พจนานุกรมที่มี `"y_true"` และ `"pred_{m}"` หรือ `"prob_{m}"` ของแต่ละโมเดล
        model_names (tuple[str, ...]): รายชื่อโมเดลที่จะนำมาจับคู่ทดสอบ

    ค่าที่คืนกลับ (Returns):
        dict: ผลทดสอบ McNemar + Holm-Bonferroni ของทุกคู่ `"{ma}_vs_{mb}"`
    """
    y_true = np.asarray(saved_preds["y_true"]) if "y_true" in saved_preds else np.array([])
    if y_true.size == 0:
        return {}
    # ใช้คำทำนายที่บันทึกไว้ (pred_{m} ซึ่งรวม threshold แล้วสำหรับ 2 คลาส) หรือ fallback เป็น argmax ของ prob_{m}
    preds = {}
    for m in model_names:
        if f"pred_{m}" in saved_preds and len(saved_preds[f"pred_{m}"]) == len(y_true):
            preds[m] = np.asarray(saved_preds[f"pred_{m}"])
        elif f"prob_{m}" in saved_preds and len(saved_preds[f"prob_{m}"]) == len(y_true):
            preds[m] = np.argmax(np.asarray(saved_preds[f"prob_{m}"]), axis=1)
    avail, out, raw_main, raw_bin = [m for m in model_names if m in preds], {}, {}, {}
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            ma, mb = avail[i], avail[j]
            key = f"{ma}_vs_{mb}"
            n10, n01, n_disc, p_raw = _exact_mcnemar_raw(y_true, preds[ma], preds[mb])
            res = {"n10": n10, "n01": n01, "discordant": n_disc, "p_value": round(p_raw, 6), "significant_005": bool(p_raw < 0.05)}
            raw_main[key] = p_raw
            # กรณีงาน 4 คลาส ทดสอบเพิ่มเฉพาะมิติแยก "ปกติ vs อุบัติเหตุ" (Binary Gate)
            if np.max(y_true) > 1:
                _, _, _, pb_raw = _exact_mcnemar_raw((y_true > 0).astype(int), (preds[ma] > 0).astype(int), (preds[mb] > 0).astype(int))
                res["binary_gate_p_value"] = round(pb_raw, 6)
                raw_bin[key] = pb_raw
            out[key] = res
    # ปรับ p-value ด้วย Holm-Bonferroni ทั้งชุดหลักและชุด Binary Gate
    holm_main = _holm_bonferroni(raw_main)
    holm_bin = _holm_bonferroni(raw_bin)
    for k, res in out.items():
        p_h = holm_main[k]
        res.update({"p_holm": round(p_h, 6), "significant_holm_0_05": bool(p_h < 0.05), "significant_holm_0_01": bool(p_h < 0.01)})
        if k in holm_bin:
            res["binary_gate_p_holm"] = round(holm_bin[k], 6)
    return out


# ==============================================================================
# ส่วนที่ 8: การคำนวณเมตริกมาตรฐาน IEEE และการประเมินผ่าน DataLoader
# ==============================================================================

def _group_metrics(vt: np.ndarray, vp: np.ndarray, nc: int, class_names: list[str]) -> dict:
    """สรุปเมตริกระดับกลุ่มคลิปวิดีโอหรือเซกเมนต์ (รวมการยุบ 3 คลาส: Normal / Rear-End / Lateral สำหรับ 4 คลาส)

    หน้าที่หลัก (Purpose):
        คำนวณ Accuracy, Macro-F1 และ Confusion Matrix สำหรับการประเมินระดับวิดีโอ (`video_level`) และเซกเมนต์
        (`segment_level`) และหากเป็นงาน 4 คลาส (`0_normal`, `1_rear_end`, `2_t_bone`, `3_sideswipe`) จะคำนวณเมตริก
        **Grouped 3-Class** โดยรวม `2_t_bone` กับ `3_sideswipe` เป็นกลุ่มชนด้านข้าง (`Lateral`) เพื่อใช้วิเคราะห์ความสับสน
        เชิงกายภาพระหว่างการชนข้างกลางลำกับเฉี่ยวชนด้านข้างในเล่ม IS

    พารามิเตอร์ (Inputs):
        vt (np.ndarray): ป้ายคลาสจริงระดับคลิป/เซกเมนต์
        vp (np.ndarray): ป้ายคลาสทำนายระดับคลิป/เซกเมนต์ (จากค่าเฉลี่ยความน่าจะเป็นทุกเฟรมในคลิป)
        nc (int): จำนวนคลาสทั้งหมด
        class_names (list[str]): รายชื่อคลาสทั้งหมด

    ค่าที่คืนกลับ (Returns):
        dict: พจนานุกรม `accuracy`, `macro_f1`, `confusion_matrix` (และฟิลด์ `grouped_3cls_*` เมื่อเป็น 4 คลาส)
    """
    out = {
        "accuracy": round(float(accuracy_score(vt, vp)), 4),
        "macro_f1": round(float(f1_score(vt, vp, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(vt, vp, labels=list(range(nc))).tolist(),
    }
    if nc == 4 and "2_t_bone" in class_names and "3_sideswipe" in class_names:
        # ยุบคลาส 3 (sideswipe) รวมเข้ากับคลาส 2 (t_bone) เป็นกลุ่ม Lateral (ชนด้านข้าง)
        vt3, vp3 = np.where(vt == 3, 2, vt), np.where(vp == 3, 2, vp)
        out.update({
            "grouped_3cls_acc": round(float(accuracy_score(vt3, vp3)), 4),
            "grouped_3cls_macro_f1": round(float(f1_score(vt3, vp3, average="macro", zero_division=0)), 4),
            "grouped_3cls_cm": confusion_matrix(vt3, vp3, labels=[0, 1, 2]).tolist(),
        })
    return out


def _compute_metrics_from_probs(
    y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], threshold: float | None = None,
    sample_paths: list[tuple[str, int]] | None = None, sample_to_vid: dict[str, str] | None = None, infer_ms: float = 0.0,
) -> dict:
    """คำนวณชุดเมตริกประเมินผลมาตรฐาน IEEE ครบชุดจาก `(y_true, y_prob)`

    หน้าที่หลัก (Purpose):
        เป็นฟังก์ชันกลางที่ใช้ร่วมกันทั้งใน `evaluate_loader()` (ประเมิน Val/Test/Fold) และ Pooled OOF
        เพื่อให้ทุกขั้นตอนคำนวณเมตริกด้วยนิยามเดียวกัน 100%:
          - กฎการตัดสินใจ: ใช้ `threshold` เฉพาะงาน 2 คลาส ส่วน >2 คลาสบังคับ `eff_thr = None` (Pure Argmax)
          - เมตริกจำแนกหลัก: Accuracy, Precision, Recall, F1 (`pos_label=1` สำหรับ 2 คลาส / `macro` สำหรับ 4 คลาส),
            Macro-F1, Weighted-F1, MCC, Balanced Accuracy, Specificity (Macro OvR สำหรับ >2 คลาส)
          - เมตริกความน่าเชื่อถือของความน่าจะเป็น (Calibration): `ECE-15` และ `Brier Score`
          - เมตริกตรวจจับอุบัติเหตุแบบ Binary Gate: `binary_acc`, `binary_f1`, `ROC-AUC`, `PR-AUC`, `False Alarm Rate (FAR)`
          - **Conditional Subtype** (เฉพาะ 4 คลาส): วัดความแม่นยำในการแยกประเภทการชน 3 คลาสเฉพาะเฟรมที่เป็นอุบัติเหตุจริง
            (`y_true > 0`) ตรงกับบทบาทของ Stage 2B ใน `detect.py` พร้อมมุมมอง `rear_vs_lateral`
          - **Video-Level & Segment-Level**: เฉลี่ยความน่าจะเป็นทุกเฟรมใน `video_id` เดียวกัน (และระดับเซกเมนต์ `(vid, cls)`)
            เพื่อสะท้อนประสิทธิภาพจริงเมื่อใช้งานกับสตรีมวิดีโอ CCTV ต่อเนื่อง

    พารามิเตอร์ (Inputs):
        y_true (np.ndarray): ป้ายคลาสจริง
        y_prob (np.ndarray): เมทริกซ์ความน่าจะเป็น Softmax ขนาด `(N, C)`
        class_names (list[str]): รายชื่อคลาสทั้งหมด
        threshold (float | None): เกณฑ์ความมั่นใจ (ใช้เฉพาะ 2 คลาส)
        sample_paths (list[tuple[str, int]] | None): รายการ `(path, label)` สำหรับจัดกลุ่มระดับคลิป/เซกเมนต์
        sample_to_vid (dict[str, str] | None): ตารางแมปชื่อไฟล์ -> `video_id` จริง
        infer_ms (float): เวลา inference เฉลี่ยต่อภาพ (มิลลิวินาที)

    ค่าที่คืนกลับ (Returns):
        dict: พจนานุกรมเมตริกฉบับเต็มครบทุกมิติตามมาตรฐานงานวิจัย IEEE
    """
    nc = len(class_names)
    eff_thr = threshold if nc == 2 else None  # ใช้ threshold เฉพาะ 2 คลาส ส่วน >2 คลาสใช้ pure argmax เสมอ
    y_pred = predict_from_probs(y_prob, threshold=eff_thr)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(nc)))
    # แปลงเป็นมุมมอง Binary (ปกติ=0 vs อุบัติเหตุทุกประเภท=1) สำหรับคำนวณ FAR, ROC-AUC, PR-AUC
    yt_bin, yp_acc, yp_bin = (y_true > 0).astype(int), 1.0 - y_prob[:, 0], (y_pred > 0).astype(int)
    nm = y_true == 0
    far = float(np.mean(yp_bin[nm] == 1)) if np.any(nm) else 0.0

    # คำนวณ MCC, Balanced Accuracy, Specificity และ Calibration (ECE-15, Brier Score)
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float(accuracy_score(y_true, y_pred))
    if nc == 2:
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        ece_15 = _compute_ece(yp_acc, yt_bin.astype(np.float64), n_bins=15)
        brier_score = float(np.mean((yp_acc - yt_bin.astype(np.float64)) ** 2))
    else:
        # สำหรับงานหลายคลาส คำนวณ Specificity แบบ One-vs-Rest (OvR) แล้วเฉลี่ย (Macro) และ Multi-class Brier Score
        total = int(cm.sum())
        specs = []
        for c in range(nc):
            tp_c, fp_c, fn_c = int(cm[c, c]), int(cm[:, c].sum() - cm[c, c]), int(cm[c, :].sum() - cm[c, c])
            tn_c = total - tp_c - fp_c - fn_c
            specs.append(float(tn_c / (tn_c + fp_c)) if (tn_c + fp_c) > 0 else 0.0)
        specificity = float(np.mean(specs))
        ece_15 = _compute_ece(y_prob[np.arange(len(y_true)), y_pred], (y_pred == y_true).astype(np.float64), n_bins=15)
        brier_score = float(np.mean(np.sum((y_prob - np.eye(nc, dtype=np.float64)[y_true]) ** 2, axis=1)))

    # สรุป Precision / Recall / F1 และจำนวนตัวอย่าง (support) รายคลาส
    avg_kw = {"pos_label": 1} if nc == 2 else {"average": "macro"}
    p_cls = precision_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    r_cls = recall_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    f_cls = f1_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    per_class = {
        c: {"precision": round(float(p_cls[i]), 4), "recall": round(float(r_cls[i]), 4), "f1": round(float(f_cls[i]), 4), "support": int(np.sum(y_true == i))}
        for i, c in enumerate(class_names)
    }

    # เมตริกเฉพาะ 3 ประเภทการชน (Conditional Subtype: y_true > 0) ตรงกับบทบาท Stage 2B ใน detect.py
    # ที่รับภาพเฉพาะกรณีที่ Stage 1+2A ยืนยันว่าเป็นอุบัติเหตุแล้ว จึงทำ argmax เฉพาะคลาส 1..3
    conditional_subtype = None
    if nc > 2 and np.any(y_true > 0):
        m_pos = y_true > 0
        yt_sub, yp_sub = y_true[m_pos], 1 + np.argmax(y_prob[m_pos, 1:], axis=1)
        sub_labels = list(range(1, nc))
        ps = precision_score(yt_sub, yp_sub, labels=sub_labels, average=None, zero_division=0)
        rs = recall_score(yt_sub, yp_sub, labels=sub_labels, average=None, zero_division=0)
        fs = f1_score(yt_sub, yp_sub, labels=sub_labels, average=None, zero_division=0)
        conditional_subtype = {
            "n_samples": int(np.sum(m_pos)),
            "accuracy": round(float(accuracy_score(yt_sub, yp_sub)), 4),
            "macro_f1": round(float(f1_score(yt_sub, yp_sub, labels=sub_labels, average="macro", zero_division=0)), 4),
            "per_class": {
                class_names[lbl]: {"precision": round(float(ps[k]), 4), "recall": round(float(rs[k]), 4), "f1": round(float(fs[k]), 4), "support": int(np.sum(yt_sub == lbl))}
                for k, lbl in enumerate(sub_labels)
            },
            "confusion_matrix": confusion_matrix(yt_sub, yp_sub, labels=sub_labels).tolist(),
        }
        if nc == 4 and "2_t_bone" in class_names and "3_sideswipe" in class_names:
            # ประเมินมุมมอง 2 กลุ่มใหญ่: ชนท้าย (Rear-End=1) vs ชนด้านข้าง (Lateral=T-Bone+Sideswipe -> 2)
            yt_rl, yp_rl = np.where(yt_sub == 3, 2, yt_sub), np.where(yp_sub == 3, 2, yp_sub)
            conditional_subtype.update({
                "rear_vs_lateral_acc": round(float(accuracy_score(yt_rl, yp_rl)), 4),
                "rear_vs_lateral_macro_f1": round(float(f1_score(yt_rl, yp_rl, labels=[1, 2], average="macro", zero_division=0)), 4),
            })

    # ผลระดับวิดีโอจริง (จัดกลุ่มตาม true video_id) พร้อมระดับเซกเมนต์ (vid, cls) และ tie-break เชิงกำหนดแน่นอน
    video_level = {}
    if sample_paths is not None and len(sample_paths) == len(y_true):
        s2v = sample_to_vid or {}
        by_clip: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
        by_seg: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        for (spath, yt), pr in zip(sample_paths, y_prob):
            vid = _resolve_video_id(spath, s2v)
            by_clip[vid].append((int(yt), pr))
            by_seg[(vid, int(yt))].append(pr)

        def _clip_label(rows: list[tuple[int, np.ndarray]]) -> int:
            """กำหนดป้ายคลาสจริงของคลิป: หากคลิปมีเฟรมอุบัติเหตุให้เลือกประเภทการชนที่พบมากสุด (tie-break คลาสเล็กสุด) มิฉะนั้นคือ 0"""
            cnt = Counter(y for y, _ in rows if y > 0)
            return min(cnt, key=lambda c: (-cnt[c], c)) if cnt else 0

        # เฉลี่ยความน่าจะเป็นทุกเฟรมในคลิป (Soft Voting / Probability Averaging) แล้วค่อยตัดสินใจ
        vt_clip = np.array([_clip_label(rows) for rows in by_clip.values()])
        vp_clip = predict_from_probs(np.array([np.mean([pr for _, pr in rows], axis=0) for rows in by_clip.values()]), threshold=eff_thr)
        vt_seg = np.array([k[1] for k in by_seg])
        vp_seg = predict_from_probs(np.array([np.mean(v, axis=0) for v in by_seg.values()]), threshold=eff_thr)
        video_level = {
            "n_clips": int(len(vt_clip)), **_group_metrics(vt_clip, vp_clip, nc, class_names),
            "segment_level": {"n_segments": int(len(vt_seg)), **_group_metrics(vt_seg, vp_seg, nc, class_names)},
        }

    # ประกอบพจนานุกรมเมตริกฉบับสมบูรณ์พร้อมคำนวณ FPS จากเวลา inference เฉลี่ยต่อเฟรม
    has_both = len(np.unique(yt_bin)) > 1
    safe_ms = float(infer_ms) if (math.isfinite(infer_ms) and infer_ms > 0.0) else 0.0
    out_metrics = {
        "n_samples": int(len(y_true)), "classes": list(class_names),
        "threshold_used": round(float(eff_thr), 4) if eff_thr is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0, **avg_kw)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0, **avg_kw)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0, **avg_kw)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "mcc": round(mcc, 4), "specificity": round(specificity, 4), "balanced_accuracy": round(bal_acc, 4),
        "ece_15": round(ece_15, 4), "brier_score": round(brier_score, 4),
        "binary_acc": round(float(accuracy_score(yt_bin, yp_bin)), 4),
        "binary_f1": round(float(f1_score(yt_bin, yp_bin, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yt_bin, yp_acc)) if has_both else 0.0, 4),
        "pr_auc": round(float(average_precision_score(yt_bin, yp_acc)) if has_both else 0.0, 4),
        "false_alarm_rate": round(far, 4), "inference_ms": round(safe_ms, 2),
        "fps": round(1000.0 / safe_ms, 1) if safe_ms > 0.0 else 0.0, "per_class": per_class,
        "confusion_matrix": cm.tolist(), "video_level": video_level,
    }
    if conditional_subtype is not None:
        out_metrics["conditional_subtype"] = conditional_subtype
    return out_metrics


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: str, class_names: list[str],
    threshold: float | None = None, sample_to_vid: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """รัน Inference โมเดลบน `DataLoader` (ปิด gradient ด้วย `@torch.no_grad()`) พร้อมจับเวลา GPU แม่นยำ

    หน้าที่หลัก (Purpose):
        สลับโมเดลเป็น `model.eval()` แล้ววนอ่านทุก batch เพื่อเก็บ `softmax(logits)` และจับเวลาประมวลผลจริง
        โดยสั่ง `torch.mps.synchronize()` / `torch.cuda.synchronize()` หลัง forward pass ทุก batch
        เพราะการรัน GPU เป็นแบบ Asynchronous หากไม่ซิงโครไนซ์เวลาที่จับได้จะเร็วหลอก (วัดแค่เวลาส่งคิว)
        จากนั้นส่ง `(y_true, y_prob)` ไปคำนวณเมตริกครบชุดใน `_compute_metrics_from_probs()`

    พารามิเตอร์ (Inputs):
        model (nn.Module): โมเดล PyTorch ที่โหลดบน `device` แล้ว
        loader (DataLoader): DataLoader ของชุดประเมิน (ต้อง `shuffle=False` เพื่อให้ตรงกับ `sample_paths`)
        device (str): อุปกรณ์ประมวลผล (`"cuda"`, `"mps"`, `"cpu"`)
        class_names (list[str]): รายชื่อคลาสทั้งหมด
        threshold (float | None): เกณฑ์ความมั่นใจ (ใช้เฉพาะ 2 คลาส)
        sample_to_vid (dict[str, str] | None): ตารางแมปชื่อไฟล์ -> `video_id`

    ค่าที่คืนกลับ (Returns):
        tuple[np.ndarray, np.ndarray, dict]: `(y_true, y_prob_matrix, metrics_dict)`
    """
    model.eval()
    all_labels, all_probs, infer_sec = [], [], 0.0
    for images, labels in loader:
        x = images.to(device)
        t0 = time.perf_counter()
        logits = model(x)
        # บังคับรอ GPU ทำงานเสร็จจริงก่อนหยุดนาฬิกา เพื่อให้ inference_ms และ FPS เที่ยงตรง
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        infer_sec += time.perf_counter() - t0
        all_labels.append(labels.numpy())
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not all_labels:
        raise ValueError("ชุดข้อมูลประเมินว่างเปล่า ไม่มีภาพให้ทดสอบ")

    y_true, y_prob = np.concatenate(all_labels), np.concatenate(all_probs, axis=0)
    ds = getattr(loader, "dataset", None)
    sample_paths = _extract_dataset_samples(ds)
    base_ds = ds.dataset if isinstance(ds, Subset) else ds
    s2v = sample_to_vid if sample_to_vid is not None else (_load_sample_to_vid(Path(base_ds.root).parent) if hasattr(base_ds, "root") else {})
    infer_ms = (infer_sec * 1000.0) / max(1, len(y_true))
    out_metrics = _compute_metrics_from_probs(y_true, y_prob, class_names, threshold=threshold, sample_paths=sample_paths, sample_to_vid=s2v, infer_ms=infer_ms)
    return y_true, y_prob, out_metrics


# ==============================================================================
# ส่วนที่ 9: ฟังก์ชันฐานการเทรน (Class Weights / Train Epoch) และโหมดเดี่ยว (Single-Split)
# ==============================================================================

def _inverse_freq_weights(targets: np.ndarray, nc: int, dev: str) -> torch.Tensor:
    """คำนวณน้ำหนักคลาสแบบ Inverse Frequency (`N / (C * count_c)`) จากชุดฝึกเท่านั้น เพื่อแก้ปัญหา Class Imbalance

    หน้าที่หลัก (Purpose):
        ในข้อมูลอุบัติเหตุจริง คลาสปกติ (`0_normal`) มักมีจำนวนมากกว่าคลาสการชนย่อย (เช่น `2_t_bone` หรือ `3_sideswipe`)
        การถ่วงน้ำหนัก Loss แบบผกผันกับความถี่ (`balanced` class weights) ช่วยให้โมเดลให้ความสำคัญคลาสที่มีตัวอย่างน้อย
        เท่าเทียมกับคลาสใหญ่ และต้องคำนวณเฉพาะจาก `targets` ของชุดฝึกในแต่ละ fold เพื่อไม่ให้ข้อมูลการกระจายของ Val/Test รั่วเข้ามา

    พารามิเตอร์ (Inputs):
        targets (np.ndarray): ป้ายคลาสจริงของชุดฝึกเท่านั้น
        nc (int): จำนวนคลาสทั้งหมด
        dev (str): อุปกรณ์ปลายทางของเทนเซอร์น้ำหนัก

    ค่าที่คืนกลับ (Returns):
        torch.Tensor: เทนเซอร์น้ำหนักขนาด `(nc,)` แบบ `float32` บน `dev` สำหรับส่งให้ `nn.CrossEntropyLoss(weight=...)`
    """
    cls_counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=nc).astype(np.float32)
    return torch.tensor(len(targets) / (nc * np.maximum(cls_counts, 1.0)), dtype=torch.float32, device=dev)


def _run_train_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, trainable: list[nn.Parameter], dev: str
) -> float:
    """รันการฝึกโครงข่าย 1 Epoch เต็ม พร้อม Frozen BatchNorm และ Gradient Clipping (`max_norm=1.0`)

    หน้าที่หลัก (Purpose):
        ขั้นตอนมาตรฐานในแต่ละรอบการเทรน:
          1) สลับโหมด `model.train()` แล้วเรียก `freeze_batchnorm(model)` ทันทีเพื่อปกป้องสถิติ ImageNet ของเลเยอร์ที่แช่แข็ง
          2) ล้าง gradient ด้วย `zero_grad(set_to_none=True)` (เร็วและประหยัด RAM กว่าเติมศูนย์)
          3) คำนวณ Loss (Weighted Cross-Entropy + Label Smoothing 0.05) และทำ Backpropagation
          4) ตัดทอนขนาด gradient ด้วย `clip_grad_norm_(..., max_norm=1.0)` ป้องกัน Exploding Gradients
             (สำคัญมากสำหรับสถาปัตยกรรมลึกอย่าง EfficientNet-B7 และ NASNet-A-Large)
          5) อัปเดตน้ำหนักด้วย AdamW และสะสม loss ถ่วงน้ำหนักตามขนาด batch จริง

    พารามิเตอร์ (Inputs):
        model (nn.Module): โมเดลที่กำลังเทรน
        loader (DataLoader): DataLoader ของชุดฝึก
        criterion (nn.Module): ฟังก์ชัน Loss (`CrossEntropyLoss`)
        optimizer (Optimizer): ตัวปรับค่าน้ำหนัก (`AdamW`)
        trainable (list[nn.Parameter]): รายการพารามิเตอร์ที่ปลดล็อก (`requires_grad=True`)
        dev (str): อุปกรณ์คำนวณ

    ค่าที่คืนกลับ (Returns):
        float: ค่าเฉลี่ย Training Loss ตลอด 1 epoch
    """
    model.train()
    freeze_batchnorm(model)
    total_loss, n_seen = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(dev), labels.to(dev)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        bs = len(labels)
        total_loss += float(loss.item()) * bs
        n_seen += bs
    return total_loss / max(1, n_seen)


def _resolve_models_dir(data_root: Path, models_dir: Path | None) -> Path:
    """เลือกโฟลเดอร์เก็บไฟล์ `.pt` โดยอัตโนมัติให้ตรงกับชุดข้อมูล (ป้องกันเซฟโมเดล 2 คลาสทับ 4 คลาส)

    หน้าที่หลัก (Purpose):
        หากผู้ใช้ไม่ได้ระบุ `--models-dir` จะเทียบพาธจริงหลัง `resolve()` เพื่อแยกเก็บ:
          - ชุด 4 คลาส (`data/cls_multiclass`) -> `models/multiclass/`
          - ชุด 2 คลาส (`data/cls_dataset`)    -> `models/`

    พารามิเตอร์ (Inputs):
        data_root (Path): โฟลเดอร์ชุดข้อมูลที่กำลังใช้งาน
        models_dir (Path | None): โฟลเดอร์ที่ผู้ใช้ระบุเอง (หรือ `None`)

    ค่าที่คืนกลับ (Returns):
        Path: พาธโฟลเดอร์เก็บ checkpoint `.pt`
    """
    if models_dir is not None:
        return Path(models_dir)
    return MULTICLASS_MODELS_DIR if data_root.resolve() == CLS_DIR.resolve() else MODELS_DIR


def eval_one_model(
    model_name: str, data_dir: Path | None = None, batch_size: int = 32, device: str | None = None,
    models_dir: Path | None = None, seed: int = SEED, limit_per_class: int = 0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """โหลดไฟล์ checkpoint `{model_name}_best.pt` มาประเมินผลบนชุด Held-Out Test พร้อมคำนวณ Bootstrap 95% CI

    หน้าที่หลัก (Purpose):
        รองรับโหมด `--eval-only` สำหรับวัดผลซ้ำหรือสร้างรายงานสถิติใหม่จากโมเดลที่เทรนไว้แล้ว โดย:
          1) โหลด checkpoint อย่างปลอดภัยด้วย `weights_only=True` และตรวจยืนยันว่ารายชื่อคลาสตรงกับชุดข้อมูล 100%
          2) โหลดเกณฑ์ `best_threshold` เฉพาะงาน 2 คลาส ส่วนงาน 4 คลาสบังคับใช้ `None` (Pure Argmax)
          3) ประเมินผลบนชุด `test/` แล้วคำนวณทั้ง Frame-Level IID Bootstrap CI และ Video-Level Block Bootstrap CI (B=1000)

    พารามิเตอร์ (Inputs):
        model_name (str): ชื่อคีย์โมเดลใน `ALL_MODELS`
        data_dir (Path | None): โฟลเดอร์ชุดข้อมูล (ค่าเริ่มต้น `CLS_DIR`)
        batch_size (int): ขนาด batch ระหว่างวัดผล (ค่าเริ่มต้น 32)
        device (str | None): อุปกรณ์ประมวลผล (`None` = เลือกอัตโนมัติ)
        models_dir (Path | None): โฟลเดอร์ไฟล์ `.pt` (`None` = เลือกอัตโนมัติตามชุดข้อมูล)
        seed (int): ค่า random seed สำหรับ Bootstrap (ค่าเริ่มต้น 42)
        limit_per_class (int): จำกัดจำนวนภาพต่อคลาสสำหรับ smoke test (`0` = ทั้งหมด)

    ค่าที่คืนกลับ (Returns):
        tuple[dict, np.ndarray, np.ndarray]: `(metrics_dict, y_true, y_prob)` ของชุด Test
    """
    dev = select_device(device)
    data_root = CLS_DIR if data_dir is None else Path(data_dir)
    m_dir = _resolve_models_dir(data_root, models_dir)
    ckpt_path = m_dir / f"{model_name}_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ checkpoint โมเดล: {ckpt_path}")

    # โหลดรายการภาพ Test และตรวจความสอดคล้องของคลาสกับไฟล์ checkpoint
    raw_test = datasets.ImageFolder(data_root / "test")
    test_samples = _subsample_per_class(list(raw_test.samples), len(raw_test.classes), limit_per_class)
    test_ds = IndexedImageDataset(test_samples, list(raw_test.classes), transform=get_transforms(model_name, False))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != list(test_ds.classes):
        raise ValueError(
            f"คลาสของ checkpoint ({list(ckpt['classes'])}) ไม่ตรงกับชุดข้อมูล ({test_ds.classes}) "
            f"— กรุณาระบุ --models-dir ให้ตรงชุดข้อมูล (models / models/multiclass)"
        )
    # 2 คลาสใช้ threshold ที่จูนไว้จาก Val/OOF; 4 คลาสบังคับ Pure Argmax (best_thr = None)
    is_binary = len(test_ds.classes) == 2
    best_thr = (float(ckpt["best_threshold"]) if ckpt.get("best_threshold") is not None else None) if is_binary else None
    s2v = _load_sample_to_vid(data_root)
    test_vids = [_resolve_video_id(spath, s2v) for spath, _ in test_ds.samples]

    # สร้างสถาปัตยกรรมเปล่า (pretrained=False) โหลด state_dict แล้วรันวัดผลบนชุด Test
    model = build_model(model_name, num_classes=len(test_ds.classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    try:
        y_true, y_prob, metrics = evaluate_loader(model, test_loader, dev, test_ds.classes, threshold=best_thr, sample_to_vid=s2v)
    finally:
        del model
        gc.collect()
        _clear_device_cache(dev)

    # เพิ่มข้อมูลอ้างอิง checkpoint และช่วงความเชื่อมั่น 95% CI ทั้งแบบ Frame-Level และ Video-Level Block Bootstrap
    metrics.update({
        "device": dev, "best_val_threshold": best_thr, "checkpoint": str(ckpt_path),
        **({"cv_mean_f1": round(float(ckpt["cv_mean_f1"]), 4)} if ckpt.get("cv_mean_f1") is not None else {}),
        **({"refit_epochs": int(ckpt["refit_epochs"])} if ckpt.get("refit_epochs") is not None else {}),
        "bootstrap_ci_95": compute_bootstrap_ci(y_true, y_prob, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
        "bootstrap_ci_95_block": compute_block_bootstrap_ci(y_true, y_prob, test_vids, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
    })
    thr_str = f"{best_thr:.2f}" if best_thr is not None else "argmax"
    print(f">>> [Eval] {MODEL_DISPLAY[model_name]} (thr={thr_str}): Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | MCC={metrics['mcc']:.4f} | AUC={metrics['roc_auc']:.4f} | FAR={metrics['false_alarm_rate']:.4f} | {metrics['fps']:.1f} FPS", flush=True)
    return metrics, y_true, y_prob


def train_one_model(
    model_name: str, data_dir: Path | None = None, epochs: int = 10, batch_size: int = 32, lr: float = 3e-4,
    device: str | None = None, models_dir: Path | None = None, seed: int = SEED, limit_per_class: int = 0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """เทรน 1 สถาปัตยกรรมแบบแบ่งเดี่ยว (`--cv-folds 0`: train 70% / val 15% / test 15%) พร้อมบันทึกโมเดลและวัดผลชุด Test

    หน้าที่หลัก (Purpose):
        ใช้สำหรับโหมดเปรียบเทียบแบบ Single Hold-Out Split (`--cv-folds 0`):
          1) ใช้ `Inverse-Frequency Class Weights` + `CrossEntropyLoss(label_smoothing=0.05)`
             (Label Smoothing 0.05 ช่วยลดความมั่นใจเกินจริง ปรับปรุง Calibration/ECE และป้องกัน Overfitting)
          2) ใช้ `AdamW(lr=3e-4, weight_decay=1e-2)` + `CosineAnnealingLR` เพื่อควบคุมตัวแปรเท่ากันทุกสถาปัตยกรรม
          3) คัดเลือก checkpoint จาก epoch ที่ได้ `val_f1` สูงสุด (ไม่แตะชุด Test)
          4) เฉพาะงาน 2 คลาส: จูน `best_threshold` บนชุด Val; งาน 4 คลาส: ใช้ Pure Argmax
          5) บันทึก `{model_name}_best.pt` แล้ววัดผลบนชุด Held-Out Test เพียงครั้งเดียวพร้อม Bootstrap 95% CI

    พารามิเตอร์ (Inputs):
        model_name (str): ชื่อคีย์โมเดลใน `ALL_MODELS`
        data_dir (Path | None): โฟลเดอร์ชุดข้อมูล (`train/`, `val/`, `test/`)
        epochs (int): จำนวนรอบการเทรน (ค่าเริ่มต้น 10)
        batch_size (int): ขนาด batch (ค่าเริ่มต้น 32 เท่ากันทุกโมเดลเพื่อควบคุมตัวแปร)
        lr (float): อัตราการเรียนรู้เริ่มต้นของ AdamW (ค่าเริ่มต้น `3e-4`)
        device (str | None): อุปกรณ์ประมวลผล (`None` = เลือกอัตโนมัติ)
        models_dir (Path | None): โฟลเดอร์ปลายทางสำหรับบันทึก `.pt`
        seed (int): ค่า random seed (ค่าเริ่มต้น 42)
        limit_per_class (int): จำกัดจำนวนภาพต่อคลาสสำหรับ smoke test (`0` = ทั้งหมด)

    ค่าที่คืนกลับ (Returns):
        tuple[dict, np.ndarray, np.ndarray]: `(test_metrics, y_true, y_prob)`
    """
    # ตรวจสอบไฮเปอร์พารามิเตอร์และตั้งค่าเริ่มต้น
    if epochs < 1 or batch_size < 1:
        raise ValueError("จำนวน epochs และ batch_size ต้องมากกว่าหรือเท่ากับ 1")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("ค่า learning rate (lr) ต้องเป็นจำนวนจริงที่มากกว่า 0")
    seed_everything(seed)
    dev = select_device(device)
    data_root = CLS_DIR if data_dir is None else Path(data_dir)
    m_dir = _resolve_models_dir(data_root, models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    s2v = _load_sample_to_vid(data_root)

    # โหลดชุด train/val/test ด้วย IndexedImageDataset เพื่อรองรับ --limit-per-class และ transform แยกชุด
    raw_tr = datasets.ImageFolder(data_root / "train")
    raw_va = datasets.ImageFolder(data_root / "val")
    raw_te = datasets.ImageFolder(data_root / "test")
    classes = list(raw_tr.classes)
    train_ds = IndexedImageDataset(_subsample_per_class(list(raw_tr.samples), len(classes), limit_per_class), classes, transform=get_transforms(model_name, True))
    val_ds = IndexedImageDataset(_subsample_per_class(list(raw_va.samples), len(classes), limit_per_class), classes, transform=get_transforms(model_name, False))
    test_ds = IndexedImageDataset(_subsample_per_class(list(raw_te.samples), len(classes), limit_per_class), classes, transform=get_transforms(model_name, False))
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError("ชุดข้อมูล train/val/test ต้องไม่ว่างเปล่า")

    # ตั้ง drop_last=True เฉพาะกรณีที่ batch สุดท้ายเหลือภาพเดียว (ป้องกัน BatchNorm ที่ปลดล็อกไว้ crash เมื่อ batch_size == 1)
    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=drop_last, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # เตรียมน้ำหนักคลาส, โมเดล, ฟังก์ชัน Loss (Label Smoothing 0.05), Optimizer (AdamW) และ Cosine LR Scheduler
    weight_tensor = _inverse_freq_weights(np.array(train_ds.targets), len(classes), dev)
    model = build_model(model_name, num_classes=len(classes), pretrained=True).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ckpt_path = m_dir / f"{model_name}_best.pt"

    # ลูปการเทรนหลัก: เก็บสำเนาน้ำหนักบน CPU จาก epoch ที่ได้ val_f1 สูงสุด
    best_val_f1, best_state, history, t_start = -1.0, None, [], time.perf_counter()
    print(f"\n=== เริ่มเทรน {MODEL_DISPLAY[model_name]} ({len(classes)} คลาส) | device={dev} | epochs={epochs} | batch={batch_size} ===", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = _run_train_epoch(model, train_loader, criterion, optimizer, trainable, dev)
        scheduler.step()
        _, _, vm = evaluate_loader(model, val_loader, dev, classes, sample_to_vid=s2v)
        history.append({"epoch": ep, "train_loss": round(train_loss, 4), "val_acc": vm["accuracy"], "val_f1": vm["f1"]})
        print(f"[{MODEL_DISPLAY[model_name]} Ep {ep}/{epochs} | {time.perf_counter() - t0:.0f}s] loss={train_loss:.4f} | val_acc={vm['accuracy']:.4f} | val_f1={vm['f1']:.4f}", flush=True)
        if math.isfinite(vm["f1"]) and vm["f1"] > best_val_f1:
            best_val_f1, best_state = vm["f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # คืนค่าน้ำหนักที่ดีที่สุดแล้วจูน threshold บน Val (เฉพาะ 2 คลาส) จากนั้นบันทึก checkpoint ลงดิสก์
    best_state = best_state or {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(dev)

    if len(classes) == 2:
        val_yt, val_yp, _ = evaluate_loader(model, val_loader, dev, classes, sample_to_vid=s2v)
        best_thr, val_bin_f1 = tune_best_threshold(val_yt, val_yp)
    else:
        best_thr, val_bin_f1 = None, None
    torch.save(
        {
            "model_name": str(model_name), "classes": list(classes),
            "best_threshold": float(best_thr) if best_thr is not None else None,
            "val_f1": float(best_val_f1),
            "val_bin_f1": float(val_bin_f1) if val_bin_f1 is not None else None,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    # ประเมินผลบนชุด Held-Out Test เพียงครั้งเดียวแล้วคืนหน่วยความจำ GPU ทันที
    test_vids = [_resolve_video_id(spath, s2v) for spath, _ in test_ds.samples]
    try:
        y_true, y_prob, test_metrics = evaluate_loader(model, test_loader, dev, classes, threshold=best_thr, sample_to_vid=s2v)
    finally:
        del model, optimizer, scheduler, criterion
        gc.collect()
        _clear_device_cache(dev)

    # ประกอบผลลัพธ์สุดท้ายพร้อม 95% Bootstrap CI (ทั้ง Frame-Level และ Video-Level Block) และประวัติการเทรน
    test_metrics.update({
        "device": dev, "best_val_threshold": float(best_thr) if best_thr is not None else None,
        "val_best_f1": round(float(best_val_f1), 4),
        "val_best_bin_f1": float(val_bin_f1) if val_bin_f1 is not None else None,
        "bootstrap_ci_95": compute_bootstrap_ci(y_true, y_prob, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
        "bootstrap_ci_95_block": compute_block_bootstrap_ci(y_true, y_prob, test_vids, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
        "checkpoint": str(ckpt_path), "train_seconds": round(time.perf_counter() - t_start, 1), "history": history,
    })
    thr_str = f"{best_thr:.2f}" if best_thr is not None else "argmax"
    print(f">>> ผลชุด Test ({MODEL_DISPLAY[model_name]} | thr={thr_str}): Acc={test_metrics['accuracy']:.4f} | F1={test_metrics['f1']:.4f} | MCC={test_metrics['mcc']:.4f} | AUC={test_metrics['roc_auc']:.4f} | FAR={test_metrics['false_alarm_rate']:.4f} | {test_metrics['fps']:.1f} FPS", flush=True)
    for cname, st in test_metrics["per_class"].items():
        print(f"    - {cname:14s}: P={st['precision']:.3f} R={st['recall']:.3f} F1={st['f1']:.3f} (n={st['support']})", flush=True)
    return test_metrics, y_true, y_prob


# ==============================================================================
# ส่วนที่ 10: Stratified Group K-Fold Cross-Validation, Full-Dev Refit & Atomic Resume
# ==============================================================================

def build_cv_folds(
    data_dir: Path, dev_samples: list[tuple[str, int]], classes: list[str], n_folds: int = 5,
    seed: int = SEED, persist_clusters: bool = True,
) -> dict:
    """จัดคลัสเตอร์ dev pool (`train+val`) ด้วย `video_id + MD5 + dHash<=6` แล้วแบ่ง `StratifiedGroupKFold` พร้อมตรวจ 0/0/0 ทุก fold

    หน้าที่หลัก (Purpose):
        สร้างแผนการแบ่ง K-Fold บน dev pool (85% ของข้อมูล โดยไม่แตะต้องชุด `test/` 15% เลย) อย่างรัดกุม:
          1) สแกนลายนิ้วมือ `(video_id, MD5, dHash)` ของทุกภาพใน dev pool บนดิสก์จริง
          2) จัดกลุ่มคลัสเตอร์ด้วย Union-Find รวม 3 เงื่อนไข (`video_id` เดียวกัน, `MD5` ซ้ำกัน, `dHash <= 6`)
             และแคชผล `sample_to_cluster` ลงใน `split_summary.json` (หากเปิด `persist_clusters=True`)
             เพื่อประหยัดเวลาเมื่อรันโมเดลถัดไป แต่จะตรวจสอบซ้ำและคำนวณใหม่อัตโนมัติหากแคชเก่าไม่ผ่าน 0/0/0
          3) แบ่งด้วย `StratifiedGroupKFold` โดยลอง seed ต่อเนื่องสูงสุด 21 ค่า (`seed..seed+20`) เพื่อคัดเลือกแผนแบ่งที่:
             - มีครบทุกคลาสในทั้ง `train` และ `val` ของทุก fold (`missing == 0`)
             - อัตราส่วนขนาด fold ใหญ่สุด/เล็กสุดสมดุล (`size_ratio <= 1.5`)
             - สัดส่วนคลาสในแต่ละ fold ใกล้เคียงสัดส่วนรวมของ dev pool มากที่สุด (`max_cls_dev` ต่ำสุด)
          4) ตรวจยืนยัน Zero-Leakage 0/0/0 ครบทุก fold (train vs val), ยืนยันว่า `fold_val` แบ่งพาร์ติชัน dev pool
             ครบ 100% พอดีครั้งเดียวต่อตัวอย่าง และสร้าง `dev_fingerprint` (SHA-256 16 ตัวอักษร) สำหรับตรวจสอบความตรงกันตอน Resume

    พารามิเตอร์ (Inputs):
        data_dir (Path): โฟลเดอร์ชุดข้อมูลที่มี `split_summary.json`
        dev_samples (list[tuple[str, int]]): รายการ `(path, label)` ของ dev pool (`train + val`)
        classes (list[str]): รายชื่อคลาสทั้งหมด
        n_folds (int): จำนวน folds (ค่าเริ่มต้น `5`)
        seed (int): ค่า random seed ตั้งต้น (ค่าเริ่มต้น `42`)
        persist_clusters (bool): `True` เพื่อแคช `sample_to_cluster` ลง `split_summary.json` (ปิดเมื่อใช้ `--limit-per-class`)

    ค่าที่คืนกลับ (Returns):
        dict: แผน CV ครบชุดประกอบด้วย `splits`, `fold_id`, `y_dev`, `cluster_ids`, `n_clusters`,
              `largest_cluster_size`, `split_seed`, `fold_audits`, `dev_fingerprint`, `zero_leakage_all_folds`, `sample_to_vid`
    """
    if n_folds < 2:
        raise ValueError(f"จำนวน folds ต้อง >= 2 (ได้รับ {n_folds})")
    if not dev_samples:
        raise ValueError("dev pool ว่างเปล่า ไม่สามารถแบ่ง fold ได้")

    s2v = _load_sample_to_vid(data_dir)
    summary_file = data_dir / "split_summary.json"
    summary_data = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    cached_s2c = summary_data.get("sample_to_cluster") if isinstance(summary_data.get("sample_to_cluster"), dict) else {}

    # อ่านลายนิ้วมือ (vid, md5, dhash) ของ dev pool จริงบนดิสก์เพื่อใช้จัดคลัสเตอร์และตรวจ 0/0/0 ทุก fold
    stems, rows = [], []
    for spath, _ in dev_samples:
        p = Path(spath)
        fp = compute_md5_and_dhash(p)
        if fp is None:
            raise RuntimeError(f"ไม่สามารถอ่านไฟล์ภาพใน dev pool ได้: {p}")
        stems.append(p.stem)
        rows.append((_resolve_video_id(p, s2v), fp[0], fp[1]))

    # ใช้ sample_to_cluster ที่บันทึกไว้แล้วหากครอบคลุมครบทุกไฟล์และไม่ขัดกับขอบ video_id/MD5/dHash<=6
    use_cached = persist_clusters and bool(cached_s2c) and all(st in cached_s2c for st in stems)
    cluster_ids: list[str] = [str(cached_s2c[st]) for st in stems] if use_cached else []

    def _compute_clusters() -> list[str]:
        """รวมคลัสเตอร์ใน dev pool ด้วย Union-Find จากเส้นเชื่อม video_id, MD5 และ dHash<=6 แล้วตั้งชื่อ cvcl_xxxxxx แบบกำหนดแน่นอน"""
        hashes = np.array([r[2] for r in rows], dtype=np.uint64)
        dpairs = find_dhash_pairs(hashes, threshold=DHASH_THRESHOLD)
        first_v: dict[str, int] = {}
        first_m: dict[str, int] = {}
        edges: list[tuple[int, int]] = list(dpairs)
        for idx, (vid, md5, _) in enumerate(rows):
            if vid in first_v:
                edges.append((first_v[vid], idx))
            else:
                first_v[vid] = idx
            if md5 in first_m:
                edges.append((first_m[md5], idx))
            else:
                first_m[md5] = idx
        roots = _union_find_components(len(rows), edges)
        by_root: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(roots):
            by_root[r].append(i)
        # เรียงลำดับคลัสเตอร์ตามชื่อไฟล์ stem น้อยสุดในแต่ละคลัสเตอร์เพื่อให้ชื่อ cvcl_000000.. คงที่เสมอ
        ordered_roots = sorted(by_root, key=lambda r: min(stems[i] for i in by_root[r]))
        root_to_cid = {r: f"cvcl_{rank:06d}" for rank, r in enumerate(ordered_roots)}
        return [root_to_cid[r] for r in roots]

    if not use_cached:
        cluster_ids = _compute_clusters()
        if persist_clusters and summary_file.is_file():
            summary_data["sample_to_cluster"] = {st: cid for st, cid in zip(stems, cluster_ids)}
            _atomic_write_json(summary_file, summary_data)

    def _split_and_score(cids: list[str], y_arr: np.ndarray, base_seed: int):
        """แบ่ง StratifiedGroupKFold และเลือก seed ที่ดีที่สุด (ครบทุกคลาส, ขนาด fold สมดุล, สัดส่วนคลาสใกล้เคียงเดิม)"""
        nc = len(classes)
        if len(set(cids)) < n_folds:
            raise ValueError(f"จำนวนคลัสเตอร์ ({len(set(cids))}) น้อยกว่าจำนวน folds ({n_folds})")
        best_splits, best_score, chosen_seed = None, None, base_seed
        for offset in range(21):
            cand_seed = base_seed + offset
            sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=cand_seed)
            splits = [(tr.astype(np.int64), va.astype(np.int64)) for tr, va in sgkf.split(np.zeros(len(y_arr)), y_arr, cids)]
            # นับจำนวน fold ที่ขาดคลาสใดคลาสหนึ่งใน train หรือ val (ต้องพยายามให้เป็น 0)
            missing = sum(
                (len(set(y_arr[tr].tolist())) < nc) + (len(set(y_arr[va].tolist())) < nc)
                for tr, va in splits
            )
            va_sizes = [len(va) for _, va in splits]
            size_ratio = max(va_sizes) / max(1, min(va_sizes))
            # วัดความเบี่ยงเบนสัดส่วนคลาสเทียบกับสัดส่วนรวมของ dev pool
            global_p = np.bincount(y_arr, minlength=nc) / max(1, len(y_arr))
            max_cls_dev = max(
                float(np.max(np.abs(np.bincount(y_arr[va], minlength=nc) / max(1, len(va)) - global_p)))
                for _, va in splits
            )
            score = (missing, 0 if size_ratio <= 1.5 else 1, round(max_cls_dev, 6), round(size_ratio, 6))
            if best_score is None or score < best_score:
                best_splits, best_score, chosen_seed = splits, score, cand_seed
            # ถ้า base_seed ตัวแรกผ่านเกณฑ์สมดุลทันทีให้หยุดค้นหาเพื่อคง seed 42 เดิมไว้
            if offset == 0 and missing == 0 and (len(y_arr) < 50 or size_ratio <= 1.5):
                break
        return best_splits, chosen_seed

    y_dev = np.array([y for _, y in dev_samples], dtype=np.int64)
    splits, split_seed = _split_and_score(cluster_ids, y_dev, seed)

    # ตรวจสอบ 0/0/0 ครบทุก fold (หาก cache เก่าคลาดเคลื่อนให้คำนวณคลัสเตอร์ใหม่ทันทีแล้วตรวจซ้ำ)
    def _audit_all_folds(cur_splits, cur_cids):
        """ตรวจ overlap 3 ชั้น (video_id, MD5, dHash<=6) ระหว่าง train และ val ของทุก fold พร้อมเก็บ val_over_train_ratio"""
        audits = []
        for k, (tr, va) in enumerate(cur_splits):
            ov = _pair_overlap([rows[i] for i in tr], [rows[i] for i in va], threshold=DHASH_THRESHOLD)
            ok = ov["shared_video_ids"] == 0 and ov["shared_md5"] == 0 and ov["cross_split_dhash_le_6"] == 0
            va_cls = Counter(int(y_dev[i]) for i in va)
            audits.append({
                "fold": k + 1, "n_train": int(len(tr)), "n_val": int(len(va)),
                "val_over_train_ratio": round(float(len(va) / max(1, len(tr))), 6),
                "train_clusters": len({cur_cids[i] for i in tr}), "val_clusters": len({cur_cids[i] for i in va}),
                "val_class_counts": {classes[c]: int(va_cls.get(c, 0)) for c in range(len(classes))},
                **ov, "zero_leakage_verified": ok,
            })
        return audits

    fold_audits = _audit_all_folds(splits, cluster_ids)
    # กลไกซ่อมแคชอัตโนมัติ: ถ้าแคช sample_to_cluster เก่าไม่ผ่าน 0/0/0 ให้คำนวณคลัสเตอร์ใหม่และเขียนทับแคชทันที
    if use_cached and not all(a["zero_leakage_verified"] for a in fold_audits):
        cluster_ids = _compute_clusters()
        if persist_clusters and summary_file.is_file():
            summary_data["sample_to_cluster"] = {st: cid for st, cid in zip(stems, cluster_ids)}
            _atomic_write_json(summary_file, summary_data)
        splits, split_seed = _split_and_score(cluster_ids, y_dev, seed)
        fold_audits = _audit_all_folds(splits, cluster_ids)

    if not all(a["zero_leakage_verified"] for a in fold_audits):
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้าม fold หลังจัดกลุ่มคลัสเตอร์: {json.dumps(fold_audits, ensure_ascii=False)}")

    # ยืนยันว่า fold_val แบ่งพาร์ติชัน dev pool ครบ 100% พอดีครั้งเดียวต่อตัวอย่าง (ไม่ตกหล่นและไม่ซ้ำ)
    fold_id = np.full(len(dev_samples), -1, dtype=np.int64)
    for k, (_, va) in enumerate(splits):
        if np.any(fold_id[va] != -1):
            raise RuntimeError("พบตัวอย่างซ้ำข้าม fold_val")
        fold_id[va] = k
    if np.any(fold_id < 0):
        raise RuntimeError("fold_val ไม่ครอบคลุม dev pool ครบ 100%")

    # สร้างลายนิ้วมือ SHA-256 ของลำดับ (stem, label, fold_id) เพื่อตรวจความตรงกัน 100% เมื่อ Resume CV
    fp_str = "\n".join(f"{st}|{y}|{fid}" for st, y, fid in zip(stems, y_dev.tolist(), fold_id.tolist()))
    dev_fp = hashlib.sha256(fp_str.encode("utf-8")).hexdigest()[:16]
    comp_sizes = Counter(cluster_ids)
    return {
        "splits": splits, "fold_id": fold_id, "y_dev": y_dev, "cluster_ids": cluster_ids,
        "n_clusters": len(comp_sizes), "largest_cluster_size": max(comp_sizes.values()),
        "split_seed": int(split_seed), "fold_audits": fold_audits, "dev_fingerprint": dev_fp,
        "zero_leakage_all_folds": True, "sample_to_vid": s2v,
    }


def _refit_and_eval_test(
    model_name: str, classes: list[str], dev_samples: list[tuple[str, int]], test_samples: list[tuple[str, int]],
    refit_epochs: int, batch_size: int, lr: float, dev: str, m_dir: Path, seed: int,
    best_thr: float | None, cv_summary: dict, oof_bin_f1: float | None, s2v: dict[str, str],
) -> tuple[dict, np.ndarray, np.ndarray]:
    """เทรนโมเดลใหม่บน dev pool เต็ม (100% ของ train+val) ตามจำนวน `refit_epochs` แล้ววัดผลชุด Held-Out Test เพียงครั้งเดียว

    หน้าที่หลัก (Purpose):
        ขั้นตอนสุดท้ายหลังจบ K-Fold CV (Standard CV-then-Refit Protocol):
          - ใช้จำนวนรอบ `refit_epochs = round(median(best_epochs))` และเกณฑ์ `best_thr` (เฉพาะ 2 คลาส)
            ที่ได้จาก OOF ของขั้นตอน CV ทั้งหมด โดย **ไม่เคยใช้ชุด Test มาเลือก epoch หรือ threshold เลย**
          - เทรนบนข้อมูล dev pool ทั้งหมด (85% ของข้อมูลรวม) เพื่อให้โมเดลที่นำไปใช้งานจริงใน `detect.py`
            ได้เรียนรู้ข้อมูลสูงสุด และบันทึกเป็น `{model_name}_best.pt`
          - นำโมเดลสุดท้ายมาประเมินบนชุด Held-Out Test (15%) เพียงครั้งเดียว พร้อมคำนวณทั้ง Frame-Level IID
            และ Video-Level Block Bootstrap 95% CI

    พารามิเตอร์ (Inputs):
        model_name (str): ชื่อคีย์โมเดลใน `ALL_MODELS`
        classes (list[str]): รายชื่อคลาสทั้งหมด
        dev_samples (list[tuple[str, int]]): ตัวอย่างทั้งหมดใน dev pool (`train + val`)
        test_samples (list[tuple[str, int]]): ตัวอย่างในชุด Held-Out Test
        refit_epochs (int): จำนวนรอบที่คำนวณจาก `median(best_epochs)` ของ CV
        batch_size (int): ขนาด batch
        lr (float): ค่า learning rate
        dev (str): อุปกรณ์คำนวณ
        m_dir (Path): โฟลเดอร์บันทึกไฟล์ `.pt`
        seed (int): ค่า random seed
        best_thr (float | None): เกณฑ์ความมั่นใจจาก OOF (2 คลาส) หรือ `None` (4 คลาส Pure Argmax)
        cv_summary (dict): สรุปผล CV ของโมเดลนี้ (เพื่อแนบเข้า checkpoint และรายงาน Test)
        oof_bin_f1 (float | None): ค่า Binary F1 บน OOF ณ `best_thr`
        s2v (dict[str, str]): ตารางแมปชื่อไฟล์ -> `video_id` จริง

    ค่าที่คืนกลับ (Returns):
        tuple[dict, np.ndarray, np.ndarray]: `(test_metrics, y_true_test, y_prob_test)`
    """
    seed_everything(seed)
    m_dir.mkdir(parents=True, exist_ok=True)
    nc = len(classes)
    full_ds = IndexedImageDataset(dev_samples, classes, transform=get_transforms(model_name, True))
    test_ds = IndexedImageDataset(test_samples, classes, transform=get_transforms(model_name, False))
    drop_last = len(full_ds) > batch_size and (len(full_ds) % batch_size == 1)
    full_loader = DataLoader(full_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=drop_last, generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # สร้างโมเดลใหม่ตั้งแต่ต้น (Fresh Pretrained Weights) พร้อม Inverse-Frequency Weights จาก dev pool เต็ม
    weight_tensor = _inverse_freq_weights(np.array(full_ds.targets), nc, dev)
    model = build_model(model_name, num_classes=nc, pretrained=True).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, refit_epochs))
    ckpt_path = m_dir / f"{model_name}_best.pt"

    # เทรนครบ refit_epochs รอบ บันทึก checkpoint ลงดิสก์ แล้ววัดผลชุด Held-Out Test เพียงครั้งเดียว
    refit_history, t_start = [], time.perf_counter()
    print(f"\n--- [Refit Full Dev n={len(full_ds)}] {MODEL_DISPLAY[model_name]} | refit_epochs={refit_epochs} | device={dev} ---", flush=True)
    try:
        for ep in range(1, refit_epochs + 1):
            t0 = time.perf_counter()
            tr_loss = _run_train_epoch(model, full_loader, criterion, optimizer, trainable, dev)
            scheduler.step()
            refit_history.append({"epoch": ep, "train_loss": round(tr_loss, 4)})
            print(f"  [Refit {MODEL_DISPLAY[model_name]} Ep {ep}/{refit_epochs} | {time.perf_counter() - t0:.0f}s] loss={tr_loss:.4f}", flush=True)

        state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(
            {
                "model_name": str(model_name), "classes": list(classes),
                "best_threshold": float(best_thr) if best_thr is not None else None,
                "cv_mean_f1": float(cv_summary["f1"]["mean"]),
                "refit_epochs": int(refit_epochs),
                "val_f1": float(cv_summary["f1"]["mean"]),
                "val_bin_f1": float(oof_bin_f1) if oof_bin_f1 is not None else None,
                "state_dict": state_cpu,
            },
            ckpt_path,
        )
        y_true, y_prob, test_metrics = evaluate_loader(model, test_loader, dev, classes, threshold=best_thr, sample_to_vid=s2v)
    finally:
        del model, optimizer, scheduler, criterion
        gc.collect()
        _clear_device_cache(dev)

    # รวมข้อมูลสรุป CV, Bootstrap 95% CI (Frame + Block) และประวัติ Refit เข้ากับเมตริกชุด Test
    test_vids = [_resolve_video_id(spath, s2v) for spath, _ in test_ds.samples]
    test_metrics.update({
        "device": dev, "best_val_threshold": float(best_thr) if best_thr is not None else None,
        "cv_folds": int(cv_summary["n_folds"]), "cv_mean_f1": float(cv_summary["f1"]["mean"]),
        "cv_std_f1": float(cv_summary["f1"]["std"]), "cv_ci95_f1": list(cv_summary["f1"]["ci_95"]),
        "refit_epochs": int(refit_epochs), "val_best_f1": float(cv_summary["f1"]["mean"]),
        "val_best_bin_f1": float(oof_bin_f1) if oof_bin_f1 is not None else None,
        "bootstrap_ci_95": compute_bootstrap_ci(y_true, y_prob, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
        "bootstrap_ci_95_block": compute_block_bootstrap_ci(y_true, y_prob, test_vids, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
        "checkpoint": str(ckpt_path), "train_seconds": round(time.perf_counter() - t_start, 1), "refit_history": refit_history,
    })
    thr_str = f"{best_thr:.2f}" if best_thr is not None else "argmax"
    print(f">>> [Held-Out Test] {MODEL_DISPLAY[model_name]} (thr={thr_str}): Acc={test_metrics['accuracy']:.4f} | F1={test_metrics['f1']:.4f} | MCC={test_metrics['mcc']:.4f} | AUC={test_metrics['roc_auc']:.4f} | FAR={test_metrics['false_alarm_rate']:.4f} | {test_metrics['fps']:.1f} FPS", flush=True)
    for cname, st in test_metrics["per_class"].items():
        print(f"    - {cname:14s}: P={st['precision']:.3f} R={st['recall']:.3f} F1={st['f1']:.3f} (n={st['support']})", flush=True)
    return test_metrics, y_true, y_prob


def run_cv_experiment(
    dataset_name: str, data_dir: Path, model_names: list[str], n_folds: int = 5, epochs: int = 10,
    batch_size: int = 32, lr: float = 3e-4, device: str | None = None, models_dir: Path | None = None,
    results_dir: Path = RESULTS_DIR, seed: int = SEED, no_resume: bool = False, limit_per_class: int = 0,
) -> dict:
    """ตัวจัดการการทดลองหลัก: Stratified Group K-Fold CV + Pooled OOF + Nadeau-Bengio/McNemar + Refit + Held-Out Test

    หน้าที่หลัก (Purpose):
        ดำเนินกระบวนการทดลองทางวิทยาศาสตร์มาตรฐานระดับงานวิจัย IEEE ครบวงจรพร้อมระบบ **Atomic Partial Resume**:
          1) แยก `dev_samples` (train+val 85%) ออกจาก `test_samples` (15% untouched) แล้วสร้างแผน K-Fold ที่ตรวจ
             Zero-Leakage 0/0/0 ครบทุก fold ด้วย `build_cv_folds()`
          2) **Atomic Partial Resume**: ตรวจสอบไฟล์ `cv_{dataset}_partial.json` และ `cv_{dataset}_oof_partial.npz`
             หาก `run_cfg` (รวม `dev_fingerprint` SHA-256), `y_dev` และ `fold_id` ตรงกัน 100% จะข้าม fold/refit
             ที่รันเสร็จแล้วทันที และบันทึกสถานะแบบ atomic หลังจบทุก fold และทุก refit
          3) สำหรับแต่ละสถาปัตยกรรมและแต่ละ fold: เทรนจากน้ำหนัก ImageNet ใหม่ (`seed + fold_idx`),
             คำนวณ Inverse-Frequency Weights เฉพาะใน fold train, เก็บความน่าจะเป็น Out-of-Fold (OOF) จาก epoch ที่ได้ `val_f1` ดีสุด
          4) ตรวจความสมบูรณ์ OOF (ครบ 100%, ไม่มี NaN, ผลรวมความน่าจะเป็นแถวละ 1.0), จูน threshold บน OOF (เฉพาะ 2 คลาส)
             หรือใช้ Pure Argmax (4 คลาส), สรุปผล CV 95% Student-t CI และรัน `_refit_and_eval_test()`
          5) รวบรวมการทดสอบนัยสำคัญทางสถิติครบทุกคู่โมเดลที่เสร็จสมบูรณ์:
             - **Nadeau-Bengio (2003) Corrected Resampled t-Test + Holm-Bonferroni** บน 5 เมตริกหลัก
             - **Exact Two-Sided McNemar's Test + Holm-Bonferroni** ทั้งบน Pooled OOF และ Held-Out Test
          6) บันทึกรายงานฉบับเต็ม (`cv_{dataset}.json`, `cv_{dataset}_oof.npz`) และไฟล์เข้ากันได้กับระบบเดิม
             (`classifier{suffix}_metrics.json`, `classifier{suffix}_predictions.npz`) และลบไฟล์ partial เมื่อครบทั้ง 3 โมเดล

    พารามิเตอร์ (Inputs):
        dataset_name (str): `"multiclass"` หรือ `"binary"`
        data_dir (Path): โฟลเดอร์ชุดข้อมูล (`data/cls_multiclass` หรือ `data/cls_dataset`)
        model_names (list[str]): รายชื่อโมเดลที่จะรันในรอบนี้
        n_folds (int): จำนวน fold ของ CV (ค่าเริ่มต้น 5)
        epochs (int): จำนวน epoch สูงสุดต่อ fold (ค่าเริ่มต้น 10)
        batch_size (int): ขนาด batch (ค่าเริ่มต้น 32)
        lr (float): ค่า learning rate (ค่าเริ่มต้น `3e-4`)
        device (str | None): อุปกรณ์คำนวณ (`None` = เลือกอัตโนมัติ)
        models_dir (Path | None): โฟลเดอร์เก็บไฟล์ `.pt`
        results_dir (Path): โฟลเดอร์เก็บผลลัพธ์ JSON/NPZ (ค่าเริ่มต้น `results`)
        seed (int): ค่า random seed (ค่าเริ่มต้น 42)
        no_resume (bool): `True` เพื่อลบไฟล์ partial เก่าและเริ่มใหม่ตั้งแต่ต้น
        limit_per_class (int): จำกัดจำนวนภาพต่อคลาสสำหรับ smoke test (`0` = ทั้งหมด)

    ค่าที่คืนกลับ (Returns):
        dict: รายงานการทดลอง CV ฉบับเต็มที่เขียนลง `results/cv_{dataset}.json`
    """
    # ตรวจสอบพารามิเตอร์และสร้างโฟลเดอร์ปลายทาง
    if n_folds < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("n_folds ต้อง >= 2 และ epochs/batch_size ต้อง >= 1")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("ค่า learning rate (lr) ต้องเป็นจำนวนจริงที่มากกว่า 0")

    dev = select_device(device)
    data_root = Path(data_dir)
    m_dir = _resolve_models_dir(data_root, models_dir)
    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    m_dir.mkdir(parents=True, exist_ok=True)

    # ขั้นที่ 1: โหลด dev pool แยกขาดจาก held-out test และสร้างแผน Stratified Group K-Fold ที่ตรวจ 0/0/0 ทุก fold
    classes, dev_samples, test_samples = _load_dev_and_test_samples(data_root, limit_per_class=limit_per_class)
    nc = len(classes)
    cv_plan = build_cv_folds(data_root, dev_samples, classes, n_folds=n_folds, seed=seed, persist_clusters=(limit_per_class == 0))
    splits, fold_id, y_dev, s2v = cv_plan["splits"], cv_plan["fold_id"], cv_plan["y_dev"], cv_plan["sample_to_vid"]
    fold_ratios = [a["val_over_train_ratio"] for a in cv_plan["fold_audits"]]
    print(
        f"\n=== Stratified Group {n_folds}-Fold CV ({dataset_name}) | dev={len(dev_samples)} | test={len(test_samples)} (untouched) | "
        f"clusters={cv_plan['n_clusters']} | 0/0/0 Verified ทุก fold ===",
        flush=True,
    )

    # ขั้นที่ 2: กำหนดไฟล์สถานะ partial และลายเซ็นคอนฟิก (run_cfg) สำหรับระบบ Resume แบบปลอดภัย
    partial_json = r_dir / f"cv_{dataset_name}_partial.json"
    partial_npz = r_dir / f"cv_{dataset_name}_oof_partial.npz"
    run_cfg = {
        "dataset": dataset_name, "data_dir": str(data_root.resolve()), "n_folds": int(n_folds),
        "epochs": int(epochs), "batch_size": int(batch_size), "lr": float(lr), "seed": int(seed),
        "limit_per_class": int(limit_per_class), "dev_n": int(len(dev_samples)), "test_n": int(len(test_samples)),
        "dev_fingerprint": cv_plan["dev_fingerprint"],
    }

    if no_resume:
        for p_old in (partial_json, partial_npz):
            if p_old.exists():
                p_old.unlink()

    # โหลดสถานะ partial เพื่อทำต่อจากจุดค้าง หากคอนฟิกและ (y_dev, fold_id) ตรงกัน 100%
    state: dict = {"config": run_cfg, "classes": classes, "models": {}}
    npz_buf: dict[str, np.ndarray] = {"y_dev": y_dev, "fold_id": fold_id}
    if not no_resume and partial_json.is_file() and partial_npz.is_file():
        try:
            loaded_state = json.loads(partial_json.read_text(encoding="utf-8"))
            if loaded_state.get("config") == run_cfg:
                with np.load(partial_npz) as z:
                    loaded_npz = {k: z[k] for k in z.files}
                if np.array_equal(loaded_npz.get("y_dev", np.array([])), y_dev) and np.array_equal(loaded_npz.get("fold_id", np.array([])), fold_id):
                    state, npz_buf = loaded_state, loaded_npz
                    print(f"[Resume] โหลดสถานะ CV ค้างเดิมจาก {partial_json} เรียบร้อย", flush=True)
            else:
                print("[Resume] คอนฟิกไม่ตรงกับไฟล์ partial เดิม — เริ่มรอบ CV ใหม่", flush=True)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"[Resume] อ่านไฟล์ partial เดิมไม่สำเร็จ ({exc}) — เริ่มรอบ CV ใหม่", flush=True)

    def _save_partial() -> None:
        """บันทึกสถานะ CV และอาร์เรย์ OOF/Test ปัจจุบันลงไฟล์ partial แบบ atomic ทันทีหลังจบแต่ละ fold หรือ refit"""
        _atomic_write_json(partial_json, state)
        _atomic_savez(partial_npz, **npz_buf)

    # ขั้นที่ 3: วนรัน K-Fold CV + สรุป OOF + Refit & Held-Out Test ทีละโมเดล
    for model_name in model_names:
        m_state = state["models"].setdefault(model_name, {"folds": {}, "refit_done": False})
        oof_prob_k, oof_fill_k = f"oof_prob_{model_name}", f"oof_filled_{model_name}"
        oof_probs = npz_buf.get(oof_prob_k)
        oof_filled = npz_buf.get(oof_fill_k)
        # เตรียมบัฟเฟอร์ OOF ใหม่หากยังไม่มีหรือขนาดไม่ตรงกับ dev_samples
        if oof_probs is None or oof_probs.shape != (len(dev_samples), nc) or oof_filled is None or len(oof_filled) != len(dev_samples):
            oof_probs = np.zeros((len(dev_samples), nc), dtype=np.float32)
            oof_filled = np.zeros(len(dev_samples), dtype=bool)
            m_state["folds"], m_state["refit_done"] = {}, False
            npz_buf[oof_prob_k], npz_buf[oof_fill_k] = oof_probs, oof_filled

        # สร้าง Base Dataset 2 ชุดแยก transform (ฝึกมี Augmentation / ประเมินไม่มี Augmentation) แล้วแบ่งด้วย Subset
        dev_train_base = IndexedImageDataset(dev_samples, classes, transform=get_transforms(model_name, True))
        dev_eval_base = IndexedImageDataset(dev_samples, classes, transform=get_transforms(model_name, False))

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fk = str(fold_idx)
            # หาก fold นี้เคยรันเสร็จและกรอกค่า OOF ครบแล้วในไฟล์ partial ให้ข้ามทันที
            if fk in m_state["folds"] and bool(np.all(oof_filled[va_idx])):
                print(f"[Resume] ข้าม {MODEL_DISPLAY[model_name]} Fold {fold_idx + 1}/{n_folds} (best_ep={m_state['folds'][fk]['best_epoch']})", flush=True)
                continue

            # ตั้ง seed เฉพาะ fold (seed + fold_idx) และเตรียม DataLoader + โมเดลใหม่สดสำหรับ fold นี้
            seed_everything(seed + fold_idx)
            fold_tr_ds = Subset(dev_train_base, tr_idx.tolist())
            fold_va_ds = Subset(dev_eval_base, va_idx.tolist())
            drop_last = len(fold_tr_ds) > batch_size and (len(fold_tr_ds) % batch_size == 1)
            tr_loader = DataLoader(fold_tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=drop_last, generator=torch.Generator().manual_seed(seed + fold_idx))
            va_loader = DataLoader(fold_va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

            weight_tensor = _inverse_freq_weights(y_dev[tr_idx], nc, dev)
            model = build_model(model_name, num_classes=nc, pretrained=True).to(dev)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

            # เทรนครบ epochs รอบ แล้วเก็บความน่าจะเป็น OOF และ val_metrics จาก epoch ที่ได้ val_f1 สูงสุด
            best_f1, best_ep, best_va_probs, best_vm = -1.0, 1, None, None
            history, t_fold = [], time.perf_counter()
            print(f"\n--- [{MODEL_DISPLAY[model_name]} Fold {fold_idx + 1}/{n_folds}] train={len(tr_idx)} val={len(va_idx)} | device={dev} ---", flush=True)
            try:
                for ep in range(1, epochs + 1):
                    t0 = time.perf_counter()
                    tr_loss = _run_train_epoch(model, tr_loader, criterion, optimizer, trainable, dev)
                    scheduler.step()
                    _, va_yp, vm = evaluate_loader(model, va_loader, dev, classes, sample_to_vid=s2v)
                    history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_acc": vm["accuracy"], "val_f1": vm["f1"]})
                    print(f"  [Fold {fold_idx + 1}/{n_folds} Ep {ep}/{epochs} | {time.perf_counter() - t0:.0f}s] loss={tr_loss:.4f} | val_acc={vm['accuracy']:.4f} | val_f1={vm['f1']:.4f}", flush=True)
                    if math.isfinite(vm["f1"]) and vm["f1"] > best_f1:
                        best_f1, best_ep, best_va_probs, best_vm = vm["f1"], ep, va_yp.copy(), vm
                if best_va_probs is None or best_vm is None:
                    best_ep, best_va_probs, best_vm = epochs, va_yp.copy(), vm
            finally:
                del model, optimizer, scheduler, criterion
                gc.collect()
                _clear_device_cache(dev)

            # บรรจุค่า OOF ของ fold นี้ลงบัฟเฟอร์รวมและบันทึก partial แบบ atomic ทันที
            oof_probs[va_idx] = best_va_probs.astype(np.float32)
            oof_filled[va_idx] = True
            npz_buf[oof_prob_k], npz_buf[oof_fill_k] = oof_probs, oof_filled
            m_state["folds"][fk] = {
                "fold": fold_idx + 1, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
                "best_epoch": int(best_ep), "val_metrics": best_vm,
                "train_seconds": round(time.perf_counter() - t_fold, 1), "history": history,
            }
            _save_partial()

        # ตรวจสอบความสมบูรณ์ของ OOF (ครบ 100% ไม่มี NaN และผลรวมความน่าจะเป็นเท่ากับ 1)
        if not bool(np.all(oof_filled)) or not bool(np.all(np.isfinite(oof_probs))) or not bool(np.allclose(oof_probs.sum(axis=1), 1.0, atol=1e-3)):
            raise RuntimeError(f"OOF probabilities ของ {model_name} ไม่สมบูรณ์ (filled={int(oof_filled.sum())}/{len(oof_filled)})")

        # สรุปเมตริกข้ามทุก fold (mean ± std, 95% Student-t CI, refit_epochs) และคำนวณเมตริก Pooled OOF
        ordered_folds = [m_state["folds"][str(k)] for k in range(n_folds)]
        cv_summary = summarize_cv_folds([f["val_metrics"] for f in ordered_folds], [f["best_epoch"] for f in ordered_folds])
        # เฉพาะ 2 คลาส: จูนเกณฑ์บน Pooled OOF; ส่วน 4 คลาส: ใช้ Pure Argmax เสมอ
        if nc == 2:
            best_thr, oof_bin_f1 = tune_best_threshold(y_dev, oof_probs)
        else:
            best_thr, oof_bin_f1 = None, None
        oof_metrics = _compute_metrics_from_probs(y_dev, oof_probs, classes, threshold=best_thr, sample_paths=dev_samples, sample_to_vid=s2v)
        oof_preds = predict_from_probs(oof_probs, threshold=best_thr).astype(np.int64)
        npz_buf[f"oof_pred_{model_name}"] = oof_preds
        m_state.update({
            "cv_summary": cv_summary,
            "oof_threshold": float(best_thr) if best_thr is not None else None,
            "oof_bin_f1": float(oof_bin_f1) if oof_bin_f1 is not None else None,
            "oof_metrics": oof_metrics,
            "refit_epochs": int(cv_summary["refit_epochs"]),
        })
        print(
            f">>> [CV Summary] {MODEL_DISPLAY[model_name]}: F1={cv_summary['f1']['mean']:.4f}±{cv_summary['f1']['std']:.4f} "
            f"(95% t-CI {cv_summary['f1']['ci_95']}) | MCC={cv_summary['mcc']['mean']:.4f} | "
            f"OOF_thr={best_thr if best_thr is not None else 'argmax'} | refit_epochs={cv_summary['refit_epochs']}",
            flush=True,
        )

        # Refit บน dev pool เต็มและวัดผลชุด Held-Out Test เพียงครั้งเดียว (ข้ามได้หาก resume พบว่าเสร็จแล้ว)
        ckpt_path = m_dir / f"{model_name}_best.pt"
        if m_state.get("refit_done") and f"test_prob_{model_name}" in npz_buf and ckpt_path.is_file():
            print(f"[Resume] ข้าม {MODEL_DISPLAY[model_name]} Refit & Held-Out Test (เสร็จแล้วที่ {ckpt_path})", flush=True)
        else:
            test_metrics, y_test, test_prob = _refit_and_eval_test(
                model_name, classes, dev_samples, test_samples, int(cv_summary["refit_epochs"]),
                batch_size, lr, dev, m_dir, seed, best_thr, cv_summary, oof_bin_f1, s2v,
            )
            m_state["test_metrics"] = test_metrics
            m_state["refit_done"] = True
            npz_buf["y_test"] = y_test.astype(np.int64)
            npz_buf[f"test_prob_{model_name}"] = test_prob.astype(np.float32)
            npz_buf[f"test_pred_{model_name}"] = predict_from_probs(test_prob, threshold=best_thr).astype(np.int64)
            _save_partial()

    # ขั้นที่ 4: รวมผลสถิติเชิงเปรียบเทียบข้ามทุกโมเดลที่เสร็จสมบูรณ์ (Nadeau-Bengio + OOF McNemar + Test McNemar)
    done_models = [m for m in ALL_MODELS if m in state["models"] and state["models"][m].get("refit_done")]
    model_fold_metrics = {m: [state["models"][m]["folds"][str(k)]["val_metrics"] for k in range(n_folds)] for m in done_models}
    nb_by_metric = {
        mk: compute_pairwise_nadeau_bengio(model_fold_metrics, fold_ratios, metric_key=mk, model_names=tuple(done_models))
        for mk in ("f1", "accuracy", "mcc", "roc_auc", "false_alarm_rate")
    }
    oof_saved = {"y_true": y_dev, **{f"prob_{m}": npz_buf[f"oof_prob_{m}"] for m in done_models}, **{f"pred_{m}": npz_buf[f"oof_pred_{m}"] for m in done_models}}
    oof_mcnemar = compute_pairwise_mcnemar(oof_saved, tuple(done_models))

    test_saved = {"y_true": npz_buf["y_test"]} if "y_test" in npz_buf else {}
    for m in done_models:
        test_saved[f"prob_{m}"] = npz_buf[f"test_prob_{m}"]
        test_saved[f"pred_{m}"] = npz_buf[f"test_pred_{m}"]
    test_mcnemar = compute_pairwise_mcnemar(test_saved, tuple(done_models))

    summary_file = data_root / "split_summary.json"
    sdata = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    leakage_audit = sdata.get("leakage_audit", {})
    cross_stage = sdata.get("cross_stage_audit")

    # ขั้นที่ 5: บันทึกผล CV ฉบับเต็มลง cv_{dataset}.json + cv_{dataset}_oof.npz แบบ atomic
    cv_report = {
        "config": run_cfg, "classes": classes, "n_clusters": cv_plan["n_clusters"],
        "largest_cluster_size": cv_plan["largest_cluster_size"], "split_seed": cv_plan["split_seed"],
        "zero_leakage_all_folds": True, "fold_audits": cv_plan["fold_audits"],
        "models": {
            m: {
                "cv_summary": state["models"][m]["cv_summary"],
                "oof_threshold": state["models"][m]["oof_threshold"],
                "oof_bin_f1": state["models"][m]["oof_bin_f1"],
                "oof_metrics": state["models"][m]["oof_metrics"],
                "refit_epochs": state["models"][m]["refit_epochs"],
                "folds": [state["models"][m]["folds"][str(k)] for k in range(n_folds)],
                "test_metrics": state["models"][m]["test_metrics"],
            }
            for m in done_models
        },
        "nadeau_bengio_tests": nb_by_metric["f1"],
        "nadeau_bengio_by_metric": nb_by_metric,
        "oof_mcnemar_tests": oof_mcnemar,
        "test_mcnemar_tests": test_mcnemar,
        "leakage_audit": leakage_audit,
        **({"cross_stage_audit": cross_stage} if cross_stage is not None else {}),
    }
    cv_json_path, cv_oof_path = r_dir / f"cv_{dataset_name}.json", r_dir / f"cv_{dataset_name}_oof.npz"
    _atomic_write_json(cv_json_path, cv_report)
    _atomic_savez(
        cv_oof_path,
        y_dev=y_dev, fold_id=fold_id,
        **{f"prob_{m}": npz_buf[f"oof_prob_{m}"] for m in done_models},
        **{f"pred_{m}": npz_buf[f"oof_pred_{m}"] for m in done_models},
    )

    # บันทึกผลชุด Held-Out Test ลง classifier{suffix}_metrics.json + .npz (คง schema เดิม 100% เพื่อเข้ากันได้กับสคริปต์อื่น)
    suffix = "_multiclass" if dataset_name == "multiclass" else ""
    metrics_file, preds_file = r_dir / f"classifier{suffix}_metrics.json", r_dir / f"classifier{suffix}_predictions.npz"
    all_test_metrics = {m: state["models"][m]["test_metrics"] for m in done_models}
    all_test_metrics["mcnemar_tests"] = test_mcnemar
    all_test_metrics["nadeau_bengio_tests"] = nb_by_metric["f1"]
    all_test_metrics["leakage_audit"] = leakage_audit
    if cross_stage is not None:
        all_test_metrics["cross_stage_audit"] = cross_stage
    _atomic_write_json(metrics_file, all_test_metrics)
    if test_saved:
        _atomic_savez(preds_file, **test_saved)

    # ลบไฟล์ partial เฉพาะเมื่อครบ ALL_MODELS ทั้ง 3 โมเดลเท่านั้น (หากรันทีละโมเดลจะคง partial ไว้ต่อรอบหน้า)
    if set(ALL_MODELS).issubset(set(done_models)):
        for p_old in (partial_json, partial_npz):
            if p_old.exists():
                p_old.unlink()
        print(f"ครบทั้ง 3 โมเดลแล้ว — ลบไฟล์ partial และบันทึกผลสมบูรณ์ที่ {cv_json_path} และ {metrics_file}", flush=True)
    else:
        print(f"บันทึกผล CV ที่ {cv_json_path} และคงไฟล์ partial ไว้สำหรับทำต่อโมเดลที่เหลือ ({len(done_models)}/{len(ALL_MODELS)})", flush=True)
    return cv_report


# ==============================================================================
# ส่วนที่ 11: จุดเริ่มต้น Command Line (CLI Entry Point & Mode Routing)
# ==============================================================================
if __name__ == "__main__":
    # กำหนดพารามิเตอร์ทั้งหมดที่รับจากบรรทัดคำสั่ง
    p = argparse.ArgumentParser(description="เทรนและเปรียบเทียบ 3 โมเดลจำแนกประเภทอุบัติเหตุ (รองรับ Stratified Group 5-Fold CV)")
    p.add_argument("--dataset", choices=["multiclass", "binary"], default="multiclass", help="เลือกชุดข้อมูล 4 คลาสหรือ 2 คลาส")
    p.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS), help="เลือกโมเดลที่จะเทรน/ทดสอบ")
    p.add_argument("--cv-folds", type=int, default=5, help="จำนวน fold สำหรับ Stratified Group K-Fold CV (0 = โหมด train/val เดี่ยวแบบเดิม)")
    p.add_argument("--no-resume", action="store_true", help="เริ่มรอบ CV ใหม่โดยไม่โหลดสถานะค้างจากไฟล์ *_partial.*")
    p.add_argument("--epochs", type=int, default=10, help="จำนวนรอบการเทรนต่อ fold/โมเดล")
    p.add_argument("--batch-size", type=int, default=32, help="ขนาด batch (เท่ากันทุกโมเดลเพื่อควบคุมตัวแปร)")
    p.add_argument("--lr", type=float, default=3e-4, help="ค่า learning rate")
    p.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    p.add_argument("--models-dir", type=Path, default=None, help="โฟลเดอร์ไฟล์ .pt (ค่าเริ่มต้น: models หรือ models/multiclass)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="โฟลเดอร์บันทึกผลเมตริก/CV (ค่าเริ่มต้น: results)")
    p.add_argument("--limit-per-class", type=int, default=0, help="จำกัดจำนวนภาพต่อคลาส (0 = ทั้งหมด; ใช้สำหรับ smoke test บน CPU)")
    p.add_argument("--seed", type=int, default=SEED, help="ค่าสุ่มคงที่ (ค่าเริ่มต้น 42)")
    p.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    p.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล .pt ที่มีอยู่บนชุด Test")
    p.add_argument("--rebuild", action="store_true", help="สร้างชุดข้อมูลใหม่ทับของเดิม")
    args = p.parse_args()

    # ตรวจสอบเงื่อนไขความถูกต้องของอาร์กิวเมนต์ก่อนเริ่มงาน
    if args.cv_folds < 0 or args.cv_folds == 1:
        p.error("--cv-folds ต้องเป็น 0 (ปิด CV) หรือ >= 2")
    if args.limit_per_class < 0:
        p.error("--limit-per-class ต้อง >= 0")

    # ตัดชื่อโมเดลซ้ำโดยคงลำดับเดิม เลือกโฟลเดอร์เก็บ .pt และเตรียมชุดข้อมูลที่ผ่านตรวจ 0/0/0 ให้พร้อม
    selected_models = list(dict.fromkeys(args.models))
    resolved_dir = args.models_dir or (MULTICLASS_MODELS_DIR if args.dataset == "multiclass" else MODELS_DIR)
    data_dir = prepare_multiclass_dataset(args.rebuild, args.seed) if args.dataset == "multiclass" else prepare_binary_dataset(args.rebuild, args.seed)

    # เส้นทางการทำงาน 3 โหมดหลัก:
    #   โหมด 1 (--prepare-only)          : จบหลังเตรียมชุดข้อมูลและตรวจ 0/0/0 เสร็จ
    #   โหมด 2 (CV Mode: --cv-folds >= 2): รัน Stratified Group K-Fold CV + OOF + Refit + Held-Out Test (ค่าเริ่มต้นของงานวิจัย)
    #   โหมด 3 (--eval-only หรือ --cv-folds 0): วัดผล checkpoint ที่มีอยู่ หรือเทรนแบบ Single Split เดี่ยว
    if args.prepare_only:
        pass
    elif not args.eval_only and args.cv_folds >= 2:
        run_cv_experiment(
            dataset_name=args.dataset, data_dir=data_dir, model_names=selected_models, n_folds=args.cv_folds,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device,
            models_dir=resolved_dir, results_dir=args.results_dir, seed=args.seed,
            no_resume=args.no_resume, limit_per_class=args.limit_per_class,
        )
    else:
        # โหมด Single-Split Train หรือ --eval-only: โหลดเมตริก/คำทำนายเดิมเพื่อผสานผลกรณีรันทีละโมเดล
        r_dir = Path(args.results_dir)
        r_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_multiclass" if args.dataset == "multiclass" else ""
        metrics_file, preds_file = r_dir / f"classifier{suffix}_metrics.json", r_dir / f"classifier{suffix}_predictions.npz"
        # ล้างไฟล์เดิมทั้งหมดเมื่อสั่ง --rebuild หรือเทรนครบทั้ง 3 โมเดลใหม่ในรอบเดียว
        fresh = args.rebuild or ((not args.eval_only) and (set(selected_models) == set(ALL_MODELS)))
        all_metrics = {} if fresh else (json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {})
        if fresh or not preds_file.exists():
            saved_preds = {}
        else:
            with np.load(preds_file) as z:
                saved_preds = {k: z[k] for k in z.files}

        processed_models: set[str] = set()
        for m_name in selected_models:
            if args.eval_only:
                m_res, y_true, y_prob = eval_one_model(m_name, data_dir, args.batch_size, args.device, resolved_dir, args.seed, args.limit_per_class)
                # รักษาประวัติการเทรน/ค่า CV เดิมจากไฟล์เมตริกไว้ไม่ให้หายเมื่อรัน --eval-only
                keep_keys = ("train_seconds", "history", "refit_history", "val_best_f1", "cv_mean_f1", "cv_std_f1", "cv_ci95_f1", "refit_epochs", "cv_folds") + (("val_best_bin_f1",) if len(m_res["classes"]) == 2 else ())
                for k in keep_keys:
                    if k in all_metrics.get(m_name, {}) and k not in m_res:
                        m_res[k] = all_metrics[m_name][k]
            else:
                m_res, y_true, y_prob = train_one_model(m_name, data_dir, args.epochs, args.batch_size, args.lr, args.device, resolved_dir, args.seed, args.limit_per_class)
            # ป้องกันคำทำนายค้างจากชุด Test เก่า (เช่น หลัง --rebuild หรือเปลี่ยน --limit-per-class) ปนกับชุด Test ใหม่
            if "y_true" in saved_preds and (len(saved_preds["y_true"]) != len(y_true) or not np.array_equal(saved_preds["y_true"], y_true)):
                saved_preds = {}
                for stale_m in ALL_MODELS:
                    if stale_m not in processed_models:
                        all_metrics.pop(stale_m, None)
                all_metrics.pop("mcnemar_tests", None)
            all_metrics[m_name] = m_res
            processed_models.add(m_name)
            saved_preds["y_true"] = y_true
            saved_preds[f"prob_{m_name}"] = y_prob.astype(np.float32)
            saved_preds[f"pred_{m_name}"] = predict_from_probs(y_prob, threshold=m_res.get("best_val_threshold")).astype(np.int64)

        # คำนวณ Exact McNemar + Holm-Bonferroni ใหม่ทุกคู่ แนบผล leakage audit แล้วบันทึกแบบ atomic
        all_metrics["mcnemar_tests"] = compute_pairwise_mcnemar(saved_preds, ALL_MODELS)
        summary_file = data_dir / "split_summary.json"
        if summary_file.is_file():
            sdata = json.loads(summary_file.read_text(encoding="utf-8"))
            all_metrics["leakage_audit"] = sdata.get("leakage_audit", {})
            if "cross_stage_audit" in sdata:
                all_metrics["cross_stage_audit"] = sdata["cross_stage_audit"]
        _atomic_write_json(metrics_file, all_metrics)
        _atomic_savez(preds_file, **saved_preds)
        print(f"บันทึกเมตริกและผลสถิติครบถ้วนที่ {metrics_file} และ {preds_file}")
