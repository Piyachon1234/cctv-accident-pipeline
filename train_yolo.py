"""สคริปต์เตรียมข้อมูล เทรน และประเมินผลโมเดลตรวจจับอุบัติเหตุ YOLO26m (Stage 1 Detector — 1 คลาส: accident)

บทบาทในสถาปัตยกรรมระบบตรวจจับอุบัติเหตุ 2 ขั้นตอน (2-Stage CCTV Accident Pipeline):
    - Stage 1 (ไฟล์นี้ — YOLO26m Object Detector): รับเฟรมภาพจากกล้อง CCTV ขนาดเต็มเฟรม (640x640)
      แล้วตรวจจับและตีกรอบตำแหน่งเหตุการณ์อุบัติเหตุ (1 คลาส: `0: accident`) เพื่อส่งภาพตัดเฉพาะกรอบ (Crop)
      ต่อไปให้ Stage 2A (Binary Verifier) ยืนยันซ้ำและ Stage 2B (4-Class Subtype Classifier) จำแนกประเภทการชน

อินพุตหลัก (Inputs):
    - ข้อมูลดิบจาก 3 แหล่งใน `data/raw/{bmd45_normal_cctv, hf_cctv_accidents, hf_hien_accidents}/metadata.jsonl`
    - น้ำหนักตั้งต้น (Pretrained Base Weights): `models/base/yolo26m.pt`

เอาต์พุตหลัก (Outputs):
    - ชุดข้อมูลพร้อมเทรน YOLO ที่ผ่านการรับรองการกันข้อมูลรั่ว 3 ชั้น (0/0/0 Zero-Leakage):
      `data/yolo_dataset/{images, labels, data.yaml, split_summary.json}`
    - น้ำหนักโมเดลที่ดีที่สุด: `models/yolo26m_best.pt`
    - ผลประเมินละเอียดบนชุด Validation (พร้อม conf sweep) และ Held-Out Test: `results/yolo_metrics.json`
    - กราฟและ checkpoint ระหว่างเทรน: `results/yolo_train/`

โหมดการใช้งานหลัก (CLI Modes):
    - `--prepare-only` : เตรียมและแบ่งชุดข้อมูล `data/yolo_dataset` พร้อมตรวจการรั่วไหล 3 ชั้นอย่างเดียว (ยังไม่เทรน)
    - `--eval-only`    : โหลด `models/yolo26m_best.pt` (หรือ `--weights`) มาจูน conf บน Val แล้ววัดผลบน Test
    - `--rebuild`      : บังคับสร้างชุดข้อมูล `data/yolo_dataset` ใหม่ทับของเดิม
    - `--resume`       : สานต่อการเทรนจาก `results/yolo_train/weights/last.pt` กรณีถูกขัดจังหวะ
    - (ค่าเริ่มต้น)     : เตรียมข้อมูล -> เทรน YOLO26m -> คัดลอก `best.pt` -> จูน conf บน Val -> วัดผลบน Test
"""

# --- นำเข้าไลบรารีมาตรฐานของ Python ---
import argparse          # จัดการพารามิเตอร์บรรทัดคำสั่ง (CLI arguments)
import gc                # เรียก Garbage Collector คืน RAM หลังจบแต่ละขั้นตอน
import json              # อ่าน/เขียนไฟล์ผลลัพธ์ JSON (split_summary.json, yolo_metrics.json)
import math              # ตรวจสอบค่าตัวเลขจำกัด (math.isfinite) ป้องกัน NaN/Inf
import shutil            # คัดลอกภาพ/ไฟล์น้ำหนัก (copy2) และลบโฟลเดอร์ชั่วคราว (rmtree)
from pathlib import Path # จัดการพาธไฟล์ข้ามระบบปฏิบัติการอย่างปลอดภัย

# --- นำเข้าไลบรารีประมวลผลตัวเลข คอนฟิก YAML และเฟรมเวิร์ก YOLO ---
import numpy as np             # คำนวณ interpolation ของเส้นโค้ง Precision/Recall และจัดการ NaN
import yaml                    # สร้างไฟล์ data.yaml ตามรูปแบบมาตรฐานของ Ultralytics YOLO
from ultralytics import YOLO # คลาสหลักสำหรับโหลด เทรน และประเมินโมเดล YOLO26m

# --- นำเข้าชุดเครื่องมือกันข้อมูลรั่ว 3 ชั้นและการจัดการอุปกรณ์จาก train_classifier.py ---
# ออกแบบให้ใช้แหล่งความจริงเดียว (Single Source of Truth) เพื่อให้เกณฑ์ MD5, 64-bit dHash (<=6),
# Union-Find Clustering, Group Split 70/15/15, Seed และ Device Selection ตรงกัน 100% ระหว่าง Stage 1 และ Stage 2
from train_classifier import (
    DHASH_THRESHOLD,              # เกณฑ์ระยะ Hamming สูงสุดของ dHash ที่ถือว่าเป็นภาพใกล้เคียงซ้ำ (= 6 บิต จาก 64 บิต)
    SEED,                         # ค่าสุ่มตั้งต้นกลางของทั้งโครงการ (= 42) เพื่อทำซ้ำผลทดลองได้ (Reproducibility)
    _check_split_pairs,           # ตรวจการซ้อนทับครบ 3 ชั้น (video_id, MD5, dHash<=6) ระหว่างทุกคู่ train/val/test
    _clear_device_cache,          # ล้างหน่วยความจำ GPU (MPS/CUDA) ป้องกัน OOM บนเครื่อง RAM จำกัด
    _summary_verified,            # ตรวจว่า split_summary.json มีอยู่จริงและยืนยัน zero_leakage_verified = True แล้ว
    cluster_zero_leakage_records, # ผสาน video_id + ภาพใกล้เคียงซ้ำ (dHash<=6) เป็น cluster_id ด้วย Union-Find + Percolation Guard
    compute_md5_and_dhash,        # อ่านภาพ 1 ครั้งเพื่อคำนวณทั้ง Exact MD5 และ 64-bit dHash
    group_split_70_15_15,         # แบ่งข้อมูลระดับ cluster_id เป็น train 70% / val 15% / test 15% ด้วย GroupShuffleSplit
    load_dedup_records,           # ชั้นที่ 1: โหลด metadata.jsonl และตัดภาพซ้ำเป๊ะด้วย MD5 พร้อมคำนวณ dHash
    seed_everything,              # ล็อก random seed ของ Python, NumPy, PyTorch (CPU/CUDA/MPS)
    select_device,                # เลือกฮาร์ดแวร์ประมวลผลอัตโนมัติตามลำดับ CUDA -> Apple MPS -> CPU
)

# --- ค่าคงที่ของพาธและพารามิเตอร์หลัก ---
RAW_DIR = Path("data/raw")                   # โฟลเดอร์รวมข้อมูลดิบจากแหล่งภายนอกทุกชุด
YOLO_DIR = Path("data/yolo_dataset")         # โฟลเดอร์ปลายทางชุดข้อมูลรูปแบบ YOLO (images/, labels/, data.yaml)
BASE_WEIGHTS = Path("models/base/yolo26m.pt")# น้ำหนักตั้งต้น YOLO26m ที่ผ่าน Pretraining บน COCO (ใช้ทำ Transfer Learning)
BEST_WEIGHTS = Path("models/yolo26m_best.pt")# ตำแหน่งเก็บน้ำหนัก YOLO26m ที่ดีที่สุดหลังเทรน เพื่อนำไปใช้งานจริงใน detect.py
RESULTS_DIR = Path("results")                # โฟลเดอร์เก็บรายงานเมตริกและผลเทรนทั้งหมด
# รายชื่อแหล่งข้อมูลดิบ 3 ชุดสำหรับ Stage 1:
#   1) bmd45_normal_cctv  : ภาพจราจรปกติจากกล้อง CCTV (Negative / Background samples ลด False Alarm)
#   2) hf_cctv_accidents  : ภาพเหตุการณ์อุบัติเหตุจากกล้อง CCTV พร้อมกรอบป้ายกำกับคลาส 5
#   3) hf_hien_accidents  : ภาพอุบัติเหตุบนถนนเพิ่มเติมเพื่อเพิ่มความหลากหลายของมุมกล้องและสภาพแสง
RAW_SOURCES = ("bmd45_normal_cctv", "hf_cctv_accidents", "hf_hien_accidents")
# ตารางกวาดเกณฑ์ความมั่นใจ (Confidence Threshold Grid) ช่วง 0.20..0.60 เพิ่มทีละ 0.05 (รวม 9 ค่า)
# เหตุผลที่เลือกช่วงนี้: ต่ำกว่า 0.20 มักเกิด False Positive สูงบน CCTV ส่วนสูงกว่า 0.60 เสี่ยงพลาดอุบัติเหตุจริง (Recall ตก)
# และจะกวาดเฉพาะบนชุด Validation เท่านั้น แล้วล็อกค่าที่ดีที่สุดไปวัดผลบนชุด Held-Out Test เพื่อไม่ให้เกิด Data Snooping
VAL_CONF_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)  # ช่วงกวาดเกณฑ์ความมั่นใจบนชุด val


def audit_yolo_splits(yolo_dir: Path, sample_to_vid: dict[str, str], threshold: int = DHASH_THRESHOLD) -> dict:
    """ตรวจสอบการรั่วไหลของข้อมูลหลังแบ่งไฟล์จริงบนดิสก์ครบ 3 ชั้น (Post-Split Leakage Audit)

    หน้าที่หลัก (Purpose):
        สแกนไฟล์ภาพ `.jpg` จริงทุกไฟล์ในโฟลเดอร์ `images/train`, `images/val`, `images/test`
        แล้วตรวจสอบการซ้อนทับระหว่างทุกคู่ split (`train vs val`, `train vs test`, `val vs test`)
        ครบ 3 ชั้น ได้แก่: (1) `video_id` เดียวกัน, (2) Exact MD5 ซ้ำกัน, และ (3) 64-bit dHash
        ที่มีระยะ Hamming <= `threshold` หากพบการรั่วไหลแม้แต่ 1 คู่จะโยน `RuntimeError` ทันที (Fail-Fast)

    พารามิเตอร์ (Inputs):
        yolo_dir (Path): พาธโฟลเดอร์ชุดข้อมูล YOLO (เช่น `data/yolo_dataset`)
        sample_to_vid (dict[str, str]): ตารางแมปชื่อไฟล์ (stem / sample_id) -> `video_id` จริง
        threshold (int): เกณฑ์ระยะ Hamming ของ 64-bit dHash (ค่าเริ่มต้น `DHASH_THRESHOLD = 6`)

    ค่าที่คืนกลับ (Returns):
        dict: รายงานผลตรวจการรั่วไหลของทุกคู่ split พร้อมคีย์ `zero_leakage_verified = True`
    """
    # อ่านไฟล์ภาพจริงบนดิสก์ทีละ split และสร้างรายการ tuple (video_id, md5_hex, dhash_uint64)
    split_rows = {
        sp: [(sample_to_vid.get(p.stem, p.stem), fp[0], fp[1])
             for p in sorted((yolo_dir / "images" / sp).glob("*.jpg")) if (fp := compute_md5_and_dhash(p)) is not None]
        for sp in ("train", "val", "test")
    }
    # เปรียบเทียบทุกคู่ split ทั้ง 3 คู่ด้วยฟังก์ชันกลางจาก train_classifier.py
    audit = _check_split_pairs(split_rows, threshold=threshold)
    # บังคับเงื่อนไข 0/0/0 อย่างเคร่งครัด: หากพบการซ้ำข้าม split แม้แต่ชั้นเดียวให้หยุดทันที
    if not audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้ามชุดข้อมูล YOLO หลังการแบ่ง: {json.dumps(audit, ensure_ascii=False)}")
    return audit


def backfill_yolo_split_manifest(yolo_dir: Path = YOLO_DIR, raw_dir: Path = RAW_DIR) -> dict:
    """เติมตารางแมปปิ้ง `vid_to_split` / `sample_to_split` / `sample_to_vid` ลงใน `split_summary.json` เดิม

    หน้าที่หลัก (Purpose):
        รองรับกรณีที่ชุดข้อมูล `data/yolo_dataset` ถูกสร้างไว้แล้วในรุ่นก่อนหน้า (ยังไม่มีฟิลด์แมปปิ้งสำหรับ
        Cross-Stage Alignment) โดยจะไล่อ่านภาพที่มีอยู่จริงใน `images/{train,val,test}` จับคู่กับ `metadata.jsonl`
        แล้วเขียนตารางแมปปิ้งเพิ่มลงใน `split_summary.json` โดยไม่แตะต้องหรือเคลื่อนย้ายไฟล์ภาพ/เลเบลใดๆ
        เพื่อให้ Stage 2A (`prepare_binary_dataset`) สามารถยึด split ให้ตรงกับ Stage 1 YOLO ได้ 100%

    พารามิเตอร์ (Inputs):
        yolo_dir (Path): โฟลเดอร์ชุดข้อมูล YOLO ที่มีอยู่แล้ว (ค่าเริ่มต้น `YOLO_DIR`)
        raw_dir (Path): โฟลเดอร์ข้อมูลดิบต้นทางที่มี `metadata.jsonl` (ค่าเริ่มต้น `RAW_DIR`)

    ค่าที่คืนกลับ (Returns):
        dict: เนื้อหา `split_summary.json` ฉบับอัปเดตที่มีตารางแมปปิ้งครบทั้ง 3 ตาราง
    """
    # ตรวจสอบว่ามีไฟล์ split_summary.json อยู่จริงก่อนอัปเดต
    summary_file = yolo_dir / "split_summary.json"
    if not summary_file.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ {summary_file} สำหรับเติมข้อมูลแมปปิ้ง split")
    # รวบรวมตาราง sample_id -> video_id จาก metadata.jsonl ของข้อมูลดิบทั้ง 3 แหล่ง
    raw_s2v: dict[str, str] = {}
    for src in RAW_SOURCES:
        mf = raw_dir / src / "metadata.jsonl"
        if not mf.is_file():
            continue
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                item = json.loads(ln)
                raw_s2v[item["sample_id"]] = item.get("video_id", item["sample_id"])

    # สแกนภาพจริงในแต่ละ split เพื่อสร้างตารางแมปทั้ง 3 ตาราง พร้อมตรวจซ้ำว่าไม่มี video_id ใดอยู่ข้าม split
    sample_to_split, sample_to_vid, vid_to_split = {}, {}, {}
    for sp in ("train", "val", "test"):
        for img_p in sorted((yolo_dir / "images" / sp).glob("*.jpg")):
            sid = img_p.stem
            vid = raw_s2v.get(sid, sid)
            if vid in vid_to_split and vid_to_split[vid] != sp:
                raise RuntimeError(f"พบ video_id={vid} ซ้ำข้าม split ({vid_to_split[vid]} vs {sp}) ใน {yolo_dir}")
            sample_to_split[sid], sample_to_vid[sid], vid_to_split[vid] = sp, vid, sp

    # ผสานตารางแมปปิ้งเข้ากับ split_summary.json เดิมแล้วบันทึกกลับลงดิสก์
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summary.update({"vid_to_split": vid_to_split, "sample_to_split": sample_to_split, "sample_to_vid": sample_to_vid})
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def prepare_yolo_dataset(rebuild: bool = False, seed: int = SEED) -> Path:
    """เตรียมและแบ่งชุดข้อมูล YOLO (1 คลาส: accident) พร้อมระบบป้องกันข้อมูลรั่วไหล 3 ชั้น

    หน้าที่หลัก (Purpose):
        สร้างโครงสร้างชุดข้อมูลมาตรฐานของ Ultralytics YOLO (`images/{train,val,test}`,
        `labels/{train,val,test}`, `data.yaml`, `split_summary.json`) จากข้อมูลดิบ 3 แหล่ง
        โดยใช้แนวทางป้องกันข้อมูลรั่วไหล (Zero-Leakage) 3 ชั้น ได้แก่:
          - ชั้นที่ 1: ตัดภาพซ้ำเป๊ะข้ามทุกแหล่งด้วย Exact MD5 (`load_dedup_records`)
          - ชั้นที่ 2: ผสานเฟรมจาก `video_id` เดียวกันและภาพใกล้เคียงซ้ำ (`dHash <= 6`) เป็น `cluster_id` เดียว
            ด้วย Union-Find + Percolation Guard แล้วแบ่งระดับคลัสเตอร์ 70/15/15 (`group_split_70_15_15`)
          - ชั้นที่ 3: ตรวจสอบไฟล์จริงหลังคัดลอกลงดิสก์ด้วย `audit_yolo_splits` ยืนยัน 0/0/0
        นอกจากนี้ยังแปลงคลาสกรอบป้ายกำกับเฉพาะอุบัติเหตุ (คลาส 5 ในข้อมูลดิบ -> คลาส 0 ใน YOLO)
        ส่วนภาพจราจรปกติจะเขียนไฟล์ `.txt` ว่าง (Background Image) เพื่อสอนโมเดลไม่ให้ตีกรอบรถปกติผิด

    พารามิเตอร์ (Inputs):
        rebuild (bool): หากเป็น `True` จะล้างและสร้างชุดข้อมูลใหม่ทั้งหมด หาก `False` จะข้ามเมื่อชุดเดิมผ่าน audit แล้ว
        seed (int): ค่า random seed สำหรับ `GroupShuffleSplit` (ค่าเริ่มต้น `42`)

    ค่าที่คืนกลับ (Returns):
        Path: พาธของไฟล์ `data/yolo_dataset/data.yaml` ที่พร้อมส่งให้ `YOLO.train()` / `YOLO.val()`
    """
    # ตรวจสอบแคช: หากมี data.yaml และ split_summary.json ที่ยืนยัน zero_leakage แล้ว (และไม่ได้สั่ง --rebuild) ให้ข้ามได้
    data_yaml, summary_file = YOLO_DIR / "data.yaml", YOLO_DIR / "split_summary.json"
    if not rebuild and data_yaml.exists() and _summary_verified(summary_file):
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        # หากไฟล์ summary เดิมยังไม่มีตารางแมปปิ้ง Cross-Stage ให้เติมแบบไม่แก้ภาพ/เลเบลทันที
        if not ("vid_to_split" in existing and "sample_to_split" in existing and "sample_to_vid" in existing):
            backfill_yolo_split_manifest(YOLO_DIR, RAW_DIR)
            print(f"เติมแมปปิ้ง vid_to_split/sample_to_split ลงใน {summary_file} เรียบร้อย (ไม่เปลี่ยนแปลงภาพ/เลเบล)")
        print(f"พบชุดข้อมูล YOLO ที่ผ่านการตรวจสอบการรั่วแล้วที่ {YOLO_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return data_yaml

    # ชั้นที่ 1-2: โหลดตัดซ้ำ MD5 + จัดกลุ่ม video_id/dHash<=6 เป็น cluster_id แล้วแบ่ง 70/15/15
    records, raw_loaded, md5_dups = load_dedup_records([RAW_DIR / s / "metadata.jsonl" for s in RAW_SOURCES])
    if not records:
        raise FileNotFoundError(f"ไม่พบข้อมูลภาพดิบสำหรับสร้างชุดข้อมูล YOLO ใน {RAW_DIR} ({', '.join(RAW_SOURCES)})")
    records, cluster_stats = cluster_zero_leakage_records(records, threshold=DHASH_THRESHOLD)
    split_map = group_split_70_15_15(records, seed=seed)

    # ล้างโฟลเดอร์ images และ labels เดิมของทั้ง 3 split ก่อนคัดลอกใหม่ เพื่อไม่ให้มีไฟล์เก่าตกค้าง
    for sp in ("train", "val", "test"):
        for sub in ("images", "labels"):
            shutil.rmtree(YOLO_DIR / sub / sp, ignore_errors=True)
            (YOLO_DIR / sub / sp).mkdir(parents=True, exist_ok=True)

    # คัดลอกภาพและแปลงเฉพาะกรอบอุบัติเหตุ (คลาส 5 ในข้อมูลดิบ -> คลาส 0 ของโมเดล 1 คลาส, ภาพปกติ = ไฟล์ว่าง)
    counts, sample_to_vid, sample_to_split, vid_to_split = {}, {}, {}, {}
    for sp, items in split_map.items():
        acc_imgs = 0
        for item in items:
            sid, vid = item["sample_id"], item["video_id"]
            # บันทึกตารางแมปปิ้งไว้ลง split_summary.json สำหรับตรวจ audit และทำ Cross-Stage Pinning กับ Stage 2A
            sample_to_vid[sid], sample_to_split[sid], vid_to_split[vid] = vid, sp, sp
            shutil.copy2(item["image_path"], YOLO_DIR / "images" / sp / f"{sid}.jpg")
            # คัดกรองเฉพาะบรรทัดป้ายกำกับที่ class_id == 5 (อุบัติเหตุ) และรีแมปเป็นคลาส 0 โดยคงพิกัด (xc, yc, w, h) เดิม
            acc_lines = []
            if item["label_path"] and item["label_path"].exists():
                for ln in item["label_path"].read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) == 5 and int(float(parts[0])) == 5:
                        acc_lines.append("0 " + " ".join(parts[1:]))
            acc_imgs += bool(acc_lines)
            # ภาพที่ไม่มีกรอบอุบัติเหตุจะได้ไฟล์ .txt ว่าง ซึ่ง Ultralytics ใช้เป็น negative/background sample
            (YOLO_DIR / "labels" / sp / f"{sid}.txt").write_text("\n".join(acc_lines) + ("\n" if acc_lines else ""), encoding="utf-8")
        counts[sp] = {"total": len(items), "accident_frames": acc_imgs, "normal_frames": len(items) - acc_imgs}

    # ชั้นที่ 3: ตรวจสอบการรั่วไหลหลังเขียนไฟล์จริง (ต้องเป็น 0/0/0) และบันทึก split_summary.json + data.yaml
    post_audit = audit_yolo_splits(YOLO_DIR, sample_to_vid, threshold=DHASH_THRESHOLD)
    summary = {
        "seed": seed, "counts": counts,
        "videos_per_split": {s: len({r["video_id"] for r in items}) for s, items in split_map.items()},
        "clusters_per_split": {s: len({r["cluster_id"] for r in items}) for s, items in split_map.items()},
        "leakage_audit": {"raw_records_loaded": raw_loaded, "md5_duplicates_removed": md5_dups, **cluster_stats, **post_audit},
        "vid_to_split": vid_to_split, "sample_to_split": sample_to_split, "sample_to_vid": sample_to_vid,
    }
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # เขียน data.yaml โดยใช้พาธสัมบูรณ์ (resolve()) เพื่อไม่ให้ Ultralytics หลงโฟลเดอร์เมื่อรันจากต่าง cwd
    yaml_cfg = {"path": str(YOLO_DIR.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "nc": 1, "names": {0: "accident"}}
    data_yaml.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")
    print(f"เตรียมชุดข้อมูล YOLO เสร็จสิ้น (0/0/0 Leakage Verified): {json.dumps(counts, ensure_ascii=False)}")
    return data_yaml


def _extract_curve_at_conf(res, conf_val: float) -> tuple[float, float, float]:
    """ประมาณค่า Precision, Recall และ F1 ณ จุดเกณฑ์ความมั่นใจ `conf_val` จากเส้นโค้งของ Ultralytics

    หน้าที่หลัก (Purpose):
        Ultralytics `model.val()` คำนวณเส้นโค้ง Precision (`p_curve`) และ Recall (`r_curve`) ตลอดแกน
        confidence `px` (0.0..1.0) ในรอบเดียว ฟังก์ชันนี้จึงใช้การประมาณค่าเชิงเส้น (`np.interp`)
        เพื่ออ่านค่า (Precision, Recall, F1) ณ จุด `conf_val` ใดๆ ได้ทันทีโดยไม่ต้องรัน inference ซ้ำหลายรอบ
        ช่วยให้ประเมิน Test ณ เกณฑ์ `best_val_conf` ที่ล็อกจาก Val ได้อย่างแม่นยำ (แทนค่า default `mp`/`mr`
        ที่ Ultralytics แอบเลือกจากจุด max-F1 ของชุด Test เอง)

    พารามิเตอร์ (Inputs):
        res: อ็อบเจกต์ผลลัพธ์ `DetMetrics` จาก `model.val()`
        conf_val (float): ค่าเกณฑ์ความมั่นใจ (Confidence Threshold) ที่ต้องการอ่านค่า

    ค่าที่คืนกลับ (Returns):
        tuple[float, float, float]: ค่า `(precision, recall, f1)` ณ จุด `conf_val`
    """
    # ดึงแกน confidence (px) และเส้นโค้ง precision/recall จาก res.box
    px, pc, rc = (np.asarray(getattr(res.box, k, []), dtype=np.float64) for k in ("px", "p_curve", "r_curve"))
    if not (px.size and pc.size and rc.size):
        # กรณีไม่มีข้อมูลเส้นโค้ง (เช่น ชุดข้อมูลว่างหรือมีกรณีขอบ) ให้ถอยกลับไปใช้ค่าเฉลี่ย mp/mr
        p, r = float(np.nan_to_num(res.box.mp)), float(np.nan_to_num(res.box.mr))
    else:
        # ใช้ linear interpolation บนเส้นโค้ง (ถ้ามีหลายคลาสให้เฉลี่ยตามแกนคลาส axis=0 ก่อน)
        p = float(np.nan_to_num(np.interp(conf_val, px, pc.mean(axis=0) if pc.ndim > 1 else pc)))
        r = float(np.nan_to_num(np.interp(conf_val, px, rc.mean(axis=0) if rc.ndim > 1 else rc)))
    # คำนวณ Harmonic Mean (F1 = 2PR / (P + R)) พร้อมกันหารด้วยศูนย์ด้วย max(1e-9, p + r)
    return p, r, 2 * p * r / max(1e-9, p + r)


def _run_yolo_val(model: YOLO, yaml_path: Path, split: str, imgsz: int, batch: int, dev: str, name: str):
    """รัน `model.val()` บน split ที่กำหนด แล้วเก็บกวาดโฟลเดอร์ชั่วคราวทันทีด้วย `finally`

    หน้าที่หลัก (Purpose):
        ห่อหุ้มการเรียก `model.val()` เพื่อตั้งค่ามาตรฐาน (`workers=0` ป้องกันปัญหา multiprocessing บน macOS/MPS,
        `plots=False` ลดเวลาและไฟล์ขยะ) และรับประกันว่าโฟลเดอร์ชั่วคราวใต้ `results/<name>` จะถูกลบทิ้งเสมอ
        แม้เกิดข้อยกเว้นระหว่างประเมินผล

    พารามิเตอร์ (Inputs):
        model (YOLO): โมเดล YOLO ที่โหลดน้ำหนักแล้ว
        yaml_path (Path): พาธไฟล์ `data.yaml`
        split (str): ชื่อชุดข้อมูลที่จะวัดผล (`"val"` หรือ `"test"`)
        imgsz (int): ขนาดภาพอินพุต (พิกเซล เช่น 640)
        batch (int): ขนาด batch ต่อรอบ
        dev (str): อุปกรณ์คำนวณ (`"mps"`, `"cuda"`, `"cpu"`)
        name (str): ชื่อโฟลเดอร์รันชั่วคราวภายใต้ `results/`

    ค่าที่คืนกลับ (Returns):
        DetMetrics: ผลลัพธ์การประเมินจาก Ultralytics (ประกอบด้วย `box.px`, `p_curve`, `r_curve`, `map50`, `map`, `speed`)
    """
    try:
        return model.val(
            data=str(yaml_path), split=split, imgsz=imgsz, batch=batch, device=dev, workers=0,
            project=str(RESULTS_DIR.resolve()), name=name, exist_ok=True, plots=False,
        )
    finally:
        # ลบโฟลเดอร์เอาต์พุตชั่วคราวทุกครั้งเพื่อให้โฟลเดอร์ results/ สะอาด
        shutil.rmtree(RESULTS_DIR / name, ignore_errors=True)


def evaluate_yolo(
    weights: Path | None = None, data_yaml: Path | None = None, imgsz: int = 640, batch: int = 8,
    device: str | None = None, epochs: int | None = None, seed: int = SEED,
    close_mosaic: int | None = None, warmup_epochs: float | None = None,
) -> dict:
    """ประเมินผล YOLO26m อย่างเคร่งครัด: จูนเกณฑ์ `conf` บนชุด Val เท่านั้น แล้ววัดผลจริงบนชุด Held-Out Test

    หน้าที่หลัก (Purpose):
        ดำเนินการประเมินผลตามหลักระเบียบวิธีวิจัยที่ปราศจาก Data Snooping:
          1) รันประเมินบนชุด `val` และกวาดเกณฑ์ `VAL_CONF_GRID` (0.20..0.60) เพื่อเลือก `best_val_conf` ที่ให้ F1 สูงสุด
          2) นำ `best_val_conf` ที่ล็อกแล้วไปอ่านค่า Precision / Recall / F1 บนชุด `test` พร้อมเก็บค่า
             `mAP@0.5`, `mAP@0.5:0.95`, `inference_ms`, `FPS` และ `test_max_f1_reference` (ไว้เปรียบเทียบอ้างอิงเท่านั้น)
          3) แนบรายงาน `leakage_audit` จาก `split_summary.json` และบันทึกผลทั้งหมดลง `results/yolo_metrics.json`

    พารามิเตอร์ (Inputs):
        weights (Path | None): พาธไฟล์ `.pt` ที่จะทดสอบ (ถ้าเป็น `None` ใช้ `BEST_WEIGHTS`)
        data_yaml (Path | None): พาธ `data.yaml` (ถ้าเป็น `None` จะเรียก `prepare_yolo_dataset(rebuild=False)`)
        imgsz (int): ขนาดภาพอินพุต (ค่าเริ่มต้น 640)
        batch (int): ขนาด batch ระหว่างวัดผล (ค่าเริ่มต้น 8 ปลอดภัยบน Apple M4 16GB)
        device (str | None): อุปกรณ์ประมวลผล (`None` = เลือกอัตโนมัติ)
        epochs (int | None): จำนวน epochs ที่เทรน (ใช้บันทึก metadata; ถ้า `None` จะดึงค่าเดิมจาก `yolo_metrics.json`)
        seed (int): ค่า random seed (ค่าเริ่มต้น 42)
        close_mosaic (int | None): ค่า `close_mosaic` ที่ใช้เทรน (ใช้บันทึก metadata)
        warmup_epochs (float | None): ค่า `warmup_epochs` ที่ใช้เทรน (ใช้บันทึก metadata)

    ค่าที่คืนกลับ (Returns):
        dict: พจนานุกรมเมตริกฉบับเต็มที่บันทึกไว้ใน `results/yolo_metrics.json`
    """
    # ตรวจสอบไฟล์น้ำหนักเป้าหมายและล็อก seed ก่อนเริ่มประเมิน
    weights_path = BEST_WEIGHTS if weights is None else Path(weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักโมเดล YOLO: {weights_path}")
    seed_everything(seed)

    # เตรียมพาธ data.yaml และเลือกอุปกรณ์ประมวลผล
    yaml_path, dev = data_yaml or prepare_yolo_dataset(rebuild=False, seed=seed), select_device(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # คงค่า epochs/hyperparams เดิมจากไฟล์เมตริกหากรัน --eval-only โดยไม่ระบุค่าใหม่ (ป้องกันข้อมูล metadata หาย)
    metrics_path = RESULTS_DIR / "yolo_metrics.json"
    prev_meta = {}
    if metrics_path.is_file():
        try:
            prev_meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            prev_meta = {}
    resolved_epochs = epochs if epochs is not None else prev_meta.get("epochs")
    resolved_close_mosaic = close_mosaic if close_mosaic is not None else prev_meta.get("close_mosaic")
    resolved_warmup = warmup_epochs if warmup_epochs is not None else prev_meta.get("warmup_epochs")
    best_model = YOLO(str(weights_path))

    try:
        # 1) กวาดเกณฑ์ conf บนชุด Validation เท่านั้น (ไม่แอบจูนบนชุด Test)
        val_res = _run_yolo_val(best_model, yaml_path, "val", imgsz, batch, dev, "yolo_val_eval")
        conf_sweep, best_val_conf, best_val_f1 = [], 0.40, -1.0
        for c in VAL_CONF_GRID:
            vp, vr, vf1 = _extract_curve_at_conf(val_res, c)
            conf_sweep.append({"conf": round(c, 2), "precision": round(vp, 4), "recall": round(vr, 4), "f1": round(vf1, 4)})
            # ใช้ margin 1e-12 ป้องกันความคลาดเคลื่อนทศนิยม float เมื่อ F1 เท่ากัน (คงค่า conf แรกที่ต่ำกว่าไว้ก่อน)
            if vf1 > best_val_f1 + 1e-12:
                best_val_f1, best_val_conf = vf1, c
        # อ่านสรุปผลบน Val ณ จุด best_val_conf พร้อมคำนวณความเร็ว inference (ms/เฟรม และ FPS)
        vp, vr, vf1 = _extract_curve_at_conf(val_res, best_val_conf)
        val_ms = float((getattr(val_res, "speed", {}) or {}).get("inference", 0.0))
        val_ms = val_ms if math.isfinite(val_ms) and val_ms > 0 else 0.0
        val_metrics = {
            "best_val_conf": round(best_val_conf, 2), "precision": round(vp, 4), "recall": round(vr, 4), "f1": round(vf1, 4),
            "map50": round(float(np.nan_to_num(val_res.box.map50)), 4), "map50_95": round(float(np.nan_to_num(val_res.box.map)), 4),
            "inference_ms": round(val_ms, 2), "fps": round(1000.0 / val_ms, 1) if val_ms > 0 else 0.0, "conf_sweep": conf_sweep,
        }

        # 2) วัดผลบนชุด Held-Out Test ณ เกณฑ์ best_val_conf ที่จูนจาก Val
        test_res = _run_yolo_val(best_model, yaml_path, "test", imgsz, batch, dev, "yolo_test")
        precision, recall, f1 = _extract_curve_at_conf(test_res, best_val_conf)
        # บันทึกค่า raw_mp/raw_mr (จุด max-F1 ของ Ultralytics บน Test) แยกไว้เป็น reference ไม่ใช้รายงานหลัก
        raw_mp, raw_mr = float(np.nan_to_num(test_res.box.mp)), float(np.nan_to_num(test_res.box.mr))
        infer_ms = float((getattr(test_res, "speed", {}) or {}).get("inference", 0.0))
        infer_ms = infer_ms if math.isfinite(infer_ms) and infer_ms > 0 else 0.0
        # แนบหลักฐานการตรวจ Zero-Leakage Audit จาก split_summary.json เพื่อความโปร่งใสในการอ้างอิงในเล่ม IS
        summary_file = yaml_path.parent / "split_summary.json"
        leakage_audit = json.loads(summary_file.read_text(encoding="utf-8")).get("leakage_audit", {}) if summary_file.is_file() else {}

        metrics = {
            "weights": str(weights_path), "device": dev, "epochs": resolved_epochs, "seed": seed, "imgsz": imgsz, "batch": batch,
            **({"close_mosaic": resolved_close_mosaic} if resolved_close_mosaic is not None else {}),
            **({"warmup_epochs": resolved_warmup} if resolved_warmup is not None else {}),
            "best_val_conf": round(best_val_conf, 2), "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "map50": round(float(np.nan_to_num(test_res.box.map50)), 4), "map50_95": round(float(np.nan_to_num(test_res.box.map)), 4),
            "inference_ms": round(infer_ms, 2), "fps": round(1000.0 / infer_ms, 1) if infer_ms > 0 else 0.0,
            "test_max_f1_reference": {"precision": round(raw_mp, 4), "recall": round(raw_mr, 4), "f1": round(2 * raw_mp * raw_mr / max(1e-9, raw_mp + raw_mr), 4)},
            "val_metrics": val_metrics, "leakage_audit": leakage_audit,
        }
    finally:
        # ปล่อยอ็อบเจกต์โมเดลและคืนหน่วยความจำ GPU (MPS/CUDA) เสมอ
        del best_model
        gc.collect()
        _clear_device_cache(dev)

    # เขียนผลลัพธ์ฉบับเต็มลง results/yolo_metrics.json และพิมพ์สรุปบนหน้าจอ
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ผลทดสอบ YOLO26m บนชุด Test:", json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def train_and_eval_yolo(
    epochs: int = 10, imgsz: int = 640, batch: int = 8, device: str | None = None, rebuild: bool = False,
    seed: int = SEED, close_mosaic: int = 2, warmup_epochs: float = 1.0, resume: bool = False,
) -> dict:
    """เทรนโมเดลตรวจจับอุบัติเหตุ YOLO26m แล้วประเมินผลบนชุด Validation และ Held-Out Test

    หน้าที่หลัก (Purpose):
        ดำเนินการเทรน Transfer Learning จาก `models/base/yolo26m.pt` (หรือสานต่อจาก `last.pt` เมื่อเปิด `resume`)
        ด้วยกลยุทธ์ที่ออกแบบเฉพาะสำหรับกล้อง CCTV จราจรในประเทศไทย:
          - `freeze=10`         : แช่แข็ง 10 เลเยอร์แรก (Backbone) เพื่อรักษาฟีเจอร์ภาพพื้นฐานจาก COCO และลด Overfitting
          - `fliplr=0.0, flipud=0.0` : ปิดการกลับภาพซ้าย-ขวาและบน-ล่าง เพื่อคงบริบทกฎจราจรวิ่งชิดซ้ายของไทย (Left-Hand Traffic: LHT)
          - `cos_lr=True`       : ลดอัตราการเรียนรู้แบบ Cosine Annealing อย่างนุ่มนวลจนจบการเทรน
          - `warmup_epochs=1.0` : อุ่นเครื่อง learning rate ในรอบแรกป้องกัน gradient พุ่งกระชาก
          - `close_mosaic=2`    : ปิด Mosaic Augmentation ใน 2 รอบสุดท้ายให้โมเดลปรับตัวเข้ากับภาพ CCTV เต็มเฟรมจริง
          - `batch=8`           : ขนาด batch ที่สมดุลและปลอดภัยต่อหน่วยความจำ Apple M4 16GB Unified Memory
          - `workers=0` บน MPS/CPU และ `deterministic=(dev != "mps")` : หลีกเลี่ยงบั๊ก multiprocessing และ CPU fallback ของ MPS
        หลังเทรนเสร็จจะคัดลอก `best.pt` ไปยัง `models/yolo26m_best.pt` แล้วเรียก `evaluate_yolo()` ทันที

    พารามิเตอร์ (Inputs):
        epochs (int): จำนวนรอบการเทรนทั้งหมด (ค่าเริ่มต้น 10)
        imgsz (int): ขนาดภาพอินพุต (ค่าเริ่มต้น 640 พิกเซล)
        batch (int): ขนาด batch ต่อรอบ (ค่าเริ่มต้น 8)
        device (str | None): อุปกรณ์ประมวลผล (`None` = เลือกอัตโนมัติ)
        rebuild (bool): สร้างชุดข้อมูล `data/yolo_dataset` ใหม่ก่อนเทรนหรือไม่
        seed (int): ค่า random seed (ค่าเริ่มต้น 42)
        close_mosaic (int): จำนวนรอบท้ายที่จะปิด Mosaic augmentation (ค่าเริ่มต้น 2)
        warmup_epochs (float): จำนวนรอบ warmup ช่วงเริ่มเทรน (ค่าเริ่มต้น 1.0)
        resume (bool): สานต่อจาก `results/yolo_train/weights/last.pt` หรือไม่

    ค่าที่คืนกลับ (Returns):
        dict: พจนานุกรมเมตริกผลประเมินบนชุด Val/Test จาก `evaluate_yolo()`
    """
    # ตรวจสอบความถูกต้องของไฮเปอร์พารามิเตอร์ก่อนเริ่มงาน (Input Validation)
    if epochs < 1 or batch < 1 or imgsz < 32:
        raise ValueError("จำนวน epochs, batch ต้อง >= 1 และ imgsz ต้อง >= 32")
    if close_mosaic < 0 or not math.isfinite(warmup_epochs) or warmup_epochs < 0.0:
        raise ValueError("close_mosaic และ warmup_epochs ต้องเป็นจำนวนที่ไม่ติดลบ")
    seed_everything(seed)
    data_yaml, dev = prepare_yolo_dataset(rebuild=rebuild, seed=seed), select_device(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    # เตรียมอ็อบเจกต์ YOLO trainer: แยกกรณี --resume (ต่อจาก last.pt) กับเริ่มเทรนใหม่จาก base weights
    train_run_dir = RESULTS_DIR / "yolo_train"
    resume_ckpt = train_run_dir / "weights" / "last.pt"
    if resume:
        if not resume_ckpt.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์ checkpoint สำหรับ --resume ที่ {resume_ckpt}")
        print(f"สานต่อการเทรน YOLO26m จาก {resume_ckpt} | device={dev}")
        trainer = YOLO(str(resume_ckpt))
    else:
        if not BASE_WEIGHTS.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักตั้งต้น YOLO: {BASE_WEIGHTS}")
        # ล้างผลเทรนเดิมก่อนเริ่มเพื่อไม่ให้คัดลอก best.pt ค้างจากรอบเก่าหากรอบใหม่ไม่เขียนทับ
        shutil.rmtree(train_run_dir, ignore_errors=True)
        print(
            f"เริ่มเทรน YOLO26m | device={dev} | epochs={epochs} | close_mosaic={close_mosaic} | "
            f"warmup_epochs={warmup_epochs} | imgsz={imgsz} | batch={batch} | seed={seed}"
        )
        trainer = YOLO(str(BASE_WEIGHTS))
    try:
        # รันการเทรนจริงพร้อมการตั้งค่าเฉพาะสำหรับกล้อง CCTV เลนซ้าย (LHT) และฮาร์ดแวร์ MPS/CUDA
        if resume:
            trainer.train(resume=True, device=dev)
        else:
            trainer.train(
                data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=dev,
                workers=0 if dev in ("mps", "cpu") else 4, project=str(RESULTS_DIR.resolve()), name="yolo_train",
                exist_ok=True, freeze=10, cos_lr=True, close_mosaic=close_mosaic, warmup_epochs=warmup_epochs,
                fliplr=0.0, flipud=0.0,  # ห้ามกลับภาพซ้าย-ขวา (คงทิศเลนซ้าย LHT)
                seed=seed, deterministic=(dev != "mps"), plots=True,  # ปิด deterministic เฉพาะ MPS เพื่อเลี่ยง CPU fallback
            )
    finally:
        # คืนหน่วยความจำโมเดลเทรนเนอร์ก่อนโหลดโมเดล best.pt ขึ้นมาประเมินผล
        del trainer
        gc.collect()
        _clear_device_cache(dev)

    # คัดเลือกไฟล์น้ำหนักที่ดีที่สุด (best.pt หรือ fallback เป็น last.pt) ไปเก็บที่ models/yolo26m_best.pt
    trained_best, trained_last = train_run_dir / "weights" / "best.pt", train_run_dir / "weights" / "last.pt"
    src_weights = trained_best if trained_best.exists() else trained_last
    if not src_weights.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักหลังเทรนที่ {trained_best}")
    shutil.copy2(src_weights, BEST_WEIGHTS)
    # ส่งต่อไปจูน conf บนชุด Val และประเมินผลบนชุด Held-Out Test
    return evaluate_yolo(
        weights=BEST_WEIGHTS, data_yaml=data_yaml, imgsz=imgsz, batch=batch, device=dev,
        epochs=epochs, seed=seed, close_mosaic=close_mosaic, warmup_epochs=warmup_epochs,
    )


# --- จุดเริ่มต้นเมื่อรันสคริปต์ผ่าน Command Line (CLI Entry Point) ---
if __name__ == "__main__":
    # กำหนดพารามิเตอร์ทั้งหมดที่รับจากบรรทัดคำสั่ง
    p = argparse.ArgumentParser(description="เทรนและทดสอบโมเดลตรวจจับอุบัติเหตุ YOLO26m")
    p.add_argument("--epochs", type=int, default=None, help="จำนวนรอบการเทรน (ค่าเริ่มต้น 10 สำหรับการเทรน)")
    p.add_argument("--close-mosaic", type=int, default=2, help="ปิด Mosaic augmentation ช่วง N รอบสุดท้าย (ค่าเริ่มต้น 2)")
    p.add_argument("--warmup-epochs", type=float, default=1.0, help="จำนวนรอบ Warmup ช่วงเริ่มต้น (ค่าเริ่มต้น 1.0)")
    p.add_argument("--imgsz", type=int, default=640, help="ขนาดภาพอินพุต (พิกเซล)")
    p.add_argument("--batch", type=int, default=8, help="ขนาด batch ต่อรอบ (ค่าเริ่มต้น 8 ปลอดภัยบน Apple M4 16GB)")
    p.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    p.add_argument("--weights", type=Path, default=None, help="ระบุไฟล์น้ำหนัก .pt เฉพาะสำหรับ --eval-only")
    p.add_argument("--seed", type=int, default=SEED, help="ค่าสุ่มคงที่ (ค่าเริ่มต้น 42)")
    p.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    p.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล models/yolo26m_best.pt บนชุด Test")
    p.add_argument("--rebuild", action="store_true", help="สร้างชุดข้อมูลใหม่ทับของเดิม")
    p.add_argument("--resume", action="store_true", help="สานต่อการเทรนจาก results/yolo_train/weights/last.pt")
    args = p.parse_args()

    # เส้นทางการทำงาน 3 โหมด: (1) เตรียมข้อมูลอย่างเดียว, (2) ประเมินผลอย่างเดียว, (3) เทรนและประเมินผลครบวงจร
    if args.prepare_only:
        seed_everything(args.seed)
        prepare_yolo_dataset(rebuild=args.rebuild, seed=args.seed)
    elif args.eval_only:
        evaluate_yolo(weights=args.weights, imgsz=args.imgsz, batch=args.batch, device=args.device, epochs=args.epochs, seed=args.seed)
    else:
        train_and_eval_yolo(
            epochs=10 if args.epochs is None else args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
            rebuild=args.rebuild, seed=args.seed, close_mosaic=args.close_mosaic, warmup_epochs=args.warmup_epochs, resume=args.resume,
        )
