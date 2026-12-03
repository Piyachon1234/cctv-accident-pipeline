"""Data cleaning, PDPA privacy blur, flip/visual dedup, label validation, and zero-leakage dataset builder."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common import (
    ACCIDENT_IMPACT_CLASS_ID,
    NORMAL_CLASS_NAME,
    STAGE2_CLASS_NAMES,
    VEHICLE_CLASS_IDS,
    batch_hamming_distance,
    compute_dhash,
    compute_normalized_thumb,
    compute_phash,
    hamming_distance,
    load_jsonl,
    save_jsonl,
)

# ชุดคลาสอุบัติเหตุส่วนน้อยที่จะครอปเพิ่มขอบกว้าง 40% (_ctx40) เฉพาะชุด train เพื่อเพิ่มตัวอย่างและบริบทถนน
MINORITY_CTX40 = {"1_rear_end", "2_curve_runoff", "4_red_light_crash"}


def check_video_integrity(video_path: str | Path, min_bytes: int = 1024, min_frames: int = 5, min_w: int = 160, min_h: int = 120) -> Tuple[bool, str]:
    p = Path(video_path)  # p: พาธไฟล์วิดีโอที่จะตรวจสอบความสมบูรณ์
    if not p.is_file() or p.stat().st_size < min_bytes:
        return False, "missing_or_undersized"
    cap = cv2.VideoCapture(str(p))  # cap: ตัวเปิดและอ่านเฟรมวิดีโอของ OpenCV
    if not cap.isOpened():
        cap.release()
        return False, "opencv_cannot_open"
    # w/h: ความกว้างและความสูงของวิดีโอ (px), n: จำนวนเฟรมที่อ่านได้สำเร็จ
    w, h, n = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0), 0
    while n < max(min_frames, 32):
        ok, fr = cap.read()  # ok: สถานะอ่านเฟรมสำเร็จหรือไม่, fr: ภาพเฟรม BGR ที่อ่านได้
        if not ok or fr is None or fr.size == 0:
            break
        n += 1
        if n == 1 and (w == 0 or h == 0):
            h, w = fr.shape[:2]
    cap.release()
    if n < min_frames:
        return False, "insufficient_frames"
    return (True, "ok") if (w >= min_w and h >= min_h) else (False, "resolution_too_low")


def assess_visual_quality(frame_bgr: np.ndarray, blur_thresh: float = 25.0) -> Tuple[bool, str]:
    if frame_bgr is None or frame_bgr.size == 0:
        return False, "empty_frame"
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr  # g: ภาพขาวดำสำหรับวัดแสงและความคมชัด
    # mean_v: ความสว่างเฉลี่ย (0-255) ใช้ดักภาพมืด/ขาวจ้า, blur: ค่าความแปรปรวน Laplacian (ต่ำ = ภาพเบลอมาก)
    mean_v, blur = float(np.mean(g)), float(cv2.Laplacian(g, cv2.CV_64F).var())
    if mean_v < 12.0:
        return False, "underexposed_dark"
    if mean_v > 245.0:
        return False, "overexposed_whiteout"
    return (False, "excessive_blur") if blur < blur_thresh else (True, "ok")


def tag_lighting_condition(frame_bgr: np.ndarray) -> str:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)  # hsv: ภาพในระบบสี HSV ใช้แยกความอิ่มสีกับความสว่าง
    s, v = hsv[:, :, 1], hsv[:, :, 2]  # s: ช่องความอิ่มสี (Saturation), v: ช่องความสว่าง (Value)
    is_night = float(np.mean(v)) < 68.0 or float(np.mean(v < 45)) > 0.55  # is_night: ธงระบุว่าเป็นภาพเวลากลางคืน
    # glare: สัดส่วนพิกเซลครึ่งล่าง (ผิวถนน) ที่สว่างจ้าและสีจืด ใช้ตรวจแสงสะท้อนพื้นเปียกฝน (rain_glare)
    glare = float(np.mean((v[v.shape[0] // 2 :] > 235) & (s[v.shape[0] // 2 :] < 45)))
    if glare >= 0.035 and (is_night or float(np.mean(s)) < 65.0):
        return "rain_glare"
    return "night" if is_night else "day"


class PrivacySanitizer:
    """In-memory PDPA Gaussian blur for faces and lower-vehicle license plate regions."""

    def __init__(self, ksize: int = 31, sigma: float = 15.0, sources: Sequence[str] = ("thai_live_cctv", "bma", "doh", "itic")) -> None:
        self.ksize = ksize if ksize % 2 == 1 else ksize + 1  # ขนาด kernel ของ Gaussian blur (ต้องเป็นเลขคี่)
        self.sigma, self.sources = float(sigma), {s.lower() for s in sources}  # sigma: ระดับความเบลอ, sources: แหล่งกล้องไทยที่ต้องเบลอตาม PDPA
        cp = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"  # cp: พาธไฟล์โมเดลตรวจจับใบหน้าของ OpenCV
        self._face = cv2.CascadeClassifier(str(cp)) if cp.exists() else None  # _face: ตัวตรวจจับใบหน้า Haar Cascade

    def requires_blur(self, source_dataset: str) -> bool:
        return any(t in source_dataset.lower() for t in self.sources)

    def sanitize_frame(self, frame_bgr: np.ndarray, source_dataset: str = "", vehicle_boxes: Sequence[Sequence[float]] = (), force: bool = False) -> Tuple[np.ndarray, int]:
        if not force and not self.requires_blur(source_dataset):
            return frame_bgr, 0
        # out: สำเนาเฟรมที่จะเบลอทับ, h/w: ความสูงและความกว้างภาพ, cnt: จำนวนบริเวณที่ถูกเบลอ
        out, h, w, cnt = frame_bgr.copy(), frame_bgr.shape[0], frame_bgr.shape[1], 0

        def _blur(x1: int, y1: int, x2: int, y2: int) -> None:
            nonlocal cnt
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)  # จำกัดพิกัดกรอบเบลอไม่ให้เลยขอบภาพ
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (self.ksize, self.ksize), self.sigma)
                cnt += 1

        if self._face is not None and not self._face.empty():
            for x, y, fw, fh in self._face.detectMultiScale(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), 1.15, 4, minSize=(18, 18)):  # x,y,fw,fh: พิกัดและขนาดใบหน้าที่พบ
                _blur(int(x), int(y), int(x + fw), int(y + fh))
        for b in vehicle_boxes:  # b: กรอบยานพาหนะแต่ละคัน ใช้คำนวณโซนป้ายทะเบียนช่วงล่างกลางตัวรถเพื่อเบลอ
            x1, y1, x2, y2 = (int(v) for v in b[:4])
            _blur(x1 + int(0.2 * (x2 - x1)), y1 + int(0.68 * (y2 - y1)), x2 - int(0.2 * (x2 - x1)), y2)
        return out, cnt


def deduplicate_images_with_flip_guard(
    records: Sequence[Dict[str, Any]], phash_t: int = 6, dhash_t: int = 6, near_dh: int = 4, near_corr: float = 0.85, check_flip: bool = True
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    # kept: รายการที่ไม่ซ้ำและเก็บไว้, dropped: รายการที่ซ้ำหรืออ่านภาพไม่ได้, sigs: ลายเซ็นแฮช/thumb ของภาพที่เก็บไว้แล้ว
    kept, dropped, sigs = [], [], []
    for rec in sorted(records, key=lambda r: (str(r.get("source_dataset", "")), str(r.get("sample_id", "")))):
        img = cv2.imread(str(rec.get("image_path") or rec.get("file_path") or ""))  # img: ภาพต้นฉบับของเรคคอร์ดปัจจุบัน
        if img is None:
            dropped.append(rec); continue
        ph, dh, th = compute_phash(img), compute_dhash(img), compute_normalized_thumb(img)  # ลายเซ็นภาพปกติ (pHash, dHash, thumb)
        fl = cv2.flip(img, 1)  # fl: ภาพกลับซ้าย-ขวาสำหรับดักภาพซ้ำแบบ mirror
        phf, dhf, thf = compute_phash(fl), compute_dhash(fl), compute_normalized_thumb(fl)  # ลายเซ็นภาพกลับซ้าย-ขวา
        is_dup = False  # is_dup: ธงระบุว่าภาพนี้ซ้ำกับภาพที่เคยเก็บไว้แล้วหรือไม่
        for e_ph, e_dh, e_th, e_phf, e_dhf, e_thf in sigs:
            checks = [(e_ph, e_dh, e_th)] + ([(e_phf, e_dhf, e_thf)] if check_flip else [])  # checks: ลายเซ็นอ้างอิงที่นำมาเทียบ (ปกติ + กลับด้าน)
            for r_ph, r_dh, r_th in checks:
                dv = hamming_distance(dh, r_dh)  # dv: ระยะ Hamming ของ dHash ระหว่างสองภาพ
                if (hamming_distance(ph, r_ph) <= phash_t and dv <= dhash_t) or (near_dh >= 0 and dv <= near_dh and float(np.dot(th, r_th)) >= near_corr):
                    is_dup = True; break
            if is_dup:
                break
        (dropped if is_dup else kept).append(rec)
        if not is_dup:
            sigs.append((ph, dh, th, phf, dhf, thf))
    return kept, dropped


def cluster_visually_similar_video_ids(records: Sequence[Dict[str, Any]], dhash_thresh: int = 4, corr_thresh: float = 0.85, check_flip: bool = True) -> Dict[str, int]:
    """Union-Find merge video_id of visually near-duplicate frames (normal + flip) before splitting."""
    n = len(records)  # n: จำนวนเรคคอร์ดทั้งหมด
    if n < 2:
        return {"records_checked": n, "pairs_linked": 0, "video_ids_merged": 0}
    parent = list(range(n))  # parent: โครงสร้าง Union-Find เก็บโหนดแม่ของแต่ละภาพเพื่อรวมกลุ่มภาพคล้าย

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)  # ra/rb: ตัวแทนกลุ่ม (root) ของภาพ a และ b
        if ra != rb:
            parent[rb] = ra

    seen_v: Dict[str, int] = {}  # seen_v: แผนที่ video_id -> ดัชนีแรกที่พบ เพื่อเชื่อมเฟรมคลิปเดียวกันเข้ากลุ่มก่อน
    # valid: ดัชนีภาพที่โหลดได้, dhs/dhfs: dHash ปกติ/กลับด้าน, ths/thfs: thumb ปกติ/กลับด้าน
    valid, dhs, dhfs, ths, thfs = [], [], [], [], []
    for i, r in enumerate(records):
        vid = str(r.get("video_id", r.get("sample_id", f"s_{i}")))  # vid: รหัสวิดีโอต้นทางของเฟรมนี้
        if vid in seen_v:
            _union(seen_v[vid], i)
        else:
            seen_v[vid] = i
        img = cv2.imread(str(r.get("image_path") or r.get("file_path") or ""))
        if img is None:
            continue
        valid.append(i); dhs.append(compute_dhash(img)); ths.append(compute_normalized_thumb(img))
        if check_flip:
            fl = cv2.flip(img, 1); dhfs.append(compute_dhash(fl)); thfs.append(compute_normalized_thumb(fl))

    m = len(valid)  # m: จำนวนภาพที่อ่านได้จริงและนำมาเปรียบเทียบความคล้าย
    if m < 2:
        return {"records_checked": m, "pairs_linked": 0, "video_ids_merged": 0}
    dh_arr, th_mat = np.array(dhs, np.uint64), np.stack(ths, axis=0)  # dh_arr/th_mat: อาเรย์ dHash และเมทริกซ์ thumb ใช้เทียบแบบเวกเตอร์
    orients = [(dh_arr, th_mat)] + ([(np.array(dhfs, np.uint64), np.stack(thfs, axis=0))] if check_flip else [])  # ชุดเทียบแบบปกติและกลับซ้าย-ขวา
    linked = 0  # linked: จำนวนคู่ภาพที่เชื่อมเข้ากลุ่มเดียวกันเพราะภาพคล้ายกันเกินเกณฑ์
    for i in range(m - 1):
        for r_dh, r_th in orients:
            for rj in np.where(batch_hamming_distance(r_dh[i + 1 :], int(dh_arr[i])) <= dhash_thresh)[0]:  # rj: ดัชนีสัมพัทธ์ของภาพที่ dHash ใกล้เคียง
                j = i + 1 + int(rj)  # j: ดัชนีจริงของภาพคู่เทียบในลิสต์ valid
                if _find(valid[i]) != _find(valid[j]) and float(np.dot(th_mat[i], r_th[j])) >= corr_thresh:
                    _union(valid[i], valid[j]); linked += 1

    clusters: Dict[int, List[int]] = defaultdict(list)  # clusters: จัดกลุ่มดัชนีภาพที่มี root เดียวกัน
    for i in range(n):
        clusters[_find(i)].append(i)
    merged = 0  # merged: จำนวน video_id ที่ถูกรวมให้ใช้ชื่อเดียวกันเพื่อกันการแยกคนละ split
    for idxs in clusters.values():
        vids = sorted({str(records[i].get("video_id", f"s_{i}")) for i in idxs})  # vids: รายชื่อ video_id ทั้งหมดในกลุ่มภาพคล้ายเดียวกัน
        if len(vids) > 1:
            merged += len(vids) - 1
            for i in idxs:
                records[i]["video_id"] = vids[0]
    return {"records_checked": m, "pairs_linked": linked, "video_ids_merged": merged}


@dataclass
class YoloBox:
    class_id: int  # รหัสคลาสวัตถุ (0-5 ตาม STAGE1_CLASS_NAMES)
    x_center: float  # พิกัดกึ่งกลางแกน X แบบนอร์มัลไลซ์ (0.0-1.0)
    y_center: float  # พิกัดกึ่งกลางแกน Y แบบนอร์มัลไลซ์ (0.0-1.0)
    width: float  # ความกว้างกรอบแบบนอร์มัลไลซ์ (0.0-1.0)
    height: float  # ความสูงกรอบแบบนอร์มัลไลซ์ (0.0-1.0)

    def to_xyxy(self, w: int, h: int) -> Tuple[float, float, float, float]:
        # bw/bh: กว้างและสูงในหน่วยพิกเซล, cx/cy: พิกัดจุดศูนย์กลางในหน่วยพิกเซล
        bw, bh, cx, cy = self.width * w, self.height * h, self.x_center * w, self.y_center * h
        return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)

    def to_line(self) -> str:
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


def compute_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    # x1,y1,x2,y2: พิกัดสี่เหลี่ยมพื้นที่ทับซ้อนระหว่างกรอบ a กับ b
    x1, y1, x2, y2 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1])), min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)  # inter: พื้นที่ส่วนที่ทับซ้อนกัน (Intersection)
    # union: พื้นที่รวมของทั้งสองกรอบ (Union) = พื้นที่ a + พื้นที่ b - พื้นที่ทับซ้อน
    union = max(0.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1]))) + max(0.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))) - inter
    return inter / union if union > 0.0 else 0.0


def validate_yolo_label_file(label_path: str | Path, img_w: int, img_h: int, min_area_px: float = 64.0, dup_iou: float = 0.95, write_back: bool = False) -> Tuple[List[YoloBox], Dict[str, int]]:
    # p: พาธไฟล์ label, valid_cls: รหัสคลาสที่ถูกต้อง (0-5), parsed: กล่องที่ผ่านเกณฑ์เบื้องต้น, stats: ตัวนับสถิติการทำความสะอาด
    p, valid_cls, parsed, stats = Path(label_path), {0, 1, 2, 3, 4, 5}, [], {"kept": 0, "rejected": 0, "removed_duplicates": 0}
    if not p.exists():
        return [], stats
    for ln in p.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()  # parts: ค่าทั้ง 5 ช่องในหนึ่งบรรทัด YOLO (class, xc, yc, w, h)
        if not parts:
            continue
        try:
            if len(parts) != 5:
                raise ValueError
            cf, xc, yc, w, h = (float(v) for v in parts)  # cf: รหัสคลาส, xc/yc: จุดศูนย์กลาง, w/h: กว้าง/สูง (สัดส่วน 0-1)
            if not (math.isfinite(cf) and cf.is_integer() and int(cf) in valid_cls and all(math.isfinite(v) for v in (xc, yc, w, h)) and w > 0 and h > 0):
                raise ValueError
            x1, y1, x2, y2 = max(0.0, xc - w / 2.0), max(0.0, yc - h / 2.0), min(1.0, xc + w / 2.0), min(1.0, yc + h / 2.0)  # ตัดพิกัดให้อยู่ในช่วง [0, 1]
            w, h = x2 - x1, y2 - y1
            if w * img_w * h * img_h < min_area_px:
                raise ValueError
            parsed.append(YoloBox(int(cf), (x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h))
        except ValueError:
            stats["rejected"] += 1
    deduped: List[YoloBox] = []  # deduped: ลิสต์กล่องสุดท้ายหลังตัดกล่องคลาสเดียวกันที่ซ้อนทับกันเกิน dup_iou
    for box in parsed:
        if any(e.class_id == box.class_id and compute_iou_xyxy(box.to_xyxy(img_w, img_h), e.to_xyxy(img_w, img_h)) > dup_iou for e in deduped):
            stats["removed_duplicates"] += 1
        else:
            deduped.append(box)
    stats["kept"] = len(deduped)
    if write_back:
        txt = "\n".join(b.to_line() for b in deduped)  # txt: ข้อความ label YOLO ที่จัดรูปแบบใหม่สำหรับเขียนกลับลงไฟล์
        p.write_text(txt + ("\n" if txt else ""), encoding="utf-8")
    return deduped, stats


def leak_free_group_split(records: Sequence[Dict[str, Any]], ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15), seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """Group-stratified 70/15/15 split by video_id with synthetic samples locked strictly to train."""
    rng = np.random.default_rng(seed)  # rng: ตัวสุ่มแบบกำหนด seed เพื่อแบ่งชุดข้อมูลได้ผลคงเดิมทุกครั้ง
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}  # splits: ผลแบ่งข้อมูลออกเป็น 3 ชุด
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)  # groups: จัดกลุ่มเฟรมจริงตาม video_id เพื่อกันคลิปเดียวกันรั่วข้าม split
    for r in records:
        if r.get("is_synthetic", False):
            splits["train"].append({**r, "split": "train"})
        else:
            groups[str(r.get("video_id", r.get("sample_id", "unknown")))].append(r)

    prio = {c: i for i, c in enumerate(reversed(STAGE2_CLASS_NAMES))}  # prio: ลำดับความสำคัญคลาส (ให้คลาสหายากถูกจัดสรรลง split ก่อน)
    items = list(groups.items())  # items: ลิสต์คู่ (video_id, เฟรมในกลุ่ม) ที่จะนำไปจัดสรร
    rng.shuffle(items)
    items.sort(key=lambda kv: (min(prio.get(str(r.get("accident_class", NORMAL_CLASS_NAME)), 99) for r in kv[1]), -len(kv[1])))

    total = sum(len(v) for v in groups.values())  # total: จำนวนเฟรมจริงทั้งหมดที่จะแบ่ง
    cls_tot = Counter(str(r.get("accident_class", NORMAL_CLASS_NAME)) for v in groups.values() for r in v)  # cls_tot: จำนวนเฟรมรวมของแต่ละคลาส
    sp_cls: Dict[str, Counter] = {s: Counter() for s in splits}  # sp_cls: จำนวนเฟรมแต่ละคลาสที่ใส่ลงแต่ละ split ไปแล้ว
    sp_n = {s: 0 for s in splits}  # sp_n: จำนวนเฟรมรวมที่ใส่ลงแต่ละ split ไปแล้ว
    names = ("train", "val", "test")  # names: ลำดับชื่อ split ให้ตรงกับ ratios
    for _, grp in items:
        gc = Counter(str(r.get("accident_class", NORMAL_CLASS_NAME)) for r in grp)  # gc: จำนวนแต่ละคลาสภายในกลุ่มวิดีโอปัจจุบัน
        # best: เลือก split ที่เติมกลุ่มนี้ลงไปแล้วได้สัดส่วนใกล้เคียง ratios 70/15/15 ทั้งระดับคลาสและจำนวนรวมมากที่สุด
        best = min(names, key=lambda s: sum((sp_cls[s][c] + n) / max(1.0, cls_tot[c] * ratios[names.index(s)]) for c, n in gc.items()) / max(1, len(gc)) + 0.5 * (sp_n[s] + len(grp)) / max(1.0, total * ratios[names.index(s)]))
        splits[best].extend({**r, "split": best} for r in grp)
        sp_cls[best].update(gc); sp_n[best] += len(grp)
    return splits


def crop_with_context(frame_bgr: np.ndarray, bbox: Sequence[float], pad_ratio: float = 0.20, min_px: int = 32, max_aspect: float = 6.0) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], str]:
    ih, iw = frame_bgr.shape[:2]  # ih/iw: ความสูงและความกว้างของภาพเต็ม
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])  # พิกัดกรอบจุดสนใจตั้งต้น
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)  # bw/bh: ความกว้างและความสูงของกรอบเดิม
    # box: พิกัดกรอบใหม่หลังขยายขอบเพิ่ม pad_ratio เพื่อติดบริบทถนนรอบจุดชน และไม่เกินขอบภาพ
    box = (max(0, int(np.floor(x1 - bw * pad_ratio))), max(0, int(np.floor(y1 - bh * pad_ratio))), min(iw, int(np.ceil(x2 + bw * pad_ratio))), min(ih, int(np.ceil(y2 + bh * pad_ratio))))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, box, "zero_area"
    crop = frame_bgr[box[1] : box[3], box[0] : box[2]]  # crop: ภาพที่ตัดออกมาสำหรับส่งเข้า Stage 2
    h, w = crop.shape[:2]  # h/w: ขนาดความสูงและความกว้างของภาพที่ตัดได้
    if crop.size == 0 or h < min_px or w < min_px or max(w / h, h / w) > max_aspect or float(np.std(crop)) < 1.5:
        return None, box, "rejected_quality"
    return crop.copy(), box, "ok"


def mine_hard_negative_boxes(vehicle_boxes: Sequence[Sequence[float]], img_w: int, img_h: int, max_crops: int = 2) -> List[Tuple[float, float, float, float]]:
    if not vehicle_boxes:
        return []
    diag = max(1.0, float(np.hypot(img_w, img_h)))  # diag: ความยาวเส้นทแยงมุมภาพ ใช้เทียบระยะห่างรถเป็นสัดส่วนของภาพ
    pairs = []  # pairs: รายการคู่รถที่อยู่ชิดหรือซ้อนกัน `(คะแนนความคล้ายจุดชน, กรอบรวมสองคัน)` ใช้เป็น hard negative
    for i in range(len(vehicle_boxes)):
        for j in range(i + 1, len(vehicle_boxes)):
            a, b = vehicle_boxes[i], vehicle_boxes[j]  # a/b: กรอบของรถสองคันที่นำมาจับคู่
            # iou: ค่าซ้อนทับของสองกรอบ, d: ระยะห่างระหว่างจุดศูนย์กลางของรถสองคัน
            iou, d = compute_iou_xyxy(a, b), float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0))
            if iou > 0.0 or d < 0.25 * diag:
                pairs.append((3.0 * iou + max(0.0, 1.0 - 4.0 * d / diag), (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))))
    if pairs:
        return [b for _, b in sorted(pairs, key=lambda x: -x[0])[:max_crops]]
    return [tuple(float(v) for v in b[:4]) for b in sorted(vehicle_boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:max_crops]]


def rebuild_leak_free_datasets(
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
    stage1_dir: str | Path = "data/stage1_yolo",
    stage2_dir: str | Path = "data/stage2_crops",
    carla_dir: Optional[str | Path] = "data/stage2_crops_v4.nosync/train",
    prov_out: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    report_out: str | Path = "logs/dataset_split_report.json",
    seed: int = 42,
    preserve_splits: bool = False,
) -> Dict[str, Any]:
    recs = [r for r in load_jsonl(manifest_path) if Path(str(r.get("image_path", ""))).exists()]  # recs: รายการเฟรมจาก manifest ที่มีไฟล์ภาพอยู่จริง
    cluster_stats = {"preserved": True} if preserve_splits else cluster_visually_similar_video_ids(recs)  # สถิติการรวมกลุ่มภาพคล้ายก่อนแบ่ง split
    all_recs = recs if preserve_splits else sum(leak_free_group_split(recs, seed=seed).values(), [])  # รายการทั้งหมดหลังกำหนด split แล้ว

    s1, s2 = Path(stage1_dir), Path(stage2_dir)  # s1/s2: โฟลเดอร์ปลายทางสำหรับชุดข้อมูล Stage 1 และ Stage 2
    for sp in ("train", "val", "test"):
        for d in [s1 / "images" / sp, s1 / "labels" / sp] + [s2 / sp / c for c in STAGE2_CLASS_NAMES]:
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    s1_cnt: Counter = Counter()  # s1_cnt: ตัวนับจำนวนภาพ Stage 1 แยกตาม split
    s2_cnt: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}  # s2_cnt: ตัวนับจำนวนภาพ crop Stage 2 แยกตาม split และคลาส
    prov: List[Dict[str, Any]] = []  # prov: บันทึกแหล่งที่มา (provenance) ของทุกภาพ crop เพื่อยืนยันไม่รั่วไหล

    for r in all_recs:
        sp, sid, src = r["split"], str(r["sample_id"]), Path(str(r["image_path"]))  # sp: split, sid: รหัสเฟรม, src: พาธภาพต้นฉบับ
        img = cv2.imread(str(src))
        if img is None:
            continue
        ih, iw = img.shape[:2]  # ih/iw: ขนาดสูง/กว้างของภาพเฟรม
        yboxes = [YoloBox(int(b["class_id"]), float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])) for b in r.get("boxes", [])]  # กล่อง label ของเฟรมนี้
        shutil.copy2(src, s1 / "images" / sp / f"{sid}{src.suffix or '.jpg'}")
        lbl_p = s1 / "labels" / sp / f"{sid}.txt"  # lbl_p: พาธไฟล์ label YOLO ของภาพนี้
        txt = "\n".join(b.to_line() for b in yboxes)
        lbl_p.write_text(txt + ("\n" if txt else ""), encoding="utf-8")
        r["label_path"] = str(lbl_p); s1_cnt[sp] += 1

        cls = str(r.get("accident_class", NORMAL_CLASS_NAME))  # cls: ชื่อคลาส Stage 2 ของเฟรมนี้
        if cls not in STAGE2_CLASS_NAMES or (r.get("stress_test_occluded") and sp == "train"):
            continue
        impacts = [b.to_xyxy(iw, ih) for b in yboxes if b.class_id == ACCIDENT_IMPACT_CLASS_ID]  # impacts: กรอบจุดชนทั้งหมดในเฟรม
        vehs = [b.to_xyxy(iw, ih) for b in yboxes if b.class_id in VEHICLE_CLASS_IDS]  # vehs: กรอบยานพาหนะทั้งหมดในเฟรม
        targets = mine_hard_negative_boxes(vehs, iw, ih) if cls == NORMAL_CLASS_NAME else impacts  # targets: กรอบที่จะตัดไปสร้างชุด Stage 2
        # variants: รูปแบบการครอป (ปกติขยายขอบ 20%, และเพิ่มแบบขอบ 40% สำหรับคลาสส่วนน้อยใน train)
        variants = [(0.20, "")] + ([(0.40, "_ctx40")] if sp == "train" and cls in MINORITY_CTX40 else [])
        for idx, box in enumerate(targets):
            for pad, suf in variants:  # pad: สัดส่วนขยายขอบ, suf: คำต่อท้ายชื่อไฟล์
                crop, _, _ = crop_with_context(img, box, pad_ratio=pad)
                if crop is None:
                    continue
                cp = s2 / sp / cls / f"{sid}_c{idx}{suf}.jpg"  # cp: พาธไฟล์ภาพ crop ปลายทาง
                cv2.imwrite(str(cp), crop); s2_cnt[sp][cls] += 1
                prov.append({"crop_path": str(cp), "split": sp, "class_name": cls, "sample_id": sid, "video_id": str(r["video_id"]), "is_synthetic": bool(r.get("is_synthetic", False))})

    carla_n = 0  # carla_n: ตัวนับจำนวนภาพสังเคราะห์ CARLA ที่เติมเข้าเฉพาะชุด train เท่านั้น
    if carla_dir and Path(carla_dir).exists():
        for c in STAGE2_CLASS_NAMES:
            for cf in sorted((Path(carla_dir) / c).glob("carla_*.jpg")) if (Path(carla_dir) / c).exists() else []:  # cf: ไฟล์ภาพ CARLA ต้นทาง
                dst = s2 / "train" / c / cf.name  # dst: พาธปลายทางในชุด train ของ Stage 2
                shutil.copy2(cf, dst); s2_cnt["train"][c] += 1; carla_n += 1
                prov.append({"crop_path": str(dst), "split": "train", "class_name": c, "sample_id": cf.stem, "video_id": "_".join(cf.stem.split("_")[:-2]) or cf.stem, "is_synthetic": True})

    save_jsonl(manifest_path, all_recs); save_jsonl(prov_out, prov)
    rep = {"visual_clustering": cluster_stats, "stage1_counts": dict(s1_cnt), "stage2_counts": {s: dict(c) for s, c in s2_cnt.items()}, "carla_synthetic_train_added": carla_n}  # rep: รายงานสรุปจำนวนข้อมูลแต่ละชุด
    Path(report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(report_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Rebuild zero-leakage Stage 1 & Stage 2 datasets.")  # p: ตัวแยกพารามิเตอร์ CLI
    p.add_argument("--seed", type=int, default=42); p.add_argument("--preserve-splits", action="store_true")
    a = p.parse_args()  # a: ค่าอาร์กิวเมนต์ที่รับจากผู้ใช้
    print(json.dumps(rebuild_leak_free_datasets(seed=a.seed, preserve_splits=a.preserve_splits), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
