"""สคริปต์เทรนและเปรียบเทียบ 3 โมเดลจำแนกอุบัติเหตุ (ShuffleNetV2, EfficientNet-B7, NASNet-A-Large)"""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

# --- ค่าคงที่หลักของสคริปต์ ---
RAW_DIR = Path("data/raw")
MULTICLASS_RAW = RAW_DIR / "caviar_nexar_multiclass"      # ข้อมูลดิบ 4 คลาส (CAViAR + Nexar)
CLS_DIR = Path("data/cls_multiclass")                     # ชุดข้อมูล 4 คลาส (0_normal..3_sideswipe)
BINARY_CLS_DIR = Path("data/cls_dataset")                 # ชุดข้อมูล 2 คลาส (0_normal, 1_accident)
MODELS_DIR = Path("models")                               # โฟลเดอร์โมเดล 2 คลาส (Stage 2A Verifier)
MULTICLASS_MODELS_DIR = Path("models/multiclass")         # โฟลเดอร์โมเดล 4 คลาส (Stage 2B Subtype)
RESULTS_DIR = Path("results")
ALL_MODELS = ("shufflenet_v2", "efficientnet_b7", "nasnetalarge")
MODEL_DISPLAY = {"shufflenet_v2": "ShuffleNetV2", "efficientnet_b7": "EfficientNet-B7", "nasnetalarge": "NASNet-A-Large"}
COLLISION_LABELS_TH = {
    "0_normal": "ปกติ (Normal)", "1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)",
    "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)",
}
NORM_STATS = {
    "shufflenet_v2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "efficientnet_b7": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "nasnetalarge": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}
SEED, DHASH_THRESHOLD, BOOTSTRAP_SAMPLES = 42, 6, 1000
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # ตาราง Popcount สำหรับ Hamming Distance
_CROP_SUFFIX_RE = re.compile(r"_(?:[an][01]|full)$")  # ส่วนท้ายไฟล์ครอปชุด 2 คลาสสำหรับดึง sample_id เดิม


def seed_everything(seed: int = SEED) -> None:
    """กำหนด random seed ของ Python, NumPy และ PyTorch (ไม่บังคับ deterministic บน MPS เพื่อคงความเร็ว GPU)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(preferred: str | None = None) -> str:
    """เลือกอุปกรณ์ประมวลผลอัตโนมัติ (CUDA -> Apple MPS -> CPU)"""
    return preferred or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


def _clear_device_cache(dev: str) -> None:
    """คืนหน่วยความจำ GPU หลังจบการเทรน/ประเมินแต่ละโมเดล"""
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()


def freeze_batchnorm(model: nn.Module) -> None:
    """คงโหมด eval() ให้ชั้น BatchNorm ที่แช่แข็งไว้ เพื่อไม่ให้ค่าสถิติ ImageNet เพี้ยน"""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters(recurse=False)):
            m.eval()


def crop_yolo_box(image_bgr: np.ndarray, xc: float, yc: float, w: float, h: float, pad: float = 0.20) -> np.ndarray | None:
    """ตัดภาพเฉพาะกรอบ YOLO พร้อมขยายขอบรอบนอก 20% เพื่อให้เห็นบริบทรอบจุดชน"""
    if image_bgr is None or image_bgr.size == 0:
        return None
    ih, iw = image_bgr.shape[:2]
    bw, bh, cx, cy = w * iw, h * ih, xc * iw, yc * ih
    x1, y1 = max(0, int(cx - bw * (0.5 + pad))), max(0, int(cy - bh * (0.5 + pad)))
    x2, y2 = min(iw, int(cx + bw * (0.5 + pad))), min(ih, int(cy + bh * (0.5 + pad)))
    return None if (x2 - x1 < 32 or y2 - y1 < 32) else image_bgr[y1:y2, x1:x2]


def _write_jpg(path: Path, image_bgr: np.ndarray) -> bool:
    """บันทึกไฟล์ JPEG ด้วย imencode รองรับพาธ Unicode/ภาษาไทย"""
    ok, buf = cv2.imencode(".jpg", image_bgr)
    if ok:
        path.write_bytes(buf.tobytes())
    return bool(ok)


def compute_dhash_from_gray(gray: np.ndarray) -> np.uint64:
    """คำนวณ 64-bit dHash (ย่อ 9x8 INTER_AREA แล้วเทียบความสว่างพิกเซลซ้าย-ขวา)"""
    r = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.uint64(int.from_bytes(np.packbits((r[:, 1:] > r[:, :-1]).flatten().astype(np.uint8)).tobytes(), "big"))


def compute_md5_and_dhash(image_path: Path) -> tuple[str, np.uint64] | None:
    """อ่านไฟล์ภาพครั้งเดียวเพื่อคำนวณทั้ง Exact MD5 และ 64-bit dHash"""
    if not image_path.is_file():
        return None
    raw = image_path.read_bytes()
    gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if raw else None
    return None if gray is None else (hashlib.md5(raw).hexdigest(), compute_dhash_from_gray(gray))


def _dhash_hits(ha: np.ndarray, hb: np.ndarray, threshold: int, chunk: int, upper_tri: bool) -> list[tuple[int, int]]:
    """ค้นหาคู่ดัชนีที่มีระยะ Hamming <= threshold ด้วย XOR + Popcount LUT แบบแบ่งก้อน"""
    na, nb = len(ha), len(hb)
    if not na or not nb or (upper_tri and na < 2):
        return []
    ba = np.ascontiguousarray(ha, dtype=np.uint64).view(np.uint8).reshape(na, 8)
    bb = np.ascontiguousarray(hb, dtype=np.uint64).view(np.uint8).reshape(nb, 8)
    hits: list[tuple[int, int]] = []
    for i in range(0, na, chunk):
        for j in range(i if upper_tri else 0, nb, chunk):
            dist = _POPCOUNT_LUT[ba[i : i + chunk, None, :] ^ bb[None, j : j + chunk, :]].sum(axis=2)
            rs, cs = np.where(np.triu(dist <= threshold, k=1) if (upper_tri and i == j) else (dist <= threshold))
            if len(rs):
                hits.extend(zip((rs + i).tolist(), (cs + j).tolist()))
    return hits


def find_cross_dhash_pairs(hashes_a: np.ndarray, hashes_b: np.ndarray, threshold: int = DHASH_THRESHOLD, chunk: int = 1024) -> list[tuple[int, int]]:
    """ค้นหาคู่ภาพข้าม split ที่มีระยะ Hamming ของ 64-bit dHash <= threshold"""
    return _dhash_hits(hashes_a, hashes_b, threshold, chunk, upper_tri=False)


def find_dhash_pairs(hashes: np.ndarray, threshold: int = DHASH_THRESHOLD, chunk: int = 1024) -> list[tuple[int, int]]:
    """ค้นหาคู่ดัชนี (i < j) ภายในชุดเดียวกันที่มีระยะ Hamming <= threshold"""
    return _dhash_hits(hashes, hashes, threshold, chunk, upper_tri=True)


def _union_find_components(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """รวมกลุ่มโหนด 0..n-1 ด้วย Union-Find (Path Compression)"""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(n)]


def cluster_zero_leakage_records(records: list[dict], threshold: int = DHASH_THRESHOLD) -> tuple[list[dict], dict]:
    """ผสาน video_id + ภาพใกล้เคียงซ้ำ (dHash<=6) เป็น cluster_id เดียว พร้อม Percolation Guard กันกลุ่มยักษ์ >35%"""

    def _run_uf(recs: list[dict]):
        dpairs = find_dhash_pairs(np.array([r["dhash"] for r in recs], dtype=np.uint64), threshold=threshold)
        first, vedges = {}, []
        for idx, rec in enumerate(recs):
            vid = rec["video_id"]
            if vid in first:
                vedges.append((first[vid], idx))
            else:
                first[vid] = idx
        return _union_find_components(len(recs), vedges + dpairs), dpairs

    roots, dhash_pairs = _run_uf(records)
    comp_sizes = Counter(roots)
    percolation_guard, near_dup_removed = False, 0

    # หากภาพซ้ำข้ามแหล่งเชื่อม synthetic video_id เป็นกลุ่มยักษ์ (>35%) ให้คงเฉพาะ video_id หลักต่อกลุ่มภาพใกล้เคียง
    if len(records) >= 20 and (max(comp_sizes.values()) / len(records)) > 0.35:
        percolation_guard = True
        by_pure: dict[int, list[int]] = defaultdict(list)
        for idx, root in enumerate(_union_find_components(len(records), dhash_pairs)):
            by_pure[root].append(idx)
        kept: list[int] = []
        for idxs in by_pure.values():
            vc = Counter(records[i]["video_id"] for i in idxs)
            canon = min(vc, key=lambda v: (-vc[v], v))
            kept.extend(i for i in idxs if records[i]["video_id"] == canon)
        near_dup_removed = len(records) - len(kept)
        records = [records[i] for i in sorted(kept)]
        roots, _ = _run_uf(records)
        comp_sizes = Counter(roots)

    for rec, root in zip(records, roots):
        rec["cluster_id"] = f"cl_{root:06d}"
    return records, {
        "dhash_threshold": threshold, "dhash_method": "64bit_9x8_gray_inter_area",
        "percolation_guard_triggered": percolation_guard, "near_dup_cross_vid_removed": near_dup_removed,
        "final_clusters": len(comp_sizes), "largest_cluster_size": max(comp_sizes.values()) if comp_sizes else 0,
    }


def load_dedup_records(meta_files: list[Path], keep_tags: set[str] | None = None) -> tuple[list[dict], int, int]:
    """ชั้นที่ 1: โหลด metadata.jsonl ตัดภาพซ้ำเป๊ะด้วย MD5 และคำนวณ 64-bit dHash ในรอบเดียว"""
    records, seen_md5, raw_loaded, md5_dups = [], set(), 0, 0
    for meta_file in meta_files:
        if not meta_file.is_file():
            continue
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if keep_tags is not None and item.get("sample_id", "").split("_")[-1] not in keep_tags:
                continue
            img_path = Path(item["image_path"])
            fp = compute_md5_and_dhash(img_path)
            if fp is None:
                continue
            raw_loaded += 1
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
    """แบ่งกลุ่ม cluster_id เป็น train 70% / val 15% / test 15% ด้วย GroupShuffleSplit"""
    groups = [r["cluster_id"] for r in records]
    if len(set(groups)) < 3:
        raise ValueError(f"จำนวนกลุ่มคลัสเตอร์ไม่เพียงพอสำหรับแบ่ง train/val/test (พบ {len(set(groups))} กลุ่ม ต้องมีอย่างน้อย 3)")
    tr_i, tmp_i = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(records, groups=groups))
    tmp = [records[i] for i in tmp_i]
    va_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed).split(tmp, groups=[r["cluster_id"] for r in tmp]))
    return {"train": [records[i] for i in tr_i], "val": [tmp[i] for i in va_i], "test": [tmp[i] for i in te_i]}


def _check_split_pairs(split_rows: dict[str, list[tuple[str, str, np.uint64]]], threshold: int) -> dict:
    """ตรวจการรั่วไหลข้ามทุกคู่ (train/val/test) ทั้ง video_id, Exact MD5 และ dHash<=threshold"""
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
    """ตรวจสอบ (และลบภาพครอปที่ซ้ำข้าม split หากเปิด remove_collisions) ยืนยัน 0/0/0 บนไฟล์จริงบนดิสก์"""

    def _scan():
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
            scanned = _scan()

    audit = _check_split_pairs({sp: [(r[1], r[2], r[3]) for r in rows] for sp, rows in scanned.items()}, threshold)
    audit["crop_collisions_removed"] = removed
    if not audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้ามชุดข้อมูลใน {data_dir}: {json.dumps(audit, ensure_ascii=False)}")
    return audit, removed


def _summary_verified(path: Path) -> bool:
    """ตรวจว่า split_summary.json มีอยู่และยืนยัน zero_leakage_verified (รวมถึง cross_stage_audit หากมี)"""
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
    """อ่านตารางแมป sample_id/file_stem -> video_id จาก split_summary.json ของชุดข้อมูล (ถ้ามี)"""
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
    """ระบุ video_id จริงของไฟล์ภาพจากตาราง sample_to_vid หรือตัดส่วนท้ายเฟรม (_c04/_n00/_pre00)"""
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
    """โหลดตาราง vid_to_split และลายนิ้วมือ MD5/dHash ของชุดข้อมูล Stage 1 YOLO เพื่อยึด split ให้ตรงกัน 100%"""
    if not (yolo_dir / "images" / "test").is_dir():
        return {}, {}
    summary_file = yolo_dir / "split_summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    vid_to_split: dict[str, str] = dict(summary.get("vid_to_split", {}))
    sample_to_vid: dict[str, str] = dict(summary.get("sample_to_vid", {}))
    if not sample_to_vid and raw_dir.is_dir():
        for d in sorted(raw_dir.iterdir()):
            mf = d / "metadata.jsonl"
            if d.is_dir() and d.name != "caviar_nexar_multiclass" and mf.is_file():
                for ln in mf.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        item = json.loads(ln)
                        sample_to_vid[item["sample_id"]] = item.get("video_id", item["sample_id"])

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
    """คำนวณจำนวนการซ้อนทับระหว่างสองชุดข้อมูลครบทั้ง 3 ชั้น (video_id, Exact MD5, dHash<=threshold)"""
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
    """ตรวจสอบการรั่วไหลข้าม Stage (YOLO <-> Binary CLS) ทั้งไปและกลับ ต้องเป็น 0/0/0 ทุกคู่ต่าง split"""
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
    """ยึดคลัสเตอร์ที่มี video_id/MD5/dHash<=6 ตรงกับชุด YOLO ให้อยู่ split เดียวกัน แล้วค่อยแบ่งกลุ่มที่เหลือ 70/15/15"""
    if not yolo_rows:
        return group_split_70_15_15(records, seed=seed), {"aligned_to_yolo": False}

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

    cl_matches: dict[str, set[str]] = defaultdict(set)
    for rec, mset in zip(records, rec_matches):
        by_cl[rec["cluster_id"]].append(rec)
        cl_matches[rec["cluster_id"]].update(mset)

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


def prepare_multiclass_dataset(rebuild: bool = False, seed: int = SEED) -> Path:
    """สร้างชุดภาพจำแนก 4 ประเภทการชนแบบกันข้อมูลรั่ว 3 ชั้น (MD5 + dHash Union-Find + Post-Split Audit)"""
    done_flag = CLS_DIR / "split_summary.json"
    if not rebuild and _summary_verified(done_flag):
        print(f"พบชุดข้อมูลจำแนกหลายคลาสที่ตรวจสอบการรั่วแล้วที่ {CLS_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return CLS_DIR
    meta_file = MULTICLASS_RAW / "metadata.jsonl"
    if not meta_file.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลดิบหลายคลาส: {meta_file}")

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

    split_clusters: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    by_primary: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(by_cluster):
        recs = by_cluster[cid]
        if len(records) >= 100 and len(recs) > 0.05 * len(records):
            split_clusters["train"].append(cid)  # คลัสเตอร์ใหญ่ (>5%) ลง train เพื่อคงสัดส่วน val/test ~15%
            continue
        non_norm = Counter(r["collision_class"] for r in recs if r["collision_class"] != "0_normal")
        by_primary[min(non_norm, key=lambda c: (-non_norm[c], c)) if non_norm else "0_normal"].append(cid)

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

    for sp in ("train", "val", "test"):
        shutil.rmtree(CLS_DIR / sp, ignore_errors=True)
        for c in class_list:
            (CLS_DIR / sp / c).mkdir(parents=True, exist_ok=True)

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
    """สร้างชุดภาพจำแนก 2 คลาส (0_normal / 1_accident) แบบยึด split ตรงกับ Stage 1 YOLO และกันข้อมูลรั่ว 3 ชั้น"""
    done_flag = BINARY_CLS_DIR / "split_summary.json"
    if not rebuild and _summary_verified(done_flag):
        print(f"พบชุดข้อมูล 2 คลาสที่ตรวจสอบการรั่วแล้วที่ {BINARY_CLS_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return BINARY_CLS_DIR
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ข้อมูลดิบ: {RAW_DIR}")

    meta_files = [d / "metadata.jsonl" for d in sorted(RAW_DIR.iterdir()) if d.is_dir() and d.name != "caviar_nexar_multiclass"]
    records, raw_loaded, md5_dups = load_dedup_records(meta_files)
    if not records:
        raise FileNotFoundError(f"ไม่พบข้อมูลภาพดิบสำหรับชุดข้อมูล 2 คลาสใน {RAW_DIR}")

    # ชั้นที่ 2: จัดกลุ่ม cluster_id แล้ว Pin ทุกคลัสเตอร์ที่ตรงกับชุด YOLO ให้ลง split เดียวกัน (แบ่งเฉพาะกลุ่มนอก YOLO 70/15/15)
    records, cluster_stats = cluster_zero_leakage_records(records, threshold=DHASH_THRESHOLD)
    ref_yolo = Path(yolo_dir) if yolo_dir is not None else (BINARY_CLS_DIR.parent / "yolo_dataset")
    yolo_v2sp, yolo_rows = _load_yolo_split_reference(ref_yolo, RAW_DIR)
    split_map, align_info = _pin_and_split_binary_records(records, yolo_v2sp, yolo_rows, seed=seed, threshold=DHASH_THRESHOLD)
    raw_audit = _check_split_pairs(
        {sp: [(r["video_id"], r["md5"], r["dhash"]) for r in items] for sp, items in split_map.items()}, DHASH_THRESHOLD
    )
    if not raw_audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลภาพดิบรั่วข้าม split ในชุด 2 คลาส: {raw_audit}")

    for sp in ("train", "val", "test"):
        shutil.rmtree(BINARY_CLS_DIR / sp, ignore_errors=True)
        for c in ("0_normal", "1_accident"):
            (BINARY_CLS_DIR / sp / c).mkdir(parents=True, exist_ok=True)

    # ตัดภาพครอปจากกรอบ YOLO (อุบัติเหตุ = คลาส 5, รถปกติ = คลาส 0/1/2 เรียงตามขนาดกรอบ)
    file_to_vid: dict[Path, str] = {}
    for sp, items in split_map.items():
        for item in items:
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
                dst = cls_dir / f"{item['sample_id']}_full.jpg"
                if _write_jpg(dst, img):
                    file_to_vid[dst] = item["video_id"]

    # ชั้นที่ 3: ลบภาพครอปที่ซ้ำข้าม split ภายในชุด 2 คลาส (MD5/dHash<=6) และยืนยัน 0/0/0 บนดิสก์
    post_audit, _ = audit_and_clean_cls_splits(BINARY_CLS_DIR, file_to_vid, threshold=DHASH_THRESHOLD, remove_collisions=True)

    # ชั้นที่ 4 (Cross-Stage Audit): ลบภาพครอปที่บังเอิญชน MD5/dHash<=6 กับ split อื่นของ YOLO แล้วยืนยัน 0/0/0 ทั้งสองทิศทาง
    cross_stage_audit = None
    if yolo_rows:
        def _scan_cls_disk():
            return {
                sp: [(p, file_to_vid.get(p, _resolve_video_id(p)), fp[0], fp[1])
                     for p in sorted((BINARY_CLS_DIR / sp).rglob("*.jpg")) if (fp := compute_md5_and_dhash(p)) is not None]
                for sp in ("train", "val", "test")
            }

        cls_disk = _scan_cls_disk()
        cross_del: set[Path] = set()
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


def get_transforms(model_name: str, is_train: bool) -> transforms.Compose:
    """ชุดแปลงภาพอินพุต 224x224 (ห้าม RandomHorizontalFlip เพื่อคงทิศทางเลนซ้าย LHT)"""
    mean, std = NORM_STATS[model_name]
    aug = [transforms.RandomAffine(5, translate=(0.05, 0.05), scale=(0.92, 1.08)), transforms.ColorJitter(0.25, 0.25, 0.20)] if is_train else []
    return transforms.Compose([transforms.Resize((224, 224)), *aug, transforms.ToTensor(), transforms.Normalize(mean, std)])


def build_model(model_name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """สร้างโมเดลและปรับหัว Classification ใหม่ (Transfer Learning แช่แข็งเลเยอร์ต้นๆ)"""
    if model_name == "shufflenet_v2":
        model = models.shufflenet_v2_x2_0(weights=models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None)
        for p in model.parameters():
            p.requires_grad = False
        for layer in (model.stage3, model.stage4, model.conv5):
            for p in layer.parameters():
                p.requires_grad = True
        model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, num_classes))
        return model
    if model_name == "efficientnet_b7":
        model = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)
        for p in model.parameters():
            p.requires_grad = False
        for layer in list(model.features)[7:]:
            for p in layer.parameters():
                p.requires_grad = True
        model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.classifier[1].in_features, num_classes))
        return model
    if model_name == "nasnetalarge":
        model = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=0.4)
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("cell_16", "cell_17", "last_linear", "head"))
        return model
    raise ValueError(f"ไม่รองรับโมเดลชื่อ: {model_name}")


class IndexedImageDataset(Dataset):
    """ชุดข้อมูลภาพอ้างอิงพาธเดิมโดยตรง (ไม่คัดลอกไฟล์บนดิสก์) รองรับ transform แยก train/eval"""

    def __init__(self, samples: list[tuple[str, int]], classes: list[str], transform=None):
        self.samples = list(samples)
        self.targets = [int(y) for _, y in self.samples]
        self.classes = list(classes)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, target = self.samples[idx]
        img = datasets.folder.default_loader(path)
        return (self.transform(img) if self.transform is not None else img), target


def _extract_dataset_samples(ds) -> list[tuple[str, int]] | None:
    """ดึงรายการ (path, label) จาก ImageFolder, IndexedImageDataset หรือ Subset แบบเรียกซ้ำได้"""
    if ds is None:
        return None
    if isinstance(ds, Subset):
        base = _extract_dataset_samples(ds.dataset)
        return [base[i] for i in ds.indices] if base is not None else None
    return list(ds.samples) if hasattr(ds, "samples") else None


def _atomic_write_json(path: Path, payload: dict) -> None:
    """บันทึกไฟล์ JSON แบบอะตอมิก (tmp -> os.replace) พร้อมปฏิเสธค่า NaN/Infinity"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_savez(path: Path, **arrays) -> None:
    """บันทึกไฟล์ .npz แบบอะตอมิก (ลงท้าย .tmp.npz เพื่อไม่ให้ NumPy ต่อท้ายชื่อซ้ำ)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _subsample_per_class(samples: list[tuple[str, int]], nc: int, limit_per_class: int) -> list[tuple[str, int]]:
    """สุ่มตัวอย่างระยะห่างคงที่ต่อคลาส (สำหรับ smoke test บน CPU โดยไม่ตัดความหลากหลายของวิดีโอ)"""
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
    """โหลดรายการภาพ dev pool (train+val รวมกัน) และ held-out test แยกขาดจากกัน (ไม่ย้ายไฟล์บนดิสก์)"""
    tr_ds = datasets.ImageFolder(data_dir / "train")
    va_ds = datasets.ImageFolder(data_dir / "val")
    te_ds = datasets.ImageFolder(data_dir / "test")
    if not (tr_ds.classes == va_ds.classes == te_ds.classes):
        raise ValueError(f"รายชื่อคลาสไม่ตรงกันระหว่าง train/val/test: {tr_ds.classes} / {va_ds.classes} / {te_ds.classes}")
    classes = list(tr_ds.classes)
    dev_samples = _subsample_per_class(list(tr_ds.samples) + list(va_ds.samples), len(classes), limit_per_class)
    test_samples = _subsample_per_class(list(te_ds.samples), len(classes), limit_per_class)
    return classes, dev_samples, test_samples


def predict_from_probs(y_prob: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """แปลงเมทริกซ์ความน่าจะเป็น (N, C) เป็นคลาสที่ทำนาย รองรับเกณฑ์ threshold บน 1 - P(normal)"""
    if threshold is None:
        return np.argmax(y_prob, axis=1)
    acc_prob = 1.0 - y_prob[:, 0]
    if y_prob.shape[1] == 2:
        return (acc_prob >= float(threshold)).astype(int)
    return np.where(acc_prob >= float(threshold), 1 + np.argmax(y_prob[:, 1:], axis=1), 0).astype(int)


def tune_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """จูนเกณฑ์ความมั่นใจอุบัติเหตุ (1 - P(normal)) เพื่อเพิ่ม F1 สูงสุด (หากเท่ากันเลือก FAR ต่ำกว่า แล้วจึงใกล้ 0.50)"""
    if len(y_true) == 0:
        return 0.50, 0.0
    yt_bin, acc_prob = (y_true > 0).astype(int), 1.0 - y_prob[:, 0]
    nm = yt_bin == 0
    best_thr, best_f1, best_far = 0.50, -1.0, 2.0
    for thr in np.linspace(0.25, 0.85, 61):
        yp = (acc_prob >= thr).astype(int)
        score = float(f1_score(yt_bin, yp, zero_division=0))
        far = float(np.mean(yp[nm] == 1)) if np.any(nm) else 0.0
        better_f1 = score > best_f1 + 1e-12
        tie_f1 = abs(score - best_f1) <= 1e-12
        better_far = tie_f1 and far < best_far - 1e-12
        tie_far = tie_f1 and abs(far - best_far) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)
        if better_f1 or better_far or tie_far:
            best_f1, best_far, best_thr = score, far, float(thr)
    return round(best_thr, 4), round(best_f1, 4)


def _compute_ece(confs: np.ndarray, accs: np.ndarray, n_bins: int = 15) -> float:
    """คำนวณ Expected Calibration Error (ECE) แบบแบ่งช่วงเท่ากัน n_bins ช่วง"""
    confs = np.clip(np.asarray(confs, dtype=np.float64), 0.0, 1.0)
    accs = np.asarray(accs, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return float(ece)


def _holm_bonferroni(raw_pvals: dict[str, float]) -> dict[str, float]:
    """ปรับค่า p-value แบบ Holm-Bonferroni step-down (คืนค่าจริงไม่ปัดเศษเพื่อคงความแม่นยำในการเทียบเกณฑ์)"""
    m = len(raw_pvals)
    if m == 0:
        return {}
    ordered = sorted(raw_pvals.items(), key=lambda kv: (kv[1], kv[0]))
    adjusted, running_max = {}, 0.0
    for rank, (key, pv) in enumerate(ordered):
        running_max = max(running_max, min(1.0, (m - rank) * float(pv)))
        adjusted[key] = float(running_max)
    return adjusted


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-15) -> float:
    """เศษส่วนต่อเนื่อง Lentz สำหรับฟังก์ชัน Regularized Incomplete Beta I_x(a, b) (ไม่พึ่ง scipy)"""
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (fpmin if abs(d) < fpmin else d)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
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
    """คำนวณค่า Regularized Incomplete Beta I_x(a, b) แม่นยำระดับ float64 ด้วย pure Python math"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return float(min(1.0, max(0.0, bt * _betacf(a, b, x) / a)))
    return float(min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b)))


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """คำนวณค่า two-sided p-value แม่นตรงของ Student-t: P(|T_df| >= |t|) = I_{df/(df+t^2)}(df/2, 1/2)"""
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
    """คำนวณค่าวิกฤตสองหาง t_{1 - alpha/2, df} ด้วยวิธีแบ่งครึ่งช่วงบน student_t_two_sided_p"""
    if df < 1 or not (0.0 < alpha < 1.0):
        raise ValueError(f"ค่า df ({df}) ต้อง >= 1 และ alpha ({alpha}) ต้องอยู่ในช่วง (0, 1)")
    lo, hi = 0.0, 1.0
    while student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def nadeau_bengio_test(scores_a: list[float], scores_b: list[float], fold_val_train_ratios: list[float]) -> dict:
    """ทดสอบความแตกต่างข้าม K-Fold ด้วย Nadeau-Bengio (2003) Corrected Resampled t-Test (df = K - 1)"""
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
    var_corr = (1.0 / k + ratio) * var_d
    se_corr = math.sqrt(max(0.0, var_corr))
    if se_corr <= 1e-15:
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
    """คำนวณ Nadeau-Bengio Corrected Resampled t-Test ครบทุกคู่พร้อม Holm-Bonferroni (m=3)"""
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
    """สรุป mean, std (ddof=1) และ exact 95% Student-t CI ข้าม K folds ของทุกเมตริกหลัก"""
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
    med_ep = float(np.median(best_epochs)) if best_epochs else 1.0
    summary["best_epochs"] = [int(e) for e in best_epochs]
    summary["median_best_epoch"] = round(med_ep, 2)
    summary["refit_epochs"] = max(1, int(round(med_ep)))
    return summary


def _summarize_bootstrap(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, index_iter, n_resamples: int, seed: int, extra: dict | None = None
) -> dict:
    """คำนวณช่วงเชื่อมั่น 95% CI ของ Accuracy, F1, ROC-AUC, FAR และ MCC จากลำดับดัชนี Bootstrap"""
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
    """คำนวณ Frame-Level IID Bootstrap 95% CI (B=1000, seed=42)"""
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
    """คำนวณ Cluster/Video-Level Block Bootstrap 95% CI (สุ่มระดับ video_id ทั้งบล็อก B=1000, seed=42)"""
    n = len(y_true)
    if n == 0 or len(group_ids) != n:
        return {"n_resamples": int(n_resamples), "n_blocks": 0, "seed": int(seed), "accuracy": [0.0, 0.0], "f1": [0.0, 0.0], "roc_auc": [0.0, 0.0], "false_alarm_rate": [0.0, 0.0], "mcc": [0.0, 0.0]}
    by_grp: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(group_ids):
        by_grp[str(g)].append(i)
    blocks = [np.asarray(idxs, dtype=np.int64) for _, idxs in sorted(by_grp.items())]
    nb, rng = len(blocks), np.random.default_rng(seed)
    eff_thr = threshold if y_prob.shape[1] == 2 else None
    y_pred = predict_from_probs(y_prob, threshold=eff_thr)
    gen = (np.concatenate([blocks[k] for k in rng.integers(0, nb, size=nb)]) for _ in range(n_resamples))
    return _summarize_bootstrap(y_true, y_pred, y_prob, gen, n_resamples, seed, extra={"n_blocks": int(nb)})


def _exact_mcnemar_raw(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[int, int, int, float]:
    """คำนวณจำนวนคู่ต่าง (n10, n01, n_disc) และ exact two-sided p-value แบบยังไม่ปัดเศษ"""
    ca, cb = (pred_a == y_true), (pred_b == y_true)
    n10, n01 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n_disc = n10 + n01
    if n_disc == 0:
        return n10, n01, n_disc, 1.0
    k = min(n10, n01)
    if n_disc <= 1000:
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / float(1 << n_disc)
    else:
        lh = -n_disc * math.log(2.0)
        lt = [math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + lh for i in range(k + 1)]
        ml = max(lt)
        tail = math.exp(ml) * sum(math.exp(t - ml) for t in lt)
    return n10, n01, n_disc, float(min(1.0, 2.0 * tail))


def exact_mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """ทดสอบความแตกต่างเชิงสถิติแบบจับคู่ Exact Two-Sided McNemar's Test (Binomial p=0.5)"""
    n10, n01, n_disc, p_val = _exact_mcnemar_raw(y_true, pred_a, pred_b)
    return {"n10": n10, "n01": n01, "discordant": n_disc, "p_value": round(p_val, 6), "significant_005": bool(p_val < 0.05)}


def compute_pairwise_mcnemar(saved_preds: dict, model_names: tuple[str, ...] = ALL_MODELS) -> dict:
    """คำนวณ Exact McNemar's Test ครบทุกคู่พร้อมปรับ Holm-Bonferroni บนค่า p ดิบที่ไม่ปัดเศษ"""
    y_true = np.asarray(saved_preds["y_true"]) if "y_true" in saved_preds else np.array([])
    if y_true.size == 0:
        return {}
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
            if np.max(y_true) > 1:
                _, _, _, pb_raw = _exact_mcnemar_raw((y_true > 0).astype(int), (preds[ma] > 0).astype(int), (preds[mb] > 0).astype(int))
                res["binary_gate_p_value"] = round(pb_raw, 6)
                raw_bin[key] = pb_raw
            out[key] = res
    holm_main = _holm_bonferroni(raw_main)
    holm_bin = _holm_bonferroni(raw_bin)
    for k, res in out.items():
        p_h = holm_main[k]
        res.update({"p_holm": round(p_h, 6), "significant_holm_0_05": bool(p_h < 0.05), "significant_holm_0_01": bool(p_h < 0.01)})
        if k in holm_bin:
            res["binary_gate_p_holm"] = round(holm_bin[k], 6)
    return out


def _group_metrics(vt: np.ndarray, vp: np.ndarray, nc: int, class_names: list[str]) -> dict:
    """สรุป Accuracy, Macro-F1, Confusion Matrix (และแบบรวม 3 คลาสสำหรับ 4 คลาส) สำหรับกลุ่มระดับคลิป/เซกเมนต์"""
    out = {
        "accuracy": round(float(accuracy_score(vt, vp)), 4),
        "macro_f1": round(float(f1_score(vt, vp, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(vt, vp, labels=list(range(nc))).tolist(),
    }
    if nc == 4 and "2_t_bone" in class_names and "3_sideswipe" in class_names:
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
    """คำนวณชุดเมตริกมาตรฐาน IEEE ครบชุดจาก (y_true, y_prob) ใช้ร่วมกันทั้ง evaluate_loader และ pooled OOF"""
    nc = len(class_names)
    eff_thr = threshold if nc == 2 else None  # ใช้ threshold เฉพาะ 2 คลาส ส่วน >2 คลาสใช้ pure argmax เสมอ
    y_pred = predict_from_probs(y_prob, threshold=eff_thr)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(nc)))
    yt_bin, yp_acc, yp_bin = (y_true > 0).astype(int), 1.0 - y_prob[:, 0], (y_pred > 0).astype(int)
    nm = y_true == 0
    far = float(np.mean(yp_bin[nm] == 1)) if np.any(nm) else 0.0

    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float(accuracy_score(y_true, y_pred))
    if nc == 2:
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        ece_15 = _compute_ece(yp_acc, yt_bin.astype(np.float64), n_bins=15)
        brier_score = float(np.mean((yp_acc - yt_bin.astype(np.float64)) ** 2))
    else:
        total = int(cm.sum())
        specs = []
        for c in range(nc):
            tp_c, fp_c, fn_c = int(cm[c, c]), int(cm[:, c].sum() - cm[c, c]), int(cm[c, :].sum() - cm[c, c])
            tn_c = total - tp_c - fp_c - fn_c
            specs.append(float(tn_c / (tn_c + fp_c)) if (tn_c + fp_c) > 0 else 0.0)
        specificity = float(np.mean(specs))
        ece_15 = _compute_ece(y_prob[np.arange(len(y_true)), y_pred], (y_pred == y_true).astype(np.float64), n_bins=15)
        brier_score = float(np.mean(np.sum((y_prob - np.eye(nc, dtype=np.float64)[y_true]) ** 2, axis=1)))

    avg_kw = {"pos_label": 1} if nc == 2 else {"average": "macro"}
    p_cls = precision_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    r_cls = recall_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    f_cls = f1_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    per_class = {
        c: {"precision": round(float(p_cls[i]), 4), "recall": round(float(r_cls[i]), 4), "f1": round(float(f_cls[i]), 4), "support": int(np.sum(y_true == i))}
        for i, c in enumerate(class_names)
    }

    # เมตริกเฉพาะ 3 ประเภทการชน (Conditional Subtype: y_true > 0) ตรงกับบทบาท Stage 2B ใน detect.py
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
            cnt = Counter(y for y, _ in rows if y > 0)
            return min(cnt, key=lambda c: (-cnt[c], c)) if cnt else 0

        vt_clip = np.array([_clip_label(rows) for rows in by_clip.values()])
        vp_clip = predict_from_probs(np.array([np.mean([pr for _, pr in rows], axis=0) for rows in by_clip.values()]), threshold=eff_thr)
        vt_seg = np.array([k[1] for k in by_seg])
        vp_seg = predict_from_probs(np.array([np.mean(v, axis=0) for v in by_seg.values()]), threshold=eff_thr)
        video_level = {
            "n_clips": int(len(vt_clip)), **_group_metrics(vt_clip, vp_clip, nc, class_names),
            "segment_level": {"n_segments": int(len(vt_seg)), **_group_metrics(vt_seg, vp_seg, nc, class_names)},
        }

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
    """ประเมินโมเดลบน DataLoader คืนค่า (y_true, y_prob_matrix, metrics ครบมาตรฐาน IEEE)"""
    model.eval()
    all_labels, all_probs, infer_sec = [], [], 0.0
    for images, labels in loader:
        x = images.to(device)
        t0 = time.perf_counter()
        logits = model(x)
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


def _inverse_freq_weights(targets: np.ndarray, nc: int, dev: str) -> torch.Tensor:
    """คำนวณค่าน้ำหนักคลาสแบบ Inverse Frequency จาก label ของชุดฝึกเท่านั้น (ไม่แตะชุด val/test)"""
    cls_counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=nc).astype(np.float32)
    return torch.tensor(len(targets) / (nc * np.maximum(cls_counts, 1.0)), dtype=torch.float32, device=dev)


def _run_train_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, trainable: list[nn.Parameter], dev: str
) -> float:
    """ฝึก 1 รอบ (คง BatchNorm ที่แช่แข็งในโหมด eval + gradient clipping 1.0) คืนค่า average loss"""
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
    """เลือกโฟลเดอร์เก็บ .pt โดยเทียบพาธจริงหลัง resolve() เพื่อรองรับทั้งพาธสัมพัทธ์และสัมบูรณ์"""
    if models_dir is not None:
        return Path(models_dir)
    return MULTICLASS_MODELS_DIR if data_root.resolve() == CLS_DIR.resolve() else MODELS_DIR


def eval_one_model(
    model_name: str, data_dir: Path | None = None, batch_size: int = 32, device: str | None = None,
    models_dir: Path | None = None, seed: int = SEED, limit_per_class: int = 0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """โหลดไฟล์ .pt มาวัดผลบนชุด Test (2 คลาสใช้ best_threshold, 4 คลาสใช้ pure argmax)"""
    dev = select_device(device)
    data_root = CLS_DIR if data_dir is None else Path(data_dir)
    m_dir = _resolve_models_dir(data_root, models_dir)
    ckpt_path = m_dir / f"{model_name}_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ checkpoint โมเดล: {ckpt_path}")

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
    is_binary = len(test_ds.classes) == 2
    best_thr = (float(ckpt["best_threshold"]) if ckpt.get("best_threshold") is not None else None) if is_binary else None
    s2v = _load_sample_to_vid(data_root)
    test_vids = [_resolve_video_id(spath, s2v) for spath, _ in test_ds.samples]

    model = build_model(model_name, num_classes=len(test_ds.classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    try:
        y_true, y_prob, metrics = evaluate_loader(model, test_loader, dev, test_ds.classes, threshold=best_thr, sample_to_vid=s2v)
    finally:
        del model
        gc.collect()
        _clear_device_cache(dev)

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
    """เทรน 1 สถาปัตยกรรมแบบโหมดเดี่ยว (--cv-folds 0) พร้อมจูน threshold เฉพาะ 2 คลาสและ Bootstrap 95% CI"""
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

    raw_tr = datasets.ImageFolder(data_root / "train")
    raw_va = datasets.ImageFolder(data_root / "val")
    raw_te = datasets.ImageFolder(data_root / "test")
    classes = list(raw_tr.classes)
    train_ds = IndexedImageDataset(_subsample_per_class(list(raw_tr.samples), len(classes), limit_per_class), classes, transform=get_transforms(model_name, True))
    val_ds = IndexedImageDataset(_subsample_per_class(list(raw_va.samples), len(classes), limit_per_class), classes, transform=get_transforms(model_name, False))
    test_ds = IndexedImageDataset(_subsample_per_class(list(raw_te.samples), len(classes), limit_per_class), classes, transform=get_transforms(model_name, False))
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError("ชุดข้อมูล train/val/test ต้องไม่ว่างเปล่า")

    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=drop_last, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    weight_tensor = _inverse_freq_weights(np.array(train_ds.targets), len(classes), dev)
    model = build_model(model_name, num_classes=len(classes), pretrained=True).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ckpt_path = m_dir / f"{model_name}_best.pt"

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

    test_vids = [_resolve_video_id(spath, s2v) for spath, _ in test_ds.samples]
    try:
        y_true, y_prob, test_metrics = evaluate_loader(model, test_loader, dev, classes, threshold=best_thr, sample_to_vid=s2v)
    finally:
        del model, optimizer, scheduler, criterion
        gc.collect()
        _clear_device_cache(dev)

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


def build_cv_folds(
    data_dir: Path, dev_samples: list[tuple[str, int]], classes: list[str], n_folds: int = 5,
    seed: int = SEED, persist_clusters: bool = True,
) -> dict:
    """จัดกลุ่ม dev pool (train+val) ด้วย video_id + MD5 + dHash<=6 แล้วแบ่ง StratifiedGroupKFold พร้อมตรวจ 0/0/0 ทุก fold"""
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
        ordered_roots = sorted(by_root, key=lambda r: min(stems[i] for i in by_root[r]))
        root_to_cid = {r: f"cvcl_{rank:06d}" for rank, r in enumerate(ordered_roots)}
        return [root_to_cid[r] for r in roots]

    if not use_cached:
        cluster_ids = _compute_clusters()
        if persist_clusters and summary_file.is_file():
            summary_data["sample_to_cluster"] = {st: cid for st, cid in zip(stems, cluster_ids)}
            _atomic_write_json(summary_file, summary_data)

    def _split_and_score(cids: list[str], y_arr: np.ndarray, base_seed: int):
        nc = len(classes)
        if len(set(cids)) < n_folds:
            raise ValueError(f"จำนวนคลัสเตอร์ ({len(set(cids))}) น้อยกว่าจำนวน folds ({n_folds})")
        best_splits, best_score, chosen_seed = None, None, base_seed
        for offset in range(21):
            cand_seed = base_seed + offset
            sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=cand_seed)
            splits = [(tr.astype(np.int64), va.astype(np.int64)) for tr, va in sgkf.split(np.zeros(len(y_arr)), y_arr, cids)]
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
            if offset == 0 and missing == 0 and (len(y_arr) < 50 or size_ratio <= 1.5):
                break
        return best_splits, chosen_seed

    y_dev = np.array([y for _, y in dev_samples], dtype=np.int64)
    splits, split_seed = _split_and_score(cluster_ids, y_dev, seed)

    # ตรวจสอบ 0/0/0 ครบทุก fold (หาก cache เก่าคลาดเคลื่อนให้คำนวณคลัสเตอร์ใหม่ทันทีแล้วตรวจซ้ำ)
    def _audit_all_folds(cur_splits, cur_cids):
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
    if use_cached and not all(a["zero_leakage_verified"] for a in fold_audits):
        cluster_ids = _compute_clusters()
        if persist_clusters and summary_file.is_file():
            summary_data["sample_to_cluster"] = {st: cid for st, cid in zip(stems, cluster_ids)}
            _atomic_write_json(summary_file, summary_data)
        splits, split_seed = _split_and_score(cluster_ids, y_dev, seed)
        fold_audits = _audit_all_folds(splits, cluster_ids)

    if not all(a["zero_leakage_verified"] for a in fold_audits):
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้าม fold หลังจัดกลุ่มคลัสเตอร์: {json.dumps(fold_audits, ensure_ascii=False)}")

    # ยืนยันว่า fold_val แบ่งพาร์ติชัน dev pool ครบ 100% พอดีครั้งเดียวต่อตัวอย่าง
    fold_id = np.full(len(dev_samples), -1, dtype=np.int64)
    for k, (_, va) in enumerate(splits):
        if np.any(fold_id[va] != -1):
            raise RuntimeError("พบตัวอย่างซ้ำข้าม fold_val")
        fold_id[va] = k
    if np.any(fold_id < 0):
        raise RuntimeError("fold_val ไม่ครอบคลุม dev pool ครบ 100%")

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
    """เทรนโมเดลใหม่บน dev pool ทั้งหมด (train+val) ตาม refit_epochs แล้ววัดผลชุด Held-Out Test เพียงครั้งเดียว"""
    seed_everything(seed)
    m_dir.mkdir(parents=True, exist_ok=True)
    nc = len(classes)
    full_ds = IndexedImageDataset(dev_samples, classes, transform=get_transforms(model_name, True))
    test_ds = IndexedImageDataset(test_samples, classes, transform=get_transforms(model_name, False))
    drop_last = len(full_ds) > batch_size and (len(full_ds) % batch_size == 1)
    full_loader = DataLoader(full_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=drop_last, generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    weight_tensor = _inverse_freq_weights(np.array(full_ds.targets), nc, dev)
    model = build_model(model_name, num_classes=nc, pretrained=True).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, refit_epochs))
    ckpt_path = m_dir / f"{model_name}_best.pt"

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
    """รัน Stratified Group K-Fold CV บน dev pool (train+val) + OOF + Nadeau-Bengio/McNemar + Refit + Held-Out Test (รองรับ Resume ราย fold)"""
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

    # โหลดสถานะ partial เพื่อทำต่อจากจุดค้าง หากคอนฟิกตรงกัน 100%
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
        _atomic_write_json(partial_json, state)
        _atomic_savez(partial_npz, **npz_buf)

    for model_name in model_names:
        m_state = state["models"].setdefault(model_name, {"folds": {}, "refit_done": False})
        oof_prob_k, oof_fill_k = f"oof_prob_{model_name}", f"oof_filled_{model_name}"
        oof_probs = npz_buf.get(oof_prob_k)
        oof_filled = npz_buf.get(oof_fill_k)
        if oof_probs is None or oof_probs.shape != (len(dev_samples), nc) or oof_filled is None or len(oof_filled) != len(dev_samples):
            oof_probs = np.zeros((len(dev_samples), nc), dtype=np.float32)
            oof_filled = np.zeros(len(dev_samples), dtype=bool)
            m_state["folds"], m_state["refit_done"] = {}, False
            npz_buf[oof_prob_k], npz_buf[oof_fill_k] = oof_probs, oof_filled

        dev_train_base = IndexedImageDataset(dev_samples, classes, transform=get_transforms(model_name, True))
        dev_eval_base = IndexedImageDataset(dev_samples, classes, transform=get_transforms(model_name, False))

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fk = str(fold_idx)
            if fk in m_state["folds"] and bool(np.all(oof_filled[va_idx])):
                print(f"[Resume] ข้าม {MODEL_DISPLAY[model_name]} Fold {fold_idx + 1}/{n_folds} (best_ep={m_state['folds'][fk]['best_epoch']})", flush=True)
                continue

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

        ordered_folds = [m_state["folds"][str(k)] for k in range(n_folds)]
        cv_summary = summarize_cv_folds([f["val_metrics"] for f in ordered_folds], [f["best_epoch"] for f in ordered_folds])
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

    # รวมผลสถิติเชิงเปรียบเทียบข้ามทุกโมเดลที่เสร็จสมบูรณ์ (Nadeau-Bengio + OOF McNemar + Test McNemar)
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

    # บันทึกผล CV ฉบับเต็ม + OOF .npz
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

    # บันทึกผลชุด Held-Out Test ลง classifier{suffix}_metrics.json + .npz (คง schema เดิม 100%)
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

    # ลบไฟล์ partial เฉพาะเมื่อครบ ALL_MODELS ทั้ง 3 โมเดลเท่านั้น
    if set(ALL_MODELS).issubset(set(done_models)):
        for p_old in (partial_json, partial_npz):
            if p_old.exists():
                p_old.unlink()
        print(f"ครบทั้ง 3 โมเดลแล้ว — ลบไฟล์ partial และบันทึกผลสมบูรณ์ที่ {cv_json_path} และ {metrics_file}", flush=True)
    else:
        print(f"บันทึกผล CV ที่ {cv_json_path} และคงไฟล์ partial ไว้สำหรับทำต่อโมเดลที่เหลือ ({len(done_models)}/{len(ALL_MODELS)})", flush=True)
    return cv_report


if __name__ == "__main__":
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

    if args.cv_folds < 0 or args.cv_folds == 1:
        p.error("--cv-folds ต้องเป็น 0 (ปิด CV) หรือ >= 2")
    if args.limit_per_class < 0:
        p.error("--limit-per-class ต้อง >= 0")

    selected_models = list(dict.fromkeys(args.models))
    resolved_dir = args.models_dir or (MULTICLASS_MODELS_DIR if args.dataset == "multiclass" else MODELS_DIR)
    data_dir = prepare_multiclass_dataset(args.rebuild, args.seed) if args.dataset == "multiclass" else prepare_binary_dataset(args.rebuild, args.seed)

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
        r_dir = Path(args.results_dir)
        r_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_multiclass" if args.dataset == "multiclass" else ""
        metrics_file, preds_file = r_dir / f"classifier{suffix}_metrics.json", r_dir / f"classifier{suffix}_predictions.npz"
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
                keep_keys = ("train_seconds", "history", "refit_history", "val_best_f1", "cv_mean_f1", "cv_std_f1", "cv_ci95_f1", "refit_epochs", "cv_folds") + (("val_best_bin_f1",) if len(m_res["classes"]) == 2 else ())
                for k in keep_keys:
                    if k in all_metrics.get(m_name, {}) and k not in m_res:
                        m_res[k] = all_metrics[m_name][k]
            else:
                m_res, y_true, y_prob = train_one_model(m_name, data_dir, args.epochs, args.batch_size, args.lr, args.device, resolved_dir, args.seed, args.limit_per_class)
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
