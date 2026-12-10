"""สคริปต์เทรนและเปรียบเทียบ 3 โมเดลจำแนกอุบัติเหตุ (ShuffleNetV2, EfficientNet-B7, NASNet-A-Large)"""

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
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
    """ตรวจว่า split_summary.json มีอยู่และยืนยัน zero_leakage_verified=True แล้ว"""
    try:
        return path.is_file() and bool(json.loads(path.read_text(encoding="utf-8")).get("leakage_audit", {}).get("zero_leakage_verified"))
    except (json.JSONDecodeError, OSError):
        return False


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
    }
    done_flag.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"เตรียมชุดข้อมูลหลายคลาสเสร็จสิ้น (0/0/0 Leakage Verified): {json.dumps(counts, ensure_ascii=False)}")
    return CLS_DIR


def prepare_binary_dataset(rebuild: bool = False, seed: int = SEED) -> Path:
    """สร้างชุดภาพจำแนก 2 คลาส (0_normal / 1_accident) กันข้อมูลรั่ว 3 ชั้นทั้งภาพดิบและภาพครอป"""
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

    # ชั้นที่ 2: จัดกลุ่ม cluster_id (video_id + dHash<=6) แบ่ง 70/15/15 และยืนยันระดับภาพดิบ 0/0/0
    records, cluster_stats = cluster_zero_leakage_records(records, threshold=DHASH_THRESHOLD)
    split_map = group_split_70_15_15(records, seed=seed)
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

    # ชั้นที่ 3: ลบภาพครอปที่ซ้ำข้าม split (MD5/dHash<=6) และยืนยัน 0/0/0 บนดิสก์
    post_audit, _ = audit_and_clean_cls_splits(BINARY_CLS_DIR, file_to_vid, threshold=DHASH_THRESHOLD, remove_collisions=True)
    counts = {sp: {c: len(list((BINARY_CLS_DIR / sp / c).glob("*.jpg"))) for c in ("0_normal", "1_accident")} for sp in ("train", "val", "test")}
    summary = {
        **counts, "seed": seed, "classes": ["0_normal", "1_accident"],
        "videos_per_split": {s: len({r["video_id"] for r in items}) for s, items in split_map.items()},
        "clusters_per_split": {s: len({r["cluster_id"] for r in items}) for s, items in split_map.items()},
        "leakage_audit": {"raw_records_loaded": raw_loaded, "md5_duplicates_removed": md5_dups, "raw_split_pairs": raw_audit["pairs"], **cluster_stats, **post_audit},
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


def predict_from_probs(y_prob: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """แปลงเมทริกซ์ความน่าจะเป็น (N, C) เป็นคลาสที่ทำนาย รองรับเกณฑ์ threshold บน 1 - P(normal)"""
    if threshold is None:
        return np.argmax(y_prob, axis=1)
    acc_prob = 1.0 - y_prob[:, 0]
    if y_prob.shape[1] == 2:
        return (acc_prob >= float(threshold)).astype(int)
    return np.where(acc_prob >= float(threshold), 1 + np.argmax(y_prob[:, 1:], axis=1), 0).astype(int)


def tune_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """จูนเกณฑ์ความมั่นใจอุบัติเหตุ (1 - P(normal)) บนชุด Validation เท่านั้นเพื่อเพิ่ม F1 สูงสุด"""
    yt_bin, acc_prob = (y_true > 0).astype(int), 1.0 - y_prob[:, 0]
    best_thr, best_f1 = 0.50, -1.0
    for thr in np.linspace(0.25, 0.85, 61):
        score = float(f1_score(yt_bin, (acc_prob >= thr).astype(int), zero_division=0))
        if score > best_f1 + 1e-12 or (abs(score - best_f1) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)):
            best_f1, best_thr = score, float(thr)
    return round(best_thr, 4), round(best_f1, 4)


def compute_bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float | None = None, n_resamples: int = BOOTSTRAP_SAMPLES, seed: int = SEED
) -> dict:
    """คำนวณ Bootstrap 95% CI (B=1000, seed=42) สำหรับ Accuracy, F1, ROC-AUC และ FAR"""
    n = len(y_true)
    if n == 0:
        return {"n_resamples": int(n_resamples), "seed": int(seed), "accuracy": [0.0, 0.0], "f1": [0.0, 0.0], "roc_auc": [0.0, 0.0], "false_alarm_rate": [0.0, 0.0]}
    rng, is_bin = np.random.default_rng(seed), (y_prob.shape[1] == 2)
    y_pred = predict_from_probs(y_prob, threshold=threshold)
    yt_bin, yp_bin, yp_acc = (y_true > 0).astype(int), (y_pred > 0).astype(int), 1.0 - y_prob[:, 0]
    accs, f1s, aucs, fars = [], [], [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt, yp, ytb, ypb, ypa = y_true[idx], y_pred[idx], yt_bin[idx], yp_bin[idx], yp_acc[idx]
        accs.append(float(np.mean(yt == yp)))
        f1s.append(float(f1_score(yt, yp, pos_label=1, zero_division=0) if is_bin else f1_score(yt, yp, average="macro", zero_division=0)))
        if np.any(ytb == 0) and np.any(ytb == 1):
            aucs.append(float(roc_auc_score(ytb, ypa)))
        nm = yt == 0
        if np.any(nm):
            fars.append(float(np.mean(ypb[nm] == 1)))
    ci = lambda vs: [round(float(x), 4) for x in np.percentile(vs, [2.5, 97.5])] if vs else [0.0, 0.0]
    return {"n_resamples": int(n_resamples), "seed": int(seed), "accuracy": ci(accs), "f1": ci(f1s), "roc_auc": ci(aucs), "false_alarm_rate": ci(fars)}


def exact_mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """ทดสอบความแตกต่างเชิงสถิติแบบจับคู่ Exact Two-Sided McNemar's Test (Binomial p=0.5)"""
    ca, cb = (pred_a == y_true), (pred_b == y_true)
    n10, n01 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        if n_disc <= 1000:
            tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / float(1 << n_disc)
        else:
            lh = -n_disc * math.log(2.0)
            lt = [math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + lh for i in range(k + 1)]
            ml = max(lt)
            tail = math.exp(ml) * sum(math.exp(t - ml) for t in lt)
        p_val = min(1.0, 2.0 * tail)
    return {"n10": n10, "n01": n01, "discordant": n_disc, "p_value": round(float(p_val), 6), "significant_005": bool(p_val < 0.05)}


def compute_pairwise_mcnemar(saved_preds: dict, model_names: tuple[str, ...] = ALL_MODELS) -> dict:
    """คำนวณ Exact McNemar's Test ครบทุกคู่ระหว่างโมเดลที่มีผลทำนายบนชุด Test เดียวกัน"""
    y_true = np.asarray(saved_preds["y_true"]) if "y_true" in saved_preds else np.array([])
    if y_true.size == 0:
        return {}
    preds = {}
    for m in model_names:
        if f"pred_{m}" in saved_preds and len(saved_preds[f"pred_{m}"]) == len(y_true):
            preds[m] = np.asarray(saved_preds[f"pred_{m}"])
        elif f"prob_{m}" in saved_preds and len(saved_preds[f"prob_{m}"]) == len(y_true):
            preds[m] = np.argmax(np.asarray(saved_preds[f"prob_{m}"]), axis=1)
    avail, out = [m for m in model_names if m in preds], {}
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            ma, mb = avail[i], avail[j]
            res = exact_mcnemar_test(y_true, preds[ma], preds[mb])
            if np.max(y_true) > 1:
                res["binary_gate_p_value"] = exact_mcnemar_test((y_true > 0).astype(int), (preds[ma] > 0).astype(int), (preds[mb] > 0).astype(int))["p_value"]
            out[f"{ma}_vs_{mb}"] = res
    return out


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: str, class_names: list[str], threshold: float | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ประเมินโมเดลบน DataLoader คืนค่า (y_true, y_prob_matrix, metrics)"""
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
    y_pred, nc = predict_from_probs(y_prob, threshold=threshold), len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(nc)))
    yt_bin, yp_acc, yp_bin = (y_true > 0).astype(int), 1.0 - y_prob[:, 0], (y_pred > 0).astype(int)
    nm = y_true == 0
    far = float(np.mean(yp_bin[nm] == 1)) if np.any(nm) else 0.0
    infer_ms = (infer_sec * 1000.0) / max(1, len(y_true))

    avg_kw = {"pos_label": 1} if nc == 2 else {"average": "macro"}
    p_cls = precision_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    r_cls = recall_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    f_cls = f1_score(y_true, y_pred, labels=list(range(nc)), average=None, zero_division=0)
    per_class = {
        c: {"precision": round(float(p_cls[i]), 4), "recall": round(float(r_cls[i]), 4), "f1": round(float(f_cls[i]), 4), "support": int(np.sum(y_true == i))}
        for i, c in enumerate(class_names)
    }

    # ผลระดับวิดีโอ (เฉลี่ยความน่าจะเป็นหลายเฟรมของแต่ละคลิป)
    video_level, ds = {}, getattr(loader, "dataset", None)
    if ds is not None and hasattr(ds, "samples") and len(ds.samples) == len(y_true):
        by_vid: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        for (spath, yt), pr in zip(ds.samples, y_prob):
            stem = Path(spath).stem
            by_vid[(stem.rsplit("_", 1)[0] if "_" in stem else stem, int(yt))].append(pr)
        vt = np.array([k[1] for k in by_vid])
        vp = predict_from_probs(np.array([np.mean(v, axis=0) for v in by_vid.values()]), threshold=threshold)
        video_level = {
            "n_clips": int(len(vt)), "accuracy": round(float(accuracy_score(vt, vp)), 4),
            "macro_f1": round(float(f1_score(vt, vp, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(vt, vp, labels=list(range(nc))).tolist(),
        }
        if nc == 4 and "2_t_bone" in class_names and "3_sideswipe" in class_names:
            vt3, vp3 = np.where(vt == 3, 2, vt), np.where(vp == 3, 2, vp)
            video_level.update({
                "grouped_3cls_acc": round(float(accuracy_score(vt3, vp3)), 4),
                "grouped_3cls_macro_f1": round(float(f1_score(vt3, vp3, average="macro", zero_division=0)), 4),
                "grouped_3cls_cm": confusion_matrix(vt3, vp3, labels=[0, 1, 2]).tolist(),
            })

    has_both = len(np.unique(yt_bin)) > 1
    return y_true, y_prob, {
        "n_samples": int(len(y_true)), "classes": list(class_names),
        "threshold_used": round(float(threshold), 4) if threshold is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0, **avg_kw)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0, **avg_kw)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0, **avg_kw)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "binary_acc": round(float(accuracy_score(yt_bin, yp_bin)), 4),
        "binary_f1": round(float(f1_score(yt_bin, yp_bin, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yt_bin, yp_acc)) if has_both else 0.0, 4),
        "pr_auc": round(float(average_precision_score(yt_bin, yp_acc)) if has_both else 0.0, 4),
        "false_alarm_rate": round(far, 4), "inference_ms": round(infer_ms, 2),
        "fps": round(1000.0 / max(infer_ms, 1e-6), 1), "per_class": per_class,
        "confusion_matrix": cm.tolist(), "video_level": video_level,
    }


def eval_one_model(
    model_name: str, data_dir: Path | None = None, batch_size: int = 32, device: str | None = None, models_dir: Path | None = None, seed: int = SEED
) -> tuple[dict, np.ndarray, np.ndarray]:
    """โหลดไฟล์ .pt ที่เทรนไว้แล้ว (พร้อม best_threshold ถ้ามี) มาวัดผลบนชุด Held-Out Test"""
    dev = select_device(device)
    ckpt_path = (MODELS_DIR if models_dir is None else Path(models_dir)) / f"{model_name}_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ checkpoint โมเดล: {ckpt_path}")

    test_ds = datasets.ImageFolder((CLS_DIR if data_dir is None else Path(data_dir)) / "test", transform=get_transforms(model_name, False))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != list(test_ds.classes):
        raise ValueError(
            f"คลาสของ checkpoint ({list(ckpt['classes'])}) ไม่ตรงกับชุดข้อมูล ({test_ds.classes}) "
            f"— กรุณาระบุ --models-dir ให้ตรงชุดข้อมูล (models / models/multiclass / models/binary_backup)"
        )
    best_thr = float(ckpt["best_threshold"]) if ckpt.get("best_threshold") is not None else None
    model = build_model(model_name, num_classes=len(test_ds.classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    y_true, y_prob, metrics = evaluate_loader(model, test_loader, dev, test_ds.classes, threshold=best_thr)
    metrics.update({
        "best_val_threshold": best_thr, "checkpoint": str(ckpt_path),
        "bootstrap_ci_95": compute_bootstrap_ci(y_true, y_prob, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
    })
    print(f">>> [Eval] {MODEL_DISPLAY[model_name]} (thr={best_thr}): Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | AUC={metrics['roc_auc']:.4f} | FAR={metrics['false_alarm_rate']:.4f} | {metrics['fps']:.1f} FPS", flush=True)
    del model
    _clear_device_cache(dev)
    return metrics, y_true, y_prob


def train_one_model(
    model_name: str, data_dir: Path | None = None, epochs: int = 10, batch_size: int = 32, lr: float = 3e-4, device: str | None = None, models_dir: Path | None = None, seed: int = SEED
) -> tuple[dict, np.ndarray, np.ndarray]:
    """เทรน 1 สถาปัตยกรรม จูน best_threshold บนชุด Val เท่านั้น แล้วทดสอบบน Held-Out Test พร้อม Bootstrap 95% CI"""
    if epochs < 1 or batch_size < 1:
        raise ValueError("จำนวน epochs และ batch_size ต้องมากกว่าหรือเท่ากับ 1")
    seed_everything(seed)
    dev = select_device(device)
    data_root, m_dir = (CLS_DIR if data_dir is None else Path(data_dir)), (MODELS_DIR if models_dir is None else Path(models_dir))
    m_dir.mkdir(parents=True, exist_ok=True)

    train_ds = datasets.ImageFolder(data_root / "train", transform=get_transforms(model_name, True))
    val_ds = datasets.ImageFolder(data_root / "val", transform=get_transforms(model_name, False))
    test_ds = datasets.ImageFolder(data_root / "test", transform=get_transforms(model_name, False))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # ค่าน้ำหนักคลาสแบบ Inverse Frequency เพื่อป้องกันคลาสตัวอย่างน้อยถูกละเลย
    targets = np.array(train_ds.targets)
    cls_counts = np.bincount(targets, minlength=len(train_ds.classes)).astype(np.float32)
    weight_tensor = torch.tensor(len(targets) / (len(train_ds.classes) * np.maximum(cls_counts, 1.0)), dtype=torch.float32, device=dev)

    model = build_model(model_name, num_classes=len(train_ds.classes), pretrained=True).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ckpt_path = m_dir / f"{model_name}_best.pt"

    best_val_f1, best_state, history, t_start = -1.0, None, [], time.perf_counter()
    print(f"\n=== เริ่มเทรน {MODEL_DISPLAY[model_name]} ({len(train_ds.classes)} คลาส) | device={dev} | epochs={epochs} | batch={batch_size} ===", flush=True)
    for ep in range(1, epochs + 1):
        t0, total_loss = time.perf_counter(), 0.0
        model.train()
        freeze_batchnorm(model)
        for images, labels in train_loader:
            images, labels = images.to(dev), labels.to(dev)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
        scheduler.step()
        train_loss = total_loss / max(1, len(train_ds))
        _, _, vm = evaluate_loader(model, val_loader, dev, val_ds.classes)
        history.append({"epoch": ep, "train_loss": round(train_loss, 4), "val_acc": vm["accuracy"], "val_f1": vm["f1"]})
        print(f"[{MODEL_DISPLAY[model_name]} Ep {ep}/{epochs} | {time.perf_counter() - t0:.0f}s] loss={train_loss:.4f} | val_acc={vm['accuracy']:.4f} | val_f1={vm['f1']:.4f}", flush=True)
        if vm["f1"] > best_val_f1:
            best_val_f1, best_state = vm["f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    best_state = best_state or {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(dev)

    # จูน best_threshold บนชุด Validation เท่านั้น แล้วบันทึก .pt (native float รองรับ weights_only=True)
    val_yt, val_yp, _ = evaluate_loader(model, val_loader, dev, val_ds.classes)
    best_thr, val_bin_f1 = tune_best_threshold(val_yt, val_yp)
    torch.save(
        {"model_name": str(model_name), "classes": list(train_ds.classes), "best_threshold": float(best_thr), "val_f1": float(best_val_f1), "val_bin_f1": float(val_bin_f1), "state_dict": best_state},
        ckpt_path,
    )

    y_true, y_prob, test_metrics = evaluate_loader(model, test_loader, dev, test_ds.classes, threshold=best_thr)
    test_metrics.update({
        "best_val_threshold": float(best_thr), "val_best_f1": round(float(best_val_f1), 4), "val_best_bin_f1": float(val_bin_f1),
        "bootstrap_ci_95": compute_bootstrap_ci(y_true, y_prob, threshold=best_thr, n_resamples=BOOTSTRAP_SAMPLES, seed=seed),
        "checkpoint": str(ckpt_path), "train_seconds": round(time.perf_counter() - t_start, 1), "history": history,
    })
    print(f">>> ผลชุด Test ({MODEL_DISPLAY[model_name]} | thr={best_thr:.2f}): Acc={test_metrics['accuracy']:.4f} | F1={test_metrics['f1']:.4f} | AUC={test_metrics['roc_auc']:.4f} | FAR={test_metrics['false_alarm_rate']:.4f} | {test_metrics['fps']:.1f} FPS", flush=True)
    for cname, st in test_metrics["per_class"].items():
        print(f"    - {cname:14s}: P={st['precision']:.3f} R={st['recall']:.3f} F1={st['f1']:.3f} (n={st['support']})", flush=True)
    del model
    _clear_device_cache(dev)
    return test_metrics, y_true, y_prob


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="เทรนและเปรียบเทียบ 3 โมเดลจำแนกประเภทอุบัติเหตุ")
    p.add_argument("--dataset", choices=["multiclass", "binary"], default="multiclass", help="เลือกชุดข้อมูล 4 คลาสหรือ 2 คลาส")
    p.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS), help="เลือกโมเดลที่จะเทรน/ทดสอบ")
    p.add_argument("--epochs", type=int, default=10, help="จำนวนรอบการเทรนต่อโมเดล")
    p.add_argument("--batch-size", type=int, default=32, help="ขนาด batch (เท่ากันทุกโมเดลเพื่อควบคุมตัวแปร)")
    p.add_argument("--lr", type=float, default=3e-4, help="ค่า learning rate")
    p.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    p.add_argument("--models-dir", type=Path, default=None, help="โฟลเดอร์ไฟล์ .pt (ค่าเริ่มต้น: models หรือ models/multiclass)")
    p.add_argument("--seed", type=int, default=SEED, help="ค่าสุ่มคงที่ (ค่าเริ่มต้น 42)")
    p.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    p.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล .pt ที่มีอยู่บนชุด Test")
    p.add_argument("--rebuild", action="store_true", help="สร้างชุดข้อมูลใหม่ทับของเดิม")
    args = p.parse_args()

    resolved_dir = args.models_dir or (MULTICLASS_MODELS_DIR if args.dataset == "multiclass" else MODELS_DIR)
    data_dir = prepare_multiclass_dataset(args.rebuild, args.seed) if args.dataset == "multiclass" else prepare_binary_dataset(args.rebuild, args.seed)
    if not args.prepare_only:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "_multiclass" if args.dataset == "multiclass" else ""
        metrics_file, preds_file = RESULTS_DIR / f"classifier{suffix}_metrics.json", RESULTS_DIR / f"classifier{suffix}_predictions.npz"
        fresh = (not args.eval_only) and (set(args.models) == set(ALL_MODELS))
        all_metrics = {} if fresh else (json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {})
        saved_preds = {} if fresh else (dict(np.load(preds_file)) if preds_file.exists() else {})

        for m_name in args.models:
            if args.eval_only:
                m_res, y_true, y_prob = eval_one_model(m_name, data_dir, args.batch_size, args.device, resolved_dir, args.seed)
                for k in ("train_seconds", "history"):
                    if k in all_metrics.get(m_name, {}):
                        m_res[k] = all_metrics[m_name][k]
            else:
                m_res, y_true, y_prob = train_one_model(m_name, data_dir, args.epochs, args.batch_size, args.lr, args.device, resolved_dir, args.seed)
            if "y_true" in saved_preds and len(saved_preds["y_true"]) != len(y_true):
                saved_preds = {}
            all_metrics[m_name] = m_res
            saved_preds["y_true"] = y_true
            saved_preds[f"prob_{m_name}"] = y_prob.astype(np.float32)
            saved_preds[f"pred_{m_name}"] = predict_from_probs(y_prob, threshold=m_res.get("best_val_threshold")).astype(np.int64)

        all_metrics["mcnemar_tests"] = compute_pairwise_mcnemar(saved_preds, ALL_MODELS)
        summary_file = data_dir / "split_summary.json"
        if summary_file.is_file():
            all_metrics["leakage_audit"] = json.loads(summary_file.read_text(encoding="utf-8")).get("leakage_audit", {})
        metrics_file.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(preds_file, **saved_preds)
        print(f"บันทึกเมตริกและผลสถิติครบถ้วนที่ {metrics_file} และ {preds_file}")
