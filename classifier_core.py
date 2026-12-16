# แกนกลางเตรียมข้อมูล เทรน 5-Fold Stratified Group CV และสถิติมาตรฐาน IEEE สำหรับ Stage 2A/2B
import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

RAW_DIR, MULTICLASS_RAW = Path("data/raw"), Path("data/raw/caviar_nexar_multiclass")
CLS_DIR, BINARY_CLS_DIR = Path("data/cls_multiclass"), Path("data/cls_dataset")
MODELS_DIR, MULTICLASS_MODELS_DIR, RESULTS_DIR = Path("models"), Path("models/multiclass"), Path("results")
ALL_MODELS = ("shufflenet_v2", "efficientnet_b7", "nasnetalarge")
MODEL_DISPLAY = {"shufflenet_v2": "ShuffleNetV2", "efficientnet_b7": "EfficientNet-B7", "nasnetalarge": "NASNet-A-Large"}
_MODS = {"shufflenet_v2": "train_shufflenet_v2", "efficientnet_b7": "train_efficientnet_b7", "nasnetalarge": "train_nasnet_a_large"}
SEED, DHASH_THRESHOLD, BOOTSTRAP_SAMPLES = 42, 6, 1000
_CROP_RE = re.compile(r"_(?:[an][01]|full)$")


# --- 1. โหลดสถาปัตยกรรมรายรุ่น, Transform, Seed, อุปกรณ์ และ Atomic I/O ---

def build_model(model_name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    # โหลดและสร้างโมเดลจากไฟล์เฉพาะรุ่นแบบ lazy เพื่อลดการซ้ำซ้อน
    if model_name not in _MODS:
        raise ValueError(f"ไม่รองรับโมเดลชื่อ: {model_name}")
    return importlib.import_module(_MODS[model_name]).build_model(num_classes=num_classes, pretrained=pretrained)


def get_transforms(model_name: str, is_train: bool) -> transforms.Compose:
    # แปลงภาพ 224x224 ตาม NORM_STATS ของแต่ละรุ่น (ไม่พลิกซ้าย-ขวาเพื่อคงบริบทเลนซ้าย LHT)
    if model_name not in _MODS:
        raise ValueError(f"ไม่รองรับโมเดลชื่อ: {model_name}")
    mean, std = importlib.import_module(_MODS[model_name]).NORM_STATS
    aug = [transforms.RandomAffine(5, translate=(0.05, 0.05), scale=(0.92, 1.08)), transforms.ColorJitter(0.25, 0.25, 0.20)] if is_train else []
    return transforms.Compose([transforms.Resize((224, 224)), *aug, transforms.ToTensor(), transforms.Normalize(mean, std)])


def seed_everything(seed: int = SEED) -> None:
    # ล็อก random seed ของ Python, NumPy และ PyTorch (CPU/CUDA/MPS)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(preferred: str | None = None) -> str:
    # เลือกอุปกรณ์คำนวณอัตโนมัติตามลำดับ CUDA -> Apple MPS -> CPU
    return preferred or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


def clear_cache(dev: str) -> None:
    # คืน RAM และล้างแคชหน่วยความจำ GPU (MPS/CUDA) ป้องกัน OOM
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()


def _atomic_save(path: Path, payload: dict | None = None, **arrays) -> None:
    # เขียนไฟล์ JSON (allow_nan=False) หรือ .npz แบบ atomic ผ่านไฟล์ชั่วคราวแล้ว os.replace
    path.parent.mkdir(parents=True, exist_ok=True)
    if payload is not None:
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    else:
        tmp = path.with_name(f".{path.stem}.tmp.npz")
        np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# --- 2. ลายนิ้วมือภาพ (MD5 + 64-bit dHash), การจัดกลุ่มกราฟ และกันข้อมูลรั่ว 3 ชั้น ---

def image_fingerprint(image_path: Path) -> tuple[str, np.uint64] | None:
    # อ่านไฟล์ภาพครั้งเดียวเพื่อคำนวณ Exact MD5 และ 64-bit dHash (9x8 grayscale INTER_AREA)
    raw = image_path.read_bytes() if image_path.is_file() else b""
    gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if raw else None
    if gray is None:
        return None
    r = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dh = np.uint64(int.from_bytes(np.packbits((r[:, 1:] > r[:, :-1]).flatten().astype(np.uint8)).tobytes(), "big"))
    return hashlib.md5(raw).hexdigest(), dh


def dhash_pairs(
    hashes_a: np.ndarray, hashes_b: np.ndarray | None = None, threshold: int = DHASH_THRESHOLD, chunk: int = 1024
) -> list[tuple[int, int]]:
    # หาคู่ภาพที่ระยะ Hamming ของ 64-bit dHash <= threshold ด้วย np.bitwise_count แบบแบ่งก้อน
    upper = hashes_b is None
    ha = np.asarray(hashes_a, dtype=np.uint64)
    hb = ha if upper else np.asarray(hashes_b, dtype=np.uint64)
    na, nb = len(ha), len(hb)
    if not na or not nb or (upper and na < 2):
        return []
    hits: list[tuple[int, int]] = []
    for i in range(0, na, chunk):
        for j in range(i if upper else 0, nb, chunk):
            dist = np.bitwise_count(ha[i : i + chunk, None] ^ hb[None, j : j + chunk])
            rs, cs = np.where(np.triu(dist <= threshold, k=1) if (upper and i == j) else (dist <= threshold))
            if len(rs):
                hits.extend(zip((rs + i).tolist(), (cs + j).tolist()))
    return hits


def _components(n: int, edges: list[tuple[int, int]]) -> list[int]:
    # หาองค์ประกอบเชื่อมต่อของกราฟด้วย SciPy csgraph.connected_components
    if not n or not edges:
        return list(range(n))
    u, v = zip(*edges)
    adj = csr_matrix((np.ones(len(edges), dtype=np.int8), (u, v)), shape=(n, n))
    return connected_components(adj, directed=False)[1].tolist()


def load_dedup_records(meta_files: list[Path], keep_tags: set[str] | None = None) -> tuple[list[dict], int, int]:
    # ชั้นที่ 1: โหลด metadata.jsonl ตัดภาพซ้ำเป๊ะด้วย Exact MD5 และคำนวณ 64-bit dHash
    records, seen, raw_n, dups = [], set(), 0, 0
    for mf in meta_files:
        for line in (mf.read_text(encoding="utf-8").splitlines() if mf.is_file() else ()):
            if not line.strip():
                continue
            it = json.loads(line)
            if keep_tags is not None and it.get("sample_id", "").split("_")[-1] not in keep_tags:
                continue
            if (fp := image_fingerprint(Path(it["image_path"]))) is None:
                continue
            raw_n += 1
            if fp[0] in seen:
                dups += 1
                continue
            seen.add(fp[0])
            records.append({
                "sample_id": it["sample_id"], "video_id": it.get("video_id", it["sample_id"]),
                "image_path": Path(it["image_path"]),
                "label_path": Path(it["label_path"]) if it.get("label_path") else None,
                "collision_class": it.get("collision_class"),
                "is_accident": it.get("accident_class", "0_normal_traffic") != "0_normal_traffic",
                "md5": fp[0], "dhash": fp[1],
            })
    return records, raw_n, dups


def cluster_records(records: list[dict], threshold: int = DHASH_THRESHOLD) -> tuple[list[dict], dict]:
    # ชั้นที่ 2: จัดกลุ่ม cluster_id จาก video_id + dHash<=threshold พร้อม Percolation Guard กันกลุ่มยักษ์ >35%
    def _grp(recs: list[dict]):
        dp = dhash_pairs(np.array([r["dhash"] for r in recs], dtype=np.uint64), threshold=threshold)
        first, ve = {}, []
        for idx, r in enumerate(recs):
            ve.append((first[r["video_id"]], idx)) if r["video_id"] in first else first.__setitem__(r["video_id"], idx)
        return _components(len(recs), ve + dp), dp

    labels, dpairs = _grp(records)
    sizes, guard, removed = Counter(labels), False, 0
    if len(records) >= 20 and (max(sizes.values()) / len(records)) > 0.35:
        guard, by_p = True, defaultdict(list)
        for i, lbl in enumerate(_components(len(records), dpairs)):
            by_p[lbl].append(i)
        kept = []
        for idxs in by_p.values():
            vc = Counter(records[j]["video_id"] for j in idxs)
            canon = min(vc, key=lambda v: (-vc[v], v))
            kept.extend(i for i in idxs if records[i]["video_id"] == canon)
        removed, records = len(records) - len(kept), [records[i] for i in sorted(kept)]
        labels, _ = _grp(records)
        sizes = Counter(labels)
    for rec, lbl in zip(records, labels):
        rec["cluster_id"] = f"cl_{lbl:06d}"
    return records, {
        "dhash_threshold": threshold, "dhash_method": "64bit_9x8_gray_inter_area",
        "percolation_guard_triggered": guard, "near_dup_cross_vid_removed": removed,
        "final_clusters": len(sizes), "largest_cluster_size": max(sizes.values()) if sizes else 0,
    }


def group_split_70_15_15(records: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    # แบ่งข้อมูลระดับ cluster_id เป็น train 70% / val 15% / test 15% ด้วย GroupShuffleSplit
    groups = [r["cluster_id"] for r in records]
    if len(set(groups)) < 3:
        raise ValueError(f"จำนวนกลุ่มคลัสเตอร์ต้อง >= 3 (พบ {len(set(groups))})")
    tr_i, tmp_i = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(records, groups=groups))
    tmp = [records[i] for i in tmp_i]
    va_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed).split(tmp, groups=[r["cluster_id"] for r in tmp]))
    return {"train": [records[i] for i in tr_i], "val": [tmp[i] for i in va_i], "test": [tmp[i] for i in te_i]}


def check_split_leakage(split_rows: dict[str, list[tuple[str, str, np.uint64]]] | tuple, threshold: int = DHASH_THRESHOLD) -> dict:
    # ตรวจการซ้อนทับครบ 3 ชั้น (video_id, MD5, dHash<=threshold) สำหรับคู่ข้อมูลหรือทุกคู่ train/val/test
    def _ov(a, b):
        ha, hb = np.array([r[2] for r in a], dtype=np.uint64), np.array([r[2] for r in b], dtype=np.uint64)
        return {
            "shared_video_ids": len({r[0] for r in a} & {r[0] for r in b}),
            "shared_md5": len({r[1] for r in a} & {r[1] for r in b}),
            "cross_split_dhash_le_6": len(dhash_pairs(ha, hb, threshold)),
        }
    if isinstance(split_rows, tuple):
        return _ov(split_rows[0], split_rows[1])
    pairs = {f"{s1}_vs_{s2}": _ov(split_rows[s1], split_rows[s2]) for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test"))}
    tv, tm, td = (sum(p[k] for p in pairs.values()) for k in ("shared_video_ids", "shared_md5", "cross_split_dhash_le_6"))
    return {
        "pairs": pairs, "total_shared_video_ids": tv, "total_shared_md5": tm,
        "total_cross_split_dhash_le_6": td, "zero_leakage_verified": (tv == 0 and tm == 0 and td == 0),
    }


def summary_verified(path: Path) -> bool:
    # ตรวจว่า split_summary.json ยืนยัน 0/0/0 (รวม cross_stage_audit หากมี)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        cross = data.get("cross_stage_audit")
        return bool(data.get("leakage_audit", {}).get("zero_leakage_verified")) and (True if cross is None else bool(cross.get("zero_cross_stage_leakage")))
    except (json.JSONDecodeError, OSError):
        return False


def _vid_lookup(spath: str | Path, s2v: dict[str, str] | None = None) -> str:
    # ดึง video_id จริงจาก sample_to_vid (รองรับไฟล์ครอป _a0/_n1/_full และ fallback ชื่อไฟล์)
    stem = Path(spath).stem
    if s2v:
        if stem in s2v:
            return s2v[stem]
        if (base := _CROP_RE.sub("", stem)) in s2v:
            return s2v[base]
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def _load_s2v(data_dir: Path | None) -> dict[str, str]:
    # โหลดตาราง sample_to_vid จาก split_summary.json
    sf = (Path(data_dir) / "split_summary.json") if data_dir is not None else None
    try:
        raw = json.loads(sf.read_text(encoding="utf-8")).get("sample_to_vid") if (sf and sf.is_file()) else None
        return dict(raw) if isinstance(raw, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _audit_disk_splits(
    data_dir: Path, f2v: dict[Path, str], clean: bool = False, cross_ref: dict | None = None
) -> tuple[dict, dict, dict | None]:
    # ชั้นที่ 3-4: สแกนไฟล์จริง ลบครอปชนข้าม split / ข้าม Stage กับ YOLO แล้วยืนยัน 0/0/0
    def _scan():
        return {
            sp: [(p, f2v.get(p, _vid_lookup(p)), fp[0], fp[1])
                 for p in sorted((data_dir / sp).rglob("*.jpg")) if (fp := image_fingerprint(p)) is not None]
            for sp in ("train", "val", "test")
        }

    def _dups(src, ref, off):
        if not src or not ref:
            return set()
        rmd5, rh = {r[off] for r in ref}, np.array([r[off + 1] for r in ref], dtype=np.uint64)
        hits = {r[0] for r in src if r[2] in rmd5}
        rem = [r for r in src if r[0] not in hits]
        if rem:
            hits.update(rem[i][0] for i, _ in dhash_pairs(np.array([r[3] for r in rem], dtype=np.uint64), rh))
        return hits

    disk, removed = _scan(), 0
    if clean:
        to_del: set[Path] = set()
        for s1, s2 in (("train", "test"), ("val", "test"), ("train", "val")):
            to_del |= _dups([r for r in disk[s1] if r[0] not in to_del], [r for r in disk[s2] if r[0] not in to_del], 2)
        removed = sum(1 for p in sorted(to_del) if p.exists() and (p.unlink() or True))
        if removed:
            disk = _scan()
    audit = check_split_leakage({sp: [(r[1], r[2], r[3]) for r in rows] for sp, rows in disk.items()})
    audit["crop_collisions_removed"] = removed
    if not audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้ามชุดข้อมูลใน {data_dir}: {json.dumps(audit, ensure_ascii=False)}")

    cross_audit = None
    if cross_ref:
        cdel = set().union(*(_dups(disk[sp], [r for osp, rows in cross_ref.items() if osp != sp for r in rows], 1) for sp in ("train", "val", "test")))
        crem = sum(1 for p in sorted(cdel) if p.exists() and (p.unlink() or True))
        if crem:
            disk = _scan()
        cr = {sp: [(r[1], r[2], r[3]) for r in rows] for sp, rows in disk.items()}
        checks = {
            "yolo_test_vs_cls_train_val": check_split_leakage((cross_ref["test"], cr["train"] + cr["val"])),
            "cls_test_vs_yolo_train_val": check_split_leakage((cr["test"], cross_ref["train"] + cross_ref["val"])),
            "yolo_val_vs_cls_train": check_split_leakage((cross_ref["val"], cr["train"])),
            "cls_val_vs_yolo_train": check_split_leakage((cr["val"], cross_ref["train"])),
        }
        zero_ok = all(v == 0 for pair in checks.values() for v in pair.values())
        cross_audit = {"cross_stage_crop_collisions_removed": crem, **checks, "zero_cross_stage_leakage": zero_ok}
        if not zero_ok:
            raise RuntimeError(f"พบข้อมูลรั่วไหลข้าม Stage (YOLO <-> Binary CLS): {json.dumps(cross_audit, ensure_ascii=False)}")
    return disk, audit, cross_audit


# --- 3. เตรียมชุดข้อมูล Stage 2B (4 คลาส) และ Stage 2A (2 คลาส + Cross-Stage Pinning กับ YOLO) ---

def prepare_dataset(dataset: str, rebuild: bool = False, seed: int = SEED, yolo_dir: Path | None = None) -> Path:
    # สร้างชุดข้อมูล 4 คลาส (Stratified Cluster) หรือ 2 คลาส (YOLO-Aligned Crop) พร้อมยืนยัน 0/0/0
    out_dir = CLS_DIR if dataset == "multiclass" else BINARY_CLS_DIR
    done = out_dir / "split_summary.json"
    if not rebuild and summary_verified(done):
        print(f"พบชุดข้อมูล {dataset} ที่ผ่านตรวจ 0/0/0 แล้วที่ {out_dir} (ข้ามการเตรียมข้อมูล)")
        return out_dir

    if dataset == "multiclass":
        if not (mf := MULTICLASS_RAW / "metadata.jsonl").exists():
            raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลดิบหลายคลาส: {mf}")
        keep = {"c04", "c05", "c06", "c07", "c08", "n00", "n01", "n02", "n03", "n04", "pre00", "pre01"}
        records, raw_n, dups = load_dedup_records([mf], keep_tags=keep)
        if not records:
            raise FileNotFoundError(f"ไม่พบภาพที่ใช้ได้ใน {MULTICLASS_RAW}")
        cls_list = sorted({r["collision_class"] for r in records})
        records, cstats = cluster_records(records)
        by_cl: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            by_cl[r["cluster_id"]].append(r)
        split_cl, by_pri = {"train": [], "val": [], "test": []}, defaultdict(list)
        for cid in sorted(by_cl):
            if len(records) >= 100 and len(by_cl[cid]) > 0.05 * len(records):
                split_cl["train"].append(cid)
                continue
            nn_c = Counter(r["collision_class"] for r in by_cl[cid] if r["collision_class"] != "0_normal")
            by_pri[min(nn_c, key=lambda c: (-nn_c[c], c)) if nn_c else "0_normal"].append(cid)
        rng = random.Random(seed)
        for pri in sorted(by_pri):
            cl = sorted(by_pri[pri])
            rng.shuffle(cl)
            n = len(cl)
            nv = max(1, int(round(n * 0.15))) if n >= 3 else 0
            nt = max(1, min(int(round(n * 0.70)), n - nv - 1)) if n >= 3 else max(1, int(round(n * 0.70)))
            split_cl["train"].extend(cl[:nt])
            split_cl["val"].extend(cl[nt : nt + nv])
            split_cl["test"].extend(cl[nt + nv :])

        counts, vids, f2v = {s: {c: 0 for c in cls_list} for s in ("train", "val", "test")}, {s: set() for s in ("train", "val", "test")}, {}
        for sp, clist in split_cl.items():
            shutil.rmtree(out_dir / sp, ignore_errors=True)
            for c in cls_list:
                (out_dir / sp / c).mkdir(parents=True, exist_ok=True)
            for cid in clist:
                for it in by_cl[cid]:
                    dst = out_dir / sp / it["collision_class"] / f"{it['sample_id']}.jpg"
                    shutil.copy2(it["image_path"], dst)
                    f2v[dst] = it["video_id"]
                    vids[sp].add(it["video_id"])
                    counts[sp][it["collision_class"]] += 1
        _, post, _ = _audit_disk_splits(out_dir, f2v, clean=False)
        summary = {
            "seed": seed, "classes": cls_list, "videos_per_split": {s: len(v) for s, v in vids.items()},
            "clusters_per_split": {s: len(c) for s, c in split_cl.items()}, "images_per_split": counts,
            "leakage_audit": {"raw_records_loaded": raw_n, "md5_duplicates_removed": dups, **cstats, **post},
            "sample_to_vid": {p.stem: v for p, v in f2v.items() if p.exists()},
        }
        _atomic_save(done, payload=summary)
        print(f"เตรียมชุด 4 คลาสเสร็จสิ้น (0/0/0 Verified): {json.dumps(counts, ensure_ascii=False)}")
        return out_dir

    # โหมด 2 คลาส (Stage 2A): โหลดข้อมูลดิบ + ปักหมุดคลัสเตอร์ตาม Stage 1 YOLO + ตัดครอป + ตรวจกันรั่ว 4 ชั้น
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ข้อมูลดิบ: {RAW_DIR}")
    mfiles = [d / "metadata.jsonl" for d in sorted(RAW_DIR.iterdir()) if d.is_dir() and d.name != "caviar_nexar_multiclass"]
    records, raw_n, dups = load_dedup_records(mfiles)
    if not records:
        raise FileNotFoundError(f"ไม่พบข้อมูลดิบชุด 2 คลาสใน {RAW_DIR}")
    records, cstats = cluster_records(records)

    ref_y = Path(yolo_dir) if yolo_dir is not None else (out_dir.parent / "yolo_dataset")
    y_v2sp, y_rows = {}, {}
    if (ref_y / "images" / "test").is_dir():
        ysum = json.loads((ref_y / "split_summary.json").read_text(encoding="utf-8")) if (ref_y / "split_summary.json").is_file() else {}
        y_v2sp, y_s2v = dict(ysum.get("vid_to_split", {})), dict(ysum.get("sample_to_vid", {}))
        if not y_s2v:
            for mf in mfiles:
                for ln in (mf.read_text(encoding="utf-8").splitlines() if mf.is_file() else ()):
                    if ln.strip():
                        it = json.loads(ln)
                        y_s2v[it["sample_id"]] = it.get("video_id", it["sample_id"])
        for sp in ("train", "val", "test"):
            y_rows[sp] = []
            for p in sorted((ref_y / "images" / sp).glob("*.jpg")):
                if (fp := image_fingerprint(p)) is not None:
                    vid = y_s2v.get(p.stem, p.stem)
                    y_v2sp.setdefault(vid, sp)
                    y_rows[sp].append((vid, fp[0], fp[1]))

    if not y_rows:
        split_map, align = group_split_70_15_15(records, seed=seed), {"aligned_to_yolo": False}
    else:
        rec_h, rec_m = np.array([r["dhash"] for r in records], dtype=np.uint64), [set() for _ in records]
        for sp in ("train", "val", "test"):
            sp_md5, sp_h = {r[1] for r in y_rows[sp]}, np.array([r[2] for r in y_rows[sp]], dtype=np.uint64)
            for i, r in enumerate(records):
                if y_v2sp.get(r["video_id"]) == sp or r["md5"] in sp_md5:
                    rec_m[i].add(sp)
            for ri, _ in dhash_pairs(rec_h, sp_h):
                rec_m[ri].add(sp)
        by_cl, cl_m = defaultdict(list), defaultdict(set)
        for r, ms in zip(records, rec_m):
            by_cl[r["cluster_id"]].append(r)
            cl_m[r["cluster_id"]].update(ms)
        split_map, unp, pinned, conflicts = {"train": [], "val": [], "test": []}, [], 0, 0
        for cid in sorted(by_cl):
            ms = cl_m[cid]
            if len(ms) == 1:
                split_map[next(iter(ms))].extend(by_cl[cid])
                pinned += 1
            elif len(ms) > 1:
                conflicts += 1
            else:
                unp.extend(by_cl[cid])
        unp_c = len({r["cluster_id"] for r in unp})
        if unp_c >= 3:
            for sp, xs in group_split_70_15_15(unp, seed=seed).items():
                split_map[sp].extend(xs)
        elif unp:
            split_map["train"].extend(unp)
        align = {"aligned_to_yolo": True, "pinned_clusters": pinned, "unpinned_clusters": unp_c, "multi_split_conflicts_removed": conflicts}

    raw_audit = check_split_leakage({sp: [(r["video_id"], r["md5"], r["dhash"]) for r in it] for sp, it in split_map.items()})
    if not raw_audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบภาพดิบรั่วข้าม split ในชุด 2 คลาส: {raw_audit}")

    # ตัดครอปกรอบ YOLO (+20% context padding, >=32x32 px) สูงสุด 2 กรอบ/เฟรม
    f2v: dict[Path, str] = {}
    for sp, items in split_map.items():
        shutil.rmtree(out_dir / sp, ignore_errors=True)
        for c in ("0_normal", "1_accident"):
            (out_dir / sp / c).mkdir(parents=True, exist_ok=True)
        for it in items:
            buf = np.fromfile(str(it["image_path"]), dtype=np.uint8)
            if not buf.size or (img := cv2.imdecode(buf, cv2.IMREAD_COLOR)) is None:
                continue
            ih, iw, is_acc = img.shape[0], img.shape[1], it["is_accident"]
            lbl_lines = it["label_path"].read_text(encoding="utf-8").splitlines() if (it["label_path"] and it["label_path"].exists()) else ()
            boxes = [(int(float(p[0])), *(float(v) for v in p[1:])) for ln in lbl_lines if len(p := ln.strip().split()) == 5]
            cdir = out_dir / sp / ("1_accident" if is_acc else "0_normal")
            sel = [b for b in boxes if b[0] == 5] if is_acc else sorted((b for b in boxes if b[0] in (0, 1, 2)), key=lambda b: -(b[3] * b[4]))
            crops = []
            if sel:
                for i, (_, xc, yc, w, h) in enumerate(sel[:2]):
                    x1, y1 = max(0, int((xc - w * 0.70) * iw)), max(0, int((yc - h * 0.70) * ih))
                    x2, y2 = min(iw, int((xc + w * 0.70) * iw)), min(ih, int((yc + h * 0.70) * ih))
                    if x2 - x1 >= 32 and y2 - y1 >= 32:
                        crops.append((cdir / f"{it['sample_id']}_{'a' if is_acc else 'n'}{i}.jpg", img[y1:y2, x1:x2]))
            else:
                crops.append((cdir / f"{it['sample_id']}_full.jpg", img))
            for dst, crop in crops:
                ok, enc = cv2.imencode(".jpg", crop)
                if ok:
                    dst.write_bytes(enc.tobytes())
                    f2v[dst] = it["video_id"]

    _, post, cross = _audit_disk_splits(out_dir, f2v, clean=True, cross_ref=y_rows or None)
    if cross is not None:
        cross = {**align, **cross}
    counts = {sp: {c: len(list((out_dir / sp / c).glob("*.jpg"))) for c in ("0_normal", "1_accident")} for sp in ("train", "val", "test")}
    summary = {
        **counts, "seed": seed, "classes": ["0_normal", "1_accident"],
        "videos_per_split": {sp: len({f2v[p] for p in (out_dir / sp).rglob("*.jpg") if p in f2v}) for sp in ("train", "val", "test")},
        "clusters_per_split": {s: len({r["cluster_id"] for r in it}) for s, it in split_map.items()},
        "leakage_audit": {"raw_records_loaded": raw_n, "md5_duplicates_removed": dups, "raw_split_pairs": raw_audit["pairs"], **cstats, **post},
        **({"cross_stage_audit": cross} if cross is not None else {}),
        "sample_to_vid": {p.stem: v for p, v in f2v.items() if p.exists()},
    }
    _atomic_save(done, payload=summary)
    print(f"เตรียมชุด 2 คลาสเสร็จสิ้น (0/0/0 Verified): {json.dumps(counts, ensure_ascii=False)} | removed={post['crop_collisions_removed']}")
    return out_dir


# --- 4. Dataset, การตัดสินใจ, เมตริก และสถิติมาตรฐาน IEEE (SciPy + scikit-learn) ---

class IndexedImageDataset(Dataset):
    # Dataset อ้างอิงรายการ (path, label) โดยตรง พร้อมคัดย่อยต่อคลาสด้วย np.linspace เมื่อ limit > 0
    def __init__(self, samples: list[tuple[str, int]], classes: list[str], transform=None, limit: int = 0):
        if limit > 0:
            by_c: dict[int, list[int]] = defaultdict(list)
            for i, (_, y) in enumerate(samples):
                by_c[int(y)].append(i)
            picked = sorted(
                i for c in range(len(classes)) for idxs in (by_c.get(c, []),)
                for i in (idxs if len(idxs) <= limit else (idxs[p] for p in np.linspace(0, len(idxs) - 1, limit, dtype=int)))
            )
            samples = [samples[i] for i in picked]
        self.samples, self.targets, self.classes, self.transform = list(samples), [int(y) for _, y in samples], list(classes), transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img = datasets.folder.default_loader(self.samples[idx][0])
        return (self.transform(img) if self.transform is not None else img), self.samples[idx][1]


def predict_from_probs(y_prob: np.ndarray, threshold: float | None = None) -> np.ndarray:
    # แปลงความน่าจะเป็นเป็นป้ายทำนาย (4 คลาสใช้ pure argmax; 2 คลาสเทียบ 1-P(normal) >= threshold)
    if threshold is None:
        return np.argmax(y_prob, axis=1)
    acc = 1.0 - y_prob[:, 0]
    return (acc >= float(threshold)).astype(int) if y_prob.shape[1] == 2 else np.where(acc >= float(threshold), 1 + np.argmax(y_prob[:, 1:], axis=1), 0).astype(int)


def tune_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    # จูน threshold ช่วง 0.25..0.85 บน Val/OOF (เฉพาะ 2 คลาส): สูงสุด F1 -> ต่ำสุด FAR -> ใกล้ 0.50
    if not len(y_true):
        return 0.50, 0.0
    yt_b, acc_p, nm, best = (y_true > 0).astype(int), 1.0 - y_prob[:, 0], y_true == 0, (0.50, -1.0, 2.0)
    for thr in np.linspace(0.25, 0.85, 61):
        yp = (acc_p >= thr).astype(int)
        sc, far = float(f1_score(yt_b, yp, zero_division=0)), (float(np.mean(yp[nm] == 1)) if np.any(nm) else 0.0)
        tf = abs(sc - best[1]) <= 1e-12
        if sc > best[1] + 1e-12 or (tf and far < best[2] - 1e-12) or (tf and abs(far - best[2]) <= 1e-12 and abs(thr - 0.50) < abs(best[0] - 0.50)):
            best = (float(thr), sc, far)
    return round(best[0], 4), round(best[1], 4)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], threshold: float | None = None,
    sample_paths: list[tuple[str, int]] | None = None, sample_to_vid: dict[str, str] | None = None, infer_ms: float = 0.0,
) -> dict:
    # คำนวณเมตริกมาตรฐาน IEEE ครบชุด (MCC, Spec, BalAcc, ECE-15, Brier, Conditional Subtype, Video/Segment-level)
    nc, labels = len(class_names), list(range(len(class_names)))
    eff_thr = threshold if nc == 2 else None
    y_pred = predict_from_probs(y_prob, threshold=eff_thr)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    yt_b, yp_acc, yp_b = (y_true > 0).astype(int), 1.0 - y_prob[:, 0], (y_pred > 0).astype(int)
    far = float(np.mean(yp_b[y_true == 0] == 1)) if np.any(y_true == 0) else 0.0

    def _ece15(confs, accs):
        c, a = np.clip(np.asarray(confs, dtype=np.float64), 0.0, 1.0), np.asarray(accs, dtype=np.float64)
        bins = np.clip(np.searchsorted(np.linspace(0.0, 1.0, 16)[1:], c, side="left"), 0, 14) if len(c) else np.array([])
        return float(sum((m.sum() / len(c)) * abs(a[m].mean() - c[m].mean()) for b in range(15) if np.any(m := bins == b))) if len(c) else 0.0

    def _cls_dict(yt, yp, lbls):
        p, r, f, s = precision_recall_fscore_support(yt, yp, labels=lbls, average=None, zero_division=0)
        return {class_names[l]: {"precision": round(float(p[k]), 4), "recall": round(float(r[k]), 4), "f1": round(float(f[k]), 4), "support": int(s[k])} for k, l in enumerate(lbls)}

    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float(accuracy_score(y_true, y_pred))
    if nc == 2:
        spec = float(cm[0, 0] / (cm[0, 0] + cm[0, 1])) if (cm[0, 0] + cm[0, 1]) > 0 else 0.0
        ece, brier = _ece15(yp_acc, yt_b), float(brier_score_loss(yt_b, np.clip(yp_acc, 0.0, 1.0), labels=[0, 1]))
    else:
        tot = int(cm.sum())
        spec = float(np.mean([(tn / (tn + fp)) if (tn + fp) > 0 else 0.0 for c in range(nc) for fp in (int(cm[:, c].sum() - cm[c, c]),) for tn in (tot - int(cm[c, :].sum()) - fp,)]))
        ece, brier = _ece15(y_prob[np.arange(len(y_true)), y_pred], y_pred == y_true), float(brier_score_loss(y_true, y_prob, labels=labels))
    pr_avg = precision_recall_fscore_support(y_true, y_pred, average="binary" if nc == 2 else "macro", pos_label=1, zero_division=0)[:3]

    # Conditional 3-Subtype (เฉพาะเฟรมอุบัติเหตุ y_true > 0) และระดับวิดีโอ/เซกเมนต์ (Soft Voting)
    is_4cls, cond_sub, video_level = (nc == 4 and "2_t_bone" in class_names and "3_sideswipe" in class_names), None, {}
    if nc > 2 and np.any(y_true > 0):
        mp, sl = y_true > 0, list(range(1, nc))
        yt_s, yp_s = y_true[mp], 1 + np.argmax(y_prob[mp, 1:], axis=1)
        cond_sub = {
            "n_samples": int(mp.sum()), "accuracy": round(float(accuracy_score(yt_s, yp_s)), 4),
            "macro_f1": round(float(f1_score(yt_s, yp_s, labels=sl, average="macro", zero_division=0)), 4),
            "per_class": _cls_dict(yt_s, yp_s, sl), "confusion_matrix": confusion_matrix(yt_s, yp_s, labels=sl).tolist(),
        }
        if is_4cls:
            yt_rl, yp_rl = np.where(yt_s == 3, 2, yt_s), np.where(yp_s == 3, 2, yp_s)
            cond_sub.update({
                "rear_vs_lateral_acc": round(float(accuracy_score(yt_rl, yp_rl)), 4),
                "rear_vs_lateral_macro_f1": round(float(f1_score(yt_rl, yp_rl, labels=[1, 2], average="macro", zero_division=0)), 4),
            })
    if sample_paths is not None and len(sample_paths) == len(y_true):
        def _gstat(vt, vp):
            g = {"accuracy": round(float(accuracy_score(vt, vp)), 4), "macro_f1": round(float(f1_score(vt, vp, average="macro", zero_division=0)), 4), "confusion_matrix": confusion_matrix(vt, vp, labels=labels).tolist()}
            if is_4cls:
                vt3, vp3 = np.where(vt == 3, 2, vt), np.where(vp == 3, 2, vp)
                g.update({"grouped_3cls_acc": round(float(accuracy_score(vt3, vp3)), 4), "grouped_3cls_macro_f1": round(float(f1_score(vt3, vp3, average="macro", zero_division=0)), 4), "grouped_3cls_cm": confusion_matrix(vt3, vp3, labels=[0, 1, 2]).tolist()})
            return g
        by_clip, by_seg = defaultdict(list), defaultdict(list)
        for (spath, yt), pr in zip(sample_paths, y_prob):
            vid = _vid_lookup(spath, sample_to_vid)
            by_clip[vid].append((int(yt), pr))
            by_seg[(vid, int(yt))].append(pr)
        vt_c = np.array([min(cnt, key=lambda c: (-cnt[c], c)) if (cnt := Counter(y for y, _ in rows if y > 0)) else 0 for rows in by_clip.values()])
        vp_c = predict_from_probs(np.array([np.mean([pr for _, pr in rows], axis=0) for rows in by_clip.values()]), threshold=eff_thr)
        vt_s, vp_s = np.array([k[1] for k in by_seg]), predict_from_probs(np.array([np.mean(v, axis=0) for v in by_seg.values()]), threshold=eff_thr)
        video_level = {"n_clips": int(len(vt_c)), **_gstat(vt_c, vp_c), "segment_level": {"n_segments": int(len(vt_s)), **_gstat(vt_s, vp_s)}}

    has_both, safe_ms = len(np.unique(yt_b)) > 1, (float(infer_ms) if (math.isfinite(infer_ms) and infer_ms > 0.0) else 0.0)
    return {
        "n_samples": int(len(y_true)), "classes": list(class_names),
        "threshold_used": round(float(eff_thr), 4) if eff_thr is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(pr_avg[0]), 4), "recall": round(float(pr_avg[1]), 4), "f1": round(float(pr_avg[2]), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "mcc": round(mcc, 4), "specificity": round(spec, 4), "balanced_accuracy": round(bal_acc, 4),
        "ece_15": round(ece, 4), "brier_score": round(brier, 4),
        "binary_acc": round(float(accuracy_score(yt_b, yp_b)), 4), "binary_f1": round(float(f1_score(yt_b, yp_b, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yt_b, yp_acc)) if has_both else 0.0, 4),
        "pr_auc": round(float(average_precision_score(yt_b, yp_acc)) if has_both else 0.0, 4),
        "false_alarm_rate": round(far, 4), "inference_ms": round(safe_ms, 2), "fps": round(1000.0 / safe_ms, 1) if safe_ms > 0.0 else 0.0,
        "per_class": _cls_dict(y_true, y_pred, labels), "confusion_matrix": cm.tolist(), "video_level": video_level,
        **({"conditional_subtype": cond_sub} if cond_sub is not None else {}),
    }


def compute_bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, group_ids: list[str] | None = None,
    threshold: float | None = None, n_resamples: int = BOOTSTRAP_SAMPLES, seed: int = SEED,
) -> dict:
    # คำนวณ Percentile 95% CI แบบ Frame-Level IID (group_ids=None) หรือ Video-Level Block Bootstrap
    n = len(y_true)
    if n == 0 or (group_ids is not None and len(group_ids) != n):
        return {"n_resamples": int(n_resamples), **({"n_blocks": 0} if group_ids is not None else {}), "seed": int(seed), **{k: [0.0, 0.0] for k in ("accuracy", "f1", "roc_auc", "false_alarm_rate", "mcc")}}
    is_bin, rng = y_prob.shape[1] == 2, np.random.default_rng(seed)
    y_pred = predict_from_probs(y_prob, threshold=threshold if is_bin else None)
    yt_b, yp_b, yp_a = (y_true > 0).astype(int), (y_pred > 0).astype(int), 1.0 - y_prob[:, 0]
    if group_ids is None:
        extra, idx_iter = {}, (rng.integers(0, n, size=n) for _ in range(n_resamples))
    else:
        by_g: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(group_ids):
            by_g[str(g)].append(i)
        blocks = [np.asarray(idxs, dtype=np.int64) for _, idxs in sorted(by_g.items())]
        extra = {"n_blocks": len(blocks)}
        idx_iter = (np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), size=len(blocks))]) for _ in range(n_resamples))
    accs, f1s, aucs, fars, mccs = [], [], [], [], []
    for idx in idx_iter:
        yt, yp, ytb, ypb, ypa = y_true[idx], y_pred[idx], yt_b[idx], yp_b[idx], yp_a[idx]
        accs.append(float(np.mean(yt == yp)))
        f1s.append(float(f1_score(yt, yp, pos_label=1, zero_division=0) if is_bin else f1_score(yt, yp, average="macro", zero_division=0)))
        if np.any(ytb == 0) and np.any(ytb == 1):
            aucs.append(float(roc_auc_score(ytb, ypa)))
        if np.any(nm := yt == 0):
            fars.append(float(np.mean(ypb[nm] == 1)))
        if len(np.unique(yt)) > 1:
            mccs.append(float(matthews_corrcoef(yt, yp)) if len(np.unique(yp)) > 1 else 0.0)
    ci = lambda vs: [round(float(x), 4) for x in np.percentile(vs, [2.5, 97.5])] if vs else [0.0, 0.0]
    return {"n_resamples": int(n_resamples), **extra, "seed": int(seed), "accuracy": ci(accs), "f1": ci(f1s), "roc_auc": ci(aucs), "false_alarm_rate": ci(fars), "mcc": ci(mccs)}


def _holm(raw_p: dict[str, float]) -> dict[str, float]:
    # ปรับ p-value แบบ Holm-Bonferroni Step-Down บนค่า p ดิบที่ไม่ปัดเศษ
    m, adj, rmax = len(raw_p), {}, 0.0
    for r, (k, pv) in enumerate(sorted(raw_p.items(), key=lambda kv: (kv[1], kv[0]))):
        rmax = max(rmax, min(1.0, (m - r) * float(pv)))
        adj[k] = float(rmax)
    return adj


def pairwise_nadeau_bengio(
    model_fold_metrics: dict[str, list[dict]], fold_ratios: list[float], metric_key: str = "f1", model_names: tuple[str, ...] = ALL_MODELS
) -> dict:
    # ทดสอบ Nadeau-Bengio (2003) Corrected Resampled t-Test ทุกคู่ด้วย scipy.stats.t.sf + Holm-Bonferroni
    k, ratio = len(fold_ratios), (float(np.mean(fold_ratios)) if fold_ratios else 0.0)
    avail, out, raw_p = [m for m in model_names if m in model_fold_metrics and len(model_fold_metrics[m]) == k], {}, {}
    for ma, mb in combinations(avail, 2):
        diffs = np.array([float(a[metric_key]) - float(b[metric_key]) for a, b in zip(model_fold_metrics[ma], model_fold_metrics[mb])], dtype=np.float64)
        mean_d, var_d = (float(np.mean(diffs)) if k else 0.0), (float(np.var(diffs, ddof=1)) if k >= 2 else 0.0)
        var_c = (1.0 / k + ratio) * var_d if k >= 2 else 0.0
        se_c = math.sqrt(max(0.0, var_c))
        if k < 2:
            t_stat, p_raw = 0.0, 1.0
        elif se_c <= 1e-15:
            t_stat, p_raw = (0.0, 1.0) if abs(mean_d) <= 1e-15 else (None, 0.0)
        else:
            t_stat = mean_d / se_c
            p_raw = float(2.0 * stats.t.sf(abs(t_stat), k - 1))
        key = f"{ma}_vs_{mb}"
        raw_p[key] = p_raw
        out[key] = {
            "mean_diff": round(mean_d, 4), "fold_diffs": [round(float(x), 4) for x in diffs],
            "std_diff": round(math.sqrt(max(0.0, var_d)), 6), "var_corrected": round(var_c, 8), "se_corrected": round(se_c, 6),
            "n_val_over_n_train": round(ratio, 6), "t_stat": round(float(t_stat), 6) if t_stat is not None else None,
            "df": max(0, k - 1), "p_value": round(p_raw, 6), "significant_005": bool(p_raw < 0.05),
        }
    for key, p_h in _holm(raw_p).items():
        out[key].update({"p_holm": round(p_h, 6), "significant_holm_0_05": bool(p_h < 0.05), "significant_holm_0_01": bool(p_h < 0.01)})
    return out


def pairwise_mcnemar(saved_preds: dict, model_names: tuple[str, ...] = ALL_MODELS) -> dict:
    # ทดสอบ Exact Two-Sided McNemar ทุกคู่ด้วย scipy.stats.binomtest + Holm-Bonferroni
    yt = np.asarray(saved_preds["y_true"]) if "y_true" in saved_preds else np.array([])
    if not yt.size:
        return {}
    preds = {}
    for m in model_names:
        if f"pred_{m}" in saved_preds and len(saved_preds[f"pred_{m}"]) == len(yt):
            preds[m] = np.asarray(saved_preds[f"pred_{m}"])
        elif f"prob_{m}" in saved_preds and len(saved_preds[f"prob_{m}"]) == len(yt):
            preds[m] = np.argmax(np.asarray(saved_preds[f"prob_{m}"]), axis=1)

    def _mc(y, a, b):
        ca, cb = (a == y), (b == y)
        n10, n01 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
        nd = n10 + n01
        return n10, n01, nd, (1.0 if not nd else float(stats.binomtest(min(n10, n01), nd, 0.5).pvalue))

    avail, out, raw_m, raw_b = [m for m in model_names if m in preds], {}, {}, {}
    for ma, mb in combinations(avail, 2):
        key = f"{ma}_vs_{mb}"
        n10, n01, nd, p_raw = _mc(yt, preds[ma], preds[mb])
        res = {"n10": n10, "n01": n01, "discordant": nd, "p_value": round(p_raw, 6), "significant_005": bool(p_raw < 0.05)}
        raw_m[key] = p_raw
        if np.max(yt) > 1:
            pb = _mc((yt > 0).astype(int), (preds[ma] > 0).astype(int), (preds[mb] > 0).astype(int))[3]
            res["binary_gate_p_value"], raw_b[key] = round(pb, 6), pb
        out[key] = res
    hm, hb = _holm(raw_m), _holm(raw_b)
    for k, res in out.items():
        res.update({"p_holm": round(hm[k], 6), "significant_holm_0_05": bool(hm[k] < 0.05), "significant_holm_0_01": bool(hm[k] < 0.01), **({"binary_gate_p_holm": round(hb[k], 6)} if k in hb else {})})
    return out


def summarize_cv_folds(fold_metrics: list[dict], best_epochs: list[int]) -> dict:
    # สรุป mean ± SD และ 95% Student-t CI ข้าม K folds ด้วย scipy.stats.t.ppf พร้อม refit_epochs
    k = len(fold_metrics)
    tc = float(stats.t.ppf(0.975, df=k - 1)) if k >= 2 else 0.0
    out: dict = {"n_folds": k, "t_crit_95": round(tc, 4)}
    for mk in ("accuracy", "f1", "macro_f1", "mcc", "roc_auc", "pr_auc", "false_alarm_rate", "specificity", "balanced_accuracy", "ece_15", "brier_score"):
        v = np.array([float(fm[mk]) for fm in fold_metrics], dtype=np.float64)
        mu, sd = (float(np.mean(v)) if k else 0.0), (float(np.std(v, ddof=1)) if k >= 2 else 0.0)
        h = tc * sd / math.sqrt(k) if k >= 2 else 0.0
        out[mk] = {"mean": round(mu, 4), "std": round(sd, 4), "ci_95": [round(mu - h, 4), round(mu + h, 4)], "per_fold": [round(float(x), 4) for x in v]}
    med = float(np.median(best_epochs)) if best_epochs else 1.0
    out.update({"far": dict(out["false_alarm_rate"]), "best_epochs": [int(e) for e in best_epochs], "median_best_epoch": round(med, 2), "refit_epochs": max(1, int(round(med)))})
    return out


# --- 5. การประเมิน DataLoader, ลูปเทรนกลาง, Stratified Group K-Fold CV และ CLI ---

@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: str, class_names: list[str],
    threshold: float | None = None, sample_to_vid: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    # รัน Inference ปิด gradient พร้อมซิงโครไนซ์ GPU เพื่อจับเวลา ms/FPS อย่างเที่ยงตรง
    model.eval()
    ys, ps, sec = [], [], 0.0
    for imgs, lbls in loader:
        x, t0 = imgs.to(device), time.perf_counter()
        logits = model(x)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        sec += time.perf_counter() - t0
        ys.append(lbls.numpy())
        ps.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not ys:
        raise ValueError("ชุดข้อมูลประเมินว่างเปล่า")
    yt, yp, cur, idxs = np.concatenate(ys), np.concatenate(ps, axis=0), getattr(loader, "dataset", None), None
    while isinstance(cur, Subset):
        idxs = list(cur.indices) if idxs is None else [cur.indices[i] for i in idxs]
        cur = cur.dataset
    sp = ([cur.samples[i] for i in idxs] if idxs is not None else list(cur.samples)) if hasattr(cur, "samples") else None
    s2v = sample_to_vid if sample_to_vid is not None else (_load_s2v(Path(cur.root).parent) if hasattr(cur, "root") else {})
    return yt, yp, compute_metrics(yt, yp, class_names, threshold=threshold, sample_paths=sp, sample_to_vid=s2v, infer_ms=(sec * 1000.0) / max(1, len(yt)))


def _fit_model(
    model_name: str, train_ds: Dataset, train_targets: np.ndarray, classes: list[str], epochs: int, batch_size: int,
    lr: float, dev: str, seed: int, val_loader: DataLoader | None = None, s2v: dict[str, str] | None = None,
    keep_state: bool = False, return_model: bool = False, tag: str = "",
) -> dict:
    # ลูปเทรนกลาง (Inverse-Freq CE + Label Smoothing 0.05 + AdamW + CosineLR + Frozen BN + Grad Clip 1.0)
    seed_everything(seed)
    nc = len(classes)
    tr_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=(len(train_ds) > batch_size and len(train_ds) % batch_size == 1), generator=torch.Generator().manual_seed(seed))
    cnt = np.bincount(np.asarray(train_targets, dtype=np.int64), minlength=nc).astype(np.float32)
    model = build_model(model_name, num_classes=nc, pretrained=True).to(dev)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(len(train_targets) / (nc * np.maximum(cnt, 1.0)), dtype=torch.float32, device=dev), label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_f1, best_ep, best_st, best_p, best_vm, hist = -1.0, 1, None, None, None, []
    try:
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            for mod in model.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters(recurse=False)):
                    mod.eval()
            tot_loss, seen = 0.0, 0
            for imgs, lbls in tr_ld:
                imgs, lbls = imgs.to(dev), lbls.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(imgs), lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step()
                tot_loss += float(loss.item()) * len(lbls)
                seen += len(lbls)
            sched.step()
            tr_loss = tot_loss / max(1, seen)
            if val_loader is not None:
                _, va_yp, vm = evaluate_loader(model, val_loader, dev, classes, sample_to_vid=s2v)
                hist.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_acc": vm["accuracy"], "val_f1": vm["f1"]})
                print(f"  [{tag} Ep {ep}/{epochs} | {time.perf_counter() - t0:.0f}s] loss={tr_loss:.4f} | val_acc={vm['accuracy']:.4f} | val_f1={vm['f1']:.4f}", flush=True)
                if math.isfinite(vm["f1"]) and vm["f1"] > best_f1:
                    best_f1, best_ep, best_p, best_vm = vm["f1"], ep, va_yp.copy(), vm
                    if keep_state:
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                hist.append({"epoch": ep, "train_loss": round(tr_loss, 4)})
                print(f"  [{tag} Ep {ep}/{epochs} | {time.perf_counter() - t0:.0f}s] loss={tr_loss:.4f}", flush=True)
        if val_loader is not None and best_p is None:
            best_ep, best_p, best_vm = epochs, va_yp.copy(), vm
        st_cpu = best_st if (keep_state and best_st is not None) else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if return_model and keep_state:
            model.load_state_dict(st_cpu)
            model.to(dev)
        return {"best_f1": best_f1, "best_ep": best_ep, "best_probs": best_p, "best_vm": best_vm, "state_dict": st_cpu, "history": hist, **({"model": model} if return_model else {})}
    finally:
        del opt, sched, crit
        if not return_model:
            del model
            clear_cache(dev)


def build_cv_folds(
    data_dir: Path, dev_samples: list[tuple[str, int]], classes: list[str], n_folds: int = 5, seed: int = SEED, persist_clusters: bool = True
) -> dict:
    # จัดคลัสเตอร์ dev pool (video_id+MD5+dHash<=6) แบ่ง StratifiedGroupKFold และตรวจ 0/0/0 ครบทุก fold
    if n_folds < 2 or not dev_samples:
        raise ValueError("n_folds ต้อง >= 2 และ dev pool ต้องไม่ว่างเปล่า")
    s2v, sf = _load_s2v(data_dir), data_dir / "split_summary.json"
    sdata = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {}
    cached = sdata.get("sample_to_cluster") if isinstance(sdata.get("sample_to_cluster"), dict) else {}
    stems, rows = [], []
    for spath, _ in dev_samples:
        if (fp := image_fingerprint(p := Path(spath))) is None:
            raise RuntimeError(f"ไม่สามารถอ่านไฟล์ใน dev pool: {p}")
        stems.append(p.stem)
        rows.append((_vid_lookup(p, s2v), fp[0], fp[1]))

    def _compute_and_save() -> list[str]:
        edges, fv, fm = list(dhash_pairs(np.array([r[2] for r in rows], dtype=np.uint64))), {}, {}
        for i, (vid, md5, _) in enumerate(rows):
            edges.append((fv[vid], i)) if vid in fv else fv.__setitem__(vid, i)
            edges.append((fm[md5], i)) if md5 in fm else fm.__setitem__(md5, i)
        lbls, by_r = _components(len(rows), edges), defaultdict(list)
        for i, r in enumerate(lbls):
            by_r[r].append(i)
        r2c = {r: f"cvcl_{rk:06d}" for rk, r in enumerate(sorted(by_r, key=lambda r: min(stems[i] for i in by_r[r])))}
        cids = [r2c[r] for r in lbls]
        if persist_clusters and sf.is_file():
            sdata["sample_to_cluster"] = dict(zip(stems, cids))
            _atomic_save(sf, payload=sdata)
        return cids

    def _split_audit(cids: list[str], y_arr: np.ndarray):
        nc = len(classes)
        if len(set(cids)) < n_folds:
            raise ValueError(f"จำนวนคลัสเตอร์ ({len(set(cids))}) น้อยกว่าจำนวน folds ({n_folds})")
        best, g_p = (None, None, seed), np.bincount(y_arr, minlength=nc) / max(1, len(y_arr))
        for off in range(21):
            cs = seed + off
            sp = [(tr.astype(np.int64), va.astype(np.int64)) for tr, va in StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=cs).split(np.zeros(len(y_arr)), y_arr, cids)]
            miss = sum((len(set(y_arr[tr].tolist())) < nc) + (len(set(y_arr[va].tolist())) < nc) for tr, va in sp)
            vs = [len(va) for _, va in sp]
            sr = max(vs) / max(1, min(vs))
            dev_c = max(float(np.max(np.abs(np.bincount(y_arr[va], minlength=nc) / max(1, len(va)) - g_p))) for _, va in sp)
            sc = (miss, 0 if sr <= 1.5 else 1, round(dev_c, 6), round(sr, 6))
            if best[1] is None or sc < best[1]:
                best = (sp, sc, cs)
            if off == 0 and miss == 0 and (len(y_arr) < 50 or sr <= 1.5):
                break
        audits = []
        for k, (tr, va) in enumerate(best[0]):
            ov, vc = check_split_leakage(([rows[i] for i in tr], [rows[i] for i in va])), Counter(int(y_arr[i]) for i in va)
            audits.append({
                "fold": k + 1, "n_train": int(len(tr)), "n_val": int(len(va)),
                "val_over_train_ratio": round(float(len(va) / max(1, len(tr))), 6),
                "train_clusters": len({cids[i] for i in tr}), "val_clusters": len({cids[i] for i in va}),
                "val_class_counts": {classes[c]: int(vc.get(c, 0)) for c in range(nc)},
                **ov, "zero_leakage_verified": all(v == 0 for v in ov.values()),
            })
        return best[0], best[2], audits

    use_cached = persist_clusters and bool(cached) and all(st in cached for st in stems)
    cids, y_dev = ([str(cached[st]) for st in stems] if use_cached else _compute_and_save()), np.array([y for _, y in dev_samples], dtype=np.int64)
    splits, split_seed, audits = _split_audit(cids, y_dev)
    if use_cached and not all(a["zero_leakage_verified"] for a in audits):
        cids = _compute_and_save()
        splits, split_seed, audits = _split_audit(cids, y_dev)
    if not all(a["zero_leakage_verified"] for a in audits):
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้าม fold: {json.dumps(audits, ensure_ascii=False)}")

    fold_id = np.full(len(dev_samples), -1, dtype=np.int64)
    for k, (_, va) in enumerate(splits):
        if np.any(fold_id[va] != -1):
            raise RuntimeError("พบตัวอย่างซ้ำข้าม fold_val")
        fold_id[va] = k
    if np.any(fold_id < 0):
        raise RuntimeError("fold_val ไม่ครอบคลุม dev pool ครบ 100%")
    fp = hashlib.sha256("\n".join(f"{st}|{y}|{fid}" for st, y, fid in zip(stems, y_dev.tolist(), fold_id.tolist())).encode()).hexdigest()[:16]
    cs = Counter(cids)
    return {
        "splits": splits, "fold_id": fold_id, "y_dev": y_dev, "cluster_ids": cids,
        "n_clusters": len(cs), "largest_cluster_size": max(cs.values()), "split_seed": int(split_seed),
        "fold_audits": audits, "dev_fingerprint": fp, "zero_leakage_all_folds": True, "sample_to_vid": s2v,
    }


def _pack_test_eval(
    model_name: str, metrics: dict, yt: np.ndarray, yp: np.ndarray, vids: list[str],
    best_thr: float | None, dev: str, ckpt_p: Path, seed: int, tag: str, extra: dict,
) -> dict:
    # แนบ Bootstrap 95% CI (Frame + Video Block) และพิมพ์สรุปผลชุด Test
    metrics.update({
        "device": dev, "best_val_threshold": best_thr, "checkpoint": str(ckpt_p), **extra,
        "bootstrap_ci_95": compute_bootstrap_ci(yt, yp, threshold=best_thr, seed=seed),
        "bootstrap_ci_95_block": compute_bootstrap_ci(yt, yp, group_ids=vids, threshold=best_thr, seed=seed),
    })
    t_str = f"{best_thr:.2f}" if best_thr is not None else "argmax"
    print(f">>> [{tag}] {MODEL_DISPLAY[model_name]} (thr={t_str}): Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | MCC={metrics['mcc']:.4f} | AUC={metrics['roc_auc']:.4f} | FAR={metrics['false_alarm_rate']:.4f} | {metrics['fps']:.1f} FPS", flush=True)
    return metrics


def eval_or_train_single(
    model_name: str, data_dir: Path, eval_only: bool = False, epochs: int = 10, batch_size: int = 32,
    lr: float = 3e-4, device: str | None = None, models_dir: Path | None = None, seed: int = SEED, limit: int = 0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    # โหมด --eval-only (โหลด weights_only=True) หรือเทรน Single-Split (--cv-folds 0)
    dev, s2v = select_device(device), _load_s2v(data_dir)
    m_dir = Path(models_dir) if models_dir is not None else (MULTICLASS_MODELS_DIR if data_dir.resolve() == CLS_DIR.resolve() else MODELS_DIR)
    m_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p, raw_te = m_dir / f"{model_name}_best.pt", datasets.ImageFolder(data_dir / "test")
    classes = list(raw_te.classes)
    test_ds = IndexedImageDataset(raw_te.samples, classes, transform=get_transforms(model_name, False), limit=limit)
    test_ld, test_vids = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0), [_vid_lookup(sp, s2v) for sp, _ in test_ds.samples]
    if eval_only:
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"ไม่พบ checkpoint: {ckpt_p}")
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        if list(ck["classes"]) != classes:
            raise ValueError(f"คลาสไม่ตรงกัน: {list(ck['classes'])} vs {classes}")
        best_thr = (float(ck["best_threshold"]) if ck.get("best_threshold") is not None else None) if len(classes) == 2 else None
        model = build_model(model_name, num_classes=len(classes), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model.to(dev)
        try:
            yt, yp, m = evaluate_loader(model, test_ld, dev, classes, threshold=best_thr, sample_to_vid=s2v)
        finally:
            del model
            clear_cache(dev)
        extra = {
            **({"cv_mean_f1": round(float(ck["cv_mean_f1"]), 4)} if ck.get("cv_mean_f1") is not None else {}),
            **({"refit_epochs": int(ck["refit_epochs"])} if ck.get("refit_epochs") is not None else {}),
        }
    else:
        if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("epochs/batch_size ต้อง >= 1 และ lr > 0")
        tr_ds = IndexedImageDataset(datasets.ImageFolder(data_dir / "train").samples, classes, transform=get_transforms(model_name, True), limit=limit)
        va_ds = IndexedImageDataset(datasets.ImageFolder(data_dir / "val").samples, classes, transform=get_transforms(model_name, False), limit=limit)
        if not (len(tr_ds) and len(va_ds) and len(test_ds)):
            raise ValueError("ชุดข้อมูล train/val/test ต้องไม่ว่างเปล่า")
        va_ld, t0 = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0), time.perf_counter()
        res = _fit_model(model_name, tr_ds, np.array(tr_ds.targets), classes, epochs, batch_size, lr, dev, seed, val_loader=va_ld, s2v=s2v, keep_state=True, return_model=True, tag=MODEL_DISPLAY[model_name])
        model = res["model"]
        try:
            best_thr, vbf1 = tune_best_threshold(*evaluate_loader(model, va_ld, dev, classes, sample_to_vid=s2v)[:2]) if len(classes) == 2 else (None, None)
            torch.save({"model_name": model_name, "classes": classes, "best_threshold": float(best_thr) if best_thr is not None else None, "val_f1": float(res["best_f1"]), "val_bin_f1": float(vbf1) if vbf1 is not None else None, "state_dict": res["state_dict"]}, ckpt_p)
            yt, yp, m = evaluate_loader(model, test_ld, dev, classes, threshold=best_thr, sample_to_vid=s2v)
        finally:
            del model
            clear_cache(dev)
        extra = {"val_best_f1": round(float(res["best_f1"]), 4), "val_best_bin_f1": float(vbf1) if vbf1 is not None else None, "train_seconds": round(time.perf_counter() - t0, 1), "history": res["history"]}
    return _pack_test_eval(model_name, m, yt, yp, test_vids, best_thr, dev, ckpt_p, seed, "Eval" if eval_only else "Test", extra), yt, yp


def run_cv_experiment(
    dataset_name: str, data_dir: Path, model_names: list[str], n_folds: int = 5, epochs: int = 10,
    batch_size: int = 32, lr: float = 3e-4, device: str | None = None, models_dir: Path | None = None,
    results_dir: Path = RESULTS_DIR, seed: int = SEED, no_resume: bool = False, limit: int = 0,
) -> dict:
    # รัน Stratified Group K-Fold CV + Atomic Partial Resume + OOF + Full-Dev Refit + Held-Out Test + สถิติ IEEE
    if n_folds < 2 or epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("n_folds >= 2, epochs/batch_size >= 1 และ lr > 0")
    dev, data_root, r_dir = select_device(device), Path(data_dir), Path(results_dir)
    m_dir = Path(models_dir) if models_dir is not None else (MULTICLASS_MODELS_DIR if data_root.resolve() == CLS_DIR.resolve() else MODELS_DIR)
    r_dir.mkdir(parents=True, exist_ok=True)
    m_dir.mkdir(parents=True, exist_ok=True)

    tr_f, va_f, te_f = (datasets.ImageFolder(data_root / sp) for sp in ("train", "val", "test"))
    if not (tr_f.classes == va_f.classes == te_f.classes):
        raise ValueError("รายชื่อคลาสระหว่าง train/val/test ไม่ตรงกัน")
    classes, nc = list(tr_f.classes), len(tr_f.classes)
    dev_samples = IndexedImageDataset(list(tr_f.samples) + list(va_f.samples), classes, limit=limit).samples
    test_samples = IndexedImageDataset(list(te_f.samples), classes, limit=limit).samples
    cv_plan = build_cv_folds(data_root, dev_samples, classes, n_folds=n_folds, seed=seed, persist_clusters=(limit == 0))
    splits, fold_id, y_dev, s2v = cv_plan["splits"], cv_plan["fold_id"], cv_plan["y_dev"], cv_plan["sample_to_vid"]
    print(f"\n=== Stratified Group {n_folds}-Fold CV ({dataset_name}) | dev={len(dev_samples)} | test={len(test_samples)} | clusters={cv_plan['n_clusters']} | 0/0/0 ทุก fold ===", flush=True)

    p_json, p_npz = r_dir / f"cv_{dataset_name}_partial.json", r_dir / f"cv_{dataset_name}_oof_partial.npz"
    run_cfg = {
        "dataset": dataset_name, "data_dir": str(data_root.resolve()), "n_folds": int(n_folds),
        "epochs": int(epochs), "batch_size": int(batch_size), "lr": float(lr), "seed": int(seed),
        "limit_per_class": int(limit), "dev_n": len(dev_samples), "test_n": len(test_samples),
        "dev_fingerprint": cv_plan["dev_fingerprint"],
    }
    if no_resume:
        for p in (p_json, p_npz):
            p.unlink(missing_ok=True)
    state, npz_buf = {"config": run_cfg, "classes": classes, "models": {}}, {"y_dev": y_dev, "fold_id": fold_id}
    if not no_resume and p_json.is_file() and p_npz.is_file():
        try:
            loaded = json.loads(p_json.read_text(encoding="utf-8"))
            if loaded.get("config") == run_cfg:
                with np.load(p_npz) as z:
                    l_npz = {k: z[k] for k in z.files}
                if np.array_equal(l_npz.get("y_dev", np.array([])), y_dev) and np.array_equal(l_npz.get("fold_id", np.array([])), fold_id):
                    state, npz_buf = loaded, l_npz
                    print(f"[Resume] โหลดสถานะค้างเดิมจาก {p_json}", flush=True)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"[Resume] อ่านไฟล์เดิมไม่สำเร็จ ({exc}) — เริ่มรอบ CV ใหม่", flush=True)

    for m_name in model_names:
        ms = state["models"].setdefault(m_name, {"folds": {}, "refit_done": False})
        pk, fkb = f"oof_prob_{m_name}", f"oof_filled_{m_name}"
        oof_p, oof_f = npz_buf.get(pk), npz_buf.get(fkb)
        if oof_p is None or oof_p.shape != (len(dev_samples), nc) or oof_f is None or len(oof_f) != len(dev_samples):
            oof_p, oof_f, ms["folds"], ms["refit_done"] = np.zeros((len(dev_samples), nc), dtype=np.float32), np.zeros(len(dev_samples), dtype=bool), {}, False
            npz_buf[pk], npz_buf[fkb] = oof_p, oof_f
        dev_tr = IndexedImageDataset(dev_samples, classes, transform=get_transforms(m_name, True))
        dev_ev = IndexedImageDataset(dev_samples, classes, transform=get_transforms(m_name, False))

        for fi, (tr_i, va_i) in enumerate(splits):
            fk = str(fi)
            if fk in ms["folds"] and bool(np.all(oof_f[va_i])):
                print(f"[Resume] ข้าม {MODEL_DISPLAY[m_name]} Fold {fi + 1}/{n_folds} (best_ep={ms['folds'][fk]['best_epoch']})", flush=True)
                continue
            va_ld, tf = DataLoader(Subset(dev_ev, va_i.tolist()), batch_size=batch_size, shuffle=False, num_workers=0), time.perf_counter()
            res = _fit_model(m_name, Subset(dev_tr, tr_i.tolist()), y_dev[tr_i], classes, epochs, batch_size, lr, dev, seed + fi, val_loader=va_ld, s2v=s2v, tag=f"{MODEL_DISPLAY[m_name]} F{fi + 1}/{n_folds}")
            oof_p[va_i], oof_f[va_i] = res["best_probs"].astype(np.float32), True
            npz_buf[pk], npz_buf[fkb] = oof_p, oof_f
            ms["folds"][fk] = {
                "fold": fi + 1, "n_train": int(len(tr_i)), "n_val": int(len(va_i)),
                "best_epoch": int(res["best_ep"]), "val_metrics": res["best_vm"],
                "train_seconds": round(time.perf_counter() - tf, 1), "history": res["history"],
            }
            _atomic_save(p_json, payload=state)
            _atomic_save(p_npz, **npz_buf)
        if not (bool(np.all(oof_f)) and bool(np.all(np.isfinite(oof_p))) and bool(np.allclose(oof_p.sum(axis=1), 1.0, atol=1e-3))):
            raise RuntimeError(f"OOF probabilities ของ {m_name} ไม่สมบูรณ์")

        ordered = [ms["folds"][str(k)] for k in range(n_folds)]
        cv_sum = summarize_cv_folds([f["val_metrics"] for f in ordered], [f["best_epoch"] for f in ordered])
        best_thr, oof_bf1 = tune_best_threshold(y_dev, oof_p) if nc == 2 else (None, None)
        npz_buf[f"oof_pred_{m_name}"] = predict_from_probs(oof_p, threshold=best_thr).astype(np.int64)
        ms.update({
            "cv_summary": cv_sum, "oof_threshold": float(best_thr) if best_thr is not None else None,
            "oof_bin_f1": float(oof_bf1) if oof_bf1 is not None else None,
            "oof_metrics": compute_metrics(y_dev, oof_p, classes, threshold=best_thr, sample_paths=dev_samples, sample_to_vid=s2v),
            "refit_epochs": int(cv_sum["refit_epochs"]),
        })
        print(f">>> [CV] {MODEL_DISPLAY[m_name]}: F1={cv_sum['f1']['mean']:.4f}±{cv_sum['f1']['std']:.4f} (95% t-CI {cv_sum['f1']['ci_95']}) | OOF_thr={best_thr if best_thr is not None else 'argmax'} | refit_ep={cv_sum['refit_epochs']}", flush=True)

        ckpt_p = m_dir / f"{m_name}_best.pt"
        if ms.get("refit_done") and f"test_prob_{m_name}" in npz_buf and ckpt_p.is_file():
            print(f"[Resume] ข้าม {MODEL_DISPLAY[m_name]} Refit & Test (เสร็จแล้วที่ {ckpt_p})", flush=True)
        else:
            ref_ep, t_ref = int(cv_sum["refit_epochs"]), time.perf_counter()
            test_ds = IndexedImageDataset(test_samples, classes, transform=get_transforms(m_name, False))
            res = _fit_model(m_name, dev_tr, y_dev, classes, ref_ep, batch_size, lr, dev, seed, return_model=True, tag=f"Refit {MODEL_DISPLAY[m_name]}")
            model = res["model"]
            try:
                torch.save({
                    "model_name": m_name, "classes": classes, "best_threshold": float(best_thr) if best_thr is not None else None,
                    "cv_mean_f1": float(cv_sum["f1"]["mean"]), "refit_epochs": ref_ep, "val_f1": float(cv_sum["f1"]["mean"]),
                    "val_bin_f1": float(oof_bf1) if oof_bf1 is not None else None, "state_dict": res["state_dict"],
                }, ckpt_p)
                yt, tp, tm = evaluate_loader(model, DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0), dev, classes, threshold=best_thr, sample_to_vid=s2v)
            finally:
                del model
                clear_cache(dev)
            refit_extra = {
                "cv_folds": int(cv_sum["n_folds"]), "cv_mean_f1": float(cv_sum["f1"]["mean"]),
                "cv_std_f1": float(cv_sum["f1"]["std"]), "cv_ci95_f1": list(cv_sum["f1"]["ci_95"]),
                "refit_epochs": ref_ep, "val_best_f1": float(cv_sum["f1"]["mean"]),
                "val_best_bin_f1": float(oof_bf1) if oof_bf1 is not None else None,
                "train_seconds": round(time.perf_counter() - t_ref, 1), "refit_history": res["history"],
            }
            ms["test_metrics"] = _pack_test_eval(m_name, tm, yt, tp, [_vid_lookup(sp, s2v) for sp, _ in test_ds.samples], best_thr, dev, ckpt_p, seed, "Held-Out Test", refit_extra)
            ms["refit_done"] = True
            npz_buf["y_test"], npz_buf[f"test_prob_{m_name}"] = yt.astype(np.int64), tp.astype(np.float32)
            npz_buf[f"test_pred_{m_name}"] = predict_from_probs(tp, threshold=best_thr).astype(np.int64)
            _atomic_save(p_json, payload=state)
            _atomic_save(p_npz, **npz_buf)

    # รวมสถิติเปรียบเทียบ (Nadeau-Bengio + OOF/Test Exact McNemar) และบันทึกไฟล์รายงานแบบ atomic
    done = [m for m in ALL_MODELS if m in state["models"] and state["models"][m].get("refit_done")]
    mfm = {m: [state["models"][m]["folds"][str(k)]["val_metrics"] for k in range(n_folds)] for m in done}
    ratios = [a["val_over_train_ratio"] for a in cv_plan["fold_audits"]]
    nb_m = {mk: pairwise_nadeau_bengio(mfm, ratios, metric_key=mk, model_names=tuple(done)) for mk in ("f1", "accuracy", "mcc", "roc_auc", "false_alarm_rate")}
    oof_s = {"y_true": y_dev, **{f"prob_{m}": npz_buf[f"oof_prob_{m}"] for m in done}, **{f"pred_{m}": npz_buf[f"oof_pred_{m}"] for m in done}}
    test_s = {"y_true": npz_buf["y_test"], **{f"prob_{m}": npz_buf[f"test_prob_{m}"] for m in done}, **{f"pred_{m}": npz_buf[f"test_pred_{m}"] for m in done}} if "y_test" in npz_buf else {}
    oof_mc, test_mc = pairwise_mcnemar(oof_s, tuple(done)), pairwise_mcnemar(test_s, tuple(done))
    sdata = json.loads((data_root / "split_summary.json").read_text(encoding="utf-8")) if (data_root / "split_summary.json").is_file() else {}
    leak, cross = sdata.get("leakage_audit", {}), sdata.get("cross_stage_audit")
    report = {
        "config": run_cfg, "classes": classes, "n_clusters": cv_plan["n_clusters"],
        "largest_cluster_size": cv_plan["largest_cluster_size"], "split_seed": cv_plan["split_seed"],
        "zero_leakage_all_folds": True, "fold_audits": cv_plan["fold_audits"],
        "models": {
            m: {k: state["models"][m][k] for k in ("cv_summary", "oof_threshold", "oof_bin_f1", "oof_metrics", "refit_epochs", "test_metrics")}
            | {"folds": [state["models"][m]["folds"][str(k)] for k in range(n_folds)]}
            for m in done
        },
        "nadeau_bengio_tests": nb_m["f1"], "nadeau_bengio_by_metric": nb_m,
        "oof_mcnemar_tests": oof_mc, "test_mcnemar_tests": test_mc, "leakage_audit": leak,
        **({"cross_stage_audit": cross} if cross is not None else {}),
    }
    _atomic_save(r_dir / f"cv_{dataset_name}.json", payload=report)
    _atomic_save(r_dir / f"cv_{dataset_name}_oof.npz", y_dev=y_dev, fold_id=fold_id, **{f"prob_{m}": npz_buf[f"oof_prob_{m}"] for m in done}, **{f"pred_{m}": npz_buf[f"oof_pred_{m}"] for m in done})
    suf = "_multiclass" if dataset_name == "multiclass" else ""
    _atomic_save(r_dir / f"classifier{suf}_metrics.json", payload={**{m: state["models"][m]["test_metrics"] for m in done}, "mcnemar_tests": test_mc, "nadeau_bengio_tests": nb_m["f1"], "leakage_audit": leak, **({"cross_stage_audit": cross} if cross is not None else {})})
    if test_s:
        _atomic_save(r_dir / f"classifier{suf}_predictions.npz", **test_s)
    if set(ALL_MODELS).issubset(set(done)):
        for p in (p_json, p_npz):
            p.unlink(missing_ok=True)
        print(f"ครบทั้ง 3 โมเดลแล้ว — ลบไฟล์ partial และบันทึกผลสมบูรณ์ที่ {r_dir / f'cv_{dataset_name}.json'}", flush=True)
    else:
        print(f"บันทึกผล CV ที่ {r_dir / f'cv_{dataset_name}.json'} และคงไฟล์ partial ไว้ ({len(done)}/{len(ALL_MODELS)})", flush=True)
    return report


def run_cli(default_models: list[str] | None = None) -> None:
    # จุดเริ่มต้น CLI กลาง รองรับทั้งรันรวม 3 โมเดล (classifier_core.py) และรันเดี่ยวจากไฟล์รายโมเดล
    p = argparse.ArgumentParser(description="เทรนและประเมินโมเดลจำแนกอุบัติเหตุ (Stratified Group K-Fold CV)")
    for flag, kw in (
        ("--dataset", dict(choices=["multiclass", "binary"], default="multiclass")),
        ("--models", dict(nargs="+", default=list(default_models or ALL_MODELS), choices=list(ALL_MODELS))),
        ("--cv-folds", dict(type=int, default=5)), ("--no-resume", dict(action="store_true")),
        ("--epochs", dict(type=int, default=10)), ("--batch-size", dict(type=int, default=32)),
        ("--lr", dict(type=float, default=3e-4)), ("--device", dict(default=None)),
        ("--models-dir", dict(type=Path, default=None)), ("--results-dir", dict(type=Path, default=RESULTS_DIR)),
        ("--limit-per-class", dict(type=int, default=0)), ("--seed", dict(type=int, default=SEED)),
        ("--prepare-only", dict(action="store_true")), ("--eval-only", dict(action="store_true")), ("--rebuild", dict(action="store_true")),
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args()
    if args.cv_folds < 0 or args.cv_folds == 1 or args.limit_per_class < 0:
        p.error("--cv-folds ต้องเป็น 0 หรือ >= 2 และ --limit-per-class >= 0")

    selected = list(dict.fromkeys(args.models))
    m_dir = args.models_dir or (MULTICLASS_MODELS_DIR if args.dataset == "multiclass" else MODELS_DIR)
    data_dir = prepare_dataset(args.dataset, args.rebuild, args.seed)
    if args.prepare_only:
        return
    if not args.eval_only and args.cv_folds >= 2:
        run_cv_experiment(args.dataset, data_dir, selected, args.cv_folds, args.epochs, args.batch_size, args.lr, args.device, m_dir, args.results_dir, args.seed, args.no_resume, args.limit_per_class)
        return

    r_dir, suf = Path(args.results_dir), ("_multiclass" if args.dataset == "multiclass" else "")
    r_dir.mkdir(parents=True, exist_ok=True)
    mf, pf = r_dir / f"classifier{suf}_metrics.json", r_dir / f"classifier{suf}_predictions.npz"
    fresh = args.rebuild or ((not args.eval_only) and set(selected) == set(ALL_MODELS))
    all_m = {} if fresh else (json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {})
    if fresh or not pf.exists():
        saved = {}
    else:
        with np.load(pf) as z:
            saved = {k: z[k] for k in z.files}
    done_m: set[str] = set()
    for m in selected:
        res, yt, yp = eval_or_train_single(m, data_dir, args.eval_only, args.epochs, args.batch_size, args.lr, args.device, m_dir, args.seed, args.limit_per_class)
        if args.eval_only:
            keep = ("train_seconds", "history", "refit_history", "val_best_f1", "cv_mean_f1", "cv_std_f1", "cv_ci95_f1", "refit_epochs", "cv_folds") + (("val_best_bin_f1",) if len(res["classes"]) == 2 else ())
            for k in keep:
                if k in all_m.get(m, {}) and k not in res:
                    res[k] = all_m[m][k]
        if "y_true" in saved and (len(saved["y_true"]) != len(yt) or not np.array_equal(saved["y_true"], yt)):
            saved = {}
            for sm in ALL_MODELS:
                if sm not in done_m:
                    all_m.pop(sm, None)
            all_m.pop("mcnemar_tests", None)
        all_m[m], saved["y_true"] = res, yt
        saved[f"prob_{m}"], saved[f"pred_{m}"] = yp.astype(np.float32), predict_from_probs(yp, threshold=res.get("best_val_threshold")).astype(np.int64)
        done_m.add(m)
    all_m["mcnemar_tests"] = pairwise_mcnemar(saved, ALL_MODELS)
    if (sf := data_dir / "split_summary.json").is_file():
        sdata = json.loads(sf.read_text(encoding="utf-8"))
        all_m["leakage_audit"] = sdata.get("leakage_audit", {})
        if "cross_stage_audit" in sdata:
            all_m["cross_stage_audit"] = sdata["cross_stage_audit"]
    _atomic_save(mf, payload=all_m)
    _atomic_save(pf, **saved)
    print(f"บันทึกผลลัพธ์ครบถ้วนที่ {mf} และ {pf}")


if __name__ == "__main__":
    run_cli()
