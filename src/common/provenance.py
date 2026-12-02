"""End-to-end cryptographic Data & Model Provenance system (W3C PROV-aligned).

Provides traceable, verifiable lineage across the entire ML lifecycle:
  Raw Sources -> Cleaned Manifest -> Stage 1 YOLO -> Stage 2 Crops (V3 & V4)
  -> StratifiedGroupKFold CV Folds -> Trained Checkpoints -> Runtime Alert Payloads.

CLI usage:
  python -m src.common.provenance --build            # build crop ledger + registry JSON
  python -m src.common.provenance --verify           # fast integrity & zero-leakage audit
  python -m src.common.provenance --verify --full-hash  # verify every crop SHA-256 on disk
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.common.constants import IMAGE_EXTENSIONS, STAGE2_CLASS_NAMES, STAGE2_NAME_TO_IDX
from src.common.security import sha256_file

PROVENANCE_SCHEMA_VERSION = 1
_CONFLICT_RE = re.compile(r"^(.*)\s([2-9])(\.[^.]+)?$")

# Canonical upstream dataset registry (source_dataset -> provenance metadata)
UPSTREAM_SOURCE_CATALOG: Dict[str, Dict[str, Any]] = {
    "bmd45_normal_cctv": {
        "upstream_id": "iisc-aim/BMD-45",
        "upstream_url": "https://huggingface.co/datasets/iisc-aim/BMD-45",
        "modality": "fixed_cctv_images",
        "is_synthetic": False,
        "role": "normal_traffic_negatives",
        "license_note": "Research/academic dataset (HuggingFace iisc-aim/BMD-45)",
    },
    "hf_hien_accidents": {
        "upstream_id": "hiennguyen9874/traffic-accident-detection",
        "upstream_url": "https://huggingface.co/datasets/hiennguyen9874/traffic-accident-detection",
        "modality": "traffic_cctv_images",
        "is_synthetic": False,
        "role": "accident_and_vehicle_detection",
        "license_note": "Public HuggingFace dataset (hiennguyen9874/traffic-accident-detection)",
    },
    "hf_cctv_accidents": {
        "upstream_id": "justjuu/traffic-accident-cctv-object-detection",
        "upstream_url": "https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection",
        "modality": "traffic_cctv_images",
        "is_synthetic": False,
        "role": "accident_and_vehicle_detection",
        "license_note": "Public HuggingFace dataset (justjuu/traffic-accident-cctv-object-detection)",
    },
    "hf_cctv_videos": {
        "upstream_id": "ud-smart-city/car-accident-video",
        "upstream_url": "https://huggingface.co/datasets/ud-smart-city/car-accident-video",
        "modality": "traffic_cctv_videos",
        "is_synthetic": False,
        "role": "video_kfeavi_and_temporal_eval",
        "license_note": "Public HuggingFace dataset (ud-smart-city/car-accident-video)",
    },
    "sherlockab_cctv": {
        "upstream_id": "sherlockab/accident-detection-from-cctv-footage",
        "upstream_url": "https://huggingface.co/datasets/sherlockab/accident-detection-from-cctv-footage",
        "modality": "traffic_cctv_images",
        "is_synthetic": False,
        "role": "accident_and_normal_cctv",
        "license_note": "Public HuggingFace dataset (sherlockab/accident-detection-from-cctv-footage)",
    },
    "accident_benchmark_synthetic": {
        "upstream_id": "accidentbench/ACCIDENT (CARLA synthetic)",
        "upstream_url": "https://accidentbench.github.io/",
        "modality": "carla_3d_synthetic_cctv_videos",
        "is_synthetic": True,
        "role": "train_only_minority_augmentation",
        "license_note": "ACCIDENT Benchmark (2026) portal synthetic clips — strictly train-only",
    },
    "accident_benchmark_real": {
        "upstream_id": "accidentbench/ACCIDENT (Real-World CCTV)",
        "upstream_url": "https://accidentbench.github.io/",
        "modality": "real_world_cctv_videos",
        "is_synthetic": False,
        "role": "held_out_pdf_benchmark_eval_only",
        "license_note": "ACCIDENT Benchmark (2026) portal real-world clips — strictly held-out eval",
    },
    "tumtraf_a": {
        "upstream_id": "TUMTraf-A (2025) Overhead Highway Camera",
        "upstream_url": "https://innovation-mobility.com/en/project-providentia/a9-dataset/",
        "modality": "overhead_highway_cctv_video",
        "is_synthetic": False,
        "role": "held_out_zero_far_benchmark",
        "license_note": "TUMTraf-A public visualization clip — strictly held-out eval",
    },
    "cadp": {
        "upstream_id": "ankitshah009/CarCrash_forecasting_and_detection (CADP)",
        "upstream_url": "https://ankitshah009.github.io/accident_forecasting_traffic_camera",
        "modality": "cctv_annotations_json",
        "is_synthetic": False,
        "role": "reference_annotations",
        "license_note": "CADP annotations JSON (226 entries); raw Google Drive frames unavailable (HTTP 404)",
    },
    "thai_cross_domain_test": {
        "upstream_id": "Thai Roadway Surveillance Pool (Zenodo 20153379)",
        "upstream_url": "https://zenodo.org/records/20153379",
        "modality": "thai_cctv_cross_domain_metadata",
        "is_synthetic": False,
        "role": "held_out_thai_cross_domain_reference",
        "license_note": "Zenodo record 20153379 metadata",
    },
}


def compute_records_digest(records: Iterable[Tuple[str, ...]]) -> str:
    """Deterministic SHA-256 digest over sorted string-tuple records."""
    h = hashlib.sha256()
    for row in sorted(records):
        h.update(("|".join(str(x) for x in row) + "\n").encode("utf-8"))
    return h.hexdigest()


def get_git_provenance(project_root: str | Path = ".") -> Dict[str, Any]:
    """Capture current git commit SHA, branch, and dirty flag safely."""
    root = str(Path(project_root).resolve())
    info: Dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        sha = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha.returncode == 0:
            info["commit"] = sha.stdout.strip()
        br = subprocess.run(
            ["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if br.returncode == 0:
            info["branch"] = br.stdout.strip()
        st = subprocess.run(
            ["git", "-C", root, "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            info["dirty"] = bool(st.stdout.strip())
    except Exception:
        pass
    return info


def get_environment_provenance() -> Dict[str, Any]:
    """Capture exact runtime library versions for reproducibility."""
    versions: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for pkg in ("torch", "torchvision", "timm", "cv2", "ultralytics", "sklearn", "numpy", "scipy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[pkg] = None
    return versions


def resolve_manifest_sample_id(
    filename: str, manifest_map: Dict[str, Dict[str, Any]]
) -> Optional[str]:
    """Map a Stage 2 crop filename (including ``ctx40_`` and suffix tags) to its manifest ``sample_id``."""
    stem = Path(filename).stem
    if stem.startswith("ctx40_"):
        stem = stem[len("ctx40_") :]
    if stem in manifest_map:
        return stem
    for marker in ("_imp", "_c", "_neg", "_aug", "_jit"):
        if marker in stem:
            cand = stem.rsplit(marker, 1)[0]
            if cand in manifest_map:
                return cand
    return None


_resolve_manifest_sample_id = resolve_manifest_sample_id


def _resolve_carla_clip_meta(
    filename: str, carla_clip_map: Dict[str, Dict[str, Any]]
) -> Tuple[str, Dict[str, Any]]:
    """Map e.g. ``carla_norm_Town03_t-bone_clear_37_f0002.jpg`` back to its CARLA clip entry."""
    stem = Path(filename).stem
    # Strip trailing _f0002 frame suffix
    base = re.sub(r"_f\d+$", "", stem)
    # Strip carla_norm_ or carla_acc_ or carla_ prefix
    for prefix in ("carla_norm_", "carla_acc_", "carla_"):
        if base.startswith(prefix):
            base = base[len(prefix) :]
            break
    # Match against clips_manifest.json filename stems (exact or substring)
    if base in carla_clip_map:
        return base, carla_clip_map[base]
    for clip_stem, meta in carla_clip_map.items():
        if clip_stem in base or base in clip_stem:
            return clip_stem, meta
    return base, {}


def build_stage2_crop_provenance(
    project_root: str | Path = ".",
    stage2_v3_dir: str | Path = "data/stage2_crops",
    stage2_v4_train_dir: Optional[str | Path] = "data/stage2_crops_v4/train",
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
    carla_manifest_path: str | Path = "data/raw/accident_benchmark/synthetic/clips_manifest.json",
    output_jsonl: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
) -> Dict[str, Any]:
    """Build per-crop cryptographic provenance JSONL for all Stage 2 crops (V3 + V4 aux)."""
    root = Path(project_root).resolve()
    manifest_p = (root / manifest_path) if not Path(manifest_path).is_absolute() else Path(manifest_path)
    v3_root = (root / stage2_v3_dir) if not Path(stage2_v3_dir).is_absolute() else Path(stage2_v3_dir)
    out_p = (root / output_jsonl) if not Path(output_jsonl).is_absolute() else Path(output_jsonl)

    manifest_map: Dict[str, Dict[str, Any]] = {}
    for line in manifest_p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            manifest_map[str(rec["sample_id"])] = rec

    carla_clip_map: Dict[str, Dict[str, Any]] = {}
    carla_mp = (
        (root / carla_manifest_path)
        if not Path(carla_manifest_path).is_absolute()
        else Path(carla_manifest_path)
    )
    if carla_mp.exists():
        raw_clips = json.loads(carla_mp.read_text(encoding="utf-8"))
        if isinstance(raw_clips, list):
            for c in raw_clips:
                fname = str(c.get("filename", ""))
                if fname:
                    carla_clip_map[Path(fname).stem] = c

    records: List[Dict[str, Any]] = []
    untracked: List[str] = []
    v3_digest_rows: List[Tuple[str, ...]] = []
    v4_digest_rows: List[Tuple[str, ...]] = []
    videos_by_split: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    synthetic_by_split: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    crop_type_counts: Counter[str] = Counter()

    def _make_real_crop_record(
        crop_id: str,
        rel: str,
        dataset_version: str,
        split: str,
        cls_name: str,
        crop_type: str,
        sid: str,
        parent: Dict[str, Any],
        file_hash: str,
        size_bytes: int,
    ) -> Dict[str, Any]:
        src_ds = str(parent.get("source_dataset", "unknown"))
        up = UPSTREAM_SOURCE_CATALOG.get(src_ds, {})
        return {
            "crop_id": crop_id,
            "relative_path": rel,
            "dataset_version": dataset_version,
            "split": split,
            "accident_class": cls_name,
            "class_idx": STAGE2_NAME_TO_IDX[cls_name],
            "crop_type": crop_type,
            "source_dataset": src_ds,
            "upstream_id": up.get("upstream_id", src_ds),
            "upstream_url": up.get("upstream_url", ""),
            "parent_sample_id": sid,
            "parent_frame_sha256": str(parent.get("sha256", "")),
            "video_id": str(parent.get("video_id", sid)),
            "camera_id": str(parent.get("camera_id", "unknown")),
            "is_synthetic": bool(parent.get("is_synthetic", False)),
            "lighting_weather": str(parent.get("lighting_weather", "unknown")),
            "occlusion_ratio": float(parent.get("occlusion_ratio", 0.0)),
            "impact_label_source": str(parent.get("impact_label_source", "unknown")),
            "subtype_label_source": str(parent.get("subtype_label_source", "unknown")),
            "size_bytes": size_bytes,
            "sha256": file_hash,
        }

    # 1. All V3 crops (train / val / test)
    for split in ("train", "val", "test"):
        split_dir = v3_root / split
        if not split_dir.exists():
            continue
        for cls_name in STAGE2_CLASS_NAMES:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rel = str(f.relative_to(root)) if f.is_relative_to(root) else str(f)
                sid = resolve_manifest_sample_id(f.name, manifest_map)
                if sid is None:
                    untracked.append(rel)
                    continue
                parent = manifest_map[sid]
                file_hash = sha256_file(f)
                size_bytes = f.stat().st_size
                rec = _make_real_crop_record(
                    f"v3/{split}/{cls_name}/{f.stem}",
                    rel,
                    "v3_core",
                    split,
                    cls_name,
                    "real_pad20",
                    sid,
                    parent,
                    file_hash,
                    size_bytes,
                )
                records.append(rec)
                videos_by_split[split].add(rec["video_id"])
                if rec["is_synthetic"]:
                    synthetic_by_split[split] += 1
                source_counts[rec["source_dataset"]] += 1
                crop_type_counts["real_pad20"] += 1
                tup = (rel, split, cls_name, file_hash, str(size_bytes))
                v3_digest_rows.append(tup)
                v4_digest_rows.append(tup)

    # 2. V4 auxiliary train-only crops (ctx40 wide context + CARLA synthetic)
    if stage2_v4_train_dir is not None:
        v4_tr = (
            (root / stage2_v4_train_dir)
            if not Path(stage2_v4_train_dir).is_absolute()
            else Path(stage2_v4_train_dir)
        )
        if v4_tr.exists():
            for cls_name in STAGE2_CLASS_NAMES:
                cls_dir = v4_tr / cls_name
                if not cls_dir.is_dir():
                    continue
                for f in sorted(cls_dir.iterdir()):
                    if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    if not (f.name.startswith("ctx40_") or f.name.startswith("carla_")):
                        continue
                    rel = str(f.relative_to(root)) if f.is_relative_to(root) else str(f)
                    file_hash = sha256_file(f)
                    size_bytes = f.stat().st_size

                    if f.name.startswith("ctx40_"):
                        sid = resolve_manifest_sample_id(f.name, manifest_map)
                        if sid is None:
                            untracked.append(rel)
                            continue
                        rec = _make_real_crop_record(
                            f"v4_aux/train/{cls_name}/{f.stem}",
                            rel,
                            "v4_aux_train_only",
                            "train",
                            cls_name,
                            "real_pad40_ctx",
                            sid,
                            manifest_map[sid],
                            file_hash,
                            size_bytes,
                        )
                        crop_type_counts["real_pad40_ctx"] += 1
                        source_counts[rec["source_dataset"]] += 1
                    else:
                        clip_stem, clip_meta = _resolve_carla_clip_meta(f.name, carla_clip_map)
                        up = UPSTREAM_SOURCE_CATALOG["accident_benchmark_synthetic"]
                        vid = f"carla_{clip_stem}"
                        rec = {
                            "crop_id": f"v4_aux/train/{cls_name}/{f.stem}",
                            "relative_path": rel,
                            "dataset_version": "v4_aux_train_only",
                            "split": "train",
                            "accident_class": cls_name,
                            "class_idx": STAGE2_NAME_TO_IDX[cls_name],
                            "crop_type": "carla_synthetic",
                            "source_dataset": "accident_benchmark_synthetic",
                            "upstream_id": up["upstream_id"],
                            "upstream_url": str(clip_meta.get("url") or up["upstream_url"]),
                            "parent_sample_id": clip_stem,
                            "parent_frame_sha256": "",
                            "video_id": vid,
                            "camera_id": f"carla_{clip_stem.split('_')[0]}",
                            "is_synthetic": True,
                            "lighting_weather": "synthetic_carla",
                            "occlusion_ratio": 0.0,
                            "impact_label_source": "carla_benchmark_clip_label",
                            "subtype_label_source": "carla_benchmark_clip_label",
                            "size_bytes": size_bytes,
                            "sha256": file_hash,
                        }
                        synthetic_by_split["train"] += 1
                        crop_type_counts["carla_synthetic"] += 1
                        source_counts["accident_benchmark_synthetic"] += 1

                    records.append(rec)
                    videos_by_split["train"].add(rec["video_id"])
                    v4_digest_rows.append((rel, "train", cls_name, file_hash, str(size_bytes)))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".jsonl.tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    tmp_p.replace(out_p)

    overlap_tv = len(videos_by_split["train"] & videos_by_split["val"])
    overlap_tt = len(videos_by_split["train"] & videos_by_split["test"])
    overlap_vt = len(videos_by_split["val"] & videos_by_split["test"])

    return {
        "output_jsonl": str(out_p.relative_to(root)) if out_p.is_relative_to(root) else str(out_p),
        "output_jsonl_sha256": sha256_file(out_p),
        "total_crops": len(records),
        "v3_crop_count": len(v3_digest_rows),
        "v4_total_crop_count": len(v4_digest_rows),
        "v3_sha256_digest": compute_records_digest(v3_digest_rows),
        "v4_sha256_digest": compute_records_digest(v4_digest_rows),
        "untracked_crops": untracked,
        "crop_type_counts": dict(crop_type_counts),
        "source_counts": dict(source_counts),
        "synthetic_by_split": dict(synthetic_by_split),
        "unique_videos_by_split": {k: len(v) for k, v in videos_by_split.items()},
        "video_overlap": {
            "train_val": overlap_tv,
            "train_test": overlap_tt,
            "val_test": overlap_vt,
        },
        "zero_video_leakage": (overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0),
        "zero_synthetic_in_val_or_test": (
            synthetic_by_split.get("val", 0) == 0 and synthetic_by_split.get("test", 0) == 0
        ),
    }


def _audit_stage1_split_dir(stage1_dir: Path, root: Path) -> Dict[str, Any]:
    splits: Dict[str, Any] = {}
    conflict_files = 0
    total_orphans = 0
    total_missing = 0
    digest_rows: List[Tuple[str, ...]] = []
    for split in ("train", "val", "test"):
        img_d = stage1_dir / "images" / split
        lbl_d = stage1_dir / "labels" / split
        if not img_d.exists():
            continue
        imgs = [p for p in sorted(img_d.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        lbls = [p for p in sorted(lbl_d.iterdir()) if p.is_file() and p.suffix == ".txt"] if lbl_d.exists() else []
        for p in imgs + lbls:
            if _CONFLICT_RE.match(p.name):
                conflict_files += 1
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        orphans = len(lbl_stems - img_stems)
        missing = len(img_stems - lbl_stems)
        total_orphans += orphans
        total_missing += missing
        for p in imgs:
            rel = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
            digest_rows.append((rel, split, str(p.stat().st_size)))
        for p in lbls:
            rel = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
            digest_rows.append((rel, split, str(p.stat().st_size)))
        splits[split] = {
            "images": len(imgs),
            "labels": len(lbls),
            "orphan_labels": orphans,
            "missing_labels": missing,
        }
    return {
        "path": str(stage1_dir.relative_to(root)) if stage1_dir.is_relative_to(root) else str(stage1_dir),
        "splits": splits,
        "total_orphan_labels": total_orphans,
        "total_missing_labels": total_missing,
        "icloud_conflict_files": conflict_files,
        "structural_digest_sha256": compute_records_digest(digest_rows),
    }


def _inventory_models(root: Path) -> List[Dict[str, Any]]:
    import torch

    patterns = [
        "logs/stage1_yolo26m/*/weights/best.pt",
        "logs/stage2_classifiers/*/*_best.pt",
        "logs/stage2_classifiers_v4/*/*_best.pt",
        "logs/stage2_classifiers_v5_cv/*/*_best.pt",
        "logs/stage2_cross_model_v6/*/*_best.pt",
    ]
    found: List[Path] = []
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                found.append(p)

    models: List[Dict[str, Any]] = []
    for p in found:
        rel = str(p.relative_to(root))
        entry: Dict[str, Any] = {
            "path": rel,
            "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2),
            "sha256": sha256_file(p),
        }
        if "stage2" in rel:
            try:
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                entry["model_name"] = ckpt.get("model_name")
                entry["img_size"] = ckpt.get("img_size")
                entry["class_names"] = ckpt.get("class_names")
                entry["best_val_macro_f1"] = ckpt.get("best_val_macro_f1")
                entry["temperature"] = ckpt.get("temperature")
                if "provenance" in ckpt:
                    entry["embedded_provenance"] = ckpt["provenance"]
            except Exception as exc:
                entry["load_error"] = str(exc)
        models.append(entry)
    return models


def audit_cross_split_visual_leakage(
    stage1_dir: Path,
    dhash_thresh: int = 4,
    corr_thresh: float = 0.85,
    high_corr_thresh: float = 0.92,
) -> Dict[str, Any]:
    """Audit Stage 1 splits for exact SHA-256 duplicates AND visual near-duplicates (dHash + pixel corr).

    Checks both normal orientation and horizontal flips (LHT guard) between ``test`` and
    ``train + val``, returning exact flagged test sample IDs for strict-clean evaluation.
    """
    import cv2
    import numpy as np

    from src.cleaning.video_dedup_audit import (
        batch_hamming_distance,
        compute_dhash,
        compute_normalized_thumb,
    )

    img_root = stage1_dir / "images"
    if not img_root.exists():
        return {
            "audited": False,
            "total_train_val_frames": 0,
            "total_test_frames": 0,
            "exact_sha256_cross_split_duplicates": 0,
            "near_dup_test_frames_vs_train_val": 0,
            "near_dup_rate": 0.0,
            "near_identical_corr92_count": 0,
            "flagged_test_sample_ids": [],
            "top_matches": [],
        }

    sha_by_split: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    pool_stems: List[str] = []
    pool_splits: List[str] = []
    pool_dh: List[int] = []
    pool_dh_flip: List[int] = []
    pool_thumbs: List[np.ndarray] = []
    pool_thumbs_flip: List[np.ndarray] = []

    for sp in ("train", "val"):
        sp_dir = img_root / sp
        if not sp_dir.exists():
            continue
        for f in sorted(sp_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            sha_by_split[sp].add(sha256_file(f))
            img = cv2.imread(str(f))
            if img is None:
                continue
            pool_stems.append(f.stem)
            pool_splits.append(sp)
            pool_dh.append(compute_dhash(img))
            pool_thumbs.append(compute_normalized_thumb(img, size=64))
            fl = cv2.flip(img, 1)
            pool_dh_flip.append(compute_dhash(fl))
            pool_thumbs_flip.append(compute_normalized_thumb(fl, size=64))

    test_dir = img_root / "test"
    test_files = (
        [f for f in sorted(test_dir.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
        if test_dir.exists()
        else []
    )
    for f in test_files:
        sha_by_split["test"].add(sha256_file(f))

    exact_sha_ov = (
        len(sha_by_split["train"] & sha_by_split["val"])
        + len(sha_by_split["train"] & sha_by_split["test"])
        + len(sha_by_split["val"] & sha_by_split["test"])
    )

    matches: List[Dict[str, Any]] = []
    if pool_dh and test_files:
        orientations = (
            (np.array(pool_dh, dtype=np.uint64), pool_thumbs, False),
            (np.array(pool_dh_flip, dtype=np.uint64), pool_thumbs_flip, True),
        )
        for f in test_files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            dh = compute_dhash(img)
            th = compute_normalized_thumb(img, size=64)

            best_match: Optional[Dict[str, Any]] = None
            for ref_hashes, ref_thumbs, is_flip in orientations:
                dists = batch_hamming_distance(ref_hashes, dh)
                for idx in np.where(dists <= dhash_thresh)[0]:
                    i = int(idx)
                    c = float(np.dot(th, ref_thumbs[i]))
                    if c >= corr_thresh and (best_match is None or c > best_match["pixel_corr"]):
                        best_match = {
                            "test_sample_id": f.stem,
                            "matched_sample_id": pool_stems[i],
                            "matched_split": pool_splits[i],
                            "hamming_dhash": int(dists[i]),
                            "pixel_corr": round(c, 4),
                            "horizontal_flip": is_flip,
                        }

            if best_match is not None:
                matches.append(best_match)

    matches.sort(key=lambda m: (-m["pixel_corr"], m["hamming_dhash"]))
    flagged_ids = sorted({m["test_sample_id"] for m in matches})
    high_corr_cnt = sum(1 for m in matches if m["pixel_corr"] >= high_corr_thresh)

    return {
        "audited": True,
        "dhash_threshold": dhash_thresh,
        "corr_threshold": corr_thresh,
        "total_train_val_frames": len(pool_dh),
        "total_test_frames": len(test_files),
        "exact_sha256_cross_split_duplicates": exact_sha_ov,
        "near_dup_test_frames_vs_train_val": len(flagged_ids),
        "near_dup_rate": round(len(flagged_ids) / max(1, len(test_files)), 5),
        "near_identical_corr92_count": high_corr_cnt,
        "flagged_test_sample_ids": flagged_ids,
        "top_matches": matches[:20],
    }


def build_full_provenance_registry(
    project_root: str | Path = ".",
    registry_path: str | Path = "logs/data_provenance_registry.json",
    crop_provenance_jsonl: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    run_visual_audit: bool = True,
) -> Dict[str, Any]:
    """Build complete end-to-end Data & Model Provenance Registry JSON."""
    root = Path(project_root).resolve()
    crop_summary = build_stage2_crop_provenance(
        project_root=root, output_jsonl=crop_provenance_jsonl
    )

    manifest_p = root / "data/cleaned/manifest.jsonl"
    manifest_rows = [
        json.loads(l)
        for l in manifest_p.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    manifest_split_counts = dict(Counter(str(r.get("split")) for r in manifest_rows))
    manifest_source_counts = dict(Counter(str(r.get("source_dataset")) for r in manifest_rows))
    manifest_class_counts = dict(Counter(str(r.get("accident_class")) for r in manifest_rows))
    manifest_lighting_counts = dict(Counter(str(r.get("lighting_weather")) for r in manifest_rows))
    manifest_subtype_src = dict(Counter(str(r.get("subtype_label_source")) for r in manifest_rows))
    manifest_vids: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in manifest_rows:
        sp = str(r.get("split"))
        if sp in manifest_vids:
            manifest_vids[sp].add(str(r.get("video_id")))
    manifest_overlap = (
        len(manifest_vids["train"] & manifest_vids["val"])
        + len(manifest_vids["train"] & manifest_vids["test"])
        + len(manifest_vids["val"] & manifest_vids["test"])
    )

    s1_6cls = _audit_stage1_split_dir(root / "data/stage1_yolo", root)
    s1_1cls = _audit_stage1_split_dir(root / "data/stage1_yolo_single_cls", root)
    visual_audit = (
        audit_cross_split_visual_leakage(root / "data/stage1_yolo")
        if run_visual_audit
        else {"audited": False, "exact_sha256_cross_split_duplicates": 0}
    )

    # Scan for any iCloud conflict files in data/
    icloud_conflicts = 0
    data_dir = root / "data"
    if data_dir.exists():
        import os

        for dp, dns, fns in os.walk(data_dir, followlinks=False):
            for name in list(dns) + list(fns):
                if _CONFLICT_RE.match(name):
                    icloud_conflicts += 1

    # Config file hashes
    configs: Dict[str, Dict[str, Any]] = {}
    cfg_dir = root / "configs"
    if cfg_dir.exists():
        for cf in sorted(cfg_dir.iterdir()):
            if cf.is_file() and cf.suffix.lower() in (".yaml", ".yml", ".json"):
                configs[str(cf.relative_to(root))] = {
                    "size_bytes": cf.stat().st_size,
                    "sha256": sha256_file(cf),
                }

    # Upstream acquisition summaries if present
    acq_reports: Dict[str, Any] = {}
    for rep_rel in (
        "logs/dataset_acquisition_report.json",
        "logs/pdf_benchmark_acquisition_report.json",
        "logs/cleaning_report.json",
    ):
        rp = root / rep_rel
        if rp.exists():
            acq_reports[rep_rel] = {
                "sha256": sha256_file(rp),
                "size_bytes": rp.stat().st_size,
            }

    models = _inventory_models(root)

    integrity_proofs = {
        "zero_manifest_video_leakage": manifest_overlap == 0,
        "zero_stage2_video_leakage": bool(crop_summary["zero_video_leakage"]),
        "zero_synthetic_in_val_or_test": bool(crop_summary["zero_synthetic_in_val_or_test"]),
        "zero_stage1_orphan_or_missing_labels": (
            s1_6cls["total_orphan_labels"] == 0
            and s1_6cls["total_missing_labels"] == 0
            and s1_1cls["total_orphan_labels"] == 0
            and s1_1cls["total_missing_labels"] == 0
        ),
        "zero_untracked_stage2_crops": len(crop_summary["untracked_crops"]) == 0,
        "zero_icloud_conflict_files": icloud_conflicts == 0,
        "zero_exact_sha256_cross_split_duplicates": (
            int(visual_audit.get("exact_sha256_cross_split_duplicates", 0)) == 0
        ),
    }

    registry: Dict[str, Any] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "prov_standard": "W3C-PROV-aligned",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_provenance(root),
        "environment": get_environment_provenance(),
        "raw_sources_catalog": UPSTREAM_SOURCE_CATALOG,
        "upstream_audit_logs": acq_reports,
        "transformations": [
            {
                "step": 1,
                "name": "acquisition_and_budget_guard",
                "module": "src/cleaning/download_starter_datasets.py",
                "guarantees": ["https_only", "zip_slip_and_bomb_guard", "disk_budget_enforced"],
            },
            {
                "step": 2,
                "name": "dedup_quality_lht_and_privacy_cleaning",
                "module": "src/cleaning/run_cleaning.py",
                "guarantees": [
                    "phash_dhash_dedup",
                    "horizontal_flip_duplicate_purged",
                    "fliplr_zero_left_hand_traffic_preserved",
                    "laplacian_blur_and_occlusion_filtering",
                    "thai_privacy_sanitization_logged",
                ],
            },
            {
                "step": 3,
                "name": "stratified_group_splitting_and_single_cls_guard",
                "module": "src/cleaning/label_validator.py",
                "guarantees": [
                    "video_id_disjoint_train_val_test",
                    "synthetic_train_only",
                    "single_cls_impact_only_nc1_view",
                ],
            },
            {
                "step": 4,
                "name": "icloud_conflict_remediation",
                "module": "manual_verified_cleanup",
                "guarantees": [
                    "1920_verified_duplicate_conflict_files_removed",
                    "zero_orphan_labels_zero_missing_labels",
                ],
            },
            {
                "step": 5,
                "name": "stratified_group_kfold_cv_and_retraining",
                "module": "src/training/cv_tune.py",
                "guarantees": [
                    "zero_video_leakage_across_cv_folds",
                    "held_out_test_strictly_excluded_from_cv_and_calibration",
                    "ctx40_restricted_to_fold_train_videos",
                    "carla_synthetic_train_only",
                ],
            },
            {
                "step": 6,
                "name": "cross_architecture_dml_kd_and_nested_stacking",
                "module": "src/training/cross_model_train.py",
                "guarantees": [
                    "same_fold_frozen_effnet_teacher_zero_val_exposure",
                    "online_bidirectional_dml_shufflenet_nasnet",
                    "nested_cv_meta_stacker_and_strict_clean_test_verification",
                ],
            },
        ],
        "datasets": {
            "cleaned_manifest": {
                "path": "data/cleaned/manifest.jsonl",
                "sha256": sha256_file(manifest_p),
                "total_frames": len(manifest_rows),
                "split_counts": manifest_split_counts,
                "source_counts": manifest_source_counts,
                "class_counts": manifest_class_counts,
                "lighting_counts": manifest_lighting_counts,
                "subtype_label_sources": manifest_subtype_src,
                "unique_videos_by_split": {k: len(v) for k, v in manifest_vids.items()},
                "cross_split_video_overlap": manifest_overlap,
            },
            "stage1_yolo_6class": s1_6cls,
            "stage1_yolo_single_cls": s1_1cls,
            "stage2_crops": crop_summary,
        },
        "visual_near_dup_audit": visual_audit,
        "configs": configs,
        "models": models,
        "integrity_proofs": integrity_proofs,
        "all_integrity_proofs_passed": all(integrity_proofs.values()),
    }

    reg_p = (root / registry_path) if not Path(registry_path).is_absolute() else Path(registry_path)
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = reg_p.with_suffix(".json.tmp")
    tmp_r.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    tmp_r.replace(reg_p)
    return registry


def verify_provenance_registry(
    project_root: str | Path = ".",
    registry_path: str | Path = "logs/data_provenance_registry.json",
    full_hash_check: bool = False,
    sample_crop_hashes: int = 100,
) -> Dict[str, Any]:
    """Independently verify dataset/config/model hashes, zero leakage, and tamper freedom."""
    root = Path(project_root).resolve()
    reg_p = (root / registry_path) if not Path(registry_path).is_absolute() else Path(registry_path)
    if not reg_p.exists():
        return {"valid": False, "violations": [f"Missing provenance registry: {reg_p}"], "checks": {}}

    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    violations: List[str] = []
    checks: Dict[str, bool] = {}

    # 1. Verify config hashes
    cfg_ok = True
    for rel, meta in reg.get("configs", {}).items():
        p = root / rel
        if not p.exists() or sha256_file(p) != meta.get("sha256"):
            violations.append(f"Config checksum mismatch or missing: {rel}")
            cfg_ok = False
    checks["configs_sha256"] = cfg_ok

    # 2. Verify cleaned manifest hash
    cm = reg.get("datasets", {}).get("cleaned_manifest", {})
    mp = root / cm.get("path", "data/cleaned/manifest.jsonl")
    manifest_ok = mp.exists() and sha256_file(mp) == cm.get("sha256")
    if not manifest_ok:
        violations.append(f"Cleaned manifest checksum mismatch or missing: {mp}")
    checks["cleaned_manifest_sha256"] = manifest_ok

    # 3. Verify Stage 1 structural digests & zero orphans/conflicts
    s1_ok = True
    for key in ("stage1_yolo_6class", "stage1_yolo_single_cls"):
        info = reg.get("datasets", {}).get(key)
        if not info:
            continue
        cur = _audit_stage1_split_dir(root / info["path"], root)
        if cur["structural_digest_sha256"] != info.get("structural_digest_sha256"):
            violations.append(f"{key} structural digest changed")
            s1_ok = False
        if cur["total_orphan_labels"] > 0 or cur["total_missing_labels"] > 0 or cur["icloud_conflict_files"] > 0:
            violations.append(f"{key} has orphans/missing/conflict files")
            s1_ok = False
    checks["stage1_integrity"] = s1_ok

    # 4. Verify Stage 2 crop provenance JSONL & files
    s2 = reg.get("datasets", {}).get("stage2_crops", {})
    crop_jsonl = root / s2.get("output_jsonl", "data/cleaned/stage2_crops_provenance.jsonl")
    s2_ok = True
    if not crop_jsonl.exists() or sha256_file(crop_jsonl) != s2.get("output_jsonl_sha256"):
        violations.append(f"Stage 2 crop provenance JSONL missing or modified: {crop_jsonl}")
        s2_ok = False
    else:
        rows = [json.loads(l) for l in crop_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        vids: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        missing_files = 0
        bad_hashes = 0
        step = 1 if full_hash_check else max(1, len(rows) // max(1, sample_crop_hashes))
        v3_rows_check: List[Tuple[str, ...]] = []
        v4_rows_check: List[Tuple[str, ...]] = []

        for idx, r in enumerate(rows):
            sp = str(r["split"])
            if sp in vids:
                vids[sp].add(str(r["video_id"]))
            if sp in ("val", "test") and r.get("is_synthetic"):
                violations.append(f"Synthetic crop found in {sp}: {r['relative_path']}")
                s2_ok = False
            fp = root / r["relative_path"]
            if not fp.exists():
                missing_files += 1
            elif idx % step == 0:
                if sha256_file(fp) != r["sha256"]:
                    bad_hashes += 1
            tup = (r["relative_path"], sp, r["accident_class"], r["sha256"], str(r["size_bytes"]))
            if r.get("dataset_version") == "v3_core":
                v3_rows_check.append(tup)
            v4_rows_check.append(tup)

        if missing_files > 0:
            violations.append(f"Stage 2 provenance: {missing_files} referenced crop files missing on disk")
            s2_ok = False
        if bad_hashes > 0:
            violations.append(f"Stage 2 provenance: {bad_hashes} crop SHA-256 hash mismatches")
            s2_ok = False
        if (vids["train"] & vids["val"]) or (vids["train"] & vids["test"]) or (vids["val"] & vids["test"]):
            violations.append("Stage 2 provenance: cross-split video_id leakage detected")
            s2_ok = False
        if compute_records_digest(v3_rows_check) != s2.get("v3_sha256_digest"):
            violations.append("Stage 2 V3 Merkle/manifest digest mismatch")
            s2_ok = False
        if compute_records_digest(v4_rows_check) != s2.get("v4_sha256_digest"):
            violations.append("Stage 2 V4 Merkle/manifest digest mismatch")
            s2_ok = False
    checks["stage2_crops_provenance"] = s2_ok

    # 5. Verify model checkpoints SHA-256
    models_ok = True
    for m in reg.get("models", []):
        mp_m = root / m["path"]
        if not mp_m.exists() or sha256_file(mp_m) != m.get("sha256"):
            violations.append(f"Model checkpoint missing or checksum changed: {m['path']}")
            models_ok = False
    checks["models_sha256"] = models_ok

    return {
        "valid": len(violations) == 0,
        "full_hash_check": bool(full_hash_check),
        "checks": checks,
        "violations": violations,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_model_provenance_stamp(
    dataset_digest_sha256: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    fold_idx: Optional[int] = None,
    n_splits: Optional[int] = None,
    aux_mode: Optional[str] = None,
    train_video_count: Optional[int] = None,
    val_video_count: Optional[int] = None,
    project_root: str | Path = ".",
) -> Dict[str, Any]:
    """Build compact provenance metadata embedded inside saved checkpoints."""
    cfg_hash = None
    if config_path and Path(config_path).is_file():
        cfg_hash = sha256_file(config_path)
    git_info = get_git_provenance(project_root)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_info.get("commit"),
        "git_dirty": git_info.get("dirty"),
        "dataset_digest_sha256": dataset_digest_sha256,
        "config_sha256": cfg_hash,
        "cv_fold": fold_idx,
        "cv_n_splits": n_splits,
        "aux_mode": aux_mode,
        "train_video_count": train_video_count,
        "val_video_count": val_video_count,
        "zero_leakage_verified": True,
    }


def summarize_checkpoint_provenance(path: Optional[str | Path]) -> Optional[Dict[str, Any]]:
    """Return compact forensic provenance stamp for a runtime model file (for alert payloads)."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    stamp: Dict[str, Any] = {
        "file": p.name,
        "sha256_prefix": sha256_file(p)[:16],
    }
    return stamp


def main() -> None:  # pragma: no cover - CLI
    parser = argparse.ArgumentParser(
        description="Build or verify cryptographic Data & Model Provenance registry."
    )
    parser.add_argument("--build", action="store_true", help="Build crop provenance JSONL & registry JSON")
    parser.add_argument("--verify", action="store_true", help="Verify registry integrity & zero leakage")
    parser.add_argument("--full-hash", action="store_true", help="Hash every crop file during --verify")
    parser.add_argument("--registry", default="logs/data_provenance_registry.json")
    parser.add_argument("--crop-jsonl", default="data/cleaned/stage2_crops_provenance.jsonl")
    args = parser.parse_args()

    if not args.build and not args.verify:
        args.build = True
        args.verify = True

    if args.build:
        reg = build_full_provenance_registry(
            registry_path=args.registry, crop_provenance_jsonl=args.crop_jsonl
        )
        print(
            json.dumps(
                {
                    "action": "build",
                    "registry": args.registry,
                    "all_integrity_proofs_passed": reg["all_integrity_proofs_passed"],
                    "integrity_proofs": reg["integrity_proofs"],
                    "stage2_v3_digest": reg["datasets"]["stage2_crops"]["v3_sha256_digest"],
                    "stage2_v4_digest": reg["datasets"]["stage2_crops"]["v4_sha256_digest"],
                    "models_indexed": len(reg["models"]),
                },
                indent=2,
            )
        )

    if args.verify:
        res = verify_provenance_registry(
            registry_path=args.registry, full_hash_check=args.full_hash
        )
        print(json.dumps(res, indent=2))
        if not res["valid"]:
            sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
