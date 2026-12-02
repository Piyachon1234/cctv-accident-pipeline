"""Cryptographic dataset/model provenance verification and cross-split visual leakage audit."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import cv2
import numpy as np

from src.cleaning.clean_and_split import batch_hamming_distance, compute_dhash, compute_normalized_thumb
from src.common.config import IMAGE_EXTENSIONS, STAGE2_CLASS_NAMES, load_jsonl
from src.common.security import sha256_file


def audit_cross_split_visual_leakage(
    stage1_root: str | Path = "data/stage1_yolo",
    dhash_thresh: int = 4,
    corr_thresh: float = 0.85,
    high_corr_thresh: float = 0.92,
) -> Dict[str, Any]:
    """Audit Stage 1 test split vs train+val for exact SHA-256 and visual near-duplicates (normal + flip)."""
    root = Path(stage1_root) / "images"
    pool_dh, pool_dh_f, pool_th, pool_th_f, pool_ids, pool_splits = [], [], [], [], [], []
    sha_by_split: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    for sp in ("train", "val"):
        sp_dir = root / sp
        if not sp_dir.exists():
            continue
        for f in sorted(p for p in sp_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            sha_by_split[sp].add(sha256_file(f))
            img = cv2.imread(str(f))
            if img is None:
                continue
            fl = cv2.flip(img, 1)
            pool_dh.append(compute_dhash(img))
            pool_dh_f.append(compute_dhash(fl))
            pool_th.append(compute_normalized_thumb(img))
            pool_th_f.append(compute_normalized_thumb(fl))
            pool_ids.append(f.stem)
            pool_splits.append(sp)

    test_dir = root / "test"
    test_files = (
        sorted(p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if test_dir.exists()
        else []
    )
    for f in test_files:
        sha_by_split["test"].add(sha256_file(f))

    exact_ov = (
        len(sha_by_split["train"] & sha_by_split["val"])
        + len(sha_by_split["train"] & sha_by_split["test"])
        + len(sha_by_split["val"] & sha_by_split["test"])
    )

    matches: List[Dict[str, Any]] = []
    if pool_dh and test_files:
        orientations = (
            (np.array(pool_dh, dtype=np.uint64), pool_th, False),
            (np.array(pool_dh_f, dtype=np.uint64), pool_th_f, True),
        )
        for f in test_files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            dh, th = compute_dhash(img), compute_normalized_thumb(img)
            best: Optional[Dict[str, Any]] = None
            for ref_dh, ref_th, is_flip in orientations:
                dists = batch_hamming_distance(ref_dh, dh)
                for idx in np.where(dists <= dhash_thresh)[0]:
                    i = int(idx)
                    c = float(np.dot(th, ref_th[i]))
                    if c >= corr_thresh and (best is None or c > best["pixel_corr"]):
                        best = {
                            "test_sample_id": f.stem,
                            "matched_sample_id": pool_ids[i],
                            "matched_split": pool_splits[i],
                            "hamming_dhash": int(dists[i]),
                            "pixel_corr": round(c, 4),
                            "horizontal_flip": is_flip,
                        }
            if best is not None:
                matches.append(best)

    matches.sort(key=lambda m: (-m["pixel_corr"], m["hamming_dhash"]))
    flagged = sorted({m["test_sample_id"] for m in matches})
    return {
        "audited": True,
        "dhash_threshold": dhash_thresh,
        "corr_threshold": corr_thresh,
        "total_train_val_frames": len(pool_dh),
        "total_test_frames": len(test_files),
        "exact_sha256_cross_split_duplicates": exact_ov,
        "near_dup_test_frames_vs_train_val": len(flagged),
        "near_dup_rate": round(len(flagged) / max(1, len(test_files)), 5),
        "near_identical_corr92_count": sum(1 for m in matches if m["pixel_corr"] >= high_corr_thresh),
        "flagged_test_sample_ids": flagged,
        "top_matches": matches[:20],
    }


def build_provenance_registry(
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
    stage1_root: str | Path = "data/stage1_yolo",
    stage2_root: str | Path = "data/stage2_crops",
    stage2_prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    models_root: str | Path = "models",
    configs_dir: str | Path = "configs",
    output_path: str | Path = "logs/data_provenance_registry.json",
) -> Dict[str, Any]:
    """Build cryptographic SHA-256 registry across configs, splits, leakage audit, and models."""
    cfg_hashes = {
        str(p): sha256_file(p)
        for p in sorted(Path(configs_dir).glob("*"))
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}
    }
    m_path = Path(manifest_path)
    manifest_recs = load_jsonl(m_path)
    vid_by_split: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in manifest_recs:
        sp = str(r.get("split", ""))
        if sp in vid_by_split:
            vid_by_split[sp].add(str(r.get("video_id", r.get("sample_id", ""))))
    vid_overlap = (
        len(vid_by_split["train"] & vid_by_split["val"])
        + len(vid_by_split["train"] & vid_by_split["test"])
        + len(vid_by_split["val"] & vid_by_split["test"])
    )

    s2_counts: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        s2_counts[sp] = {
            cls: sum(1 for p in (Path(stage2_root) / sp / cls).glob("*.jpg"))
            if (Path(stage2_root) / sp / cls).exists()
            else 0
            for cls in STAGE2_CLASS_NAMES
        }

    model_hashes: Dict[str, str] = {}
    m_root = Path(models_root)
    if m_root.exists():
        for p in sorted(m_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pt", ".json"} and "base" not in p.parts:
                model_hashes[str(p)] = sha256_file(p)

    visual_audit = audit_cross_split_visual_leakage(stage1_root)
    registry: Dict[str, Any] = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "configs_sha256": cfg_hashes,
        "cleaned_manifest": {
            "path": str(m_path),
            "sha256": sha256_file(m_path) if m_path.exists() else "",
            "records": len(manifest_recs),
            "cross_split_video_id_overlap": vid_overlap,
        },
        "stage1_visual_leakage_audit": visual_audit,
        "stage2_crops": {
            "root": str(stage2_root),
            "provenance_sha256": sha256_file(stage2_prov_path) if Path(stage2_prov_path).exists() else "",
            "counts": s2_counts,
        },
        "models_sha256": model_hashes,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry


def verify_provenance_registry(
    registry_path: str | Path = "logs/data_provenance_registry.json",
    require_zero_visual_leakage: bool = True,
) -> Dict[str, Any]:
    """Re-verify every pinned SHA-256 hash and cross-split leakage invariant."""
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    violations: List[str] = []

    def _check_map(mapping: Dict[str, str], label: str) -> bool:
        ok = True
        for fpath, expected in mapping.items():
            p = Path(fpath)
            if not p.exists():
                violations.append(f"{label}: missing {fpath}")
                ok = False
            elif sha256_file(p) != expected:
                violations.append(f"{label}: hash mismatch {fpath}")
                ok = False
        return ok

    cfg_ok = _check_map(reg.get("configs_sha256", {}), "config")
    mod_ok = _check_map(reg.get("models_sha256", {}), "model")
    cm = reg.get("cleaned_manifest", {})
    man_ok = bool(cm.get("sha256")) and Path(cm["path"]).exists() and sha256_file(cm["path"]) == cm["sha256"]
    if not man_ok:
        violations.append("cleaned_manifest: missing or hash mismatch")
    if int(cm.get("cross_split_video_id_overlap", 0)) > 0:
        violations.append(f"video_id overlap across splits: {cm['cross_split_video_id_overlap']}")
        man_ok = False

    va = reg.get("stage1_visual_leakage_audit", {})
    leak_ok = int(va.get("exact_sha256_cross_split_duplicates", 0)) == 0
    if not leak_ok:
        violations.append("exact SHA-256 cross-split duplicates detected")
    if require_zero_visual_leakage and int(va.get("near_dup_test_frames_vs_train_val", 0)) > 0:
        leak_ok = False
        violations.append(f"visual near-dup test leakage: {va['near_dup_test_frames_vs_train_val']} frames")

    return {
        "valid": len(violations) == 0,
        "checks": {
            "configs_sha256": cfg_ok,
            "cleaned_manifest": man_ok,
            "visual_leakage_zero": leak_ok,
            "models_sha256": mod_ok,
        },
        "violations": violations,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Build or verify cryptographic data & model provenance.")
    p.add_argument("--build", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--registry", default="logs/data_provenance_registry.json")
    args = p.parse_args(argv)
    if args.build:
        res = build_provenance_registry(output_path=args.registry)
        print(json.dumps({k: v for k, v in res.items() if k != "configs_sha256"}, indent=2))
    else:
        res = verify_provenance_registry(args.registry)
        print(json.dumps(res, indent=2))
        if not res["valid"]:
            raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
