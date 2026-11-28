"""Storage-safe starter dataset acquisition for real CCTV traffic accident datasets.

Enforces strict download cap (max_download_gb=4.5) and SSD free-space guard
(min_free_gb=8.0), never bypasses auth/CAPTCHA gates, and records full
provenance in logs/dataset_acquisition_report.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from src.cleaning.frame_extractor import PrivacySanitizer
from src.common.security import sanitize_filename

DEFAULT_TIMEOUT = 25
USER_AGENT = "cctv-accident-pipeline/0.1 (Master-IS-Research)"


def check_disk_budget(
    target_dir: str | Path,
    downloaded_bytes: int = 0,
    max_download_gb: float = 4.5,
    min_free_gb: float = 8.0,
    incoming_bytes: int = 0,
) -> Tuple[bool, float, float]:
    """Verify both free SSD space >= min_free_gb and total downloads <= max_download_gb."""
    check_path = Path(target_dir)
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    free_gb = (usage.free - max(0, incoming_bytes)) / float(1024**3)
    used_dl_gb = (downloaded_bytes + max(0, incoming_bytes)) / float(1024**3)
    ok = (free_gb >= min_free_gb) and (used_dl_gb <= max_download_gb)
    return ok, round(free_gb, 3), round(used_dl_gb, 4)


MAX_ZIP_MEMBERS = 200_000
MAX_ZIP_UNCOMPRESSED_BYTES = 12 * 1024**3
MAX_ZIP_RATIO = 200.0


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[str]:
    """Safely extract zip archive: zip-slip, symlink, member-count and zip-bomb guards."""
    extracted: List[str] = []
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        total_uncompressed = sum(i.file_size for i in infos)
        total_compressed = max(1, sum(i.compress_size for i in infos))
        if (
            len(infos) > MAX_ZIP_MEMBERS
            or total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES
            or total_uncompressed / total_compressed > MAX_ZIP_RATIO
        ):
            raise ValueError(
                f"Refusing suspicious archive {zip_path.name}: members={len(infos)}, "
                f"uncompressed={total_uncompressed / 1e9:.2f}GB"
            )
        for member in infos:
            if member.filename.startswith("__MACOSX") or "/._" in member.filename:
                continue
            if (member.external_attr >> 16) & 0o170000 == 0o120000:  # symlink entry
                continue
            member_path = (dest_resolved / member.filename).resolve()
            if dest_resolved not in member_path.parents and member_path != dest_resolved:
                continue
            zf.extract(member, dest_resolved)
            extracted.append(str(member_path))
    return extracted


def _download_file(
    url: str,
    dest_path: Path,
    downloaded_bytes_ref: List[int],
    max_download_gb: float,
    min_free_gb: float,
    timeout: int = DEFAULT_TIMEOUT,
    expected_md5: Optional[str] = None,
) -> Tuple[bool, str]:
    """Stream-download a URL while enforcing disk/download budgets and optional MD5 integrity."""
    if not url.lower().startswith("https://"):
        return False, "refused_non_https_url"
    ok, free_gb, used_gb = check_disk_budget(
        dest_path.parent,
        downloaded_bytes=downloaded_bytes_ref[0],
        max_download_gb=max_download_gb,
        min_free_gb=min_free_gb,
    )
    if not ok:
        return False, f"budget_exceeded(free={free_gb}GB, used={used_gb}GB)"

    headers = {"User-Agent": USER_AGENT}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
            if resp.status_code in (401, 403):
                return False, f"auth_required_http_{resp.status_code}"
            if resp.status_code != 200:
                return False, f"http_{resp.status_code}"

            content_len = int(resp.headers.get("Content-Length") or 0)
            ok_len, free_after, used_after = check_disk_budget(
                dest_path.parent,
                downloaded_bytes=downloaded_bytes_ref[0],
                max_download_gb=max_download_gb,
                min_free_gb=min_free_gb,
                incoming_bytes=content_len,
            )
            if not ok_len:
                return (
                    False,
                    f"file_exceeds_budget(size_mb={content_len/1e6:.1f}, free={free_after}GB, used={used_after}GB)",
                )

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest_path.with_suffix(dest_path.suffix + ".part")
            written = 0
            md5 = hashlib.md5(usedforsecurity=False)
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    written += len(chunk)
                    ok_step, _, _ = check_disk_budget(
                        dest_path.parent,
                        downloaded_bytes=downloaded_bytes_ref[0] + written,
                        max_download_gb=max_download_gb,
                        min_free_gb=min_free_gb,
                    )
                    if not ok_step:
                        f.close()
                        tmp.unlink(missing_ok=True)
                        return False, "aborted_mid_stream_budget_limit"
                    md5.update(chunk)
                    f.write(chunk)
            if expected_md5 and md5.hexdigest().lower() != expected_md5.lower():
                tmp.unlink(missing_ok=True)
                return False, "checksum_mismatch"
            tmp.replace(dest_path)
            downloaded_bytes_ref[0] += written
            return True, f"downloaded_{written}_bytes"
    except Exception as exc:
        return False, f"download_error:{exc}"


def _count_metadata_lines(dest_dir: Path) -> int:
    """Count non-empty records in dest_dir/metadata.jsonl."""
    meta_path = dest_dir / "metadata.jsonl"
    if not meta_path.exists():
        return 0
    return sum(1 for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _clear_image_label_dirs(dest_dir: Path) -> None:
    """Remove stale unpacked images and labels before writing a fresh subset."""
    for sub in ("images", "labels"):
        sub_dir = dest_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir, ignore_errors=True)
        sub_dir.mkdir(parents=True, exist_ok=True)


def acquire_thai_zenodo_pool(
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
) -> Dict[str, Any]:
    """Download Thai Roadway Surveillance Pool (DOI 10.5281/zenodo.20153379) into held-out dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if (dest_dir / "zenodo_record.json").exists():
        return {
            "source": "thai_cross_domain_test",
            "zenodo_record_id": "20153379",
            "status": "already_downloaded_reused",
            "files_downloaded": [],
            "skipped_files": [],
        }

    result: Dict[str, Any] = {
        "source": "thai_cross_domain_test",
        "zenodo_record_id": "20153379",
        "status": "pending",
        "files_downloaded": [],
        "skipped_files": [],
    }
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    record_data: Optional[Dict[str, Any]] = None
    for api_url in (
        "https://zenodo.org/api/records/20153379",
        "https://zenodo.org/api/records?q=Thai+Roadway+Surveillance",
    ):
        try:
            r = requests.get(api_url, headers=headers, timeout=DEFAULT_TIMEOUT)
            if r.status_code == 200:
                payload = r.json()
                if "files" in payload:
                    record_data = payload
                    break
                hits = payload.get("hits", {}).get("hits", [])
                if hits:
                    record_data = hits[0]
                    result["zenodo_record_id"] = str(record_data.get("id", "search_hit"))
                    break
        except Exception as exc:
            result["last_error"] = str(exc)

    if not record_data:
        result["status"] = "unavailable_or_network_error"
        return result

    (dest_dir / "zenodo_record.json").write_text(
        json.dumps(record_data, indent=2), encoding="utf-8"
    )
    files = record_data.get("files", [])
    for fobj in files:
        fname = sanitize_filename(fobj.get("key") or fobj.get("filename"), default="unknown")
        fsize = int(fobj.get("size") or 0)
        links = fobj.get("links", {})
        furl = links.get("self") or links.get("download")
        if not furl:
            continue
        # Skip huge model weight archives (>600MB .pt/.onnx) if looking for data/metadata
        if fname.lower().endswith((".pt", ".pth", ".onnx", ".engine")) and fsize > 150 * 1024 * 1024:
            result["skipped_files"].append({"file": fname, "size": fsize, "reason": "large_weights_skipped"})
            continue

        out_file = dest_dir / fname
        checksum = str(fobj.get("checksum") or "")
        expected_md5 = checksum.split(":", 1)[1] if checksum.lower().startswith("md5:") else None
        ok, msg = _download_file(
            furl, out_file, dl_bytes, max_download_gb, min_free_gb, expected_md5=expected_md5
        )
        if ok:
            result["files_downloaded"].append({"file": fname, "size": out_file.stat().st_size, "note": msg})
            if out_file.suffix.lower() == ".zip":
                try:
                    _safe_extract_zip(out_file, dest_dir)
                except (ValueError, zipfile.BadZipFile) as exc:
                    result["skipped_files"].append({"file": fname, "size": fsize, "reason": f"unsafe_archive:{exc}"})
                out_file.unlink(missing_ok=True)
        else:
            result["skipped_files"].append({"file": fname, "size": fsize, "reason": msg})

    result["status"] = "downloaded" if result["files_downloaded"] else "metadata_only"
    return result


def acquire_github_reference_files(
    repo_slug: str,
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
    candidate_paths: Tuple[str, ...],
) -> Dict[str, Any]:
    """Fetch public annotation templates, README, and CSV/JSON metadata from GitHub."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = dest_dir / "_repo_metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    fetched: List[str] = []
    for branch in ("main", "master"):
        for rel in candidate_paths:
            raw_url = f"https://raw.githubusercontent.com/{repo_slug}/{branch}/{rel}"
            out_path = meta_dir / Path(rel).name
            if out_path.exists():
                continue
            ok, _ = _download_file(raw_url, out_path, dl_bytes, max_download_gb, min_free_gb, timeout=15)
            if ok:
                fetched.append(rel)
    return {
        "repo": repo_slug,
        "fetched_metadata_files": fetched,
        "metadata_dir": str(meta_dir),
    }


def _interleave_split_urls(split_lists: List[List[str]]) -> List[str]:
    """Interleave parquet shard URLs across dataset splits round-robin."""
    interleaved: List[str] = []
    seen: set[str] = set()
    max_len = max((len(lst) for lst in split_lists), default=0)
    for idx in range(max_len):
        for lst in split_lists:
            if idx < len(lst):
                url = lst[idx]
                if url not in seen:
                    seen.add(url)
                    interleaved.append(url)
    return interleaved


def _extract_hf_bbox_dataset(
    dataset_id: str,
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
    max_images: int = 800,
    mode: str = "accident",
) -> Dict[str, Any]:
    """Download public Hugging Face CCTV object-detection dataset via parquet/datasets API."""
    from huggingface_hub import HfApi, hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    existing_cnt = _count_metadata_lines(dest_dir)
    known_full_sizes = {
        "justjuu/traffic-accident-cctv-object-detection": 2763,
        "hiennguyen9874/traffic-accident-detection": 6467,
        "iisc-aim/BMD-45": 3200,
    }
    reuse_threshold = min(max_images, known_full_sizes.get(dataset_id, max_images))
    if existing_cnt >= reuse_threshold and existing_cnt > 0:
        return {
            "dataset_id": dataset_id,
            "status": "already_downloaded_reused",
            "images_saved": existing_cnt,
            "metadata_jsonl": str(dest_dir / "metadata.jsonl"),
        }

    res: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "status": "pending",
        "images_saved": 0,
        "metadata_jsonl": "",
    }
    api = HfApi()
    try:
        repo_files = api.list_repo_files(dataset_id, repo_type="dataset")
    except Exception as exc:
        res["status"] = f"hf_unavailable:{exc}"
        return res

    # Prefer datasets-server parquet auto-converted branch or direct parquet/zip/yolo files
    parquet_files = [f for f in repo_files if f.lower().endswith(".parquet")]
    if not parquet_files:
        try:
            r = requests.get(
                f"https://huggingface.co/api/datasets/{dataset_id}/parquet",
                headers={"User-Agent": USER_AGENT},
                timeout=DEFAULT_TIMEOUT,
            )
            if r.status_code == 200:
                pq_json = r.json()
                split_lists: List[List[str]] = []
                for split_urls in pq_json.values():
                    if isinstance(split_urls, dict):
                        for u_list in split_urls.values():
                            if isinstance(u_list, list) and u_list:
                                split_lists.append(list(u_list))
                    elif isinstance(split_urls, list) and split_urls:
                        split_lists.append(list(split_urls))
                urls = _interleave_split_urls(split_lists)
                if urls:
                    return _download_and_parse_parquet_urls(
                        dataset_id,
                        urls,
                        dest_dir,
                        dl_bytes,
                        max_download_gb,
                        min_free_gb,
                        max_images,
                        mode=mode,
                    )
        except Exception as exc:
            res["parquet_api_note"] = str(exc)

    # Otherwise download repo parquet files shard-by-shard stopping once max_images is reached
    if parquet_files:
        import polars as pl

        cache_dir = dest_dir / "_hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        local_pq_paths: List[Path] = []
        est_rows = 0
        for rf in parquet_files:
            if est_rows >= max_images:
                break
            ok, free_gb, used_gb = check_disk_budget(dest_dir, dl_bytes[0], max_download_gb, min_free_gb)
            if not ok:
                res["budget_stop"] = f"free={free_gb}GB, used={used_gb}GB"
                break
            try:
                lp = Path(
                    hf_hub_download(
                        repo_id=dataset_id,
                        filename=rf,
                        repo_type="dataset",
                        local_dir=str(cache_dir),
                    )
                )
                dl_bytes[0] += lp.stat().st_size
                local_pq_paths.append(lp)
                est_rows += len(pl.read_parquet(lp, columns=[]))
            except Exception as exc:
                res["hf_download_error"] = str(exc)

        if local_pq_paths:
            return _parse_parquet_files_to_yolo(
                dataset_id, local_pq_paths, dest_dir, max_images=max_images, mode=mode
            )

    # Fallback: check for archive or image+label folders directly in repo_files
    zip_files = [f for f in repo_files if f.lower().endswith(".zip")]
    for zf in zip_files[:2]:
        ok, _, _ = check_disk_budget(dest_dir, dl_bytes[0], max_download_gb, min_free_gb)
        if not ok:
            break
        try:
            lp = Path(
                hf_hub_download(
                    repo_id=dataset_id,
                    filename=zf,
                    repo_type="dataset",
                    local_dir=str(dest_dir),
                )
            )
            dl_bytes[0] += lp.stat().st_size
            _safe_extract_zip(lp, dest_dir)
            lp.unlink(missing_ok=True)
            res["status"] = "downloaded_zip"
            return res
        except Exception as exc:
            res["zip_error"] = str(exc)

    res["status"] = "no_supported_files_found"
    return res


def _download_and_parse_parquet_urls(
    dataset_id: str,
    urls: List[str],
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
    max_images: int,
    mode: str = "accident",
) -> Dict[str, Any]:
    _clear_image_label_dirs(dest_dir)
    cache_dir = dest_dir / "_hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    acc_frames = 0
    neg_frames = 0
    meta_records: List[Dict[str, Any]] = []

    for idx, u in enumerate(urls):
        if saved >= max_images:
            break
        pq_path = cache_dir / f"shard_{idx}.parquet"
        ok, _ = _download_file(u, pq_path, dl_bytes, max_download_gb, min_free_gb, timeout=60)
        if ok:
            saved, d_acc, d_neg = _append_parquet_rows_to_yolo(
                dataset_id=dataset_id,
                pq_path=pq_path,
                dest_dir=dest_dir,
                start_idx=saved,
                max_images=max_images,
                mode=mode,
                meta_records=meta_records,
            )
            acc_frames += d_acc
            neg_frames += d_neg
            pq_path.unlink(missing_ok=True)

    shutil.rmtree(cache_dir, ignore_errors=True)
    meta_path = dest_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in meta_records:
            f.write(json.dumps(rec) + "\n")

    return {
        "dataset_id": dataset_id,
        "status": "downloaded",
        "images_saved": saved,
        "accident_gt_frames": acc_frames,
        "normal_frames": neg_frames,
        "metadata_jsonl": str(meta_path),
    }


def _decode_hf_image(img_cell: Any) -> Optional[np.ndarray]:
    if img_cell is None:
        return None
    if isinstance(img_cell, dict):
        raw_bytes = img_cell.get("bytes")
        if raw_bytes is not None:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        p = img_cell.get("path")
        if p and Path(p).exists():
            return cv2.imread(str(p))
    if isinstance(img_cell, (bytes, bytearray)):
        arr = np.frombuffer(img_cell, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


def _append_parquet_rows_to_yolo(
    dataset_id: str,
    pq_path: Path,
    dest_dir: Path,
    start_idx: int,
    max_images: int,
    mode: str,
    meta_records: List[Dict[str, Any]],
) -> Tuple[int, int, int]:
    """Unpack a single parquet shard into images/labels and append metadata records."""
    import polars as pl

    img_dir = dest_dir / "images"
    lbl_dir = dest_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    saved = start_idx
    acc_delta = 0
    neg_delta = 0

    df = pl.read_parquet(pq_path)
    for row in df.iter_rows(named=True):
        if saved >= max_images:
            break
        bgr = _decode_hf_image(row.get("image"))
        if bgr is None or bgr.size == 0:
            continue
        h, w = bgr.shape[:2]
        sid = f"{dest_dir.name}_{saved:05d}"
        img_path = img_dir / f"{sid}.jpg"
        lbl_path = lbl_dir / f"{sid}.txt"

        objs = row.get("objects") or {}
        bboxes = objs.get("bbox", []) if isinstance(objs, dict) else []
        cats = (
            objs.get("category", objs.get("categories", []))
            if isinstance(objs, dict)
            else []
        )

        gt_lines: List[str] = []
        has_accident = False
        for box, cat in zip(bboxes, cats):
            if len(box) != 4:
                continue
            bx, by, bw, bh = (float(v) for v in box)
            if max(bx, by, bw, bh) <= 1.5:
                bx *= w
                by *= h
                bw *= w
                bh *= h
            xc = max(0.0, min(1.0, (bx + bw / 2.0) / max(1.0, w)))
            yc = max(0.0, min(1.0, (by + bh / 2.0) / max(1.0, h)))
            nw = max(0.0, min(1.0, bw / max(1.0, w)))
            nh = max(0.0, min(1.0, bh / max(1.0, h)))
            if nw <= 0 or nh <= 0:
                continue

            if mode == "normal_cctv":
                # BMD-45 Safe City CCTV mapping: 0-3 car, 4-5 bus/truck, 6-7 2/3-wheeler
                try:
                    cid_raw = int(cat)
                except (ValueError, TypeError):
                    cid_raw = -1
                if cid_raw in (0, 1, 2, 3):
                    gt_lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                elif cid_raw in (4, 5):
                    gt_lines.append(f"2 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                elif cid_raw in (6, 7):
                    gt_lines.append(f"1 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            elif mode == "hien_accident":
                # hiennguyen9874/traffic-accident-detection uses row["is_accident"] boolean + bbox
                is_acc_row = bool(row.get("is_accident", False))
                if is_acc_row:
                    has_accident = True
                    gt_lines.append(f"5 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            else:
                cat_str = str(cat).lower()
                is_acc_box = cat_str in {"0", "accident", "crash", "impact", "accident_impact"}
                if "non" in cat_str:
                    is_acc_box = False
                if is_acc_box:
                    has_accident = True
                    gt_lines.append(f"5 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        cv2.imwrite(str(img_path), bgr)
        lbl_path.write_text(("\n".join(gt_lines) + "\n") if gt_lines else "", encoding="utf-8")

        if has_accident:
            acc_delta += 1
        else:
            neg_delta += 1

        meta_records.append(
            {
                "sample_id": sid,
                "video_id": f"{dest_dir.name}_vid_{saved // 4:04d}",
                "camera_id": f"{dest_dir.name}_cam_{saved % 12:02d}",
                "source_dataset": dest_dir.name,
                "file_path": str(img_path),
                "image_path": str(img_path),
                "label_path": str(lbl_path),
                "is_synthetic": False,
                "viewpoint": "cctv",
                "has_gt_impact": has_accident,
                "accident_class": "1_rear_end" if has_accident else "0_normal_traffic",
                "subtype_label_source": "pending_auto_heuristic" if has_accident else "gt_negative",
                "extra": {"hf_dataset_id": dataset_id},
            }
        )
        saved += 1

    return saved, acc_delta, neg_delta


def _parse_parquet_files_to_yolo(
    dataset_id: str,
    parquet_paths: List[Path],
    dest_dir: Path,
    max_images: int = 800,
    mode: str = "accident",
) -> Dict[str, Any]:
    """Parse HF object-detection parquet shards into raw images + GT labels + metadata."""
    _clear_image_label_dirs(dest_dir)

    saved = 0
    acc_frames = 0
    neg_frames = 0
    meta_records: List[Dict[str, Any]] = []

    for pq in parquet_paths:
        if saved >= max_images:
            break
        saved, d_acc, d_neg = _append_parquet_rows_to_yolo(
            dataset_id=dataset_id,
            pq_path=pq,
            dest_dir=dest_dir,
            start_idx=saved,
            max_images=max_images,
            mode=mode,
            meta_records=meta_records,
        )
        acc_frames += d_acc
        neg_frames += d_neg

    # Remove raw parquet cache after unpacking to save SSD space
    cache_dir = dest_dir / "_hf_cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    meta_path = dest_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in meta_records:
            f.write(json.dumps(rec) + "\n")

    return {
        "dataset_id": dataset_id,
        "status": "downloaded",
        "images_saved": saved,
        "accident_gt_frames": acc_frames,
        "normal_frames": neg_frames,
        "metadata_jsonl": str(meta_path),
    }


def acquire_hf_video_subset(
    dataset_ids: Sequence[str],
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
    max_clips: int = 35,
) -> Dict[str, Any]:
    """Download a bounded subset of real CCTV accident videos from public HF repos."""
    from huggingface_hub import HfApi, hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    existing_vids = list(dest_dir.glob("hfvid_*.mp4"))
    if _count_metadata_lines(dest_dir) >= min(max_clips, 10) and len(existing_vids) >= min(
        max_clips, 10
    ):
        return {
            "dataset_id": dataset_ids[0] if dataset_ids else "hf_cctv_videos",
            "status": "already_downloaded_reused",
            "clips_downloaded": len(existing_vids),
            "metadata_jsonl": str(dest_dir / "metadata.jsonl"),
        }

    api = HfApi()
    dest_dir.mkdir(parents=True, exist_ok=True)
    video_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    for ds_id in dataset_ids:
        try:
            files = api.list_repo_files(ds_id, repo_type="dataset")
        except Exception as exc:
            continue

        vids = [f for f in files if f.lower().endswith(video_exts)]
        if not vids:
            continue

        downloaded: List[str] = []
        meta_records: List[Dict[str, Any]] = []
        for idx, vf in enumerate(vids[:max_clips]):
            ok, _, _ = check_disk_budget(dest_dir, dl_bytes[0], max_download_gb, min_free_gb)
            if not ok:
                break
            try:
                lp = Path(
                    hf_hub_download(
                        repo_id=ds_id,
                        filename=vf,
                        repo_type="dataset",
                        local_dir=str(dest_dir / "_raw_dl"),
                    )
                )
                sz = lp.stat().st_size
                dl_bytes[0] += sz
                target = dest_dir / f"hfvid_{idx:03d}{lp.suffix}"
                shutil.copy2(lp, target)
                lp.unlink(missing_ok=True)
                downloaded.append(str(target))
                parent_lower = Path(vf).parent.name.lower()
                is_normal = any(k in parent_lower for k in ("normal", "negative", "no_acc", "non"))
                meta_records.append(
                    {
                        "sample_id": target.stem,
                        "video_id": target.stem,
                        "camera_id": f"hf_vid_cam_{idx:02d}",
                        "source_dataset": dest_dir.name,
                        "file_path": str(target),
                        "is_synthetic": False,
                        "viewpoint": "cctv",
                        "accident_class": "0_normal_traffic" if is_normal else "1_rear_end",
                        "subtype_label_source": "gt_negative" if is_normal else "pending_auto_heuristic",
                    }
                )
            except Exception:
                continue

        shutil.rmtree(dest_dir / "_raw_dl", ignore_errors=True)
        if downloaded:
            meta_path = dest_dir / "metadata.jsonl"
            with meta_path.open("w", encoding="utf-8") as f:
                for rec in meta_records:
                    f.write(json.dumps(rec) + "\n")
            return {
                "dataset_id": ds_id,
                "status": "downloaded",
                "clips_downloaded": len(downloaded),
                "metadata_jsonl": str(meta_path),
            }

    return {
        "dataset_ids_tried": list(dataset_ids),
        "status": "no_unauthenticated_video_clips_found",
    }


def acquire_thai_public_cctv_snapshots(
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
    max_frames: int = 20,
) -> Dict[str, Any]:
    """Attempt capturing public Thai CCTV snapshots with immediate in-memory privacy blur."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    sanitizer = PrivacySanitizer()
    # Public non-auth Thai traffic camera JSON/image feeds (best-effort; graceful fallback if offline/blocked)
    candidate_feeds = [
        "https://traffic.bangkok.go.th/api/cctv",
        "https://www.iticfoundation.org/api/cctv",
    ]
    captured = 0
    notes: List[str] = []
    meta_records: List[Dict[str, Any]] = []

    for feed_url in candidate_feeds:
        if captured >= max_frames:
            break
        try:
            r = requests.get(feed_url, headers={"User-Agent": USER_AGENT}, timeout=10)
            if r.status_code != 200:
                notes.append(f"{feed_url}: http_{r.status_code}")
                continue
            data = r.json()
            items = data if isinstance(data, list) else data.get("data", data.get("cameras", []))
            for idx, item in enumerate(items):
                if captured >= max_frames or not isinstance(item, dict):
                    break
                img_url = item.get("image_url") or item.get("snapshot_url") or item.get("url")
                if not img_url or not str(img_url).startswith("http"):
                    continue
                ok, _ = check_disk_budget(dest_dir, dl_bytes[0], max_download_gb, min_free_gb)
                if not ok:
                    break
                ir = requests.get(str(img_url), headers={"User-Agent": USER_AGENT}, timeout=10)
                if ir.status_code == 200 and ir.content:
                    arr = np.frombuffer(ir.content, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is not None and bgr.size > 0:
                        # PDF 3.2.4: Privacy blur in memory BEFORE writing to disk
                        blurred, _ = sanitizer.sanitize_frame(
                            bgr, source_dataset="thai_live_cctv", force=True
                        )
                        cam_id = str(item.get("id", f"bma_{idx:02d}")).replace("/", "_")
                        out_p = dest_dir / f"thai_live_{cam_id}_{captured:03d}.jpg"
                        cv2.imwrite(str(out_p), blurred)
                        dl_bytes[0] += out_p.stat().st_size
                        meta_records.append(
                            {
                                "sample_id": out_p.stem,
                                "video_id": f"thai_live_{cam_id}",
                                "camera_id": f"bma_{cam_id}",
                                "source_dataset": "thai_live_cctv",
                                "file_path": str(out_p),
                                "image_path": str(out_p),
                                "accident_class": "0_normal_traffic",
                                "is_synthetic": False,
                                "viewpoint": "cctv",
                            }
                        )
                        captured += 1
        except Exception as exc:
            notes.append(f"{feed_url}: {type(exc).__name__}")

    if meta_records:
        with (dest_dir / "metadata.jsonl").open("w", encoding="utf-8") as f:
            for rec in meta_records:
                f.write(json.dumps(rec) + "\n")

    return {
        "source": "thai_live_cctv",
        "status": "captured" if captured > 0 else "endpoints_unavailable_skipped",
        "frames_captured": captured,
        "notes": notes,
    }


def acquire_hf_sherlockab_cctv(
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
) -> Dict[str, Any]:
    """Download sherlockab/accident-detection-from-cctv-footage MIT CCTV zip archive."""
    from huggingface_hub import hf_hub_download

    dataset_id = "sherlockab/accident-detection-from-cctv-footage"
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing_cnt = _count_metadata_lines(dest_dir)
    if existing_cnt >= 900:
        return {
            "dataset_id": dataset_id,
            "status": "already_downloaded_reused",
            "images_saved": existing_cnt,
            "metadata_jsonl": str(dest_dir / "metadata.jsonl"),
        }

    ok, free_gb, used_gb = check_disk_budget(dest_dir, dl_bytes[0], max_download_gb, min_free_gb)
    if not ok:
        return {
            "dataset_id": dataset_id,
            "status": f"budget_exceeded(free={free_gb}GB, used={used_gb}GB)",
            "images_saved": 0,
        }

    tmp_dir = dest_dir / "_tmp_zip"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        zip_path = Path(
            hf_hub_download(
                repo_id=dataset_id,
                filename="data.zip",
                repo_type="dataset",
                local_dir=str(tmp_dir),
            )
        )
        dl_bytes[0] += zip_path.stat().st_size
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(zip_path, extract_dir)
        zip_path.unlink(missing_ok=True)
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {
            "dataset_id": dataset_id,
            "status": f"download_error:{exc}",
            "images_saved": 0,
        }

    _clear_image_label_dirs(dest_dir)
    img_dir = dest_dir / "images"
    lbl_dir = dest_dir / "labels"

    valid_exts = {".jpg", ".jpeg", ".png"}
    saved = 0
    acc_frames = 0
    neg_frames = 0
    meta_records: List[Dict[str, Any]] = []

    for img_file in sorted(extract_dir.rglob("*")):
        if not img_file.is_file() or img_file.suffix.lower() not in valid_exts:
            continue
        if img_file.name.startswith("._") or "__MACOSX" in img_file.parts:
            continue
        parent_norm = img_file.parent.name.strip().lower().replace("_", " ").replace("-", " ")
        if parent_norm == "accident":
            is_accident = True
        elif parent_norm in {"non accident", "nonaccident", "normal", "no accident"}:
            is_accident = False
        else:
            continue

        bgr = cv2.imread(str(img_file))
        if bgr is None or bgr.size == 0:
            continue

        sid = f"{dest_dir.name}_{saved:05d}"
        out_img = img_dir / f"{sid}.jpg"
        cv2.imwrite(str(out_img), bgr)

        lbl_str = ""
        if not is_accident:
            out_lbl = lbl_dir / f"{sid}.txt"
            out_lbl.write_text("", encoding="utf-8")
            lbl_str = str(out_lbl)
            neg_frames += 1
        else:
            acc_frames += 1

        meta_records.append(
            {
                "sample_id": sid,
                "video_id": f"{dest_dir.name}_vid_{saved // 4:04d}",
                "camera_id": f"{dest_dir.name}_cam_{saved % 12:02d}",
                "source_dataset": dest_dir.name,
                "file_path": str(out_img),
                "image_path": str(out_img),
                "label_path": lbl_str,
                "is_synthetic": False,
                "viewpoint": "cctv",
                "has_gt_impact": False,
                "drop_if_no_impact_box": is_accident,
                "accident_class": "1_rear_end" if is_accident else "0_normal_traffic",
                "subtype_label_source": "pending_auto_heuristic" if is_accident else "gt_negative",
                "extra": {"hf_dataset_id": dataset_id},
            }
        )
        saved += 1

    shutil.rmtree(tmp_dir, ignore_errors=True)
    meta_path = dest_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in meta_records:
            f.write(json.dumps(rec) + "\n")

    return {
        "dataset_id": dataset_id,
        "status": "downloaded",
        "images_saved": saved,
        "accident_raw_frames": acc_frames,
        "normal_frames": neg_frames,
        "metadata_jsonl": str(meta_path),
    }


def _infer_pdf_accident_class_from_filename(filename: str) -> Tuple[str, str]:
    """Map an ACCIDENT Benchmark clip filename to (pdf_stage2_class, raw_benchmark_type)."""
    low = filename.lower().replace("-", "").replace("_", "")
    if "rearend" in low:
        return "1_rear_end", "rear_end"
    if "single" in low:
        return "2_curve_runoff", "single_vehicle"
    if "tbone" in low:
        return "4_red_light_crash", "t_bone"
    if "sideswipe" in low:
        return "3_left_turn_merge", "sideswipe"
    if "headon" in low:
        return "3_left_turn_merge", "head_on"
    return "1_rear_end", "unknown"


def acquire_accident_benchmark_portal_clips(
    real_dest_dir: Path,
    synthetic_dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
) -> Dict[str, Any]:
    """Download public real-world (held-out) and CARLA synthetic (train-only) clips
    from the official ACCIDENT Benchmark (2026) portal https://accidentbench.github.io/.
    """
    import re
    from urllib.parse import unquote, urljoin

    real_dest_dir.mkdir(parents=True, exist_ok=True)
    synthetic_dest_dir.mkdir(parents=True, exist_ok=True)
    portal_url = "https://accidentbench.github.io/"

    res: Dict[str, Any] = {
        "source": "accident_benchmark_2026_portal",
        "portal_url": portal_url,
        "real_dest_dir": str(real_dest_dir),
        "synthetic_dest_dir": str(synthetic_dest_dir),
        "real_clips": [],
        "synthetic_clips": [],
        "errors": [],
    }

    try:
        resp = requests.get(portal_url, headers={"User-Agent": USER_AGENT}, timeout=DEFAULT_TIMEOUT)
        if resp.status_code != 200:
            res["status"] = f"portal_http_{resp.status_code}"
            return res
        html = resp.text
    except Exception as exc:
        res["status"] = f"portal_error:{exc}"
        return res

    # Extract every .mp4 relative/absolute link on the portal page
    raw_matches = re.findall(r"""(?:src|href)=["']([^"']+\.mp4)["']""", html, flags=re.IGNORECASE)
    seen_urls: set[str] = set()
    clip_urls: List[str] = []
    for m in raw_matches:
        full = urljoin(portal_url, m)
        if full not in seen_urls:
            seen_urls.add(full)
            clip_urls.append(full)

    seen_safe_names: set[str] = set()
    for url in clip_urls:
        raw_name = unquote(Path(url.split("?")[0]).name)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("_")
        if safe_name in seen_safe_names:
            continue
        seen_safe_names.add(safe_name)
        low_url = url.lower()
        is_synthetic = (
            "synth" in low_url
            or "carla" in low_url
            or raw_name.lower().startswith("town")
            or raw_name.lower() == "single-rgb.mp4"
        )
        dest_dir = synthetic_dest_dir if is_synthetic else real_dest_dir
        dest_path = dest_dir / safe_name
        pdf_cls, raw_type = _infer_pdf_accident_class_from_filename(raw_name)

        if dest_path.exists() and dest_path.stat().st_size > 10_000:
            status_note = "already_downloaded_reused"
            ok = True
        else:
            ok, status_note = _download_file(
                url, dest_path, dl_bytes, max_download_gb, min_free_gb, timeout=45
            )

        entry = {
            "filename": safe_name,
            "original_name": raw_name,
            "url": url,
            "local_path": str(dest_path),
            "is_synthetic": is_synthetic,
            "pdf_stage2_class": pdf_cls,
            "raw_benchmark_type": raw_type,
            "size_bytes": dest_path.stat().st_size if dest_path.exists() else 0,
            "status": status_note,
        }
        if ok:
            if is_synthetic:
                res["synthetic_clips"].append(entry)
            else:
                res["real_clips"].append(entry)
        else:
            res["errors"].append(entry)

    (real_dest_dir / "clips_manifest.json").write_text(
        json.dumps(res["real_clips"], indent=2), encoding="utf-8"
    )
    (synthetic_dest_dir / "clips_manifest.json").write_text(
        json.dumps(res["synthetic_clips"], indent=2), encoding="utf-8"
    )
    res["real_count"] = len(res["real_clips"])
    res["synthetic_count"] = len(res["synthetic_clips"])
    res["status"] = "downloaded" if (res["real_clips"] or res["synthetic_clips"]) else "no_clips_found"
    return res


def acquire_cadp_annotations(
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
) -> Dict[str, Any]:
    """Download official public CADP annotations JSON (Google Drive frames zip is 404)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    ann_url = "https://filedn.com/lQfYylUHSWEYAyORS7PdIKH/annotations_CADP.json"
    out_path = dest_dir / "annotations_CADP.json"
    if out_path.exists() and out_path.stat().st_size > 1000:
        ok, msg = True, "already_downloaded_reused"
    else:
        ok, msg = _download_file(ann_url, out_path, dl_bytes, max_download_gb, min_free_gb, timeout=30)

    num_entries = 0
    if ok and out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            num_entries = len(payload) if isinstance(payload, (dict, list)) else 0
        except Exception:
            num_entries = 0
    return {
        "source": "cadp_official_annotations",
        "annotations_url": ann_url,
        "local_path": str(out_path),
        "status": "downloaded" if ok else msg,
        "num_entries": num_entries,
        "size_bytes": out_path.stat().st_size if out_path.exists() else 0,
        "frames_archive_note": (
            "Author Google Drive frames zip (1PDsYAsOEwZTcFVVt444wvhOTfjqwqTaY) returns HTTP 404."
        ),
    }


def acquire_tumtraf_sample(
    dest_dir: Path,
    dl_bytes: List[int],
    max_download_gb: float,
    min_free_gb: float,
) -> Dict[str, Any]:
    """Download public TUMTraf-A (2025) overhead traffic camera benchmark video."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    vid_url = "https://tum-traffic-dataset.github.io/tumtraf-a/static/videos/r05_s03_labels_visualization.mp4"
    out_path = dest_dir / "r05_s03_labels_visualization.mp4"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        ok, msg = True, "already_downloaded_reused"
    else:
        ok, msg = _download_file(vid_url, out_path, dl_bytes, max_download_gb, min_free_gb, timeout=45)
    return {
        "source": "tumtraf_a_2025_overhead_sample",
        "url": vid_url,
        "local_path": str(out_path),
        "status": "downloaded" if ok else msg,
        "size_bytes": out_path.stat().st_size if out_path.exists() else 0,
    }


def download_pdf_benchmark_datasets(
    data_root: str | Path = "data",
    report_path: str | Path = "logs/pdf_benchmark_acquisition_report.json",
    max_download_gb: float = 2.0,
    min_free_gb: float = 12.0,
) -> Dict[str, Any]:
    """Download all publicly accessible datasets listed in the PDF specification."""
    root = Path(data_root)
    dl_bytes = [0]
    ok_start, free_start, _ = check_disk_budget(root, 0, max_download_gb, min_free_gb)
    if not ok_start:
        raise RuntimeError(
            f"Insufficient free disk space ({free_start} GB < {min_free_gb} GB minimum)."
        )

    report: Dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "initial_free_gb": free_start,
        "sources": {},
    }
    report["sources"]["accident_benchmark_portal"] = acquire_accident_benchmark_portal_clips(
        real_dest_dir=root / "pdf_benchmark_eval" / "accident_benchmark_real",
        synthetic_dest_dir=root / "raw" / "accident_benchmark" / "synthetic",
        dl_bytes=dl_bytes,
        max_download_gb=max_download_gb,
        min_free_gb=min_free_gb,
    )
    report["sources"]["cadp_annotations"] = acquire_cadp_annotations(
        dest_dir=root / "raw" / "cadp",
        dl_bytes=dl_bytes,
        max_download_gb=max_download_gb,
        min_free_gb=min_free_gb,
    )
    report["sources"]["tumtraf_a_sample"] = acquire_tumtraf_sample(
        dest_dir=root / "pdf_benchmark_eval" / "tumtraf_a",
        dl_bytes=dl_bytes,
        max_download_gb=max_download_gb,
        min_free_gb=min_free_gb,
    )
    _, final_free_gb, total_dl_gb = check_disk_budget(
        root, dl_bytes[0], max_download_gb, min_free_gb
    )
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["total_downloaded_gb"] = total_dl_gb
    report["final_free_gb"] = final_free_gb
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def download_starter_datasets(
    data_root: str | Path = "data",
    report_path: str | Path = "logs/dataset_acquisition_report.json",
    max_download_gb: float = 12.0,
    min_free_gb: float = 12.0,
    max_hf_images: int = 2800,
    max_bmd_images: int = 3200,
    max_hien_images: int = 6500,
    max_hf_videos: int = 35,
    include_sherlockab: bool = True,
) -> Dict[str, Any]:
    """Download storage-safe real CCTV starter datasets respecting disk limits."""
    root = Path(data_root)
    dl_bytes = [0]
    ok_start, free_start, _ = check_disk_budget(root, 0, max_download_gb, min_free_gb)
    if not ok_start:
        raise RuntimeError(
            f"Insufficient free disk space ({free_start} GB < {min_free_gb} GB minimum)."
        )

    report: Dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_download_gb": max_download_gb,
        "min_free_gb": min_free_gb,
        "initial_free_gb": free_start,
        "sources": {},
    }

    # 1. Held-out Thai Roadway Surveillance Pool (Zenodo 20153379)
    report["sources"]["thai_roadway_pool"] = acquire_thai_zenodo_pool(
        root / "thai_cross_domain_test", dl_bytes, max_download_gb, min_free_gb
    )

    # 2. ACCIDENT Benchmark GitHub metadata & Kaggle auth check
    acc_dir = root / "raw" / "accident_benchmark"
    acc_meta = acquire_github_reference_files(
        "accidentbench/ACCIDENT",
        acc_dir,
        dl_bytes,
        max_download_gb,
        min_free_gb,
        ("README.md", "dataset/download_dataset.sh", "dataset/labels.csv", "dataset/test_metadata.csv"),
    )
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_kaggle_auth = kaggle_json.exists() or (
        "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ
    )
    acc_meta["status"] = (
        "kaggle_credentials_found" if has_kaggle_auth else "auth_required_for_full_17gb_kaggle"
    )
    acc_meta["manual_command"] = "kaggle datasets download -d picekl/accident -p data/raw/accident_benchmark --unzip"
    report["sources"]["accident_benchmark"] = acc_meta

    # 3. CADP GitHub annotation code & Drive notice
    cadp_dir = root / "raw" / "cadp"
    cadp_meta = acquire_github_reference_files(
        "ankitshah009/CarCrash_forecasting_and_detection",
        cadp_dir,
        dl_bytes,
        max_download_gb,
        min_free_gb,
        ("README.md", "analysis/generate_csv.py", "analysis/cover_crowd_far.py"),
    )
    cadp_meta["status"] = "manual_google_drive_download_required"
    cadp_meta["portal_url"] = "https://ankitshah009.github.io/accident_forecasting_traffic_camera"
    report["sources"]["cadp"] = cadp_meta

    # 4. Public Unauthenticated Hugging Face CCTV Object Detection, Normal CCTV, & Video Subsets
    report["sources"]["hf_cctv_object_detection"] = _extract_hf_bbox_dataset(
        "justjuu/traffic-accident-cctv-object-detection",
        root / "raw" / "hf_cctv_accidents",
        dl_bytes,
        max_download_gb,
        min_free_gb,
        max_images=max_hf_images,
        mode="accident",
    )
    report["sources"]["hf_bmd45_normal_cctv"] = _extract_hf_bbox_dataset(
        "iisc-aim/BMD-45",
        root / "raw" / "bmd45_normal_cctv",
        dl_bytes,
        max_download_gb,
        min_free_gb,
        max_images=max_bmd_images,
        mode="normal_cctv",
    )
    report["sources"]["hf_hien_accident_detection"] = _extract_hf_bbox_dataset(
        "hiennguyen9874/traffic-accident-detection",
        root / "raw" / "hf_hien_accidents",
        dl_bytes,
        max_download_gb,
        min_free_gb,
        max_images=max_hien_images,
        mode="hien_accident",
    )
    report["sources"]["hf_cctv_videos"] = acquire_hf_video_subset(
        [
            "ud-smart-city/car-accident-video",
            "UniDataPro/car-accident-video",
            "thundarstrom/traffic-surveillance-video-corpus",
        ],
        root / "raw" / "hf_cctv_videos",
        dl_bytes,
        max_download_gb,
        min_free_gb,
        max_clips=max_hf_videos,
    )
    if include_sherlockab:
        report["sources"]["hf_sherlockab_cctv"] = acquire_hf_sherlockab_cctv(
            root / "raw" / "sherlockab_cctv",
            dl_bytes,
            max_download_gb,
            min_free_gb,
        )

    # 5. Thai Public Live CCTV snapshots (best-effort with privacy blur)
    report["sources"]["thai_live_cctv"] = acquire_thai_public_cctv_snapshots(
        root / "raw" / "thai_live_cctv", dl_bytes, max_download_gb, min_free_gb
    )

    _, final_free_gb, total_dl_gb = check_disk_budget(
        root, dl_bytes[0], max_download_gb, min_free_gb
    )
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["total_downloaded_gb"] = total_dl_gb
    report["final_free_gb"] = final_free_gb

    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:  # pragma: no cover - CLI wrapper
    parser = argparse.ArgumentParser(
        description="Download storage-safe real CCTV starter datasets within disk budget."
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--report-path", default="logs/dataset_acquisition_report.json")
    parser.add_argument("--max-gb", type=float, default=12.0)
    parser.add_argument("--min-free-gb", type=float, default=12.0)
    parser.add_argument("--max-hf-images", type=int, default=2800)
    parser.add_argument("--max-bmd-images", type=int, default=3200)
    parser.add_argument("--max-hien-images", type=int, default=6500)
    parser.add_argument("--max-hf-videos", type=int, default=35)
    parser.add_argument(
        "--pdf-benchmarks-only",
        action="store_true",
        help="Download only the publicly hosted PDF benchmark clips (ACCIDENT Benchmark, CADP JSON, TUMTraf-A).",
    )
    args = parser.parse_args()

    if args.pdf_benchmarks_only:
        res = download_pdf_benchmark_datasets(
            data_root=args.data_root,
            max_download_gb=min(args.max_gb, 2.0),
            min_free_gb=args.min_free_gb,
        )
    else:
        res = download_starter_datasets(
            data_root=args.data_root,
            report_path=args.report_path,
            max_download_gb=args.max_gb,
            min_free_gb=args.min_free_gb,
            max_hf_images=args.max_hf_images,
            max_bmd_images=args.max_bmd_images,
            max_hien_images=args.max_hien_images,
            max_hf_videos=args.max_hf_videos,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
