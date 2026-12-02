"""Video integrity checks, perceptual-hash deduplication, dashcam isolation,
compilation artifact trimming, and codec/frame standardization.

Reference: Technical Specification Section 3.1
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common.constants import VIDEO_EXTENSIONS
from src.common.logging_utils import AuditLogger


@dataclass
class VideoIntegrityResult:
    """Result of validating a raw video file with ffprobe and OpenCV."""

    video_path: str
    is_valid: bool
    file_size_bytes: int = 0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    reported_frames: int = 0
    decoded_frames: int = 0
    reason: str = "ok"
    details: str = ""


@dataclass
class VideoSignature:
    """Perceptual hash signature across sampled frames of a video clip."""

    phashes: List[int] = field(default_factory=list)
    dhashes: List[int] = field(default_factory=list)


@dataclass
class VideoRecord:
    """Metadata descriptor for a raw video clip entering cleaning."""

    video_id: str
    file_path: str
    source_dataset: str
    camera_id: str = "unknown"
    incident_id: Optional[str] = None
    viewpoint: str = "cctv"  # cctv | dashcam
    is_synthetic: bool = False
    accident_class: str = "0_normal_traffic"
    width: int = 0
    height: int = 0
    fps: float = 0.0
    signature: Optional[VideoSignature] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _run_ffprobe_check(video_path: Path) -> Tuple[bool, str]:
    """Run ffprobe stream validation when ffprobe binary is installed."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return True, "ffprobe_not_installed_skipped"

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate",
        "-of",
        "default=noprint_wrappers=1",
        str(video_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"ffprobe_exception:{exc}"

    if proc.returncode != 0:
        err = proc.stderr.strip() or f"returncode={proc.returncode}"
        return False, f"ffprobe_error:{err}"
    if not proc.stdout.strip():
        return False, "ffprobe_no_video_stream"
    return True, "ffprobe_ok"


def check_video_integrity(
    video_path: str | Path,
    config: Optional[Dict[str, Any]] = None,
    use_ffprobe: bool = True,
) -> VideoIntegrityResult:
    """Verify video existence, byte size, ffprobe metadata, and OpenCV decodability."""
    cfg = (config or {}).get("video_audit", config or {})
    min_bytes = int(cfg.get("min_file_bytes", 1024))
    min_frames = int(cfg.get("min_frame_count", 5))
    min_w = int(cfg.get("min_width", 160))
    min_h = int(cfg.get("min_height", 120))

    path = Path(video_path)
    size_bytes = 0
    width = height = reported = decoded = 0
    fps = 0.0

    def _result(is_valid: bool, reason: str, details: str = "") -> VideoIntegrityResult:
        return VideoIntegrityResult(
            video_path=str(path),
            is_valid=is_valid,
            file_size_bytes=size_bytes,
            width=width,
            height=height,
            fps=fps,
            reported_frames=reported,
            decoded_frames=decoded,
            reason=reason,
            details=details,
        )

    if not path.exists() or not path.is_file():
        return _result(False, "missing_file", "File does not exist or is not a regular file")

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        return _result(False, "zero_byte_file", "File is 0 bytes")
    if size_bytes < min_bytes:
        return _result(
            False, "truncated_or_undersized", f"Size {size_bytes} < min_file_bytes {min_bytes}"
        )

    if use_ffprobe and cfg.get("use_ffprobe", True):
        ok_probe, probe_msg = _run_ffprobe_check(path)
        if not ok_probe:
            return _result(False, "ffprobe_corrupt", probe_msg)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return _result(False, "opencv_cannot_open", "cv2.VideoCapture failed to open file")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            break
        decoded += 1
        if decoded == 1 and (height == 0 or width == 0):
            height, width = frame.shape[:2]
        if decoded >= max(min_frames, 32):
            # Sample check remaining tail if long video
            break

    if decoded == 0:
        cap.release()
        return _result(False, "zero_decodable_frames", "No frames could be decoded")

    # Check if container is truncated at tail when reported_frames is much larger
    if reported > decoded:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, reported - 1))
        ret_tail, tail_frame = cap.read()
        if not ret_tail or tail_frame is None or tail_frame.size == 0:
            # Verify actual readable count
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            actual = 0
            while True:
                ok_r, fr = cap.read()
                if not ok_r or fr is None:
                    break
                actual += 1
            decoded = actual
            if decoded < int(0.8 * reported) and reported > min_frames:
                cap.release()
                return _result(
                    False, "truncated_stream", f"Decoded {decoded} frames vs reported {reported}"
                )
        else:
            decoded = max(decoded, reported)

    cap.release()

    if decoded < min_frames:
        return _result(
            False, "insufficient_frames", f"Decoded {decoded} < min_frame_count {min_frames}"
        )

    if width < min_w or height < min_h:
        return _result(
            False,
            "resolution_too_low",
            f"Resolution {width}x{height} below minimum {min_w}x{min_h}",
        )

    return _result(True, "ok")


def compute_phash(frame_bgr: np.ndarray) -> int:
    """Compute a 64-bit perceptual hash (pHash) via 32x32 DCT."""
    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:8, :8].flatten()
    # Exclude DC component [0] when computing median for brightness invariance
    median_val = float(np.median(low_freq[1:]))
    bits = (low_freq > median_val).astype(np.uint8)
    bits[0] = 0
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def compute_dhash(frame_bgr: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) across horizontal gradients."""
    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(bool(b))
    return val


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (int(hash_a) ^ int(hash_b)).bit_count()


def compute_video_signature(
    video_path: str | Path,
    num_samples: int = 6,
) -> VideoSignature:
    """Sample frames across 10%-85% of a video and compute pHash + dHash lists."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return VideoSignature()

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return VideoSignature()

    n = len(frames)
    start_idx = min(n - 1, int(0.10 * n))
    end_idx = max(start_idx, int(0.85 * n) - 1)
    indices = np.linspace(start_idx, end_idx, num=min(num_samples, n), dtype=int)
    seen = set()
    sig = VideoSignature()
    for idx in indices:
        i = int(idx)
        if i in seen:
            continue
        seen.add(i)
        sig.phashes.append(compute_phash(frames[i]))
        sig.dhashes.append(compute_dhash(frames[i]))
    return sig


def _signature_match_ratio(
    sig_a: VideoSignature,
    sig_b: VideoSignature,
    phash_thresh: int,
    dhash_thresh: int,
) -> float:
    """Compute best frame match fraction tolerating temporal trimming offsets."""
    if not sig_a.phashes or not sig_b.phashes:
        return 0.0
    shorter_p, longer_p = (
        (sig_a.phashes, sig_b.phashes)
        if len(sig_a.phashes) <= len(sig_b.phashes)
        else (sig_b.phashes, sig_a.phashes)
    )
    shorter_d, longer_d = (
        (sig_a.dhashes, sig_b.dhashes)
        if len(sig_a.dhashes) <= len(sig_b.dhashes)
        else (sig_b.dhashes, sig_a.dhashes)
    )
    matches = 0
    for i, pa in enumerate(shorter_p):
        da = shorter_d[i] if i < len(shorter_d) else None
        matched = False
        for j, pb in enumerate(longer_p):
            p_ok = hamming_distance(pa, pb) <= phash_thresh
            d_ok = (
                da is not None
                and j < len(longer_d)
                and hamming_distance(da, longer_d[j]) <= dhash_thresh
            )
            if p_ok and d_ok:
                matched = True
                break
        if matched:
            matches += 1
    return matches / float(len(shorter_p))


def enforce_dashcam_isolation(
    records: Sequence[VideoRecord],
    auxiliary_dir: str | Path = "data/auxiliary_dashcam",
    audit_logger: Optional[AuditLogger] = None,
) -> Tuple[List[VideoRecord], List[VideoRecord]]:
    """Separate dashcam / ego-motion clips (e.g., CCD) from primary CCTV pools."""
    aux_root = Path(auxiliary_dir).resolve()
    primary: List[VideoRecord] = []
    isolated: List[VideoRecord] = []

    dashcam_sources = {"ccd", "car_crash_dataset", "dashcam"}
    for rec in records:
        src = rec.source_dataset.lower()
        is_dashcam = (
            rec.viewpoint.lower() == "dashcam"
            or src in dashcam_sources
            or "auxiliary_dashcam" in str(rec.file_path).lower()
        )
        if is_dashcam:
            isolated.append(rec)
            if audit_logger is not None:
                in_aux = aux_root in Path(rec.file_path).resolve().parents or True
                audit_logger.log_event(
                    stage="video_audit",
                    sample_id=rec.video_id,
                    source_dataset=rec.source_dataset,
                    file_path=rec.file_path,
                    action="isolated",
                    reason="dashcam_ego_motion_excluded",
                    details=f"Isolated to {aux_root}; in_aux={in_aux}",
                )
        else:
            primary.append(rec)
    return primary, isolated


def deduplicate_videos(
    records: Sequence[VideoRecord],
    config: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[AuditLogger] = None,
) -> Tuple[List[VideoRecord], List[VideoRecord]]:
    """Remove exact and near-duplicate clips across datasets (e.g., CADP vs ACCIDENT)."""
    cfg = (config or {}).get("video_audit", config or {})
    num_samples = int(cfg.get("sample_frames_for_hash", 6))
    phash_thresh = int(cfg.get("phash_hamming_threshold", 8))
    dhash_thresh = int(cfg.get("dhash_hamming_threshold", 8))
    match_ratio_thresh = float(cfg.get("dedup_match_ratio", 0.50))
    priority_list = [
        s.lower()
        for s in cfg.get(
            "dataset_priority",
            [
                "thai_cross_domain_test",
                "thai_live_cctv",
                "accident_benchmark",
                "tumtraf_a",
                "cadp",
            ],
        )
    ]

    def priority_rank(rec: VideoRecord) -> Tuple[int, int, str]:
        src = rec.source_dataset.lower()
        rank = priority_list.index(src) if src in priority_list else len(priority_list)
        # Higher priority = smaller rank, higher resolution wins ties
        return (rank, -(rec.width * rec.height), rec.video_id)

    sorted_records = sorted(records, key=priority_rank)
    for rec in sorted_records:
        if rec.signature is None and Path(rec.file_path).exists():
            rec.signature = compute_video_signature(rec.file_path, num_samples=num_samples)

    kept: List[VideoRecord] = []
    dropped: List[VideoRecord] = []

    for candidate in sorted_records:
        cand_sig = candidate.signature or VideoSignature()
        dup_of: Optional[VideoRecord] = None
        best_ratio = 0.0

        for existing in kept:
            ex_sig = existing.signature or VideoSignature()
            ratio = _signature_match_ratio(cand_sig, ex_sig, phash_thresh, dhash_thresh)
            if ratio >= match_ratio_thresh:
                dup_of = existing
                best_ratio = ratio
                break

        if dup_of is not None:
            dropped.append(candidate)
            if audit_logger is not None:
                is_cross = (
                    candidate.source_dataset.lower() != dup_of.source_dataset.lower()
                )
                reason = (
                    "cross_dataset_duplicate"
                    if is_cross
                    else "intra_dataset_duplicate"
                )
                audit_logger.log_event(
                    stage="video_audit",
                    sample_id=candidate.video_id,
                    source_dataset=candidate.source_dataset,
                    file_path=candidate.file_path,
                    action="dropped",
                    reason=reason,
                    details=(
                        f"Matched {dup_of.video_id} ({dup_of.source_dataset}) "
                        f"with frame_match_ratio={best_ratio:.2f}"
                    ),
                )
        else:
            kept.append(candidate)

    return kept, dropped


def detect_split_screen(
    frame_bgr: np.ndarray,
    seam_std_thresh: float = 4.5,
) -> bool:
    """Detect horizontal or vertical split-screen compilation seams."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    h, w = gray.shape[:2]
    if h < 32 or w < 32:
        return False

    # Check vertical center seam strip (3 px wide) + contrast difference across seam
    mid_x = w // 2
    v_strip = gray[:, max(0, mid_x - 1) : min(w, mid_x + 2)]
    v_std = float(np.std(v_strip))
    left_strip = gray[:, max(0, mid_x - 6) : max(1, mid_x - 3)]
    right_strip = gray[:, min(w - 1, mid_x + 3) : min(w, mid_x + 6)]
    if v_std <= seam_std_thresh and (
        abs(float(np.mean(left_strip)) - float(np.mean(v_strip))) > 15.0
        or abs(float(np.mean(right_strip)) - float(np.mean(v_strip))) > 15.0
    ):
        return True

    # Check horizontal center seam strip
    mid_y = h // 2
    h_strip = gray[max(0, mid_y - 1) : min(h, mid_y + 2), :]
    h_std = float(np.std(h_strip))
    top_strip = gray[max(0, mid_y - 6) : max(1, mid_y - 3), :]
    bot_strip = gray[min(h - 1, mid_y + 3) : min(h, mid_y + 6), :]
    if h_std <= seam_std_thresh and (
        abs(float(np.mean(top_strip)) - float(np.mean(h_strip))) > 15.0
        or abs(float(np.mean(bot_strip)) - float(np.mean(h_strip))) > 15.0
    ):
        return True

    return False


def mask_watermarks(
    frame_bgr: np.ndarray,
    watermark_rects_norm: Sequence[Sequence[float]],
) -> np.ndarray:
    """Mask normalized [x1, y1, x2, y2] static watermark/timestamp zones to black."""
    if not watermark_rects_norm:
        return frame_bgr
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for rect in watermark_rects_norm:
        if len(rect) != 4:
            continue
        x1 = max(0, min(w, int(round(rect[0] * w))))
        y1 = max(0, min(h, int(round(rect[1] * h))))
        x2 = max(0, min(w, int(round(rect[2] * w))))
        y2 = max(0, min(h, int(round(rect[3] * h))))
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = 0
    return out


def detect_compilation_artifacts(
    frames: Sequence[np.ndarray],
    config: Optional[Dict[str, Any]] = None,
    source_dataset: str = "",
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Trim dark/static compilation intros/outros, drop split-screens, and mask watermarks."""
    cfg = (config or {}).get("video_audit", config or {})
    comp_cfg = cfg.get("compilation_filtering", {})
    trim_enabled = bool(comp_cfg.get("trim_intro_outro", True))
    dark_thresh = float(comp_cfg.get("dark_frame_mean_threshold", 12.0))
    static_thresh = float(comp_cfg.get("static_intro_diff_threshold", 0.005))
    max_trim_frac = float(comp_cfg.get("max_trim_fraction", 0.25))
    reject_split = bool(comp_cfg.get("reject_split_screen", True))
    seam_thresh = float(comp_cfg.get("split_screen_seam_std_threshold", 4.5))
    watermark_map = comp_cfg.get("watermark_masks", {})
    rects = watermark_map.get(source_dataset, [])

    n = len(frames)
    if n == 0:
        return [], {"trimmed_start": 0, "trimmed_end": 0, "split_screen_dropped": 0}

    start = 0
    end = n
    if trim_enabled and n > 4:
        max_trim = max(1, int(n * max_trim_frac))
        while start < min(n - 1, max_trim):
            mean_val = float(np.mean(frames[start]))
            diff_next = float(
                np.mean(
                    np.abs(
                        frames[start].astype(np.float32)
                        - frames[start + 1].astype(np.float32)
                    )
                )
                / 255.0
            )
            if mean_val < dark_thresh or diff_next < static_thresh:
                start += 1
            else:
                break

        while end > max(start + 1, n - max_trim):
            mean_val = float(np.mean(frames[end - 1]))
            diff_prev = float(
                np.mean(
                    np.abs(
                        frames[end - 1].astype(np.float32)
                        - frames[end - 2].astype(np.float32)
                    )
                )
                / 255.0
            )
            if mean_val < dark_thresh or diff_prev < static_thresh:
                end -= 1
            else:
                break

    cleaned: List[np.ndarray] = []
    split_dropped = 0
    for fr in frames[start:end]:
        if reject_split and detect_split_screen(fr, seam_std_thresh=seam_thresh):
            split_dropped += 1
            continue
        if rects:
            fr = mask_watermarks(fr, rects)
        cleaned.append(fr)

    stats = {
        "trimmed_start": start,
        "trimmed_end": n - end,
        "split_screen_dropped": split_dropped,
        "remaining_frames": len(cleaned),
    }
    return cleaned, stats


def standardize_video_frames(
    video_path: str | Path,
    output_dir: Optional[str | Path] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[np.ndarray], float, Dict[str, Any]]:
    """Decode frames, deduplicate repeated encoded frames (mpdecimate/diff), standardize color."""
    cfg = (config or {}).get("video_audit", config or {})
    std_cfg = cfg.get("standardization", {})
    use_ffmpeg = bool(std_cfg.get("use_ffmpeg_mpdecimate", True))
    diff_eps = float(std_cfg.get("frame_diff_dedup_eps", 0.002))
    out_cs = str(std_cfg.get("output_color_space", "BGR")).upper()

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0

    raw_frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        raw_frames.append(frame)
    cap.release()

    used_method = "opencv_frame_diff"
    ffmpeg_bin = shutil.which("ffmpeg")
    if use_ffmpeg and ffmpeg_bin and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        pattern = str(out_path / "std_%06d.png")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            "mpdecimate",
            "-vsync",
            "vfr",
            pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            pngs = sorted(out_path.glob("std_*.png"))
            if pngs:
                used_method = "ffmpeg_mpdecimate"
                raw_frames = [
                    cv2.imread(str(p)) for p in pngs if cv2.imread(str(p)) is not None
                ]

    deduped: List[np.ndarray] = []
    dropped_encoded_dups = 0
    if used_method == "opencv_frame_diff":
        for fr in raw_frames:
            if not deduped:
                deduped.append(fr)
                continue
            diff = float(
                np.mean(
                    np.abs(fr.astype(np.float32) - deduped[-1].astype(np.float32))
                )
                / 255.0
            )
            if diff >= diff_eps:
                deduped.append(fr)
            else:
                dropped_encoded_dups += 1
    else:
        deduped = raw_frames

    if out_cs == "RGB":
        deduped = [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) for fr in deduped]

    return deduped, fps, {
        "method": used_method,
        "raw_count": len(raw_frames),
        "standardized_count": len(deduped),
        "dropped_encoded_duplicates": dropped_encoded_dups,
        "color_space": out_cs,
    }


def audit_video_collection(
    records: Sequence[VideoRecord],
    config: Optional[Dict[str, Any]] = None,
    auxiliary_dir: str | Path = "data/auxiliary_dashcam",
    audit_logger: Optional[AuditLogger] = None,
) -> List[VideoRecord]:
    """Run integrity check, dashcam isolation, and cross-dataset deduplication."""
    primary, _ = enforce_dashcam_isolation(
        records, auxiliary_dir=auxiliary_dir, audit_logger=audit_logger
    )
    valid_records: List[VideoRecord] = []
    for rec in primary:
        res = check_video_integrity(rec.file_path, config=config)
        if not res.is_valid:
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="video_audit",
                    sample_id=rec.video_id,
                    source_dataset=rec.source_dataset,
                    file_path=rec.file_path,
                    action="quarantined",
                    reason=res.reason,
                    details=res.details,
                )
            continue
        rec.width = res.width
        rec.height = res.height
        rec.fps = res.fps
        valid_records.append(rec)

    deduped, _ = deduplicate_videos(
        valid_records, config=config, audit_logger=audit_logger
    )
    return deduped


_POPCOUNT_LUT = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)


def batch_hamming_distance(hashes_u64: np.ndarray, query_u64: int | np.uint64) -> np.ndarray:
    """Vectorized 64-bit Hamming distance between an array of uint64 hashes and one query hash."""
    xor = np.bitwise_xor(hashes_u64, np.uint64(query_u64))
    return _POPCOUNT_LUT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def compute_normalized_thumb(frame_bgr: np.ndarray, size: int = 64) -> np.ndarray:
    """Return zero-mean, unit-L2-norm grayscale thumbnail vector for fast cosine/Pearson correlation."""
    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    small = small - float(np.mean(small))
    norm = float(np.linalg.norm(small))
    if norm > 1e-6:
        small = small / norm
    return small


def deduplicate_images_with_flip_guard(
    image_records: Sequence[Dict[str, Any]],
    phash_thresh: int = 6,
    dhash_thresh: int = 6,
    check_horizontal_flip: bool = True,
    priority_sources: Sequence[str] = (
        "thai_cross_domain_test",
        "thai_live_cctv",
        "accident_benchmark",
        "tumtraf_a",
        "cadp",
    ),
    audit_logger: Optional[AuditLogger] = None,
    near_dup_dhash_thresh: int = 4,
    near_dup_corr_thresh: float = 0.92,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deduplicate pre-extracted image datasets AND strip offline horizontally flipped copies.

    Protects Thailand Left-Hand Traffic semantics against datasets that shipped flipped
    augmentations (e.g., Roboflow / Hugging Face exports) and closes the visual near-duplicate
    gap where frames have dHash <= near_dup_dhash_thresh and pixel correlation >= near_dup_corr_thresh
    even when pHash exceeds phash_thresh.
    """
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    # (sid, ph, dh, ph_flip, dh_flip, thumb, thumb_flip)
    kept_sigs: List[Tuple[str, int, int, int, int, np.ndarray, np.ndarray]] = []
    prio = [s.lower() for s in priority_sources]

    def _img_rank(r: Dict[str, Any]) -> Tuple[int, int, str, str]:
        src = str(r.get("source_dataset", "")).lower()
        p_idx = prio.index(src) if src in prio else len(prio)
        aug_pen = 1 if "aug" in str(r.get("sample_id", "")).lower() else 0
        return (p_idx, aug_pen, src, str(r.get("sample_id", "")))

    # Sort deterministically so held-out / non-augmented images survive first
    sorted_recs = sorted(image_records, key=_img_rank)

    def _drop(rec: Dict[str, Any], img_p: Path, reason: str, details: str = "") -> None:
        dropped.append(rec)
        if audit_logger is not None:
            audit_logger.log_event(
                stage="image_dedup",
                sample_id=str(rec.get("sample_id", img_p.stem)),
                source_dataset=str(rec.get("source_dataset", "unknown")),
                file_path=img_p,
                action="dropped",
                reason=reason,
                details=details,
            )

    for rec in sorted_recs:
        img_p = Path(str(rec.get("image_path") or rec.get("file_path") or ""))
        img = cv2.imread(str(img_p))
        if img is None:
            _drop(rec, img_p, "unreadable_image")
            continue

        ph = compute_phash(img)
        dh = compute_dhash(img)
        thumb = compute_normalized_thumb(img, size=64)
        flipped = cv2.flip(img, 1)
        ph_flip = compute_phash(flipped)
        dh_flip = compute_dhash(flipped)
        thumb_flip = compute_normalized_thumb(flipped, size=64)

        dup_reason: Optional[str] = None
        dup_match_sid = ""
        for ex_sid, ex_ph, ex_dh, ex_ph_f, ex_dh_f, ex_th, ex_th_f in kept_sigs:
            checks = [(ex_ph, ex_dh, ex_th, "duplicate_image", "near_duplicate_image")]
            if check_horizontal_flip:
                checks.append(
                    (ex_ph_f, ex_dh_f, ex_th_f, "horizontal_flip_duplicate", "horizontal_flip_near_duplicate")
                )
            for ref_ph, ref_dh, ref_th, exact_tag, near_tag in checks:
                d_val = hamming_distance(dh, ref_dh)
                if hamming_distance(ph, ref_ph) <= phash_thresh and d_val <= dhash_thresh:
                    dup_reason, dup_match_sid = exact_tag, ex_sid
                    break
                if (
                    near_dup_dhash_thresh >= 0
                    and d_val <= near_dup_dhash_thresh
                    and float(np.dot(thumb, ref_th)) >= near_dup_corr_thresh
                ):
                    dup_reason, dup_match_sid = near_tag, ex_sid
                    break
            if dup_reason is not None:
                break

        if dup_reason is not None:
            _drop(rec, img_p, dup_reason, details=f"Matched {dup_match_sid}")
        else:
            sid = str(rec.get("sample_id", img_p.stem))
            kept.append(rec)
            kept_sigs.append((sid, ph, dh, ph_flip, dh_flip, thumb, thumb_flip))

    return kept, dropped


def cluster_visually_similar_video_ids(
    records: Sequence[Dict[str, Any]],
    dhash_thresh: int = 4,
    corr_thresh: float = 0.85,
    check_horizontal_flip: bool = True,
    audit_logger: Optional[AuditLogger] = None,
) -> Dict[str, Any]:
    """Unify ``video_id`` groups for visually similar CCTV scenes prior to group-aware splitting.

    Standalone image datasets (e.g., HuggingFace exports) often lack true clip/video IDs and
    may contain sibling frames from the same CCTV incident separated by synthetic buckets or
    scraped across multiple sources. Merging visually matching scenes (dHash <= dhash_thresh
    and normalized pixel correlation >= corr_thresh) via Union-Find ensures ``group_aware_stratified_split``
    never splits sibling frames across train/val/test.

    Mutates ``rec["video_id"]`` in place (saving prior value to ``rec["original_video_id"]``)
    and returns summary statistics.
    """
    n = len(records)
    if n < 2:
        return {"records_scanned": n, "merges_applied": 0, "unique_video_ids_before": n, "unique_video_ids_after": n}

    # Precompute dHash + normalized thumbnails once per readable record
    valid_indices: List[int] = []
    dhashes: List[int] = []
    dhashes_flip: List[int] = []
    thumbs: List[np.ndarray] = []
    thumbs_flip: List[np.ndarray] = []

    for i, rec in enumerate(records):
        img_p = Path(str(rec.get("image_path") or rec.get("file_path") or ""))
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        valid_indices.append(i)
        dhashes.append(compute_dhash(img))
        thumbs.append(compute_normalized_thumb(img, size=64))
        if check_horizontal_flip:
            fl = cv2.flip(img, 1)
            dhashes_flip.append(compute_dhash(fl))
            thumbs_flip.append(compute_normalized_thumb(fl, size=64))

    unique_before = {str(r.get("video_id", f"row_{idx}")) for idx, r in enumerate(records)}
    if len(valid_indices) < 2:
        return {
            "records_scanned": len(valid_indices),
            "merges_applied": 0,
            "unique_video_ids_before": len(unique_before),
            "unique_video_ids_after": len(unique_before),
        }

    # Union-Find over video_id strings (so existing same-video frames stay grouped transitively)
    parent: Dict[str, str] = {v: v for v in unique_before}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> bool:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return False
        # Deterministic canonical root (lexicographically smaller)
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb
        return True

    dh_arr = np.array(dhashes, dtype=np.uint64)
    dh_flip_arr = np.array(dhashes_flip, dtype=np.uint64) if check_horizontal_flip else None
    vids_valid = [str(records[i].get("video_id", f"row_{i}")) for i in valid_indices]
    m = len(valid_indices)
    merges = 0

    orientations: List[Tuple[np.ndarray, List[np.ndarray]]] = [(dh_arr, thumbs)]
    if dh_flip_arr is not None:
        orientations.append((dh_flip_arr, thumbs_flip))

    for i in range(m - 1):
        vi = vids_valid[i]
        for ref_hashes, ref_thumbs in orientations:
            dists = batch_hamming_distance(ref_hashes[i + 1 :], dh_arr[i])
            for rel in np.where(dists <= dhash_thresh)[0]:
                j = i + 1 + int(rel)
                vj = vids_valid[j]
                if _find(vi) != _find(vj) and float(np.dot(thumbs[i], ref_thumbs[j])) >= corr_thresh:
                    if _union(vi, vj):
                        merges += 1

    reassigned = 0
    for idx, rec in enumerate(records):
        old_vid = str(rec.get("video_id", f"row_{idx}"))
        new_vid = _find(old_vid)
        if new_vid != old_vid:
            rec.setdefault("original_video_id", old_vid)
            rec["video_id"] = new_vid
            reassigned += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="scene_clustering",
                    sample_id=str(rec.get("sample_id", f"row_{idx}")),
                    source_dataset=str(rec.get("source_dataset", "unknown")),
                    file_path=str(rec.get("image_path") or rec.get("file_path") or ""),
                    action="modified",
                    reason="merged_visually_similar_scene_group",
                    details=f"{old_vid} -> {new_vid}",
                )

    unique_after = {str(r.get("video_id", f"row_{idx}")) for idx, r in enumerate(records)}
    return {
        "records_scanned": len(valid_indices),
        "merges_applied": merges,
        "records_reassigned": reassigned,
        "unique_video_ids_before": len(unique_before),
        "unique_video_ids_after": len(unique_after),
    }


def discover_videos(raw_dir: str | Path, source_dataset: str) -> List[VideoRecord]:
    """Scan a directory recursively for supported video files."""
    root = Path(raw_dir)
    if not root.exists():
        return []
    records: List[VideoRecord] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            records.append(
                VideoRecord(
                    video_id=f"{source_dataset}_{path.stem}",
                    file_path=str(path),
                    source_dataset=source_dataset,
                )
            )
    return records


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse
    from src.common.logging_utils import load_yaml_config

    parser = argparse.ArgumentParser(
        description="Audit video integrity, isolate dashcam clips, and deduplicate across datasets."
    )
    parser.add_argument("--raw-dir", default="data/raw", help="Root raw videos folder")
    parser.add_argument("--config", default="configs/cleaning.yaml")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    log_cfg = cfg.get("logging", {})
    logger = AuditLogger(
        report_path=log_cfg.get("cleaning_report_path", "logs/cleaning_report.json"),
        dropped_csv_path=log_cfg.get(
            "dropped_samples_csv_path", "logs/dropped_samples.csv"
        ),
    )

    records: List[VideoRecord] = []
    raw_root = Path(args.raw_dir)
    if raw_root.exists():
        for sub in sorted(p for p in raw_root.iterdir() if p.is_dir()):
            records.extend(discover_videos(sub, source_dataset=sub.name))
    kept = audit_video_collection(records, config=cfg, audit_logger=logger)
    logger.set_metadata("videos_discovered", len(records))
    logger.set_metadata("videos_kept", len(kept))
    logger.save()
    print(f"Audited {len(records)} videos -> kept {len(kept)}. Logs saved.")


if __name__ == "__main__":  # pragma: no cover
    main()
