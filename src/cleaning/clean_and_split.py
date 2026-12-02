"""Data cleaning, PDPA privacy blur, visual/flip dedup, label validation, and leak-free splitting."""

from __future__ import annotations

import math
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common.config import AuditLogger, STAGE2_CLASS_NAMES

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Video integrity & visual quality
# ---------------------------------------------------------------------------

@dataclass
class VideoIntegrityResult:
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


def check_video_integrity(
    video_path: str | Path,
    min_bytes: int = 1024,
    min_frames: int = 5,
    min_w: int = 160,
    min_h: int = 120,
    use_ffprobe: bool = False,
) -> VideoIntegrityResult:
    """Verify video existence, byte size, optional ffprobe status, and OpenCV decodability."""
    path = Path(video_path)
    size_bytes = width = height = reported = decoded = 0
    fps = 0.0

    def _res(ok: bool, reason: str, details: str = "") -> VideoIntegrityResult:
        return VideoIntegrityResult(
            str(path), ok, size_bytes, width, height, fps, reported, decoded, reason, details
        )

    if not path.exists() or not path.is_file():
        return _res(False, "missing_file")
    size_bytes = path.stat().st_size
    if size_bytes < min_bytes:
        return _res(False, "zero_byte_file" if size_bytes == 0 else "truncated_or_undersized")
    if use_ffprobe:
        try:
            proc = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode != 0:
                return _res(False, "ffprobe_corrupt", proc.stderr.strip()[:160])
        except FileNotFoundError:
            pass

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return _res(False, "opencv_cannot_open")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    while decoded < max(min_frames, 32):
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            break
        decoded += 1
        if decoded == 1 and (height == 0 or width == 0):
            height, width = frame.shape[:2]
    cap.release()

    if decoded == 0:
        return _res(False, "zero_decodable_frames")
    if decoded < min_frames:
        return _res(False, "insufficient_frames", f"{decoded} < {min_frames}")
    if width < min_w or height < min_h:
        return _res(False, "resolution_too_low", f"{width}x{height} < {min_w}x{min_h}")
    return _res(True, "ok")


def assess_visual_quality(
    frame_bgr: np.ndarray,
    blur_thresh: float = 25.0,
    min_mean: float = 12.0,
    max_mean: float = 245.0,
) -> Tuple[bool, str, float, float]:
    """Return (is_valid, reason, laplacian_var, mean_luma)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False, "empty_frame", 0.0, 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_v = float(np.mean(gray))
    if mean_v < min_mean:
        return False, "underexposed_dark", blur, mean_v
    if mean_v > max_mean:
        return False, "overexposed_whiteout", blur, mean_v
    if blur < blur_thresh:
        return False, "excessive_blur", blur, mean_v
    return True, "ok", blur, mean_v


def tag_lighting_condition(frame_bgr: np.ndarray) -> str:
    """Classify frame lighting as 'day', 'night', or 'rain_glare'."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    h = v.shape[0]
    is_night = float(np.mean(v)) < 68.0 or float(np.mean(v < 45)) > 0.55
    glare = float(np.mean((v[h // 2 :] > 235) & (s[h // 2 :] < 45)))
    if glare >= 0.035 and (is_night or float(np.mean(s)) < 65.0):
        return "rain_glare"
    return "night" if is_night else "day"


# ---------------------------------------------------------------------------
# PDPA Privacy Sanitization (Thai CCTV faces & license plates)
# ---------------------------------------------------------------------------

class PrivacySanitizer:
    """In-memory Gaussian blur for faces and lower-vehicle license plate zones (PDPA)."""

    def __init__(
        self,
        blur_kernel_size: int = 31,
        blur_sigma: float = 15.0,
        privacy_blur_sources: Sequence[str] = ("thai_live_cctv", "bma", "doh", "itic"),
    ) -> None:
        k = int(blur_kernel_size)
        self.ksize = k if k % 2 == 1 else k + 1
        self.sigma = float(blur_sigma)
        self.sources = {s.lower() for s in privacy_blur_sources}
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(str(cascade_path)) if cascade_path.exists() else None

    def requires_blur(self, source_dataset: str) -> bool:
        s = source_dataset.lower()
        return any(tok in s for tok in self.sources)

    def _blur_box(self, img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return False
        img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (self.ksize, self.ksize), self.sigma)
        return True

    def sanitize_frame(
        self,
        frame_bgr: np.ndarray,
        source_dataset: str = "",
        vehicle_boxes_xyxy: Optional[Sequence[Sequence[float]]] = None,
        force: bool = False,
    ) -> Tuple[np.ndarray, int]:
        if not force and not self.requires_blur(source_dataset):
            return frame_bgr, 0
        out = frame_bgr.copy()
        blurred = 0
        if self._face_cascade is not None and not self._face_cascade.empty():
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self._face_cascade.detectMultiScale(gray, 1.15, 4, minSize=(18, 18)):
                blurred += int(self._blur_box(out, int(x), int(y), int(x + fw), int(y + fh)))
        for box in vehicle_boxes_xyxy or ():
            bx1, by1, bx2, by2 = (int(v) for v in box[:4])
            bh, bw = max(1, by2 - by1), max(1, bx2 - bx1)
            # Lower center plate strip of vehicle bounding box
            blurred += int(self._blur_box(out, bx1 + int(0.2 * bw), by1 + int(0.68 * bh), bx2 - int(0.2 * bw), by2))
        return out, blurred


# ---------------------------------------------------------------------------
# Perceptual Hashing, Flip-Aware Dedup & Visual Near-Dup Clustering
# ---------------------------------------------------------------------------

def compute_phash(frame_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    dct = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = (low > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def compute_dhash(frame_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = (small[:, 1:] > small[:, :-1]).flatten()
    val = 0
    for b in diff:
        val = (val << 1) | int(b)
    return val


def compute_normalized_thumb(frame_bgr: np.ndarray, size: int = 64) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    vec = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    vec -= float(vec.mean())
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.zeros_like(vec)


def hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def batch_hamming_distance(hashes_u64: np.ndarray, query_u64: int) -> np.ndarray:
    xor = np.bitwise_xor(hashes_u64, np.uint64(query_u64))
    return _POPCOUNT_LUT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def deduplicate_images_with_flip_guard(
    image_records: Sequence[Dict[str, Any]],
    phash_thresh: int = 6,
    dhash_thresh: int = 6,
    near_dup_dhash_thresh: int = 4,
    near_dup_corr_thresh: float = 0.85,
    check_horizontal_flip: bool = True,
    audit_logger: Optional[AuditLogger] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Remove exact, near-duplicate, and horizontally-flipped duplicate images."""
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    sigs: List[Tuple[str, int, int, int, int, np.ndarray, np.ndarray]] = []

    def _drop(rec: Dict[str, Any], img_p: Path, reason: str, details: str = "") -> None:
        dropped.append(rec)
        if audit_logger is not None:
            audit_logger.log_event(
                "image_dedup", str(rec.get("sample_id", img_p.stem)),
                str(rec.get("source_dataset", "unknown")), img_p, "dropped", reason, details,
            )

    for rec in sorted(image_records, key=lambda r: (str(r.get("source_dataset", "")), str(r.get("sample_id", "")))):
        img_p = Path(str(rec.get("image_path") or rec.get("file_path") or ""))
        img = cv2.imread(str(img_p))
        if img is None:
            _drop(rec, img_p, "unreadable_image")
            continue
        ph, dh, th = compute_phash(img), compute_dhash(img), compute_normalized_thumb(img)
        fl = cv2.flip(img, 1)
        ph_f, dh_f, th_f = compute_phash(fl), compute_dhash(fl), compute_normalized_thumb(fl)

        reason: Optional[str] = None
        matched = ""
        for ex_sid, e_ph, e_dh, e_phf, e_dhf, e_th, e_thf in sigs:
            checks = [(e_ph, e_dh, e_th, "duplicate_image", "near_duplicate_image")]
            if check_horizontal_flip:
                checks.append((e_phf, e_dhf, e_thf, "horizontal_flip_duplicate", "horizontal_flip_near_duplicate"))
            for r_ph, r_dh, r_th, tag_ex, tag_near in checks:
                d_val = hamming_distance(dh, r_dh)
                if hamming_distance(ph, r_ph) <= phash_thresh and d_val <= dhash_thresh:
                    reason, matched = tag_ex, ex_sid
                    break
                if near_dup_dhash_thresh >= 0 and d_val <= near_dup_dhash_thresh and float(np.dot(th, r_th)) >= near_dup_corr_thresh:
                    reason, matched = tag_near, ex_sid
                    break
            if reason is not None:
                break

        if reason is not None:
            _drop(rec, img_p, reason, f"Matched {matched}")
        else:
            kept.append(rec)
            sigs.append((str(rec.get("sample_id", img_p.stem)), ph, dh, ph_f, dh_f, th, th_f))
    return kept, dropped


def cluster_visually_similar_video_ids(
    records: Sequence[Dict[str, Any]],
    dhash_thresh: int = 4,
    corr_thresh: float = 0.85,
    check_horizontal_flip: bool = True,
) -> Dict[str, Any]:
    """Union-Find merge video_id of visually near-duplicate images (normal + flip) to prevent cross-split leakage."""
    n = len(records)
    if n < 2:
        return {"records_checked": n, "pairs_linked": 0, "video_ids_merged": 0}

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Pre-merge identical video_ids
    vid_first: Dict[str, int] = {}
    for idx, rec in enumerate(records):
        vid = str(rec.get("video_id", rec.get("sample_id", f"s_{idx}")))
        if vid in vid_first:
            _union(vid_first[vid], idx)
        else:
            vid_first[vid] = idx

    valid_idx: List[int] = []
    dhashes: List[int] = []
    dhashes_flip: List[int] = []
    thumbs: List[np.ndarray] = []
    thumbs_flip: List[np.ndarray] = []

    for idx, rec in enumerate(records):
        img = cv2.imread(str(rec.get("image_path") or rec.get("file_path") or ""))
        if img is None:
            continue
        valid_idx.append(idx)
        dhashes.append(compute_dhash(img))
        thumbs.append(compute_normalized_thumb(img))
        if check_horizontal_flip:
            fl = cv2.flip(img, 1)
            dhashes_flip.append(compute_dhash(fl))
            thumbs_flip.append(compute_normalized_thumb(fl))

    m = len(valid_idx)
    if m < 2:
        return {"records_checked": m, "pairs_linked": 0, "video_ids_merged": 0}

    dh_arr = np.array(dhashes, dtype=np.uint64)
    th_mat = np.stack(thumbs, axis=0)
    orientations = [(dh_arr, th_mat)]
    if check_horizontal_flip:
        orientations.append((np.array(dhashes_flip, dtype=np.uint64), np.stack(thumbs_flip, axis=0)))

    pairs_linked = 0
    for i in range(m - 1):
        rec_i = valid_idx[i]
        th_i = th_mat[i]
        for ref_dh, ref_th in orientations:
            dists = batch_hamming_distance(ref_dh[i + 1 :], int(dh_arr[i]))
            for rel_j in np.where(dists <= dhash_thresh)[0]:
                j = i + 1 + int(rel_j)
                if _find(rec_i) != _find(valid_idx[j]) and float(np.dot(th_i, ref_th[j])) >= corr_thresh:
                    _union(rec_i, valid_idx[j])
                    pairs_linked += 1

    clusters: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        clusters[_find(idx)].append(idx)

    merged_vids = 0
    for idxs in clusters.values():
        vids = sorted({str(records[i].get("video_id", f"s_{i}")) for i in idxs})
        if len(vids) > 1:
            merged_vids += len(vids) - 1
            canon = vids[0]
            for i in idxs:
                records[i]["original_video_id"] = records[i].get("video_id", canon)
                records[i]["video_id"] = canon
    return {"records_checked": m, "pairs_linked": pairs_linked, "video_ids_merged": merged_vids}


# ---------------------------------------------------------------------------
# YOLO Box Validation & Leak-Free Group-Aware Splitting
# ---------------------------------------------------------------------------

@dataclass
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_xyxy(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        bw, bh = self.width * img_w, self.height * img_h
        cx, cy = self.x_center * img_w, self.y_center * img_h
        return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0.0, (float(box_a[2]) - float(box_a[0])) * (float(box_a[3]) - float(box_a[1])))
    area_b = max(0.0, (float(box_b[2]) - float(box_b[0])) * (float(box_b[3]) - float(box_b[1])))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def validate_yolo_label_file(
    label_path: str | Path,
    img_width: int,
    img_height: int,
    single_cls: bool = False,
    min_area_px: float = 64.0,
    dup_iou_thresh: float = 0.95,
    write_back: bool = False,
) -> Tuple[List[YoloBox], Dict[str, int]]:
    """Validate YOLO labels: schema, class range, finiteness, clip-to-[0,1], micro-noise, IoU dedup."""
    path = Path(label_path)
    valid_cls = {0} if single_cls else {0, 1, 2, 3, 4, 5}
    stats = {"total": 0, "kept": 0, "rejected": 0, "clipped": 0, "removed_duplicates": 0}
    if not path.exists():
        return [], stats

    parsed: List[YoloBox] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        stats["total"] += 1
        if len(parts) != 5:
            stats["rejected"] += 1
            continue
        try:
            cf = float(parts[0])
            if not math.isfinite(cf) or not cf.is_integer():
                raise ValueError
            cid = int(cf)
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            stats["rejected"] += 1
            continue
        if cid not in valid_cls or not all(math.isfinite(v) for v in (xc, yc, w, h)) or w <= 0 or h <= 0:
            stats["rejected"] += 1
            continue
        x1, y1, x2, y2 = xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0
        if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
            w, h = x2 - x1, y2 - y1
            if w <= 1e-6 or h <= 1e-6:
                stats["rejected"] += 1
                continue
            xc, yc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            stats["clipped"] += 1
        if (w * img_width) * (h * img_height) < min_area_px:
            stats["rejected"] += 1
            continue
        parsed.append(YoloBox(cid, xc, yc, w, h))

    deduped: List[YoloBox] = []
    for box in parsed:
        b_xy = box.to_xyxy(img_width, img_height)
        if any(e.class_id == box.class_id and compute_iou_xyxy(b_xy, e.to_xyxy(img_width, img_height)) > dup_iou_thresh for e in deduped):
            stats["removed_duplicates"] += 1
            continue
        deduped.append(box)
    stats["kept"] = len(deduped)

    if write_back:
        txt = "\n".join(b.to_yolo_line() for b in deduped)
        path.write_text(txt + ("\n" if txt else ""), encoding="utf-8")
    return deduped, stats


def leak_free_group_split(
    records: Sequence[Dict[str, Any]],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Stratified group split by video_id: synthetic strictly train-only, zero group overlap."""
    rng = np.random.default_rng(seed)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("is_synthetic", False):
            r = dict(rec)
            r["split"] = "train"
            splits["train"].append(r)
        else:
            groups[str(rec.get("video_id", rec.get("sample_id", "unknown")))].append(rec)

    # Sort groups by dominant class (rarest first) so minority classes balance cleanly across splits
    cls_priority = {c: i for i, c in enumerate(reversed(STAGE2_CLASS_NAMES))}
    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: (
        min(cls_priority.get(str(r.get("accident_class", "0_normal_traffic")), 99) for r in kv[1]),
        -len(kv[1]),
    ))

    total_real = sum(len(v) for v in groups.values())
    targets = {"train": total_real * ratios[0], "val": total_real * ratios[1], "test": total_real * ratios[2]}
    cls_totals = Counter(str(r.get("accident_class", "0_normal_traffic")) for v in groups.values() for r in v)
    split_cls: Dict[str, Counter] = {s: Counter() for s in splits}
    split_sizes = {s: 0 for s in splits}

    for _, grp_recs in items:
        g_cls = Counter(str(r.get("accident_class", "0_normal_traffic")) for r in grp_recs)
        best_split = min(
            ("train", "val", "test"),
            key=lambda s: (
                sum(
                    ((split_cls[s][c] + cnt) / max(1.0, cls_totals[c] * r_ratio) - 1.0) ** 2
                    for c, cnt in g_cls.items()
                    for r_ratio in [ratios[("train", "val", "test").index(s)]]
                )
                + 0.5 * ((split_sizes[s] + len(grp_recs)) / max(1.0, targets[s]) - 1.0) ** 2
            ),
        )
        for r in grp_recs:
            rc = dict(r)
            rc["split"] = best_split
            splits[best_split].append(rc)
        split_cls[best_split].update(g_cls)
        split_sizes[best_split] += len(grp_recs)

    return splits
