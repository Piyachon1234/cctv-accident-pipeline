"""Frame-level cleaning, KFEAVI keyframe selection, visual quality & lighting tagging,
occlusion filtering, Thai privacy blurring, and static ROI masking.

Reference: Technical Specification Section 3.2
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.stats import beta

from src.common.logging_utils import AuditLogger
from src.common.security import safe_join, validate_camera_id


@dataclass
class FrameQualityResult:
    """Visual quality metrics for a single video frame."""

    is_valid: bool
    blur_score: float
    mean_brightness: float
    std_brightness: float
    reason: str = "ok"


def compute_l1_frame_diffs(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Compute normalized frame-to-frame L1 difference D_t = ||I_t - I_{t-1}||_1 / (HWC*255)."""
    if len(frames) < 2:
        return np.array([], dtype=np.float64)
    diffs = np.zeros(len(frames) - 1, dtype=np.float64)
    prev = frames[0].astype(np.float32)
    for idx in range(1, len(frames)):
        curr = frames[idx].astype(np.float32)
        if curr.shape != prev.shape:
            curr = cv2.resize(
                curr, (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_AREA
            )
        diffs[idx - 1] = float(np.mean(np.abs(curr - prev)) / 255.0)
        prev = curr
    return diffs


def fit_beta_threshold(
    diffs: np.ndarray,
    quantile: float = 0.70,
    min_samples: int = 5,
) -> Tuple[float, Tuple[float, float]]:
    """Fit a Beta(alpha, beta) distribution to L1 differences and return quantile threshold."""
    if diffs.size == 0:
        return 0.0, (1.0, 1.0)

    positive = diffs[diffs > 1e-6]
    if positive.size == 0:
        return 1e-6, (1.0, 1.0)

    clamped = np.clip(positive, 1e-5, 1.0 - 1e-5)
    if clamped.size < min_samples or float(np.std(clamped)) < 1e-6:
        return float(np.quantile(clamped, quantile)), (1.0, 1.0)

    try:
        alpha_hat, beta_hat, _, _ = beta.fit(clamped, floc=0.0, fscale=1.0)
        if not (np.isfinite(alpha_hat) and np.isfinite(beta_hat)) or alpha_hat <= 0 or beta_hat <= 0:
            raise ValueError("Invalid beta parameters")
        tau = float(beta.ppf(quantile, alpha_hat, beta_hat))
        if not np.isfinite(tau):
            raise ValueError("Non-finite Beta PPF")
        return tau, (float(alpha_hat), float(beta_hat))
    except Exception:
        return float(np.quantile(clamped, quantile)), (1.0, 1.0)


def kfeavi_select_keyframes(
    frames: Sequence[np.ndarray],
    fps: float = 30.0,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select keyframes via KFEAVI Beta-distribution thresholding + controlled FPS throttling."""
    n = len(frames)
    if n == 0:
        return [], {"selected": 0, "total": 0, "tau": 0.0}
    if n == 1:
        return [0], {"selected": 1, "total": 1, "tau": 0.0}

    cfg = (config or {}).get("frame_extraction", config or {})
    kf_cfg = cfg.get("kfeavi", {})
    enabled = bool(kf_cfg.get("enabled", True))
    quantile = float(kf_cfg.get("beta_quantile", 0.70))
    min_fps = max(0.5, float(kf_cfg.get("min_fps", 5.0)))
    max_fps = max(min_fps, float(kf_cfg.get("max_fps", 10.0)))
    min_samples = int(kf_cfg.get("min_samples_for_beta", 5))
    filter_shake = bool(kf_cfg.get("filter_global_camera_shake", True))
    max_shake_spike = float(kf_cfg.get("max_global_l1_spike", 0.45))

    fps_safe = fps if fps > 0 else 30.0
    min_step_frames = max(1, int(round(fps_safe / max_fps)))
    max_step_frames = max(min_step_frames, int(round(fps_safe / min_fps)))

    if not enabled:
        indices = list(range(0, n, min_step_frames))
        return indices, {"selected": len(indices), "total": n, "tau": 0.0, "mode": "uniform"}

    diffs = compute_l1_frame_diffs(frames)
    valid_diffs = diffs[diffs <= max_shake_spike] if filter_shake else diffs
    tau, (alpha_hat, beta_hat) = fit_beta_threshold(
        valid_diffs if valid_diffs.size > 0 else diffs,
        quantile=quantile,
        min_samples=min_samples,
    )

    selected: List[int] = [0]
    last_kept = 0
    shake_skipped = 0

    for idx in range(1, n):
        d_val = float(diffs[idx - 1])
        gap = idx - last_kept

        if filter_shake and d_val > max_shake_spike and gap < max_step_frames:
            shake_skipped += 1
            continue

        if gap < min_step_frames:
            continue

        if d_val >= tau or gap >= max_step_frames:
            selected.append(idx)
            last_kept = idx

    return selected, {
        "mode": "kfeavi_beta",
        "total": n,
        "selected": len(selected),
        "tau": float(tau),
        "beta_alpha": alpha_hat,
        "beta_beta": beta_hat,
        "shake_skipped": shake_skipped,
        "min_step_frames": min_step_frames,
        "max_step_frames": max_step_frames,
    }


class StreamingKFEAVIFilter:
    """Online sliding-window KFEAVI + FPS throttle for real-time CCTV inference."""

    def __init__(
        self,
        beta_quantile: float = 0.70,
        min_fps: float = 5.0,
        max_fps: float = 10.0,
        window_size: int = 60,
        max_global_l1_spike: float = 0.45,
        enabled: bool = True,
    ) -> None:
        self.beta_quantile = beta_quantile
        self.min_dt = 1.0 / max(min_fps, 0.5)  # max gap before forced keyframe
        self.max_dt = 1.0 / max(max_fps, min_fps)  # min gap between processed frames
        self.window_size = window_size
        self.max_global_l1_spike = max_global_l1_spike
        self.enabled = enabled
        self._prev_frame: Optional[np.ndarray] = None
        self._last_kept_ts: Optional[float] = None
        self._diff_window: List[float] = []

    def reset(self) -> None:
        self._prev_frame = None
        self._last_kept_ts = None
        self._diff_window.clear()

    def should_process(self, frame_bgr: np.ndarray, timestamp_sec: float) -> Tuple[bool, float]:
        """Return (keep_frame, l1_diff) under online KFEAVI and FPS bounds."""
        if not self.enabled or self._prev_frame is None or self._last_kept_ts is None:
            self._prev_frame = frame_bgr.astype(np.float32)
            self._last_kept_ts = float(timestamp_sec)
            return True, 1.0

        curr = frame_bgr.astype(np.float32)
        if curr.shape != self._prev_frame.shape:
            curr = cv2.resize(
                curr,
                (self._prev_frame.shape[1], self._prev_frame.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
        l1_diff = float(np.mean(np.abs(curr - self._prev_frame)) / 255.0)
        self._prev_frame = curr

        dt = float(timestamp_sec) - self._last_kept_ts
        if dt < self.max_dt - 1e-6:
            return False, l1_diff

        if l1_diff <= self.max_global_l1_spike:
            self._diff_window.append(l1_diff)
            if len(self._diff_window) > self.window_size:
                self._diff_window.pop(0)

        tau, _ = fit_beta_threshold(
            np.asarray(self._diff_window, dtype=np.float64),
            quantile=self.beta_quantile,
            min_samples=5,
        )

        if dt >= self.min_dt - 1e-6 or (
            l1_diff >= tau and l1_diff <= self.max_global_l1_spike
        ):
            self._last_kept_ts = float(timestamp_sec)
            return True, l1_diff

        return False, l1_diff


def assess_visual_quality(
    frame_bgr: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> FrameQualityResult:
    """Evaluate Laplacian sharpness, black/white corruption, and pixel integrity."""
    if frame_bgr is None or frame_bgr.size == 0 or not np.isfinite(frame_bgr).all():
        return FrameQualityResult(
            is_valid=False,
            blur_score=0.0,
            mean_brightness=0.0,
            std_brightness=0.0,
            reason="corrupt_or_empty_frame",
        )

    cfg = (config or {}).get("frame_extraction", config or {})
    vq_cfg = cfg.get("visual_quality", {})
    blur_thresh = float(vq_cfg.get("laplacian_blur_threshold", 50.0))
    min_bright = float(vq_cfg.get("min_brightness", 10.0))
    max_bright = float(vq_cfg.get("max_brightness", 245.0))
    min_std = float(vq_cfg.get("min_pixel_std", 4.0))

    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    mean_b = float(np.mean(gray))
    std_b = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if mean_b < min_bright:
        return FrameQualityResult(
            is_valid=False,
            blur_score=blur_score,
            mean_brightness=mean_b,
            std_brightness=std_b,
            reason="all_black_frame",
        )
    if mean_b > max_bright:
        return FrameQualityResult(
            is_valid=False,
            blur_score=blur_score,
            mean_brightness=mean_b,
            std_brightness=std_b,
            reason="all_white_overexposed_frame",
        )
    if std_b < min_std:
        return FrameQualityResult(
            is_valid=False,
            blur_score=blur_score,
            mean_brightness=mean_b,
            std_brightness=std_b,
            reason="flat_corrupt_frame",
        )
    if blur_score < blur_thresh:
        return FrameQualityResult(
            is_valid=False,
            blur_score=blur_score,
            mean_brightness=mean_b,
            std_brightness=std_b,
            reason="severe_motion_blur",
        )

    return FrameQualityResult(
        is_valid=True,
        blur_score=blur_score,
        mean_brightness=mean_b,
        std_brightness=std_b,
        reason="ok",
    )


def tag_lighting_weather(
    frame_bgr: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """Tag frame lighting/weather condition: 'day', 'night', or 'rain_glare'."""
    cfg = (config or {}).get("frame_extraction", config or {})
    lw_cfg = cfg.get("lighting_weather", {})
    night_v_thresh = float(lw_cfg.get("night_v_mean_threshold", 65.0))
    night_dark_ratio_thresh = float(lw_cfg.get("night_dark_ratio_threshold", 0.65))
    glare_ratio_thresh = float(lw_cfg.get("rain_glare_bright_ratio_threshold", 0.045))
    glare_sat_thresh = float(lw_cfg.get("rain_glare_sat_threshold", 45.0))

    if frame_bgr.ndim == 2:
        bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = frame_bgr

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    v_mean = float(np.mean(v))
    dark_ratio = float(np.mean(v < 50))

    h = v.shape[0]
    lower_v = v[h // 2 :, :]
    lower_s = s[h // 2 :, :]
    glare_mask = (lower_v > 235) & (lower_s < glare_sat_thresh)
    glare_ratio = float(np.mean(glare_mask))

    is_night = v_mean < night_v_thresh or dark_ratio > night_dark_ratio_thresh
    if glare_ratio >= glare_ratio_thresh and (is_night or float(np.mean(s)) < 65.0):
        return "rain_glare"
    if is_night:
        return "night"
    return "day"


def _bbox_intersection_area(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def evaluate_occlusion_scope(
    accident_boxes_xyxy: Sequence[Sequence[float]],
    occluder_boxes_xyxy: Sequence[Sequence[float]],
    max_occlusion_ratio: float = 0.70,
    explicit_occlusion_ratio: Optional[float] = None,
) -> Tuple[float, bool]:
    """Compute max occlusion ratio of crash impacts by heavy vehicles (buses/trucks)."""
    if explicit_occlusion_ratio is not None:
        ratio = float(np.clip(explicit_occlusion_ratio, 0.0, 1.0))
        return ratio, ratio > max_occlusion_ratio

    if not accident_boxes_xyxy or not occluder_boxes_xyxy:
        return 0.0, False

    max_ratio = 0.0
    for acc_box in accident_boxes_xyxy:
        acc_area = max(
            1e-6, (float(acc_box[2]) - float(acc_box[0])) * (float(acc_box[3]) - float(acc_box[1]))
        )
        covered_area = 0.0
        for occ_box in occluder_boxes_xyxy:
            covered_area += _bbox_intersection_area(acc_box, occ_box)
        ratio = min(1.0, covered_area / acc_area)
        if ratio > max_ratio:
            max_ratio = ratio

    return max_ratio, max_ratio > max_occlusion_ratio


def derive_vehicle_privacy_regions(
    detections_xyxy_cls: Sequence[Tuple[Sequence[float], int]],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """Derive license-plate and occupant/rider-face (x, y, w, h) regions from Stage 1 vehicle boxes.

    Class mapping (Stage 1 6-class):
      * 0 (car) / 2 (heavy_vehicle): lower bumper plate band + upper cabin/windshield face band
        (cabin band added only when box height >= 48 px so tiny distant cars aren't over-blurred).
      * 1 (motorcycle): upper rider head/face region + lower rear license-plate region.
    """
    if img_w <= 0 or img_h <= 0:
        return []

    regions: List[Tuple[int, int, int, int]] = []

    def _add(rx1: float, ry1: float, rx2: float, ry2: float) -> None:
        ix1 = max(0, min(img_w, int(math.floor(rx1))))
        iy1 = max(0, min(img_h, int(math.floor(ry1))))
        ix2 = max(0, min(img_w, int(math.ceil(rx2))))
        iy2 = max(0, min(img_h, int(math.ceil(ry2))))
        if (ix2 - ix1) >= 4 and (iy2 - iy1) >= 4:
            regions.append((ix1, iy1, ix2 - ix1, iy2 - iy1))

    for bbox, cid in detections_xyxy_cls:
        if cid not in (0, 1, 2) or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        bw = x2 - x1
        bh = y2 - y1
        if bw < 8.0 or bh < 8.0:
            continue

        if cid in (0, 2):  # car or heavy_vehicle
            # Front/rear license plate band (lower 35%, centered 70% width)
            _add(x1 + 0.15 * bw, y1 + 0.65 * bh, x2 - 0.15 * bw, y2)
            # Cabin/windshield face band for close/medium vehicles
            if bh >= 48.0:
                _add(x1 + 0.175 * bw, y1 + 0.15 * bh, x2 - 0.175 * bw, y1 + 0.45 * bh)
        elif cid == 1:  # motorcycle
            # Rider head/face region (top 35%, centered 70% width)
            _add(x1 + 0.15 * bw, y1, x2 - 0.15 * bw, y1 + 0.35 * bh)
            # Rear license plate region (bottom 30%, centered 60% width)
            _add(x1 + 0.20 * bw, y1 + 0.70 * bh, x2 - 0.20 * bw, y2)

    return regions


class PrivacySanitizer:
    """Automated face and license-plate Gaussian blurring prior to writing CCTV frames/snapshots."""

    def __init__(
        self,
        blur_kernel_size: int = 31,
        blur_sigma: float = 15.0,
        privacy_blur_sources: Sequence[str] = ("thai_live_cctv", "bma", "doh", "itic"),
        extra_detector_fn: Optional[
            Callable[[np.ndarray], Sequence[Tuple[int, int, int, int]]]
        ] = None,
        face_model_path: Optional[str | Path] = None,
    ) -> None:
        k = max(3, int(blur_kernel_size))
        self.blur_kernel_size = k if k % 2 == 1 else k + 1
        self.blur_sigma = float(blur_sigma)
        self.privacy_blur_sources = {s.lower() for s in privacy_blur_sources}
        self.extra_detector_fn = extra_detector_fn
        self._lock = threading.Lock()

        self._cascades: List[Any] = []
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        if cascade_cls is not None and haar_dir:
            for name in (
                "haarcascade_frontalface_default.xml",
                "haarcascade_profileface.xml",
                "haarcascade_russian_plate_number.xml",
            ):
                p = Path(haar_dir) / name
                if p.exists():
                    clf = cascade_cls(str(p))
                    if not clf.empty():
                        self._cascades.append(clf)

        self._face_detector: Any = None
        if face_model_path is not None:
            model_p = Path(face_model_path)
            if not model_p.is_file():
                raise FileNotFoundError(f"Face detector model not found: {face_model_path}")
            create_yn = getattr(cv2, "FaceDetectorYN_create", None)
            if create_yn is None and hasattr(cv2, "FaceDetectorYN"):
                create_yn = getattr(cv2.FaceDetectorYN, "create", None)
            if create_yn is None:
                raise RuntimeError("OpenCV build does not provide FaceDetectorYN")
            self._face_detector = create_yn(str(model_p), "", (320, 320), 0.6, 0.3, 500)

    @property
    def has_active_detector(self) -> bool:
        """Return True if at least one face/plate detector backend is configured."""
        return bool(
            self._cascades
            or self._face_detector is not None
            or self.extra_detector_fn is not None
        )

    def requires_blur(self, source_dataset: str) -> bool:
        src = source_dataset.lower()
        return any(tag in src for tag in self.privacy_blur_sources)

    def detect_sensitive_regions(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """Detect faces and license plates as (x, y, w, h) regions."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        img_h, img_w = frame_bgr.shape[:2]
        if img_h < 16 or img_w < 16:
            return []

        regions: List[Tuple[int, int, int, int]] = []
        with self._lock:
            if self._cascades:
                gray = (
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    if frame_bgr.ndim == 3
                    else frame_bgr
                )
                for clf in self._cascades:
                    found = clf.detectMultiScale(
                        gray, scaleFactor=1.1, minNeighbors=3, minSize=(16, 16)
                    )
                    if len(found) > 0:
                        for (x, y, w, h) in found:
                            regions.append((int(x), int(y), int(w), int(h)))

            if self._face_detector is not None and frame_bgr.ndim == 3:
                self._face_detector.setInputSize((img_w, img_h))
                _, faces = self._face_detector.detect(frame_bgr)
                if faces is not None:
                    for row in faces:
                        regions.append((int(row[0]), int(row[1]), int(row[2]), int(row[3])))

        if self.extra_detector_fn is not None:
            for (x, y, w, h) in self.extra_detector_fn(frame_bgr):
                regions.append((int(x), int(y), int(w), int(h)))
        return regions

    def sanitize_frame(
        self,
        frame_bgr: np.ndarray,
        source_dataset: str = "thai_live_cctv",
        explicit_regions_xywh: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        force: bool = False,
    ) -> Tuple[np.ndarray, int]:
        """Blur detected/explicit face & plate regions in memory before writing to disk."""
        if not force and not self.requires_blur(source_dataset):
            return frame_bgr, 0

        out = frame_bgr.copy()
        regions = list(self.detect_sensitive_regions(out))
        if explicit_regions_xywh:
            regions.extend((int(x), int(y), int(w), int(h)) for x, y, w, h in explicit_regions_xywh)

        img_h, img_w = out.shape[:2]
        blurred_count = 0
        for (x, y, w, h) in regions:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + max(0, w))
            y2 = min(img_h, y + max(0, h))
            if x2 > x1 and y2 > y1:
                roi = out[y1:y2, x1:x2]
                out[y1:y2, x1:x2] = cv2.GaussianBlur(
                    roi,
                    (self.blur_kernel_size, self.blur_kernel_size),
                    self.blur_sigma,
                )
                blurred_count += 1
        return out, blurred_count


def apply_static_roi_mask(
    frame_bgr: np.ndarray,
    camera_id: str,
    roi_masks_dir: str | Path = "data/cleaned/roi_masks",
    mask_path_override: Optional[str | Path] = None,
) -> Tuple[np.ndarray, bool]:
    """Apply per-camera binary mask roi_masks/<camera_id>.png to zero non-road pixels."""
    if mask_path_override:
        mask_path = Path(mask_path_override)
        if mask_path.suffix.lower() not in (".png", ".bmp", ".jpg", ".jpeg"):
            return frame_bgr, False
    else:
        # camera_id is interpolated into a path: refuse traversal such as "../../etc/x"
        try:
            mask_path = safe_join(roi_masks_dir, f"{validate_camera_id(camera_id)}.png")
        except ValueError as exc:
            logging.getLogger("cctv.cleaning").warning("ROI mask skipped: %s", exc)
            return frame_bgr, False
    if not mask_path.exists():
        return frame_bgr, False

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return frame_bgr, False

    h, w = frame_bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    binary = (mask > 0).astype(np.uint8) * 255
    masked = cv2.bitwise_and(frame_bgr, frame_bgr, mask=binary)
    return masked, True


def extract_clean_frames(
    frames: Sequence[np.ndarray],
    fps: float,
    video_id: str,
    source_dataset: str,
    camera_id: str = "unknown",
    output_dir: Optional[str | Path] = None,
    config: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[AuditLogger] = None,
    privacy_sanitizer: Optional[PrivacySanitizer] = None,
) -> List[Dict[str, Any]]:
    """Run KFEAVI selection, quality filtering, lighting tagging, privacy blur, and ROI mask."""
    cfg = config or {}
    fe_cfg = cfg.get("frame_extraction", cfg)
    roi_cfg = fe_cfg.get("static_roi_mask", {})
    roi_enabled = bool(roi_cfg.get("enabled", True))
    roi_dir = roi_cfg.get("roi_masks_dir", "data/cleaned/roi_masks")

    if privacy_sanitizer is None:
        priv_cfg = fe_cfg.get("privacy_sanitization", {})
        privacy_sanitizer = PrivacySanitizer(
            blur_kernel_size=int(priv_cfg.get("blur_kernel_size", 31)),
            blur_sigma=float(priv_cfg.get("blur_sigma", 15.0)),
            privacy_blur_sources=priv_cfg.get(
                "privacy_blur_sources", ["thai_live_cctv", "bma", "doh", "itic"]
            ),
        )

    selected_indices, kf_stats = kfeavi_select_keyframes(frames, fps=fps, config=cfg)
    if audit_logger is not None:
        audit_logger.increment("frame_extraction", "frames_total", len(frames))
        audit_logger.increment(
            "frame_extraction", "kfeavi_selected", len(selected_indices)
        )

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    kept_frames: List[Dict[str, Any]] = []
    fps_safe = fps if fps > 0 else 30.0

    for idx in selected_indices:
        fr = frames[idx]
        sample_id = f"{video_id}_f{idx:06d}"
        qual = assess_visual_quality(fr, config=cfg)
        if not qual.is_valid:
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="frame_extraction",
                    sample_id=sample_id,
                    source_dataset=source_dataset,
                    file_path=f"{video_id}#frame={idx}",
                    action="dropped",
                    reason=qual.reason,
                    details=(
                        f"blur={qual.blur_score:.2f}, "
                        f"mean={qual.mean_brightness:.1f}, std={qual.std_brightness:.1f}"
                    ),
                )
            continue

        lighting = tag_lighting_weather(fr, config=cfg)
        fr_proc, blur_cnt = privacy_sanitizer.sanitize_frame(
            fr, source_dataset=source_dataset
        )
        if blur_cnt > 0 and audit_logger is not None:
            audit_logger.log_event(
                stage="frame_extraction",
                sample_id=sample_id,
                source_dataset=source_dataset,
                file_path=f"{video_id}#frame={idx}",
                action="modified",
                reason="thai_privacy_blur_applied",
                details=f"blurred_regions={blur_cnt}",
            )

        roi_applied = False
        if roi_enabled:
            fr_proc, roi_applied = apply_static_roi_mask(
                fr_proc, camera_id=camera_id, roi_masks_dir=roi_dir
            )

        saved_path = ""
        if out_path is not None:
            file_path = out_path / f"{sample_id}.jpg"
            cv2.imwrite(str(file_path), fr_proc)
            saved_path = str(file_path)

        kept_frames.append(
            {
                "sample_id": sample_id,
                "video_id": video_id,
                "source_dataset": source_dataset,
                "camera_id": camera_id,
                "frame_idx": idx,
                "timestamp_sec": round(idx / fps_safe, 4),
                "lighting_weather": lighting,
                "blur_score": round(qual.blur_score, 3),
                "roi_masked": roi_applied,
                "privacy_blurred_regions": blur_cnt,
                "kfeavi_tau": kf_stats.get("tau", 0.0),
                "image_path": saved_path,
                "frame_bgr": fr_proc if out_path is None else None,
            }
        )

    return kept_frames


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse
    from src.common.logging_utils import load_yaml_config
    from src.cleaning.video_dedup_audit import standardize_video_frames

    parser = argparse.ArgumentParser(
        description="Extract KFEAVI keyframes with blur check, privacy blur, and ROI mask."
    )
    parser.add_argument("--video", required=True, help="Input video file")
    parser.add_argument("--source", default="thai_live_cctv")
    parser.add_argument("--camera-id", default="bma_intersection_01")
    parser.add_argument("--output-dir", default="data/cleaned/frames")
    parser.add_argument("--config", default="configs/cleaning.yaml")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    frames, fps, _ = standardize_video_frames(args.video, config=cfg)
    results = extract_clean_frames(
        frames=frames,
        fps=fps,
        video_id=Path(args.video).stem,
        source_dataset=args.source,
        camera_id=args.camera_id,
        output_dir=args.output_dir,
        config=cfg,
    )
    print(f"Extracted {len(results)} clean keyframes to {args.output_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()
