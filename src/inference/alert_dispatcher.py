"""Debounced, hardened JSON alert dispatcher.

Features
* spatial + class cooldown debouncing (robust to stream-clock restarts)
* annotated snapshot + optional ring-buffer evidence clip (owner-only file permissions)
* JSONL audit log (thread-safe) with ``alert_id``, ``severity`` and ``schema_version``
* webhook delivery on a bounded background queue with retries, jittered backoff,
  HMAC-SHA256 signature + timestamp (replay protection), HTTPS / SSRF validation,
  redirects disabled, local paths redacted, dead-letter file and ``replay_dead_letter``
* pluggable secondary ``notifiers`` (SMS / LINE / e-mail bridges, ...) that always run, so one
  failing channel never silences an alert
* escalation: repeated delivery failures raise a ``system_health`` event
* ``dispatch_system_event`` for operational alerts (stalled stream, model errors, ...)

Reference: Technical Specification Section 6 (Step 5)
"""

from __future__ import annotations

import json
import logging
import os
import queue
import random
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.frame_extractor import PrivacySanitizer
from src.common.security import (
    ALERT_ID_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    harden_path,
    redact_paths,
    sign_payload,
    validate_camera_id,
    validate_webhook_url,
)

logger = logging.getLogger("cctv.alerts")

SCHEMA_VERSION = 1
SEVERITY_CRITICAL_CONF = 0.90
SEVERITY_HIGH_CONF = 0.75
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_STOP = object()


def severity_for(confidence: float) -> str:
    """Map Stage 2 confidence to an alert severity label."""
    if confidence >= SEVERITY_CRITICAL_CONF:
        return "critical"
    if confidence >= SEVERITY_HIGH_CONF:
        return "high"
    return "medium"


class AlertDispatcher:
    """Handles cooldown debouncing, evidence artifacts, JSONL logging, and webhooks."""

    def __init__(
        self,
        alerts_log_path: str | Path = "logs/alerts.jsonl",
        snapshots_dir: str | Path = "logs/alert_snapshots",
        dead_letter_path: str | Path = "logs/alerts_dead_letter.jsonl",
        cooldown_seconds: float = 30.0,
        spatial_grid_size: int = 4,
        webhook_url: Optional[str] = None,
        webhook_timeout: float = 3.0,
        webhook_retries: int = 2,
        ring_buffer_frames: int = 30,
        webhook_secret: Optional[str] = None,
        allow_insecure_webhook: bool = False,
        allow_private_webhook: bool = False,
        redact_webhook_paths: bool = True,
        queue_size: int = 256,
        notifiers: Optional[Sequence[Callable[[Dict[str, Any]], None]]] = None,
        system_events_log_path: str | Path = "logs/system_events.jsonl",
        system_event_cooldown_seconds: float = 300.0,
        failure_escalation_threshold: int = 3,
        privacy_blur: bool = True,
        privacy_sanitizer: Optional[PrivacySanitizer] = None,
    ) -> None:
        self.alerts_log_path = Path(alerts_log_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.dead_letter_path = Path(dead_letter_path)
        self.system_events_log_path = Path(system_events_log_path)
        self.cooldown_seconds = float(cooldown_seconds)
        self.spatial_grid_size = max(1, int(spatial_grid_size))
        self.webhook_timeout = float(webhook_timeout)
        self.webhook_retries = max(0, int(webhook_retries))
        self.redact_webhook_paths = bool(redact_webhook_paths)
        self.system_event_cooldown_seconds = float(system_event_cooldown_seconds)
        self.failure_escalation_threshold = max(1, int(failure_escalation_threshold))
        self.notifiers: List[Callable[[Dict[str, Any]], None]] = list(notifiers or [])
        self.privacy_blur = bool(privacy_blur)
        self._privacy_sanitizer: Optional[PrivacySanitizer] = privacy_sanitizer
        self._privacy_lock = threading.Lock()
        self._warned_no_privacy_detector = False

        self.webhook_secret = webhook_secret or os.environ.get("ALERT_WEBHOOK_SECRET") or None
        self.webhook_url: Optional[str] = None
        if webhook_url:
            self.webhook_url = validate_webhook_url(
                webhook_url,
                allow_insecure=allow_insecure_webhook,
                allow_private_network=allow_private_webhook,
            )
            if not self.webhook_secret:
                logger.warning(
                    "Webhook configured WITHOUT a signing secret: receivers cannot authenticate alerts. "
                    "Set ALERT_WEBHOOK_SECRET."
                )

        self.alerts_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        harden_path(self.snapshots_dir, 0o700)

        self._last_alert_ts: Dict[Tuple[str, str, int, int], float] = {}
        self._ring_buffers: Dict[
            str, Deque[Tuple[float, np.ndarray, Tuple[Tuple[int, int, int, int], ...]]]
        ] = {}
        self._ring_maxlen = max(1, int(ring_buffer_frames))

        self._file_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stats: Dict[str, int] = {
            "alerts_emitted": 0,
            "alerts_suppressed": 0,
            "webhook_sent": 0,
            "webhook_failed": 0,
            "webhook_dead_lettered": 0,
            "webhook_dropped_queue_full": 0,
            "notifier_errors": 0,
            "persist_errors": 0,
            "privacy_regions_blurred": 0,
            "privacy_blur_errors": 0,
        }
        self._consecutive_delivery_failures = 0
        self._last_system_event: Dict[Tuple[str, str], float] = {}

        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, int(queue_size)))
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()

    # ------------------------------------------------------------------ stats
    def _inc(self, key: str, n: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + n

    def stats(self) -> Dict[str, int]:
        """Snapshot of delivery counters (for dashboards / health checks)."""
        with self._stats_lock:
            return dict(self._stats)

    # ------------------------------------------------------------ ring buffer
    def push_frame(
        self,
        camera_id: str,
        timestamp_sec: float,
        frame_bgr: np.ndarray,
        privacy_regions_xywh: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> None:
        """Append frame to per-camera circular buffer for pre-impact evidence export."""
        validate_camera_id(camera_id)
        buf = self._ring_buffers.setdefault(camera_id, deque(maxlen=self._ring_maxlen))
        regions = tuple(
            (int(x), int(y), int(w), int(h)) for x, y, w, h in (privacy_regions_xywh or ())
        )
        buf.append((float(timestamp_sec), frame_bgr.copy(), regions))

    def update_latest_frame_privacy_regions(
        self,
        camera_id: str,
        timestamp_sec: float,
        privacy_regions_xywh: Sequence[Tuple[int, int, int, int]],
    ) -> None:
        """Attach detected vehicle/face privacy regions to the latest buffered frame."""
        buf = self._ring_buffers.get(camera_id)
        if not buf or not privacy_regions_xywh:
            return
        last_ts, last_frame, _ = buf[-1]
        if abs(last_ts - float(timestamp_sec)) < 1e-6:
            regions = tuple((int(x), int(y), int(w), int(h)) for x, y, w, h in privacy_regions_xywh)
            buf[-1] = (last_ts, last_frame, regions)

    def _get_privacy_sanitizer(self) -> PrivacySanitizer:
        with self._privacy_lock:
            if self._privacy_sanitizer is None:
                self._privacy_sanitizer = PrivacySanitizer()
            return self._privacy_sanitizer

    def _sanitize_evidence_frame(
        self,
        frame_bgr: np.ndarray,
        camera_id: str,
        explicit_regions_xywh: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[np.ndarray, bool, int]:
        """Blur faces and license plates on an evidence frame without mutating input.

        Returns ``(sanitized_frame, applied_ok, blurred_region_count)``.
        Never raises: a sanitizer fault must not suppress a safety-critical accident alert.
        """
        if not self.privacy_blur:
            return frame_bgr.copy(), False, 0
        try:
            sanitizer = self._get_privacy_sanitizer()
            if (
                not sanitizer.has_active_detector
                and not explicit_regions_xywh
                and not self._warned_no_privacy_detector
            ):
                self._warned_no_privacy_detector = True
                logger.warning(
                    "Runtime privacy blur has no active face/plate detector (OpenCV 5 dropped "
                    "Haar cascades) and received no vehicle regions; pass --face-model <yunet.onnx>, "
                    "a custom extra_detector_fn, or 6-class vehicle detections for full coverage."
                )
            sanitized, count = sanitizer.sanitize_frame(
                frame_bgr,
                source_dataset=camera_id,
                explicit_regions_xywh=explicit_regions_xywh,
                force=True,
            )
            return sanitized, True, int(count)
        except Exception:
            self._inc("privacy_blur_errors")
            logger.exception("Runtime privacy blur failed on %s; emitting alert unblurred", camera_id)
            return frame_bgr.copy(), False, 0

    def clear_camera(self, camera_id: str) -> None:
        """Forget ring buffer and cooldown state for a camera (stream restart / new video)."""
        self._ring_buffers.pop(camera_id, None)
        for key in [k for k in self._last_alert_ts if k[0] == camera_id]:
            del self._last_alert_ts[key]

    # --------------------------------------------------------------- cooldown
    def _spatial_cell(
        self, bbox_xyxy: Sequence[float], img_w: int, img_h: int
    ) -> Tuple[int, int]:
        cx = (float(bbox_xyxy[0]) + float(bbox_xyxy[2])) / 2.0
        cy = (float(bbox_xyxy[1]) + float(bbox_xyxy[3])) / 2.0
        gx = min(
            self.spatial_grid_size - 1,
            max(0, int((cx / max(1.0, img_w)) * self.spatial_grid_size)),
        )
        gy = min(
            self.spatial_grid_size - 1,
            max(0, int((cy / max(1.0, img_h)) * self.spatial_grid_size)),
        )
        return gx, gy

    def is_in_cooldown(
        self,
        camera_id: str,
        accident_type: str,
        bbox_xyxy: Sequence[float],
        timestamp_sec: float,
        img_w: int,
        img_h: int,
    ) -> bool:
        """Check whether (camera_id, accident_type, spatial_cell) is still debounced.

        A timestamp that moved *backwards* means the stream / video restarted; the stale
        cooldown must not silence new accidents, so it is treated as expired.
        """
        gx, gy = self._spatial_cell(bbox_xyxy, img_w, img_h)
        prev = self._last_alert_ts.get((camera_id, accident_type, gx, gy))
        if prev is None:
            return False
        delta = float(timestamp_sec) - prev
        if delta < 0:
            return False
        return delta < self.cooldown_seconds

    # --------------------------------------------------------------- delivery
    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop, name="alert-delivery", daemon=True
                )
                self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                self._deliver(item)
            except Exception:  # pragma: no cover - never let the worker die
                logger.exception("Unexpected alert delivery error")
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 10.0) -> bool:
        """Block until queued deliveries are done (or timeout). Returns True if drained."""
        deadline = time.monotonic() + max(0.0, timeout)
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def close(self, timeout: float = 10.0) -> None:
        """Drain pending deliveries and stop the worker."""
        self.flush(timeout)
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait(_STOP)
            except queue.Full:  # pragma: no cover
                return
            self._worker.join(timeout=1.0)

    def _append_jsonl(self, path: Path, record: Dict[str, Any]) -> bool:
        line = json.dumps(record, default=str) + "\n"
        try:
            with self._file_lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                new_file = not path.exists()
                with path.open("a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
                if new_file:
                    harden_path(path, 0o600)
            return True
        except OSError:
            self._inc("persist_errors")
            logger.critical("Failed to persist record to %s", path, exc_info=True)
            return False

    def _dead_letter(self, payload: Dict[str, Any], reason: str) -> None:
        record = dict(payload)
        record["dead_letter_reason"] = reason
        record["dead_lettered_at"] = datetime.now(timezone.utc).isoformat()
        self._append_jsonl(self.dead_letter_path, record)
        self._inc("webhook_dead_lettered")

    def _post_once(self, payload: Dict[str, Any]) -> Tuple[bool, bool, str]:
        """POST one signed payload. Returns (ok, retryable, detail)."""
        import requests

        assert self.webhook_url is not None
        body_payload = redact_paths(payload) if self.redact_webhook_paths else payload
        body = json.dumps(body_payload, default=str).encode("utf-8")
        ts = str(int(time.time()))
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "cctv-accident-alerts/1",
            TIMESTAMP_HEADER: ts,
            ALERT_ID_HEADER: str(payload.get("alert_id", "")),
        }
        if self.webhook_secret:
            headers[SIGNATURE_HEADER] = sign_payload(self.webhook_secret, ts, body)
        try:
            resp = requests.post(
                self.webhook_url,
                data=body,
                headers=headers,
                timeout=self.webhook_timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            return False, True, f"{type(exc).__name__}: {exc}"
        if 200 <= resp.status_code < 300:
            return True, False, "ok"
        return False, resp.status_code in _RETRYABLE_STATUS, f"http_{resp.status_code}"

    def _deliver_webhook(self, payload: Dict[str, Any]) -> bool:
        attempts = self.webhook_retries + 1
        detail = "unknown"
        for attempt in range(attempts):
            ok, retryable, detail = self._post_once(payload)
            if ok:
                self._inc("webhook_sent")
                self._consecutive_delivery_failures = 0
                return True
            logger.warning(
                "Webhook attempt %d/%d failed for alert %s: %s",
                attempt + 1, attempts, payload.get("alert_id"), detail,
            )
            if not retryable or attempt == attempts - 1:
                break
            time.sleep(0.5 * (2**attempt) + random.uniform(0, 0.25))

        self._inc("webhook_failed")
        self._dead_letter(payload, detail)
        self._consecutive_delivery_failures += 1
        if self._consecutive_delivery_failures == self.failure_escalation_threshold:
            self.dispatch_system_event(
                "webhook_delivery_failing",
                f"{self._consecutive_delivery_failures} consecutive alert deliveries failed ({detail}); "
                "alerts are being written to the dead-letter file",
                severity="critical",
                details={"dead_letter_path": str(self.dead_letter_path)},
                deliver=False,
            )
        return False

    def _run_notifiers(self, payload: Dict[str, Any]) -> None:
        for notifier in self.notifiers:
            try:
                notifier(payload)
            except Exception:
                self._inc("notifier_errors")
                logger.exception("Notifier %r failed", notifier)

    def _deliver(self, payload: Dict[str, Any]) -> None:
        if self.webhook_url:
            self._deliver_webhook(payload)
        self._run_notifiers(payload)

    def _post_webhook_worker(self, payload: Dict[str, Any]) -> None:  # backwards-compatible name
        self._deliver(payload)

    def _enqueue(self, payload: Dict[str, Any], async_delivery: bool) -> None:
        if not (self.webhook_url or self.notifiers):
            return
        if not async_delivery:
            self._deliver(payload)
            return
        self._ensure_worker()
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            self._inc("webhook_dropped_queue_full")
            logger.error("Alert delivery queue full; dead-lettering alert %s", payload.get("alert_id"))
            self._dead_letter(payload, "queue_full")

    def replay_dead_letter(self, max_items: int = 100) -> Dict[str, int]:
        """Retry dead-lettered alerts; entries that still fail are kept. Returns counts."""
        if not self.webhook_url or not self.dead_letter_path.exists():
            return {"replayed": 0, "remaining": 0}
        with self._file_lock:
            lines = [ln for ln in self.dead_letter_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        remaining: List[str] = []
        replayed = 0
        for idx, line in enumerate(lines):
            if idx >= max_items:
                remaining.append(line)
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                remaining.append(line)
                continue
            record.pop("dead_letter_reason", None)
            record.pop("dead_lettered_at", None)
            ok, _, _ = self._post_once(record)
            if ok:
                replayed += 1
            else:
                remaining.append(line)
        with self._file_lock:
            tmp = self.dead_letter_path.with_suffix(".tmp")
            tmp.write_text("".join(r + "\n" for r in remaining), encoding="utf-8")
            harden_path(tmp, 0o600)
            tmp.replace(self.dead_letter_path)
        return {"replayed": replayed, "remaining": len(remaining)}

    # ------------------------------------------------------------- dispatching
    def dispatch(
        self,
        frame_bgr: np.ndarray,
        camera_id: str,
        accident_type: str,
        confidence: float,
        bbox_xyxy: Sequence[float],
        timestamp_sec: float,
        track_ids: Optional[Sequence[int]] = None,
        rule_evidence: Optional[Dict[str, Any]] = None,
        stage2_probabilities: Optional[Dict[str, float]] = None,
        save_evidence_clip: bool = False,
        async_webhook: bool = True,
        privacy_regions_xywh: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Emit JSON alert + snapshot if not debounced; return payload or None if suppressed."""
        validate_camera_id(camera_id)
        img_h, img_w = frame_bgr.shape[:2]
        if self.is_in_cooldown(
            camera_id, accident_type, bbox_xyxy, timestamp_sec, img_w, img_h
        ):
            self._inc("alerts_suppressed")
            return None

        gx, gy = self._spatial_cell(bbox_xyxy, img_w, img_h)
        self._last_alert_ts[(camera_id, accident_type, gx, gy)] = float(timestamp_sec)

        now_utc = datetime.now(timezone.utc)
        ts_slug = now_utc.strftime("%Y%m%dT%H%M%S_%f")
        snap_path = self.snapshots_dir / f"{camera_id}_{accident_type}_{ts_slug}.jpg"

        # Blur faces/plates BEFORE drawing alert bbox & text so annotations stay crisp.
        annotated, privacy_blurred, blurred_regions = self._sanitize_evidence_frame(
            frame_bgr, camera_id, explicit_regions_xywh=privacy_regions_xywh
        )
        if blurred_regions:
            self._inc("privacy_regions_blurred", blurred_regions)

        x1, y1, x2, y2 = (int(round(v)) for v in bbox_xyxy[:4])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            annotated,
            f"{accident_type} ({confidence:.2f})",
            (max(4, x1), max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

        saved_snapshot: Optional[str] = None
        try:
            if cv2.imwrite(str(snap_path), annotated):
                harden_path(snap_path, 0o600)
                saved_snapshot = str(snap_path)
            else:
                logger.error("cv2.imwrite failed for %s", snap_path)
        except cv2.error:
            logger.exception("Snapshot write failed for %s", snap_path)

        evidence_clip_path: Optional[str] = None
        if save_evidence_clip and self._ring_buffers.get(camera_id):
            evidence_clip_path = self._write_clip(
                snap_path.with_suffix(".mp4"),
                camera_id,
                self._ring_buffers[camera_id],
                annotated,
                img_w,
                img_h,
            )

        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "alert_id": uuid.uuid4().hex,
            "event_type": "accident",
            "severity": severity_for(float(confidence)),
            "timestamp": now_utc.isoformat(),
            "timestamp_sec": round(float(timestamp_sec), 3),
            "camera_id": camera_id,
            "accident_type": accident_type,
            "confidence": round(float(confidence), 4),
            "bbox": [round(float(v), 2) for v in bbox_xyxy[:4]],
            "saved_snapshot_path": saved_snapshot,
            "evidence_clip_path": evidence_clip_path,
            "privacy_blurred": privacy_blurred,
            "privacy_blur_regions": blurred_regions,
            "track_ids": [int(t) for t in (track_ids or [])],
            "rule_evidence": rule_evidence or {},
            "stage2_probabilities": stage2_probabilities or {},
        }

        # Persist first; if the disk is failing the alert must STILL be delivered below.
        self._append_jsonl(self.alerts_log_path, payload)
        self._inc("alerts_emitted")
        logger.warning(
            "ALERT %s camera=%s type=%s conf=%.2f severity=%s",
            payload["alert_id"], camera_id, accident_type, confidence, payload["severity"],
        )
        self._enqueue(payload, async_delivery=async_webhook)
        return payload

    def _write_clip(
        self,
        clip_path: Path,
        camera_id: str,
        buffer: Deque[Tuple[float, np.ndarray, Tuple[Tuple[int, int, int, int], ...]]],
        annotated: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> Optional[str]:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, 10.0, (img_w, img_h))
        if not writer.isOpened():
            logger.error("Could not open evidence clip writer for %s", clip_path)
            return None
        try:
            for _, buf_frame, buf_regions in buffer:
                frame_out = buf_frame
                if self.privacy_blur:
                    frame_out, _, n_blur = self._sanitize_evidence_frame(
                        buf_frame, camera_id, explicit_regions_xywh=buf_regions
                    )
                    if n_blur:
                        self._inc("privacy_regions_blurred", n_blur)
                if frame_out.shape[1] != img_w or frame_out.shape[0] != img_h:
                    frame_out = cv2.resize(frame_out, (img_w, img_h))
                writer.write(frame_out)
            writer.write(annotated)
        finally:
            writer.release()
        harden_path(clip_path, 0o600)
        return str(clip_path)

    def dispatch_system_event(
        self,
        event_type: str,
        message: str,
        camera_id: Optional[str] = None,
        severity: str = "warning",
        details: Optional[Dict[str, Any]] = None,
        deliver: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Emit an operational alert (stalled stream, repeated errors, delivery failures...).

        Rate limited per (event_type, camera_id) so a flapping fault cannot flood receivers.
        """
        key = (event_type, camera_id or "")
        now_mono = time.monotonic()
        prev = self._last_system_event.get(key)
        if prev is not None and (now_mono - prev) < self.system_event_cooldown_seconds:
            return None
        self._last_system_event[key] = now_mono

        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "alert_id": uuid.uuid4().hex,
            "event_type": "system_health",
            "health_event": event_type,
            "severity": severity,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "camera_id": camera_id,
            "message": message,
            "details": details or {},
        }
        self._append_jsonl(self.system_events_log_path, payload)
        log_fn = logger.critical if severity == "critical" else logger.warning
        log_fn("SYSTEM EVENT %s camera=%s: %s", event_type, camera_id, message)
        if deliver:
            self._enqueue(payload, async_delivery=True)
        else:
            self._run_notifiers(payload)
        return payload
