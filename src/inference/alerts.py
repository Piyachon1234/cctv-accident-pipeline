"""Hardened alert dispatching: rate limits, 0600 snapshots, HMAC webhooks, and SMTP/TLS email alerts."""

from __future__ import annotations

import json
import logging
import os
import smtplib
import ssl
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import requests

from src.common.security import (
    ALERT_ID_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    append_jsonl_secure,
    harden_path,
    redact_paths,
    safe_join,
    sanitize_header_value,
    sign_payload,
    validate_camera_id,
    validate_email_address,
    validate_smtp_host,
    validate_webhook_url,
)

logger = logging.getLogger("cctv.alerts")
MAX_EMAIL_ATTACHMENT_BYTES = 5 * 1024 * 1024


@dataclass
class AlertPayload:
    camera_id: str
    accident_type: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    probabilities: Dict[str, float] = field(default_factory=dict)
    rule_evidence: Dict[str, Any] = field(default_factory=dict)
    saved_snapshot_path: str = ""
    alert_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_recipients(raw: str | Sequence[str]) -> List[str]:
    items = [raw] if isinstance(raw, str) else list(raw)
    out: List[str] = []
    for item in items:
        for tok in str(item).replace(";", ",").split(","):
            tok = tok.strip()
            if tok:
                out.append(validate_email_address(tok))
    if not out:
        raise ValueError("At least one valid email recipient is required.")
    return list(dict.fromkeys(out))


class EmailAlertNotifier:
    """Hardened SMTP/TLS notifier (STARTTLS 587 / SMTPS 465) with SSRF guard and snapshot attachment."""

    def __init__(
        self,
        smtp_host: str,
        to_addrs: str | Sequence[str],
        from_addr: Optional[str] = None,
        smtp_port: int = 587,
        username: Optional[str] = None,
        password: Optional[str] = None,
        password_env_var: str = "CCTV_SMTP_PASSWORD",
        use_ssl: bool = False,
        allow_private_smtp: bool = False,
        subject_prefix: str = "[CCTV Accident Alert]",
        attach_snapshot: bool = True,
        timeout_sec: float = 15.0,
        max_retries: int = 3,
        dead_letter_path: str | Path = "logs/alerts_email_dead_letter.jsonl",
        smtp_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.smtp_host = validate_smtp_host(smtp_host, port=smtp_port, allow_private_network=allow_private_smtp)
        self.smtp_port = int(smtp_port)
        self.to_addrs = parse_recipients(to_addrs)
        self.username = username.strip() if isinstance(username, str) and username.strip() else None
        self.from_addr = validate_email_address(from_addr or self.username or self.to_addrs[0])
        self._password = password if password is not None else os.environ.get(password_env_var)
        self.use_ssl = bool(use_ssl)
        self.subject_prefix = sanitize_header_value(subject_prefix, max_len=60)
        self.attach_snapshot = bool(attach_snapshot)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self.dead_letter_path = Path(dead_letter_path)
        self._smtp_factory = smtp_factory
        self._lock = threading.Lock()
        self._stats = {"sent": 0, "failed": 0}

    def build_message(self, payload: Dict[str, Any]) -> EmailMessage:
        cam = sanitize_header_value(payload.get("camera_id", "unknown"), 64)
        atype = sanitize_header_value(payload.get("accident_type", "accident"), 64)
        conf = float(payload.get("confidence", 0.0))
        msg = EmailMessage()
        msg["From"] = self.from_addr
        msg["To"] = ", ".join(self.to_addrs)
        msg["Subject"] = sanitize_header_value(f"{self.subject_prefix} {atype} ({conf:.1%}) — {cam}")
        msg["X-Alert-Id"] = sanitize_header_value(payload.get("alert_id", ""), 64)
        safe = redact_paths(payload)
        lines = [
            "CCTV Traffic Accident Alert",
            f"Alert ID   : {safe.get('alert_id', '')}",
            f"Time (UTC) : {safe.get('timestamp_utc', '')}",
            f"Camera     : {cam}",
            f"Type       : {atype}",
            f"Confidence : {conf:.2%}",
            f"BBox (xyxy): {safe.get('bbox_xyxy', [])}",
        ]
        if safe.get("probabilities"):
            lines.append("Probabilities: " + json.dumps(safe["probabilities"]))
        msg.set_content("\n".join(lines))

        snap = payload.get("saved_snapshot_path", "")
        if self.attach_snapshot and snap:
            p = Path(str(snap))
            if p.is_file() and 0 < p.stat().st_size <= MAX_EMAIL_ATTACHMENT_BYTES:
                msg.add_attachment(p.read_bytes(), maintype="image", subtype="jpeg", filename=sanitize_header_value(p.name, 100))
        return msg

    def send(self, payload: Dict[str, Any]) -> bool:
        msg = self.build_message(payload)
        ctx = ssl.create_default_context()
        last_err = ""
        for attempt in range(self.max_retries):
            try:
                if self._smtp_factory is not None:
                    cm = self._smtp_factory(self.smtp_host, self.smtp_port, timeout=self.timeout_sec)
                elif self.use_ssl:
                    cm = smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=self.timeout_sec, context=ctx)
                else:
                    cm = smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=self.timeout_sec)
                with cm as server:
                    if not self.use_ssl and self._smtp_factory is None:
                        server.ehlo()
                        server.starttls(context=ctx)
                        server.ehlo()
                    if self.username and self._password:
                        server.login(self.username, self._password)
                    server.send_message(msg, from_addr=self.from_addr, to_addrs=self.to_addrs)
                with self._lock:
                    self._stats["sent"] += 1
                return True
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0**attempt, 4.0))
        with self._lock:
            self._stats["failed"] += 1
        append_jsonl_secure(self.dead_letter_path, {"error": last_err, "alert": redact_paths(payload)}, lock=self._lock)
        return False

    def __call__(self, payload: Dict[str, Any]) -> bool:
        return self.send(payload)


class AlertDispatcher:
    """Rate-limited dispatcher persisting 0600 snapshots/JSONL and sending HMAC webhooks + email."""

    def __init__(
        self,
        log_path: str | Path = "logs/alerts.jsonl",
        snapshot_dir: str | Path = "logs/alert_snapshots",
        dead_letter_path: str | Path = "logs/alerts_dead_letter.jsonl",
        webhook_url: Optional[str] = None,
        webhook_secret: Optional[str] = None,
        allow_insecure_webhook: bool = False,
        allow_private_webhook: bool = False,
        cooldown_seconds: float = 15.0,
        max_alerts_per_minute: int = 30,
        notifiers: Optional[Sequence[Callable[[Dict[str, Any]], Any]]] = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.dead_letter_path = Path(dead_letter_path)
        self.webhook_url = (
            validate_webhook_url(webhook_url, allow_insecure_webhook, allow_private_webhook)
            if webhook_url
            else None
        )
        self.webhook_secret = webhook_secret or os.environ.get("CCTV_WEBHOOK_SECRET")
        self.cooldown_seconds = float(cooldown_seconds)
        self.max_alerts_per_minute = int(max_alerts_per_minute)
        self.notifiers: List[Callable[[Dict[str, Any]], Any]] = list(notifiers or [])
        self._lock = threading.Lock()
        self._last_sent: Dict[Tuple[str, str], float] = {}
        self._window_ts: List[float] = []
        self._stats = {"dispatched": 0, "suppressed": 0, "webhook_ok": 0, "webhook_fail": 0}

    def _allow(self, camera_id: str, accident_type: str, now: float) -> bool:
        with self._lock:
            key = (camera_id, accident_type)
            if now - self._last_sent.get(key, -1e9) < self.cooldown_seconds:
                self._stats["suppressed"] += 1
                return False
            self._window_ts = [t for t in self._window_ts if now - t < 60.0]
            if len(self._window_ts) >= self.max_alerts_per_minute:
                self._stats["suppressed"] += 1
                return False
            self._last_sent[key] = now
            self._window_ts.append(now)
            return True

    def dispatch(self, payload: AlertPayload, frame_bgr: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        cam = validate_camera_id(payload.camera_id)
        if not self._allow(cam, payload.accident_type, time.monotonic()):
            return None

        if frame_bgr is not None:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            harden_path(self.snapshot_dir, 0o700)
            snap_p = safe_join(self.snapshot_dir, f"{cam}_{payload.alert_id}.jpg")
            cv2.imwrite(str(snap_p), frame_bgr)
            harden_path(snap_p, 0o600)
            payload.saved_snapshot_path = str(snap_p)

        data = payload.to_dict()
        append_jsonl_secure(self.log_path, data, lock=self._lock)
        with self._lock:
            self._stats["dispatched"] += 1

        if self.webhook_url:
            self._post_webhook(data)
        for fn in self.notifiers:
            try:
                fn(data)
            except Exception as exc:
                logger.warning("Notifier %s failed: %s", type(fn).__name__, exc)
        return data

    def _post_webhook(self, data: Dict[str, Any]) -> bool:
        body = json.dumps(redact_paths(data), sort_keys=True).encode("utf-8")
        ts = str(int(time.time()))
        headers = {"Content-Type": "application/json", TIMESTAMP_HEADER: ts, ALERT_ID_HEADER: str(data.get("alert_id", ""))}
        if self.webhook_secret:
            headers[SIGNATURE_HEADER] = sign_payload(self.webhook_secret, ts, body)
        for attempt in range(3):
            try:
                r = requests.post(self.webhook_url, data=body, headers=headers, timeout=5.0)
                if 200 <= r.status_code < 300:
                    with self._lock:
                        self._stats["webhook_ok"] += 1
                    return True
            except Exception:
                pass
            time.sleep(min(2.0**attempt, 4.0))
        with self._lock:
            self._stats["webhook_fail"] += 1
        append_jsonl_secure(self.dead_letter_path, {"webhook_failed": True, "alert": redact_paths(data)}, lock=self._lock)
        return False
