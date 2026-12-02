"""Hardened SMTP Email Alert Notifier for the CCTV Accident Detection Pipeline.

Plugs directly into ``AlertDispatcher(notifiers=[email_notifier])`` so accident
and system-health alerts are delivered asynchronously on the background worker
thread without ever blocking real-time CCTV video processing.

Security controls:
* TLS required by default (STARTTLS on port 587 or implicit SSL/TLS on port 465
  with verified system CA certificates); plaintext SMTP rejected unless
  ``allow_insecure_smtp=True`` is passed explicitly.
* SSRF guard on SMTP host (link-local/multicast always blocked; private/loopback
  blocked unless ``allow_private_smtp=True``).
* Strict email address & header sanitization (blocks CR/LF SMTP header injection).
* Password read from ``ALERT_SMTP_PASSWORD`` environment variable (never logged,
  never included in ``__repr__`` or dead-letter files).
* PDPA & path-traversal attachment guard: snapshot attachments must reside inside
  ``allowed_snapshot_dir``, be within ``max_attachment_bytes``, and have
  ``privacy_blurred=True`` (unless explicitly disabled).
* HTML body escapes all dynamic fields and redacts internal filesystem paths.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import random
import smtplib
import ssl
import sys
import threading
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.common.security import (
    append_jsonl_secure,
    redact_paths,
    sanitize_header_value,
    validate_email_address,
    validate_smtp_host,
)

logger = logging.getLogger("cctv.alerts.email")

SEVERITY_RANK: Dict[str, int] = {
    "low": 0,
    "info": 0,
    "warning": 1,
    "medium": 1,
    "high": 2,
    "critical": 3,
}

SEVERITY_COLOR: Dict[str, str] = {
    "critical": "#C62828",
    "high": "#E65100",
    "medium": "#1565C0",
    "warning": "#F9A825",
    "info": "#37474F",
    "low": "#37474F",
}

ACCIDENT_LABELS_TH_EN: Dict[str, str] = {
    "0_normal_traffic": "การจราจรปกติ / Normal Traffic",
    "1_rear_end": "ชนท้าย / Rear-End Collision",
    "2_curve_runoff": "แหกโค้ง-เสียหลัก / Curve Run-Off",
    "3_left_turn_merge": "ชนจุดรวมเลนเลี้ยวซ้าย / Left-Turn Merge Crash",
    "4_red_light_crash": "ฝ่าไฟแดงชนกลางแยก / Red-Light Intersection Crash",
}


def parse_recipients(recipients: str | Sequence[str]) -> List[str]:
    """Parse and validate comma-separated string or sequence of email addresses."""
    if isinstance(recipients, str):
        raw_list = [part.strip() for part in recipients.split(",") if part.strip()]
    else:
        raw_list = [str(part).strip() for part in recipients if str(part).strip()]
    if not raw_list:
        raise ValueError("At least one recipient email address is required")
    seen: set[str] = set()
    validated: List[str] = []
    for addr in raw_list:
        clean = validate_email_address(addr)
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            validated.append(clean)
    return validated


class EmailAlertNotifier:
    """Callable notifier that sends formatted accident & health alerts over SMTP/TLS."""

    def __init__(
        self,
        smtp_host: str,
        to_addrs: str | Sequence[str],
        from_addr: Optional[str] = None,
        smtp_port: int = 587,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        use_ssl: Optional[bool] = None,
        use_starttls: bool = True,
        allow_insecure_smtp: bool = False,
        allow_private_smtp: bool = False,
        timeout: float = 10.0,
        retries: int = 2,
        attach_snapshot: bool = True,
        allowed_snapshot_dir: Optional[str | Path] = "logs/alert_snapshots",
        require_privacy_blurred_attachment: bool = True,
        max_attachment_bytes: int = 8 * 1024 * 1024,
        min_severity: str = "medium",
        include_system_events: bool = True,
        subject_prefix: str = "[CCTV ALERT]",
        dead_letter_path: Optional[str | Path] = "logs/email_alerts_dead_letter.jsonl",
        smtp_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.smtp_port = int(smtp_port)
        self.smtp_host = validate_smtp_host(
            smtp_host,
            port=self.smtp_port,
            allow_private_network=allow_private_smtp,
        )
        self.to_addrs = parse_recipients(to_addrs)
        self.smtp_user = (smtp_user or "").strip() or None
        self._smtp_password = (
            smtp_password
            if smtp_password is not None
            else os.environ.get("ALERT_SMTP_PASSWORD")
        ) or None

        resolved_from = from_addr or self.smtp_user
        if not resolved_from:
            raise ValueError("from_addr (or smtp_user / ALERT_EMAIL_FROM) is required")
        self.from_addr = validate_email_address(resolved_from)

        # Auto-select implicit SSL on port 465 unless explicitly specified
        self.use_ssl = (self.smtp_port == 465) if use_ssl is None else bool(use_ssl)
        self.use_starttls = False if self.use_ssl else bool(use_starttls)
        if not self.use_ssl and not self.use_starttls and not allow_insecure_smtp:
            raise ValueError(
                "Unencrypted SMTP rejected; enable STARTTLS (port 587) or SSL (port 465), "
                "or set allow_insecure_smtp=True for lab testing"
            )

        self.timeout = max(1.0, float(timeout))
        self.retries = max(0, int(retries))
        self.attach_snapshot = bool(attach_snapshot)
        self.allowed_snapshot_dir = (
            Path(allowed_snapshot_dir).resolve() if allowed_snapshot_dir is not None else None
        )
        self.require_privacy_blurred_attachment = bool(require_privacy_blurred_attachment)
        self.max_attachment_bytes = max(1024, int(max_attachment_bytes))

        sev_key = str(min_severity).strip().lower()
        if sev_key not in SEVERITY_RANK:
            raise ValueError(f"Unsupported min_severity {min_severity!r}; use low|medium|high|critical")
        self.min_severity = sev_key
        self._min_severity_rank = SEVERITY_RANK[sev_key]
        self.include_system_events = bool(include_system_events)
        self.subject_prefix = sanitize_header_value(subject_prefix, max_len=40)
        self.dead_letter_path = Path(dead_letter_path) if dead_letter_path else None
        self._smtp_factory = smtp_factory

        self._lock = threading.Lock()
        self._stats: Dict[str, int] = {
            "emails_sent": 0,
            "emails_failed": 0,
            "emails_skipped_severity": 0,
            "emails_skipped_system_event": 0,
            "attachments_included": 0,
            "attachments_skipped": 0,
        }

    def __repr__(self) -> str:
        # Never expose _smtp_password in repr or logs
        return (
            f"EmailAlertNotifier(host={self.smtp_host!r}, port={self.smtp_port}, "
            f"from={self.from_addr!r}, recipients={len(self.to_addrs)}, "
            f"tls={'ssl' if self.use_ssl else ('starttls' if self.use_starttls else 'plain')})"
        )

    def _inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._stats[key] = self._stats.get(key, 0) + n

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._stats)

    @classmethod
    def from_env(
        cls,
        smtp_host: Optional[str] = None,
        to_addrs: Optional[str | Sequence[str]] = None,
        from_addr: Optional[str] = None,
        smtp_port: Optional[int] = None,
        smtp_user: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional["EmailAlertNotifier"]:
        """Build an ``EmailAlertNotifier`` from CLI overrides + ``ALERT_*`` env vars.

        Returns ``None`` if neither recipients nor SMTP host are configured.
        Raises ``ValueError`` if partially configured (e.g. ``--email-to`` set without SMTP host).
        """
        host = (smtp_host or os.environ.get("ALERT_SMTP_HOST") or "").strip()
        recips = to_addrs if to_addrs is not None else (os.environ.get("ALERT_EMAIL_TO") or "").strip()
        if not host and not recips:
            return None
        if not host:
            raise ValueError("Email recipients configured but ALERT_SMTP_HOST / --smtp-host is missing")
        if not recips:
            raise ValueError("SMTP host configured but ALERT_EMAIL_TO / --email-to is missing")

        port_raw = smtp_port if smtp_port is not None else os.environ.get("ALERT_SMTP_PORT", "587")
        user = smtp_user if smtp_user is not None else os.environ.get("ALERT_SMTP_USER")
        sender = from_addr if from_addr is not None else (os.environ.get("ALERT_EMAIL_FROM") or user)
        return cls(
            smtp_host=host,
            to_addrs=recips,
            from_addr=sender,
            smtp_port=int(port_raw),
            smtp_user=user,
            **kwargs,
        )

    def _resolve_safe_snapshot_path(self, payload: Dict[str, Any]) -> Optional[Path]:
        """Validate snapshot attachment path against traversal, size, and PDPA blur rules."""
        if not self.attach_snapshot:
            return None
        raw_path = payload.get("saved_snapshot_path")
        if not raw_path:
            return None

        if self.require_privacy_blurred_attachment and not bool(payload.get("privacy_blurred", False)):
            logger.warning(
                "Skipping email attachment for alert %s: snapshot is not privacy_blurred",
                payload.get("alert_id"),
            )
            self._inc("attachments_skipped")
            return None

        candidate = Path(str(raw_path)).resolve()
        if self.allowed_snapshot_dir is not None:
            if candidate != self.allowed_snapshot_dir and self.allowed_snapshot_dir not in candidate.parents:
                logger.error(
                    "Blocked unsafe email attachment outside snapshot directory: %s",
                    candidate.name,
                )
                self._inc("attachments_skipped")
                return None

        if not candidate.is_file():
            self._inc("attachments_skipped")
            return None
        if candidate.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            self._inc("attachments_skipped")
            return None
        size = candidate.stat().st_size
        if size <= 0 or size > self.max_attachment_bytes:
            logger.warning("Skipping email attachment %s: size=%d bytes", candidate.name, size)
            self._inc("attachments_skipped")
            return None
        return candidate

    def build_message(self, payload: Dict[str, Any]) -> EmailMessage:
        """Build a multipart (plain-text + HTML) alert email with optional blurred JPEG attachment."""
        safe_payload = redact_paths(payload)
        event_type = str(safe_payload.get("event_type", "accident"))
        severity = str(safe_payload.get("severity", "medium")).lower()
        sev_upper = sanitize_header_value(severity.upper(), max_len=16)
        camera_id = sanitize_header_value(safe_payload.get("camera_id") or "unknown", max_len=64)
        alert_id = sanitize_header_value(safe_payload.get("alert_id") or "-", max_len=64)
        timestamp = sanitize_header_value(
            safe_payload.get("timestamp") or datetime.now(timezone.utc).isoformat(), max_len=64
        )
        badge_color = SEVERITY_COLOR.get(severity, "#1565C0")

        msg = EmailMessage()
        msg["From"] = self.from_addr
        msg["To"] = ", ".join(self.to_addrs)
        msg["X-Alert-Id"] = alert_id
        msg["X-Alert-Severity"] = sev_upper

        if event_type == "system_health":
            health_ev = sanitize_header_value(safe_payload.get("health_event") or "system_event", max_len=64)
            message_txt = str(safe_payload.get("message") or "")
            msg["Subject"] = sanitize_header_value(
                f"{self.subject_prefix} [{sev_upper}] System Health: {health_ev} @ {camera_id}"
            )
            plain = (
                f"CCTV System Health Notification\n"
                f"Severity : {sev_upper}\n"
                f"Event    : {health_ev}\n"
                f"Camera   : {camera_id}\n"
                f"Time UTC : {timestamp}\n"
                f"Alert ID : {alert_id}\n"
                f"Message  : {message_txt}\n"
            )
            html_body = f"""<!doctype html>
<html><body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; color:#222;">
  <div style="max-width:600px; border:1px solid #ddd; border-radius:8px; overflow:hidden;">
    <div style="background:{badge_color}; color:#fff; padding:14px 18px; font-weight:700; font-size:16px;">
      {html.escape(self.subject_prefix)} SYSTEM HEALTH — {html.escape(sev_upper)}
    </div>
    <div style="padding:16px 18px; font-size:14px; line-height:1.5;">
      <p><b>Event:</b> {html.escape(health_ev)}</p>
      <p><b>Camera:</b> {html.escape(camera_id)}</p>
      <p><b>Time (UTC):</b> {html.escape(timestamp)}</p>
      <p><b>Message:</b> {html.escape(message_txt)}</p>
      <p style="color:#666; font-size:12px;">Alert ID: {html.escape(alert_id)}</p>
    </div>
  </div>
</body></html>"""
            msg.set_content(plain)
            msg.add_alternative(html_body, subtype="html")
            return msg

        # Accident alert
        acc_type = sanitize_header_value(safe_payload.get("accident_type") or "unknown", max_len=64)
        acc_label = ACCIDENT_LABELS_TH_EN.get(acc_type, acc_type)
        conf = float(safe_payload.get("confidence", 0.0))
        conf_pct = f"{conf * 100.0:.1f}%"
        bbox = safe_payload.get("bbox") or []
        privacy_blurred = bool(safe_payload.get("privacy_blurred", False))
        blur_regions = int(safe_payload.get("privacy_blur_regions", 0))
        snap_name = safe_payload.get("saved_snapshot_path") or "none"

        prov = safe_payload.get("model_provenance") or {}
        s1_prov = prov.get("stage1") or {}
        s2_prov = prov.get("stage2") or {}
        prov_summary = (
            f"Stage1={s1_prov.get('file', '-')} ({s1_prov.get('sha256_prefix', '-')}) | "
            f"Stage2={s2_prov.get('model_name', s2_prov.get('file', '-'))} ({s2_prov.get('sha256_prefix', '-')})"
        )

        msg["Subject"] = sanitize_header_value(
            f"{self.subject_prefix} [{sev_upper}] {acc_type} @ {camera_id} ({conf_pct})"
        )

        plain_lines = [
            "แจ้งเตือนตรวจพบอุบัติเหตุทางถนนจากกล้องวงจรปิด (CCTV Road Accident Alert)",
            "=" * 64,
            f"ระดับความรุนแรง (Severity) : {sev_upper}",
            f"ประเภทอุบัติเหตุ (Type)    : {acc_label} ({acc_type})",
            f"ความมั่นใจ (Confidence)    : {conf_pct}",
            f"กล้อง (Camera ID)          : {camera_id}",
            f"เวลา (Timestamp UTC)       : {timestamp}",
            f"ตำแหน่งกรอบ (BBox)         : {bbox}",
            f"การคุ้มครองข้อมูล (PDPA)   : privacy_blurred={privacy_blurred} (regions={blur_regions})",
            f"ไฟล์ภาพหลักฐาน (Snapshot)  : {snap_name}",
            f"โมเดล (Provenance)         : {prov_summary}",
            f"รหัสแจ้งเตือน (Alert ID)   : {alert_id}",
        ]
        msg.set_content("\n".join(plain_lines))

        html_body = f"""<!doctype html>
<html><body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; color:#222; background:#f7f8fa; padding:16px;">
  <div style="max-width:620px; margin:0 auto; background:#fff; border:1px solid #e0e4ea; border-radius:10px; overflow:hidden;">
    <div style="background:{badge_color}; color:#fff; padding:16px 20px;">
      <div style="font-size:12px; letter-spacing:0.6px; opacity:0.9;">CCTV ROAD ACCIDENT DETECTION SYSTEM</div>
      <div style="font-size:18px; font-weight:700; margin-top:4px;">[{html.escape(sev_upper)}] {html.escape(acc_label)}</div>
    </div>
    <div style="padding:18px 20px; font-size:14px;">
      <table style="width:100%; border-collapse:collapse;">
        <tr><td style="padding:6px 0; color:#555; width:38%;"><b>Camera ID</b></td><td style="padding:6px 0;">{html.escape(camera_id)}</td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>Accident Class</b></td><td style="padding:6px 0;"><code>{html.escape(acc_type)}</code></td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>Confidence</b></td><td style="padding:6px 0;"><b>{html.escape(conf_pct)}</b></td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>Timestamp (UTC)</b></td><td style="padding:6px 0;">{html.escape(timestamp)}</td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>Bounding Box</b></td><td style="padding:6px 0;"><code>{html.escape(str(bbox))}</code></td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>PDPA Privacy Blur</b></td><td style="padding:6px 0;">{html.escape(str(privacy_blurred))} ({blur_regions} regions)</td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>Evidence Snapshot</b></td><td style="padding:6px 0;">{html.escape(str(snap_name))}</td></tr>
        <tr><td style="padding:6px 0; color:#555;"><b>Model Provenance</b></td><td style="padding:6px 0; font-size:12px; color:#444;">{html.escape(prov_summary)}</td></tr>
      </table>
      <hr style="border:none; border-top:1px solid #eee; margin:14px 0;">
      <div style="font-size:12px; color:#777;">Alert ID: <code>{html.escape(alert_id)}</code></div>
    </div>
  </div>
</body></html>"""
        msg.add_alternative(html_body, subtype="html")

        snap_file = self._resolve_safe_snapshot_path(payload)
        if snap_file is not None:
            subtype = "png" if snap_file.suffix.lower() == ".png" else "jpeg"
            msg.add_attachment(
                snap_file.read_bytes(),
                maintype="image",
                subtype=subtype,
                filename=snap_file.name,
            )
            self._inc("attachments_included")

        return msg

    def _open_smtp(self) -> Any:
        if self._smtp_factory is not None:
            return self._smtp_factory(self.smtp_host, self.smtp_port, timeout=self.timeout)
        ssl_ctx = ssl.create_default_context()
        if self.use_ssl:
            return smtplib.SMTP_SSL(
                self.smtp_host, self.smtp_port, timeout=self.timeout, context=ssl_ctx
            )
        conn = smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=self.timeout)
        if self.use_starttls:
            conn.ehlo()
            conn.starttls(context=ssl_ctx)
            conn.ehlo()
        return conn

    def _send_once(self, msg: EmailMessage) -> Tuple[bool, bool, str]:
        """Send one email message. Returns (ok, retryable, detail)."""
        try:
            with self._open_smtp() as smtp:
                if self.smtp_user and self._smtp_password:
                    smtp.login(self.smtp_user, self._smtp_password)
                smtp.send_message(msg, from_addr=self.from_addr, to_addrs=self.to_addrs)
            return True, False, "ok"
        except smtplib.SMTPAuthenticationError as exc:
            return False, False, f"smtp_auth_failed_{exc.smtp_code}"
        except smtplib.SMTPRecipientsRefused:
            return False, False, "smtp_recipients_refused"
        except smtplib.SMTPResponseException as exc:
            retryable = 400 <= int(exc.smtp_code) < 500
            return False, retryable, f"smtp_{exc.smtp_code}"
        except (smtplib.SMTPException, OSError, TimeoutError) as exc:
            return False, True, f"{type(exc).__name__}"

    def _record_dead_letter(self, payload: Dict[str, Any], reason: str) -> None:
        if self.dead_letter_path is None:
            return
        record = redact_paths(payload)
        record["email_dead_letter_reason"] = reason
        record["email_dead_lettered_at"] = datetime.now(timezone.utc).isoformat()
        record["email_recipients_count"] = len(self.to_addrs)
        try:
            append_jsonl_secure(self.dead_letter_path, record, lock=self._lock)
        except OSError:
            logger.exception("Failed writing email dead-letter entry")

    def __call__(self, payload: Dict[str, Any]) -> bool:
        """Send alert email if payload passes event/severity filters. Returns True if sent."""
        event_type = str(payload.get("event_type", "accident"))
        if event_type == "system_health" and not self.include_system_events:
            self._inc("emails_skipped_system_event")
            return False

        sev = str(payload.get("severity", "medium")).lower()
        if SEVERITY_RANK.get(sev, 1) < self._min_severity_rank:
            self._inc("emails_skipped_severity")
            return False

        msg = self.build_message(payload)
        attempts = self.retries + 1
        detail = "unknown"
        for attempt in range(attempts):
            ok, retryable, detail = self._send_once(msg)
            if ok:
                self._inc("emails_sent")
                logger.info(
                    "Email alert sent for %s to %d recipient(s)",
                    payload.get("alert_id"),
                    len(self.to_addrs),
                )
                return True
            logger.warning(
                "Email attempt %d/%d failed for alert %s: %s",
                attempt + 1,
                attempts,
                payload.get("alert_id"),
                detail,
            )
            if not retryable or attempt == attempts - 1:
                break
            time.sleep(0.5 * (2**attempt) + random.uniform(0, 0.25))

        self._inc("emails_failed")
        self._record_dead_letter(payload, detail)
        return False


def main() -> None:  # pragma: no cover - CLI helper for verifying SMTP setup
    parser = argparse.ArgumentParser(
        description="Test SMTP email alert configuration for the CCTV Accident Pipeline."
    )
    parser.add_argument("--test", action="store_true", help="Send a sample test accident alert email")
    parser.add_argument("--smtp-host", default=os.environ.get("ALERT_SMTP_HOST"))
    parser.add_argument("--smtp-port", type=int, default=int(os.environ.get("ALERT_SMTP_PORT", "587")))
    parser.add_argument("--smtp-user", default=os.environ.get("ALERT_SMTP_USER"))
    parser.add_argument("--email-from", default=os.environ.get("ALERT_EMAIL_FROM"))
    parser.add_argument("--email-to", default=os.environ.get("ALERT_EMAIL_TO"))
    parser.add_argument("--allow-insecure-smtp", action="store_true")
    parser.add_argument("--allow-private-smtp", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.test:
        parser.error("Pass --test to send a verification email (password via ALERT_SMTP_PASSWORD env var)")

    notifier = EmailAlertNotifier.from_env(
        smtp_host=args.smtp_host,
        to_addrs=args.email_to,
        from_addr=args.email_from,
        smtp_port=args.smtp_port,
        smtp_user=args.smtp_user,
        allow_insecure_smtp=args.allow_insecure_smtp,
        allow_private_smtp=args.allow_private_smtp,
        attach_snapshot=False,
    )
    if notifier is None:
        parser.error("Provide --smtp-host and --email-to (or set ALERT_SMTP_HOST and ALERT_EMAIL_TO)")

    sample_payload = {
        "schema_version": 1,
        "alert_id": "test_email_verification_0001",
        "event_type": "accident",
        "severity": "high",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "camera_id": "bma_intersection_01",
        "accident_type": "4_red_light_crash",
        "confidence": 0.915,
        "bbox": [120.0, 210.0, 440.0, 460.0],
        "saved_snapshot_path": None,
        "privacy_blurred": True,
        "privacy_blur_regions": 2,
        "model_provenance": {
            "stage1": {"file": "yolo26m_6class_640/best.pt", "sha256_prefix": "verified"},
            "stage2": {"model_name": "shufflenet_v2_x2_0", "sha256_prefix": "verified"},
        },
    }
    ok = notifier(sample_payload)
    print(json.dumps({"sent": ok, "stats": notifier.stats()}, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
