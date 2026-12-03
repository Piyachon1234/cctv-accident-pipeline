"""Hardened alert dispatching: cooldown/rate-limit, 0600 snapshots, HMAC webhooks, and SMTP/TLS email."""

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

from src.common import (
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

logger = logging.getLogger("cctv.alerts")  # ตัวบันทึก log ของระบบส่งแจ้งเตือน
MAX_ATTACH_BYTES = 5 * 1024 * 1024  # ขนาดไฟล์ภาพหลักฐานสูงสุดที่อนุญาตให้แนบไปกับอีเมล (5 MB)


@dataclass
class AlertPayload:
    camera_id: str  # รหัสกล้อง CCTV ที่ตรวจพบอุบัติเหตุ
    accident_type: str  # ชื่อประเภทอุบัติเหตุที่จำแนกได้จาก Stage 2
    confidence: float  # ค่าความมั่นใจของคลาสที่แจ้งเตือน (0.0-1.0)
    bbox_xyxy: Tuple[float, float, float, float]  # พิกัดกรอบเหตุการณ์ (x1, y1, x2, y2) ในภาพ
    probabilities: Dict[str, float] = field(default_factory=dict)  # ความน่าจะเป็นครบทั้ง 5 คลาส
    rule_evidence: Dict[str, Any] = field(default_factory=dict)  # หลักฐานประกอบจากกฎฟิสิกส์/โซนถนน
    saved_snapshot_path: str = ""  # พาธไฟล์ภาพหลักฐานที่เซฟไว้บนเครื่อง
    alert_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])  # รหัสอ้างอิงเฉพาะของการแจ้งเตือนแต่ละครั้ง
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())  # เวลาที่เกิดแจ้งเตือนมาตรฐาน UTC

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_recipients(raw: str | Sequence[str]) -> List[str]:
    items = [raw] if isinstance(raw, str) else list(raw)  # items: รายการข้อความอีเมลตั้งต้น
    # out: รายชื่ออีเมลผู้รับที่แยกด้วย ,/; และตรวจสอบรูปแบบแล้วทุกตัว
    out = [validate_email_address(t.strip()) for it in items for t in str(it).replace(";", ",").split(",") if t.strip()]
    if not out:
        raise ValueError("At least one valid email recipient is required.")
    return list(dict.fromkeys(out))


class EmailAlertNotifier:
    """Hardened SMTP/TLS notifier (STARTTLS 587 / SMTPS 465) with SSRF guard and JPEG attachment."""

    def __init__(
        self, smtp_host: str, to_addrs: str | Sequence[str], from_addr: Optional[str] = None,
        smtp_port: int = 587, username: Optional[str] = None, password: Optional[str] = None,
        use_ssl: bool = False, allow_private_smtp: bool = False, max_retries: int = 3,
        dead_letter_path: str | Path = "logs/alerts_email_dead_letter.jsonl",
        smtp_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.host = validate_smtp_host(smtp_host, smtp_port, allow_private_smtp)  # ชื่อโฮสต์เซิร์ฟเวอร์ SMTP ที่ผ่านการตรวจ SSRF แล้ว
        self.port, self.to_addrs = int(smtp_port), parse_recipients(to_addrs)  # port: พอร์ต SMTP, to_addrs: ลิสต์อีเมลผู้รับ
        self.user = username.strip() if isinstance(username, str) and username.strip() else None  # ชื่อผู้ใช้สำหรับล็อกอิน SMTP
        self.from_addr = validate_email_address(from_addr or self.user or self.to_addrs[0])  # อีเมลผู้ส่ง (From)
        self._pwd = password if password is not None else os.environ.get("CCTV_SMTP_PASSWORD")  # รหัสผ่าน/App Password ของ SMTP
        self.use_ssl, self.max_retries = bool(use_ssl), max(1, int(max_retries))  # use_ssl: โหมด SMTPS (465), max_retries: จำนวนครั้งลองส่งซ้ำ
        # dead_letter_path: ไฟล์บันทึกอีเมลที่ส่งพลาด, _factory: ตัวสร้าง SMTP client (ใช้ตอนเทส), _lock: ล็อกกันเขียนไฟล์ชนกัน
        self.dead_letter_path, self._factory, self._lock = Path(dead_letter_path), smtp_factory, threading.Lock()

    def build_message(self, payload: Dict[str, Any]) -> EmailMessage:
        # cam/atype/conf: รหัสกล้อง, ประเภทเหตุ และความมั่นใจที่ล้างอักขระอันตรายแล้วสำหรับใส่หัวข้ออีเมล
        cam, atype, conf = sanitize_header_value(payload.get("camera_id", "cam"), 64), sanitize_header_value(payload.get("accident_type", "accident"), 64), float(payload.get("confidence", 0.0))
        msg = EmailMessage()  # msg: ออบเจ็กต์ข้อความอีเมล MIME
        msg["From"], msg["To"] = self.from_addr, ", ".join(self.to_addrs)
        msg["Subject"] = sanitize_header_value(f"[CCTV Accident Alert] {atype} ({conf:.1%}) — {cam}")
        msg["X-Alert-Id"] = sanitize_header_value(payload.get("alert_id", ""), 64)
        safe = redact_paths(payload)  # safe: ข้อมูลแจ้งเตือนที่ตัดพาธเต็มในเครื่องออกแล้ว
        msg.set_content(f"CCTV Accident Alert\nID: {safe.get('alert_id')}\nTime: {safe.get('timestamp_utc')}\nCamera: {cam}\nType: {atype} ({conf:.2%})\nBBox: {safe.get('bbox_xyxy')}\nProbs: {json.dumps(safe.get('probabilities', {}))}")
        snap = Path(str(payload.get("saved_snapshot_path", "")))  # snap: พาธภาพหลักฐาน JPEG ที่จะแนบไปกับอีเมล
        if snap.is_file() and 0 < snap.stat().st_size <= MAX_ATTACH_BYTES:
            msg.add_attachment(snap.read_bytes(), maintype="image", subtype="jpeg", filename=sanitize_header_value(snap.name, 100))
        return msg

    def send(self, payload: Dict[str, Any]) -> bool:
        # msg: อีเมลที่พร้อมส่ง, ctx: TLS context มาตรฐาน, err: ข้อความ error ล่าสุดกรณีส่งไม่สำเร็จ
        msg, ctx, err = self.build_message(payload), ssl.create_default_context(), ""
        for i in range(self.max_retries):
            try:
                # cm: ตัวจัดการเชื่อมต่อ SMTP (รองรับทั้ง custom factory, SMTPS 465 และ STARTTLS 587)
                cm = self._factory(self.host, self.port, timeout=15.0) if self._factory else (
                    smtplib.SMTP_SSL(self.host, self.port, timeout=15.0, context=ctx) if self.use_ssl else smtplib.SMTP(self.host, self.port, timeout=15.0)
                )
                with cm as srv:  # srv: เซสชันการเชื่อมต่อกับเซิร์ฟเวอร์ SMTP
                    if not self.use_ssl and not self._factory:
                        srv.ehlo(); srv.starttls(context=ctx); srv.ehlo()
                    if self.user and self._pwd:
                        srv.login(self.user, self._pwd)
                    srv.send_message(msg, from_addr=self.from_addr, to_addrs=self.to_addrs)
                return True
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                if i + 1 < self.max_retries:
                    time.sleep(min(2.0**i, 4.0))
        append_jsonl_secure(self.dead_letter_path, {"error": err, "alert": redact_paths(payload)}, self._lock)
        return False

    def __call__(self, payload: Dict[str, Any]) -> bool:
        return self.send(payload)


class AlertDispatcher:
    """Rate-limited dispatcher saving 0600 snapshots/JSONL and sending HMAC webhooks + email."""

    def __init__(
        self, log_path: str | Path = "logs/alerts.jsonl", snapshot_dir: str | Path = "logs/alert_snapshots",
        dead_letter_path: str | Path = "logs/alerts_dead_letter.jsonl", webhook_url: Optional[str] = None,
        webhook_secret: Optional[str] = None, allow_insecure_webhook: bool = False, allow_private_webhook: bool = False,
        cooldown_seconds: float = 15.0, max_per_min: int = 30, notifiers: Sequence[Callable[[Dict[str, Any]], Any]] = (),
    ) -> None:
        # log_path: ไฟล์ log แจ้งเตือน, snap_dir: โฟลเดอร์เก็บรูปหลักฐาน, dl_path: ไฟล์ dead-letter ของ webhook ที่ส่งพลาด
        self.log_path, self.snap_dir, self.dl_path = Path(log_path), Path(snapshot_dir), Path(dead_letter_path)
        self.webhook_url = validate_webhook_url(webhook_url, allow_insecure_webhook, allow_private_webhook) if webhook_url else None  # URL ปลายทาง webhook
        self.webhook_secret = webhook_secret or os.environ.get("CCTV_WEBHOOK_SECRET")  # คีย์ลับใช้เซ็นลายเซ็น HMAC-SHA256
        # cooldown: ช่วงพักขั้นต่ำต่อกล้อง/ประเภทเหตุ (วินาที), max_per_min: จำกัดจำนวนแจ้งเตือนต่อนาที, notifiers: ช่องทางแจ้งเตือนเสริม (เช่น อีเมล)
        self.cooldown, self.max_per_min, self.notifiers = float(cooldown_seconds), int(max_per_min), list(notifiers)
        # _lock: ล็อก thread-safe, _last: เวลาส่งล่าสุดของแต่ละคู่ (กล้อง, ประเภทเหตุ), _win: ประวัติเวลาส่งภายใน 60 วินาทีล่าสุด
        self._lock, self._last, self._win = threading.Lock(), {}, []

    def _allow(self, cam: str, atype: str, now: float) -> bool:
        with self._lock:
            if now - self._last.get((cam, atype), -1e9) < self.cooldown:
                return False
            self._win = [t for t in self._win if now - t < 60.0]
            if len(self._win) >= self.max_per_min:
                return False
            self._last[(cam, atype)] = now; self._win.append(now)
            return True

    def dispatch(self, payload: AlertPayload, frame_bgr: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        cam = validate_camera_id(payload.camera_id)  # cam: รหัสกล้องที่ผ่านการตรวจความปลอดภัยแล้ว
        if not self._allow(cam, payload.accident_type, time.monotonic()):
            return None
        if frame_bgr is not None:
            self.snap_dir.mkdir(parents=True, exist_ok=True); harden_path(self.snap_dir, 0o700)
            sp = safe_join(self.snap_dir, f"{cam}_{payload.alert_id}.jpg")  # sp: พาธปลอดภัยสำหรับเซฟภาพ snapshot (สิทธิ์ 0600)
            cv2.imwrite(str(sp), frame_bgr); harden_path(sp, 0o600)
            payload.saved_snapshot_path = str(sp)
        data = payload.to_dict()  # data: ข้อมูลแจ้งเตือนแบบ dict สำหรับบันทึก log และส่งออกทุกช่องทาง
        append_jsonl_secure(self.log_path, data, self._lock)
        if self.webhook_url:
            # body: เนื้อหา JSON แบบไบต์ที่ redact พาธแล้ว, ts: เวลาส่งแบบ Unix timestamp (วินาที)
            body, ts = json.dumps(redact_paths(data), sort_keys=True).encode(), str(int(time.time()))
            # hdrs: HTTP headers สำหรับส่ง webhook พร้อมเวลาและรหัสแจ้งเตือน
            hdrs = {"Content-Type": "application/json", TIMESTAMP_HEADER: ts, ALERT_ID_HEADER: str(data["alert_id"])}
            if self.webhook_secret:
                hdrs[SIGNATURE_HEADER] = sign_payload(self.webhook_secret, ts, body)
            if not any(200 <= requests.post(self.webhook_url, data=body, headers=hdrs, timeout=5.0).status_code < 300 for _ in range(1)):
                append_jsonl_secure(self.dl_path, {"webhook_failed": True, "alert": redact_paths(data)}, self._lock)
        for fn in self.notifiers:  # fn: ฟังก์ชัน/ออบเจ็กต์แจ้งเตือนแต่ละช่องทาง (เช่น EmailAlertNotifier)
            try:
                fn(data)
            except Exception as exc:
                logger.warning("Notifier failed: %s", exc)
        return data
