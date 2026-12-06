"""ระบบแจ้งเตือนอุบัติเหตุทางอีเมลแบบเรียบง่าย (ใช้ไลบรารีมาตรฐาน Python smtplib + EmailMessage)"""

import argparse
import json
import os
import smtplib
import ssl
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

# --- ค่าคงที่และตัวแปรเก็บเวลาแจ้งเตือนล่าสุด ---
ENV_PATH = Path(".env")                      # ไฟล์เก็บรหัสผ่าน SMTP ในเครื่อง (ถูกกันไว้ใน .gitignore ไม่ขึ้น GitHub)
LOG_PATH = Path("results/alerts_log.jsonl")  # ไฟล์บันทึกประวัติการแจ้งเตือนทั้งหมด
LAST_ALERT_TIME: dict[str, float] = {}       # จำเวลาแจ้งเตือนล่าสุดของแต่ละกล้องในหน่วยความจำ


def load_env_file(env_path: Path = ENV_PATH) -> None:
    """อ่านค่าตัวแปร (เช่น SMTP_USER, SMTP_PASSWORD, ALERT_EMAIL) จากไฟล์ .env เข้าสู่ os.environ"""
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_env_file()


def get_last_alert_time(camera_id: str) -> float:
    """อ่านเวลาแจ้งเตือนล่าสุดของกล้องนี้จากทั้ง RAM และไฟล์ log (เพื่อให้ cooldown ทำงานแม้เรียกผ่าน CLI แยกครั้ง)"""
    last_t = LAST_ALERT_TIME.get(camera_id, 0.0)
    if LOG_PATH.exists():
        for line in reversed(LOG_PATH.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("camera_id") == camera_id and "epoch_time" in rec:
                    return max(last_t, float(rec["epoch_time"]))
            except (json.JSONDecodeError, ValueError):
                continue
    return last_t


def send_email_alert(
    to_email: str,
    accident_type: str = "accident",
    confidence: float = 0.0,
    camera_id: str = "cam_01",
    image_path: str | Path | None = None,
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    smtp_user: str | None = None,
    smtp_password: str | None = None,
    use_ssl: bool = False,
    cooldown_sec: float = 15.0,
    dry_run: bool = False,
) -> bool:
    """ส่งอีเมลแจ้งเตือนอุบัติเหตุพร้อมแนบภาพหลักฐาน (รองรับโหมด dry_run สำหรับทดสอบโดยไม่ต้องต่อเซิร์ฟเวอร์)"""
    now = time.time()                           # เวลาปัจจุบัน (Unix timestamp วินาที)
    last_time = get_last_alert_time(camera_id)  # เวลาแจ้งเตือนครั้งก่อนของกล้องนี้
    if now - last_time < cooldown_sec:
        print(f"[ข้าม] กล้อง {camera_id} เพิ่งแจ้งเตือนไปเมื่อ {now - last_time:.1f} วินาทีก่อน (cooldown={cooldown_sec}s)")
        return False

    # อ่านค่าตั้งต้นของเซิร์ฟเวอร์อีเมลจากพารามิเตอร์หรือตัวแปรแวดล้อม/.env (รองรับ Gmail เป็นค่าเริ่มต้น)
    load_env_file()
    host = smtp_host or os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(smtp_port or os.environ.get("SMTP_PORT", "465" if use_ssl else "587"))
    user = smtp_user or os.environ.get("SMTP_USER", "")
    password = smtp_password or os.environ.get("SMTP_PASSWORD", "")
    sender = user or to_email  # อีเมลผู้ส่ง
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")  # เวลาเกิดเหตุ

    # สร้างเนื้อหาอีเมล
    msg = EmailMessage()  # ออบเจ็กต์อีเมลมาตรฐานของ Python
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = f"[CCTV Alert] ตรวจพบอุบัติเหตุ ({accident_type}) ความมั่นใจ {confidence:.1%} - {camera_id}"
    msg.set_content(
        f"แจ้งเตือนตรวจพบอุบัติเหตุจากกล้อง CCTV\n"
        f"- เวลา: {timestamp}\n"
        f"- กล้อง: {camera_id}\n"
        f"- ประเภท: {accident_type}\n"
        f"- ความมั่นใจ: {confidence:.2%}\n"
    )

    # แนบไฟล์ภาพหลักฐาน (รองรับ .jpg และ .png)
    attached_file = ""  # ชื่อไฟล์ภาพที่แนบสำเร็จ
    if image_path and Path(image_path).is_file():
        img_file = Path(image_path)
        subtype = "png" if img_file.suffix.lower() == ".png" else "jpeg"  # ชนิดไฟล์ภาพ MIME
        msg.add_attachment(img_file.read_bytes(), maintype="image", subtype=subtype, filename=img_file.name)
        attached_file = img_file.name

    # ส่งอีเมลจริง หรือจำลองการส่งในโหมด dry_run
    if dry_run:
        print("=== [DRY RUN] ตัวอย่างอีเมลแจ้งเตือน ===")
        print(f"To: {to_email}\nSubject: {msg['Subject']}\nAttachment: {attached_file or 'ไม่มี'}")
    else:
        if not user or not password:
            raise ValueError("กรุณาระบุ --smtp-user และตั้งค่าตัวแปรแวดล้อม SMTP_PASSWORD (หรือ App Password) ก่อนส่งจริง")
        ssl_ctx = ssl.create_default_context()  # การเข้ารหัส TLS มาตรฐาน
        if use_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=15, context=ssl_ctx) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as server:
                server.starttls(context=ssl_ctx)
                server.login(user, password)
                server.send_message(msg)
        print(f"[ส่งสำเร็จ] ส่งอีเมลแจ้งเตือนไปยัง {to_email} เรียบร้อยแล้ว")

    # บันทึกประวัติแจ้งเตือนลงไฟล์ log และอัปเดตเวลา cooldown
    LAST_ALERT_TIME[camera_id] = now
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "epoch_time": round(now, 3),
        "timestamp_utc": timestamp,
        "camera_id": camera_id,
        "accident_type": accident_type,
        "confidence": round(float(confidence), 4),
        "to_email": to_email,
        "attachment": attached_file,
        "dry_run": dry_run,
    }
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ส่งอีเมลแจ้งเตือนอุบัติเหตุจากกล้อง CCTV")
    parser.add_argument("--to", required=True, help="อีเมลผู้รับแจ้งเตือน")
    parser.add_argument("--type", dest="accident_type", default="accident", help="ประเภทอุบัติเหตุ")
    parser.add_argument("--confidence", type=float, default=0.90, help="ความมั่นใจของโมเดล (0.0-1.0)")
    parser.add_argument("--camera", default="cam_01", help="รหัสกล้อง CCTV")
    parser.add_argument("--image", default=None, help="พาธไฟล์รูปภาพหลักฐานที่ต้องการแนบ (.jpg/.png)")
    parser.add_argument("--smtp-host", default=None, help="เซิร์ฟเวอร์ SMTP (ค่าเริ่มต้น smtp.gmail.com)")
    parser.add_argument("--smtp-port", type=int, default=None, help="พอร์ต SMTP (587 STARTTLS / 465 SSL)")
    parser.add_argument("--smtp-user", default=None, help="อีเมลผู้ส่งสำหรับล็อกอิน SMTP")
    parser.add_argument("--ssl", action="store_true", help="ใช้การเชื่อมต่อแบบ SMTPS (พอร์ต 465)")
    parser.add_argument("--cooldown", type=float, default=15.0, help="เวลารอขั้นต่ำก่อนส่งซ้ำ (วินาที)")
    parser.add_argument("--dry-run", action="store_true", help="โหมดทดสอบ (ไม่ส่งอีเมลจริง แค่พิมพ์ตัวอย่างและบันทึกลง log)")
    args = parser.parse_args()

    send_email_alert(
        to_email=args.to,
        accident_type=args.accident_type,
        confidence=args.confidence,
        camera_id=args.camera,
        image_path=args.image,
        smtp_host=args.smtp_host,
        smtp_port=args.smtp_port,
        smtp_user=args.smtp_user,
        use_ssl=args.ssl,
        cooldown_sec=args.cooldown,
        dry_run=args.dry_run,
    )
