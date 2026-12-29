# แจ้งเตือนอุบัติเหตุทางอีเมล (Gmail SMTP TLS + พิกัดกล้อง + เวลาไทย UTC+7)
import json, os, smtplib, ssl, time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

BKK_TZ, LAST_SENT = timezone(timedelta(hours=7)), {}

def load_env(path: Path = Path(".env")) -> None:
    if path.is_file():
        for s in (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()):
            if s and not s.startswith("#") and "=" in s:
                k, v = (x.strip() for x in s.split("=", 1))
                os.environ.setdefault(k, v.strip("\"'"))

def send_email_alert(to_email: str, accident_type: str, confidence: float, camera_id: str = "cam_01", image_path: Path | None = None, cooldown_sec: float = 15.0) -> bool:
    if (now := time.time()) - LAST_SENT.get(camera_id, 0.0) < cooldown_sec:
        return False
    load_env()
    user, pw = os.environ.get("SMTP_USER", ""), os.environ.get("SMTP_PASSWORD", "")
    if not user or not pw:
        raise ValueError("กรุณาตั้งค่า SMTP_USER และ SMTP_PASSWORD ใน .env")
    cam = (json.loads(Path("cameras.json").read_text(encoding="utf-8")) if Path("cameras.json").is_file() else {}).get(camera_id, {})
    loc, lat, lon, dt = cam.get("location", camera_id), cam.get("lat"), cam.get("lon"), datetime.now(BKK_TZ)
    ts = f"{dt.day:02d}/{dt.month:02d}/{dt.year + 543} {dt:%H:%M:%S} น. (UTC+7)"
    msg = EmailMessage()
    msg["From"], msg["To"] = user, to_email
    msg["Subject"] = f"[CCTV Alert] ตรวจพบอุบัติเหตุ: {accident_type} ({confidence:.1%}) | {loc} ({camera_id})"
    body = [f"ประเภทเหตุการณ์: {accident_type}", f"ความมั่นใจ: {confidence:.2%}", f"สถานที่: {loc} ({camera_id})", *([] if lat is None or lon is None else [f"Google Maps: https://maps.google.com/?q={lat:.6f},{lon:.6f}"]), f"เวลา: {ts}"]
    msg.set_content("\n".join(body) + "\n", subtype="plain", charset="utf-8")
    if image_path and (p := Path(image_path)).is_file():
        msg.add_attachment(p.read_bytes(), maintype="image", subtype=p.suffix.lstrip(".").lower().replace("jpg", "jpeg") or "jpeg", filename=p.name)
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as srv:
        srv.starttls(context=ssl.create_default_context())
        srv.login(user, pw)
        srv.send_message(msg)
    LAST_SENT[camera_id] = now
    print(f"[ส่งแจ้งเตือนแล้ว] {accident_type} ({confidence:.1%}) -> {to_email}")
    return True
