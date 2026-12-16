"""ระบบแจ้งเตือนอุบัติเหตุทางอีเมลพร้อมพิกัดสถานที่และเวลาประเทศไทย (ใช้ไลบรารีมาตรฐาน Python)"""

import argparse
import json
import math
import os
import re
import smtplib
import ssl
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo


def _load_bangkok_tz():
    """โหลดเขตเวลา Asia/Bangkok พร้อม fallback เป็น UTC+7 คงที่เมื่อระบบไม่มี tzdata"""
    try:
        return ZoneInfo("Asia/Bangkok")
    except Exception:
        return timezone(timedelta(hours=7), name="ICT")


# --- ค่าคงที่หลักและสถานะ cooldown ---
ENV_PATH = Path(".env")                      # ไฟล์เก็บรหัสผ่าน SMTP ในเครื่อง (กันไว้ใน .gitignore)
LOG_PATH = Path("results/alerts_log.jsonl")  # ไฟล์บันทึกประวัติการแจ้งเตือนทั้งหมด
CAMERAS_PATH = Path("cameras.json")          # ทะเบียนกล้อง CCTV (ชื่อสถานที่ ถนน จังหวัด พิกัด GPS)
BANGKOK_TZ = _load_bangkok_tz()              # เขตเวลาประเทศไทย (UTC+7 พร้อม fallback ข้ามแพลตฟอร์ม)
LAST_ALERT_TIME: dict[str, float] = {}       # จำเวลาแจ้งเตือนจริงล่าสุดของแต่ละกล้อง (ไม่ปนกับ dry-run)
LAST_DRY_RUN_TIME: dict[str, float] = {}     # จำเวลาจำลองแจ้งเตือนของโหมด dry-run แยกต่างหาก
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")   # กรองอักขระควบคุม C0 และ DEL ทุกตัวออกจากหัวอีเมล
IMAGE_MIME_SUBTYPES = {".png": "png", ".webp": "webp", ".bmp": "bmp", ".gif": "gif", ".jpg": "jpeg", ".jpeg": "jpeg"}


def load_env_file(env_path: Path | None = None) -> None:
    """อ่านค่าตัวแปร (SMTP_USER, SMTP_PASSWORD, ALERT_EMAIL) จากไฟล์ .env เข้าสู่ os.environ"""
    path = ENV_PATH if env_path is None else Path(env_path)
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip().removeprefix("export ").strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


load_env_file()


def _clean_header(text: str) -> str:
    """ลบอักขระควบคุม C0 และ DEL (รวม CR/LF) เพื่อป้องกัน Email Header Injection"""
    return " ".join(_CTRL_RE.sub(" ", str(text)).split())


def _safe_coord(val, limit: float = 180.0) -> float | None:
    """แปลงค่าพิกัดเป็น float ที่สมบูรณ์และอยู่ในช่วงที่ถูกต้อง (กรอง bool/NaN/Inf ออก)"""
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
        return num if (math.isfinite(num) and abs(num) <= limit) else None
    except (TypeError, ValueError):
        return None


def load_camera_info(camera_id: str, cameras_path: str | Path | None = CAMERAS_PATH) -> dict:
    """ค้นหาข้อมูลสถานที่และพิกัด GPS ของกล้องจาก cameras.json (คืน dict ว่างหากไม่พบ)"""
    path = Path(CAMERAS_PATH if cameras_path is None else cameras_path)
    if not path.is_file() and path == Path("cameras.json"):
        path = Path(__file__).resolve().parent / "cameras.json"
    try:
        registry = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}
    entry = registry.get(_clean_header(camera_id)) if isinstance(registry, dict) else None
    if not isinstance(entry, dict):
        return {}
    info = {k: entry[k] for k in ("location", "road", "province") if entry.get(k)}
    lat_v, lon_v = _safe_coord(entry.get("lat"), 90.0), _safe_coord(entry.get("lon"), 180.0)
    return info | ({"lat": lat_v, "lon": lon_v} if (lat_v is not None and lon_v is not None) else {})


def format_bangkok_time(dt: datetime | None = None) -> tuple[str, str]:
    """แปลงเวลาเป็นเขตเวลาประเทศไทย (Asia/Bangkok) คืนค่า (รูปแบบ พ.ศ. ภาษาไทย, ISO-8601)"""
    local_dt = datetime.now(BANGKOK_TZ) if dt is None else (
        dt.replace(tzinfo=BANGKOK_TZ) if dt.tzinfo is None else dt.astimezone(BANGKOK_TZ)
    )
    thai_be = f"{local_dt.day:02d}/{local_dt.month:02d}/{local_dt.year + 543} {local_dt:%H:%M:%S} น. (UTC+7)"
    return thai_be, local_dt.isoformat(timespec="seconds")


def build_maps_url(lat: float | None, lon: float | None) -> str | None:
    """สร้างลิงก์ Google Maps แบบคลิกได้จากพิกัดละติจูดและลองจิจูด"""
    a, b = _safe_coord(lat, 90.0), _safe_coord(lon, 180.0)
    return f"https://maps.google.com/?q={a:.6f},{b:.6f}" if (a is not None and b is not None) else None


def resolve_location_fields(
    camera_id: str, location: str | None = None, lat: float | None = None, lon: float | None = None,
    cameras_path: str | Path | None = CAMERAS_PATH,
) -> tuple[str | None, float | None, float | None, str | None]:
    """รวมสถานที่และพิกัด GPS โดยใช้ค่าที่ระบุตรงก่อน (หากระบุ location เองไม่ตรงกล้อง จะไม่ดึงพิกัดกล้องเดิมมาปน)"""
    cam = load_camera_info(camera_id, cameras_path) if (location is None or (lat is None and lon is None)) else {}
    cam_loc = cam.get("location")
    custom_loc = location is not None and _clean_header(location) != _clean_header(cam_loc or "")
    res_loc = location if location is not None else cam_loc
    if lat is not None or lon is not None:
        res_lat, res_lon = _safe_coord(lat, 90.0), _safe_coord(lon, 180.0)
    elif custom_loc:
        res_lat = res_lon = None
    else:
        res_lat, res_lon = _safe_coord(cam.get("lat"), 90.0), _safe_coord(cam.get("lon"), 180.0)
    if res_lat is None or res_lon is None:
        res_lat = res_lon = None
    return res_loc, res_lat, res_lon, build_maps_url(res_lat, res_lon)


def get_last_alert_time(camera_id: str, log_path: Path | None = None, include_dry_run: bool = False) -> float:
    """อ่านเวลาแจ้งเตือนล่าสุดของกล้องนี้จาก RAM และไฟล์ log (แยก dry-run ออกจากการส่งจริงและกันไฟล์เสีย)"""
    clean_cam = _clean_header(camera_id)
    cache = LAST_DRY_RUN_TIME if include_dry_run else LAST_ALERT_TIME
    last_t = max(cache.get(camera_id, 0.0), cache.get(clean_cam, 0.0))
    if include_dry_run:
        last_t = max(last_t, LAST_ALERT_TIME.get(camera_id, 0.0), LAST_ALERT_TIME.get(clean_cam, 0.0))
    log_file = LOG_PATH if log_path is None else Path(log_path)
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines() if log_file.is_file() else []
    except OSError:
        return last_t
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict) or rec.get("camera_id") not in (camera_id, clean_cam):
                continue
            if not include_dry_run and bool(rec.get("dry_run", False)):
                continue
            raw_t = rec.get("epoch_time")
            if isinstance(raw_t, bool) or raw_t is None:
                continue
            epoch_t = float(raw_t)
            if math.isfinite(epoch_t):
                return max(last_t, epoch_t)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return last_t


def build_alert_message(
    sender: str, to_email: str, accident_type: str, confidence: float, camera_id: str, timestamp: str,
    image_path: str | Path | None = None, location: str | None = None, lat: float | None = None,
    lon: float | None = None, cameras_path: str | Path | None = CAMERAS_PATH,
    video_timecode: str | None = None, frame_index: int | None = None,
    stage1_conf: float | None = None, timestamp_iso: str | None = None,
) -> tuple[EmailMessage, str]:
    """สร้าง EmailMessage ภาษาไทย UTF-8 ระบุครบ WHAT/WHERE/WHEN พร้อมลิงก์ Google Maps และภาพหลักฐาน"""
    clean_to = _clean_header(to_email)
    if clean_to.count("@") != 1 or any(ch in clean_to for ch in " ,;<>") or not all(clean_to.split("@")):
        raise ValueError(f"รูปแบบอีเมลผู้รับไม่ถูกต้อง: {to_email!r}")
    conf_val = float(confidence)
    if not math.isfinite(conf_val):
        raise ValueError(f"ค่าความมั่นใจไม่ถูกต้อง: {confidence!r}")
    s1_val = float(stage1_conf) if stage1_conf is not None else None
    if s1_val is not None and not math.isfinite(s1_val):
        s1_val = None
    clean_type, clean_cam, clean_ts = _clean_header(accident_type), _clean_header(camera_id), _clean_header(timestamp)
    clean_iso = _clean_header(timestamp_iso) if timestamp_iso else None
    clean_tc = _clean_header(video_timecode) if video_timecode else None

    res_loc, res_lat, res_lon, maps_url = resolve_location_fields(clean_cam, location, lat, lon, cameras_path)
    clean_loc = _clean_header(res_loc) if res_loc else ""

    # จัดหัวข้อและเนื้อหาอีเมลครบ 3 ส่วน (WHAT / WHERE / WHEN)
    msg = EmailMessage()
    msg["From"], msg["To"] = _clean_header(sender) or clean_to, clean_to
    where_tag = f"{clean_loc} ({clean_cam})" if clean_loc else clean_cam
    msg["Subject"] = f"[CCTV Alert] ตรวจพบอุบัติเหตุ: {clean_type} ({conf_val:.1%}) | {where_tag}"

    lines = [
        "แจ้งเตือนตรวจพบอุบัติเหตุทางถนนจากระบบกล้อง CCTV อัตโนมัติ", "",
        "[เกิดอะไรขึ้น / WHAT]",
        f"- ประเภทเหตุการณ์: {clean_type}",
        f"- ความมั่นใจ Stage 2 (ยืนยันอุบัติเหตุ): {conf_val:.2%}",
    ]
    if s1_val is not None:
        lines.append(f"- ความมั่นใจ Stage 1 (YOLO26m): {s1_val:.2%}")

    lines.extend(["", "[สถานที่เกิดเหตุ / WHERE]", f"- สถานที่: {clean_loc or f'ไม่ระบุสถานที่ ({clean_cam})'}", f"- รหัสกล้อง: {clean_cam}"])
    if res_lat is not None and res_lon is not None and maps_url:
        lines.extend([f"- พิกัด GPS: {res_lat:.6f}, {res_lon:.6f}", f"- แผนที่ Google Maps: {maps_url}"])
    else:
        lines.append("- พิกัด GPS: ไม่ระบุ")

    lines.extend(["", "[วัน-เวลาที่ตรวจพบ / WHEN]", f"- เวลาประเทศไทย: {clean_ts}"])
    if clean_iso:
        lines.append(f"- มาตรฐาน ISO-8601: {clean_iso}")
    if clean_tc or frame_index is not None:
        pos = f"{clean_tc} (เฟรม #{int(frame_index)})" if (clean_tc and frame_index is not None) else (clean_tc or f"เฟรม #{int(frame_index)}")
        lines.append(f"- ตำแหน่งในวิดีโอ: {pos}")
    msg.set_content("\n".join(lines) + "\n", subtype="plain", charset="utf-8")

    attached = ""
    if image_path and Path(image_path).is_file():
        img = Path(image_path)
        safe_name = _clean_header(img.name) or "evidence.jpg"
        msg.add_attachment(img.read_bytes(), maintype="image", subtype=IMAGE_MIME_SUBTYPES.get(img.suffix.lower(), "jpeg"), filename=safe_name)
        attached = safe_name
    return msg, attached


def send_email_alert(
    to_email: str, accident_type: str = "accident", confidence: float = 0.0, camera_id: str = "cam_01",
    image_path: str | Path | None = None, smtp_host: str | None = None, smtp_port: int | None = None,
    smtp_user: str | None = None, smtp_password: str | None = None, use_ssl: bool = False,
    cooldown_sec: float = 15.0, dry_run: bool = False, log_path: str | Path | None = None,
    location: str | None = None, lat: float | None = None, lon: float | None = None,
    cameras_path: str | Path | None = CAMERAS_PATH, video_timecode: str | None = None,
    frame_index: int | None = None, stage1_conf: float | None = None,
) -> bool:
    """ส่งอีเมลแจ้งเตือนอุบัติเหตุพร้อมสถานที่ เวลาประเทศไทย และภาพหลักฐาน (รองรับ dry_run และ cooldown)"""
    clean_cam = _clean_header(camera_id)
    log_file = LOG_PATH if log_path is None else Path(log_path)
    now = time.time()
    last_time = get_last_alert_time(clean_cam, log_file, include_dry_run=dry_run)
    if cooldown_sec > 0 and now - last_time < cooldown_sec:
        print(f"[ข้าม] กล้อง {clean_cam} เพิ่งแจ้งเตือนไปเมื่อ {now - last_time:.1f} วินาทีก่อน (cooldown={cooldown_sec}s)")
        return False

    # อ่านค่า SMTP จากพารามิเตอร์หรือ .env/os.environ (ค่าเริ่มต้น Gmail STARTTLS 587 / SSL 465)
    load_env_file()
    host = (smtp_host or os.environ.get("SMTP_HOST", "")).strip() or "smtp.gmail.com"
    env_port = os.environ.get("SMTP_PORT", "").strip()
    default_port = 465 if (use_ssl and env_port in ("", "587")) else (int(env_port) if env_port.isdigit() else (465 if use_ssl else 587))
    port = int(smtp_port) if smtp_port is not None else default_port
    user = (smtp_user or os.environ.get("SMTP_USER", "")).strip()
    password = smtp_password or os.environ.get("SMTP_PASSWORD", "")

    # สร้างเวลาประเทศไทย (พ.ศ. UTC+7 + ISO-8601) และรวมพิกัดกล้องจาก cameras.json
    now_dt = datetime.now(BANGKOK_TZ)
    ts_th, ts_iso = format_bangkok_time(now_dt)
    ts_utc = now_dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    res_loc, res_lat, res_lon, maps_url = resolve_location_fields(clean_cam, location, lat, lon, cameras_path)

    msg, attached = build_alert_message(
        sender=user or to_email, to_email=to_email, accident_type=accident_type, confidence=confidence,
        camera_id=clean_cam, timestamp=ts_th, image_path=image_path, location=res_loc, lat=res_lat, lon=res_lon,
        cameras_path=cameras_path, video_timecode=video_timecode, frame_index=frame_index,
        stage1_conf=stage1_conf, timestamp_iso=ts_iso,
    )

    if dry_run:
        body_part = msg.get_body(preferencelist=("plain",))
        print(f"=== [DRY RUN] ตัวอย่างอีเมลแจ้งเตือน ===\nTo: {msg['To']}\nSubject: {msg['Subject']}\nAttachment: {attached or 'ไม่มี'}")
        if body_part is not None:
            print(body_part.get_content().strip())
    else:
        if not user or not password:
            raise ValueError("กรุณาระบุ --smtp-user และตั้งค่าตัวแปรแวดล้อม SMTP_PASSWORD (หรือ App Password) ก่อนส่งจริง")
        ctx = ssl.create_default_context()
        conn = smtplib.SMTP_SSL(host, port, timeout=15, context=ctx) if use_ssl else smtplib.SMTP(host, port, timeout=15)
        with conn as srv:
            if not use_ssl:
                srv.starttls(context=ctx)
            srv.login(user, password)
            srv.send_message(msg)
        print(f"[ส่งสำเร็จ] ส่งอีเมลแจ้งเตือนไปยัง {msg['To']} เรียบร้อยแล้ว")

    # บันทึกประวัติลง JSONL (ตั้งสิทธิ์ 0600) และอัปเดต cooldown แยกโหมดจริงกับ dry-run (ห้ามเก็บรหัสผ่านเด็ดขาด)
    if dry_run:
        LAST_DRY_RUN_TIME[clean_cam] = now
    else:
        LAST_ALERT_TIME[clean_cam] = now
    log_file.parent.mkdir(parents=True, exist_ok=True)
    s1_val = float(stage1_conf) if stage1_conf is not None else None
    s1_clean = round(s1_val, 4) if (s1_val is not None and math.isfinite(s1_val)) else None
    record = {
        "epoch_time": round(now, 3), "timestamp_th": ts_th, "timestamp_iso": ts_iso, "timestamp_utc": ts_utc,
        "camera_id": clean_cam, "location": _clean_header(res_loc) if res_loc else "",
        "lat": round(res_lat, 6) if res_lat is not None else None,
        "lon": round(res_lon, 6) if res_lon is not None else None,
        "maps_url": maps_url, "accident_type": _clean_header(accident_type), "confidence": round(float(confidence), 4),
        "stage1_conf": s1_clean,
        "video_timecode": _clean_header(video_timecode) if video_timecode else None,
        "frame_index": int(frame_index) if frame_index is not None else None,
        "to_email": msg["To"], "attachment": attached, "dry_run": dry_run,
    }
    fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    try:
        os.chmod(log_file, 0o600)
    except OSError:
        pass
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ส่งอีเมลแจ้งเตือนอุบัติเหตุจากกล้อง CCTV พร้อมสถานที่และเวลาประเทศไทย")
    p.add_argument("--to", dest="to_email", default=os.environ.get("ALERT_EMAIL"), help="อีเมลผู้รับ (อ่านจาก ALERT_EMAIL ใน .env อัตโนมัติ)")
    p.add_argument("--type", dest="accident_type", default="accident", help="ประเภทอุบัติเหตุ")
    p.add_argument("--confidence", type=float, default=0.90, help="ความมั่นใจ Stage 2 (0.0-1.0)")
    p.add_argument("--stage1-conf", type=float, default=None, help="ความมั่นใจ Stage 1 YOLO (0.0-1.0)")
    p.add_argument("--camera", dest="camera_id", default="cam_01", help="รหัสกล้อง CCTV (จับคู่พิกัดจาก cameras.json)")
    p.add_argument("--location", default=None, help="ระบุสถานที่เอง (แทนค่าใน cameras.json)")
    p.add_argument("--lat", type=float, default=None, help="ละติจูด GPS")
    p.add_argument("--lon", type=float, default=None, help="ลองจิจูด GPS")
    p.add_argument("--cameras", dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธไฟล์ cameras.json")
    p.add_argument("--video-timecode", default=None, help="เวลาในวิดีโอ (เช่น 00:12.40)")
    p.add_argument("--frame-index", type=int, default=None, help="หมายเลขเฟรมวิดีโอ")
    p.add_argument("--image", dest="image_path", default=None, help="พาธไฟล์ภาพหลักฐาน (.jpg/.png)")
    p.add_argument("--smtp-host", default=None, help="เซิร์ฟเวอร์ SMTP (ค่าเริ่มต้น smtp.gmail.com)")
    p.add_argument("--smtp-port", type=int, default=None, help="พอร์ต SMTP (587 STARTTLS / 465 SSL)")
    p.add_argument("--smtp-user", default=None, help="อีเมลผู้ส่ง SMTP")
    p.add_argument("--ssl", dest="use_ssl", action="store_true", help="ใช้การเชื่อมต่อ SMTPS (พอร์ต 465)")
    p.add_argument("--cooldown", dest="cooldown_sec", type=float, default=15.0, help="เวลารอขั้นต่ำก่อนส่งซ้ำ (วินาที)")
    p.add_argument("--log-path", type=Path, default=None, help="พาธไฟล์ log ประวัติแจ้งเตือน")
    p.add_argument("--dry-run", action="store_true", help="โหมดทดสอบ (จำลองส่งเมลและบันทึก log)")
    args = p.parse_args()
    if not args.to_email:
        p.error("กรุณาระบุ --to หรือตั้งค่าตัวแปร ALERT_EMAIL ในไฟล์ .env")
    send_email_alert(**vars(args))
