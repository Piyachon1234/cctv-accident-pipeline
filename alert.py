# ระบบแจ้งเตือนอุบัติเหตุ CCTV ทางอีเมล (UTF-8 WHAT/WHERE/WHEN, GPS, เวลาไทย UTC+7, Cooldown, Log 0600)
import argparse, json, math, os, re, smtplib, ssl, time
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

ENV_PATH, LOG_PATH, CAMERAS_PATH = Path(".env"), Path("results/alerts_log.jsonl"), Path("cameras.json")
LAST_ALERT_TIME, LAST_DRY_RUN_TIME = {}, {}
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
IMAGE_MIME_SUBTYPES = {".png": "png", ".webp": "webp", ".bmp": "bmp", ".gif": "gif", ".jpg": "jpeg", ".jpeg": "jpeg"}
try: BANGKOK_TZ = ZoneInfo("Asia/Bangkok")
except Exception: BANGKOK_TZ = timezone(timedelta(hours=7), name="ICT")

# ล้างอักขระควบคุม C0/DEL ตรวจเลขจำกัดช่วง (ปฏิเสธ bool/NaN/Inf) โหลด .env (setdefault) และเวลาไทย UTC+7
def _clean(text) -> str: return " ".join(_CTRL_RE.sub(" ", str(text)).split())
def _num(val, lim: float | None = None) -> float | None:
    try: return n if val is not None and not isinstance(val, bool) and math.isfinite(n := float(val)) and (lim is None or abs(n) <= lim) else None
    except (TypeError, ValueError): return None

def load_env_file(env_path: Path | None = None) -> None:
    for raw in (p.read_text(encoding="utf-8").splitlines() if (p := ENV_PATH if env_path is None else Path(env_path)).is_file() else ()):
        if (s := raw.strip()) and not s.startswith("#") and "=" in s:
            k, v = (x.strip() for x in s.split("=", 1))
            if k := k.removeprefix("export ").strip(): os.environ.setdefault(k, v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'" else v)
load_env_file()

def format_bangkok_time(dt: datetime | None = None) -> tuple[str, str]:
    loc = datetime.now(BANGKOK_TZ) if dt is None else (dt.replace(tzinfo=BANGKOK_TZ) if dt.tzinfo is None else dt.astimezone(BANGKOK_TZ))
    return f"{loc.day:02d}/{loc.month:02d}/{loc.year + 543} {loc:%H:%M:%S} น. (UTC+7)", loc.isoformat(timespec="seconds")

# รวมสถานที่ พิกัด GPS และลิงก์ Google Maps (ตรวจช่วง/ครบคู่ และล้าง GPS เมื่อกำหนดสถานที่เอง)
def resolve_location_fields(camera_id: str, location: str | None = None, lat: float | None = None, lon: float | None = None, cameras_path: str | Path | None = CAMERAS_PATH) -> tuple[str | None, float | None, float | None, str | None]:
    cam: dict = {}
    if location is None or (lat is None and lon is None):
        p = Path(CAMERAS_PATH if cameras_path is None else cameras_path)
        p = Path(__file__).resolve().parent / "cameras.json" if not p.is_file() and p == Path("cameras.json") else p
        with suppress(OSError, json.JSONDecodeError):
            if isinstance(reg := json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}, dict) and isinstance(e := reg.get(_clean(camera_id)), dict): cam = e
    cam_loc = cam.get("location") or None
    rlat, rlon = (lat, lon) if (lat is not None or lon is not None) else ((None, None) if (location is not None and _clean(location) != _clean(cam_loc or "")) else (cam.get("lat"), cam.get("lon")))
    rlat, rlon = (a, b) if (a := _num(rlat, 90.0)) is not None and (b := _num(rlon, 180.0)) is not None else (None, None)
    return (location if location is not None else cam_loc), rlat, rlon, (f"https://maps.google.com/?q={rlat:.6f},{rlon:.6f}" if rlat is not None else None)

# อ่านเวลาแจ้งเตือนล่าสุดต่อกล้องจาก RAM และ JSONL (แยก dry-run และทนไฟล์ UTF-8/JSON เสีย)
def get_last_alert_time(camera_id: str, log_path: str | Path | None = None, include_dry_run: bool = False) -> float:
    cam, lf = _clean(camera_id), (LOG_PATH if log_path is None else Path(log_path))
    last_t = max((c.get(k, 0.0) for c in ((LAST_DRY_RUN_TIME, LAST_ALERT_TIME) if include_dry_run else (LAST_ALERT_TIME,)) for k in (camera_id, cam)), default=0.0)
    with suppress(OSError):
        for line in reversed(lf.read_text(encoding="utf-8", errors="replace").splitlines() if lf.is_file() else ()):
            with suppress(json.JSONDecodeError):
                if isinstance(rec := json.loads(line) if line.strip() else None, dict) and rec.get("camera_id") in (camera_id, cam) and (include_dry_run or not bool(rec.get("dry_run", False))) and (ep := _num(rec.get("epoch_time"))) is not None: return max(last_t, ep)
    return last_t

# สร้างอีเมล MIME UTF-8 ภาษาไทย (WHAT/WHERE/WHEN) ตรวจผู้รับ/ความมั่นใจ และแนบภาพหลักฐาน
def build_alert_message(sender: str, to_email: str, accident_type: str, confidence: float, camera_id: str, timestamp: str, image_path: str | Path | None = None, location: str | None = None, lat: float | None = None, lon: float | None = None, cameras_path: str | Path | None = CAMERAS_PATH, video_timecode: str | None = None, frame_index: int | None = None, stage1_conf: float | None = None, timestamp_iso: str | None = None) -> tuple[EmailMessage, str]:
    clean_to = _clean(to_email)
    if clean_to.count("@") != 1 or any(ch in clean_to for ch in " ,;<>") or not all(clean_to.split("@")): raise ValueError(f"รูปแบบอีเมลผู้รับไม่ถูกต้อง: {to_email!r}")
    if (conf_val := _num(confidence)) is None: raise ValueError(f"ค่าความมั่นใจไม่ถูกต้อง: {confidence!r}")
    s1, c_type, c_cam, c_ts = _num(stage1_conf), _clean(accident_type), _clean(camera_id), _clean(timestamp)
    c_iso, c_tc = (_clean(timestamp_iso) if timestamp_iso else None), (_clean(video_timecode) if video_timecode else None)
    r_loc, r_lat, r_lon, maps_url = resolve_location_fields(c_cam, location, lat, lon, cameras_path)
    c_loc = _clean(r_loc) if r_loc else ""
    pos = f"{c_tc} (เฟรม #{int(frame_index)})" if (c_tc and frame_index is not None) else (c_tc or (f"เฟรม #{int(frame_index)}" if frame_index is not None else ""))
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = _clean(sender) or clean_to, clean_to, f"[CCTV Alert] ตรวจพบอุบัติเหตุ: {c_type} ({conf_val:.1%}) | {f'{c_loc} ({c_cam})' if c_loc else c_cam}"
    body = [
        "แจ้งเตือนตรวจพบอุบัติเหตุทางถนนจากระบบกล้อง CCTV อัตโนมัติ", "", "[เกิดอะไรขึ้น / WHAT]", f"- ประเภทเหตุการณ์: {c_type}", f"- ความมั่นใจ Stage 2 (ยืนยันอุบัติเหตุ): {conf_val:.2%}",
        *([f"- ความมั่นใจ Stage 1 (YOLO26m): {s1:.2%}"] if s1 is not None else []), "", "[สถานที่เกิดเหตุ / WHERE]", f"- สถานที่: {c_loc or f'ไม่ระบุสถานที่ ({c_cam})'}", f"- รหัสกล้อง: {c_cam}",
        *([f"- พิกัด GPS: {r_lat:.6f}, {r_lon:.6f}", f"- แผนที่ Google Maps: {maps_url}"] if maps_url else ["- พิกัด GPS: ไม่ระบุ"]), "", "[วัน-เวลาที่ตรวจพบ / WHEN]", f"- เวลาประเทศไทย: {c_ts}",
        *([f"- มาตรฐาน ISO-8601: {c_iso}"] if c_iso else []), *([f"- ตำแหน่งในวิดีโอ: {pos}"] if pos else []),
    ]
    msg.set_content("\n".join(body) + "\n", subtype="plain", charset="utf-8")
    attached = ""
    if image_path and (img := Path(image_path)).is_file():
        msg.add_attachment(img.read_bytes(), maintype="image", subtype=IMAGE_MIME_SUBTYPES.get(img.suffix.lower(), "jpeg"), filename=(attached := _clean(img.name) or "evidence.jpg"))
    return msg, attached

# ส่งอีเมลผ่าน Verified TLS (465 SSL / 587 STARTTLS) หรือ dry-run พร้อม Cooldown และบันทึก Log 0600
def send_email_alert(to_email: str, accident_type: str = "accident", confidence: float = 0.0, camera_id: str = "cam_01", image_path: str | Path | None = None, smtp_host: str | None = None, smtp_port: int | None = None, smtp_user: str | None = None, smtp_password: str | None = None, use_ssl: bool = False, cooldown_sec: float = 15.0, dry_run: bool = False, log_path: str | Path | None = None, location: str | None = None, lat: float | None = None, lon: float | None = None, cameras_path: str | Path | None = CAMERAS_PATH, video_timecode: str | None = None, frame_index: int | None = None, stage1_conf: float | None = None) -> bool:
    cam, log_file, now = _clean(camera_id), (LOG_PATH if log_path is None else Path(log_path)), time.time()
    if cooldown_sec > 0 and now - (last_t := get_last_alert_time(cam, log_file, include_dry_run=dry_run)) < cooldown_sec:
        print(f"[ข้าม] กล้อง {cam} เพิ่งแจ้งเตือนไปเมื่อ {now - last_t:.1f} วินาทีก่อน (cooldown={cooldown_sec}s)")
        return False
    load_env_file()
    host, env_p = (smtp_host or os.environ.get("SMTP_HOST", "")).strip() or "smtp.gmail.com", os.environ.get("SMTP_PORT", "").strip()
    port = int(smtp_port) if smtp_port is not None else (465 if (use_ssl and env_p in ("", "587")) else (int(env_p) if env_p.isdigit() else (465 if use_ssl else 587)))
    user, pw = (smtp_user or os.environ.get("SMTP_USER", "")).strip(), (smtp_password or os.environ.get("SMTP_PASSWORD", ""))
    ts_th, ts_iso = format_bangkok_time(now_dt := datetime.now(BANGKOK_TZ))
    r_loc, r_lat, r_lon, maps_url = resolve_location_fields(cam, location, lat, lon, cameras_path)
    msg, attached = build_alert_message(user or to_email, to_email, accident_type, confidence, cam, ts_th, image_path, location, lat, lon, cameras_path, video_timecode, frame_index, stage1_conf, ts_iso)
    if dry_run:
        print(f"=== [DRY RUN] ตัวอย่างอีเมลแจ้งเตือน ===\nTo: {msg['To']}\nSubject: {msg['Subject']}\nAttachment: {attached or 'ไม่มี'}" + (f"\n{b.get_content().strip()}" if (b := msg.get_body(("plain",))) else ""))
    else:
        if not user or not pw: raise ValueError("กรุณาระบุ --smtp-user และตั้งค่าตัวแปรแวดล้อม SMTP_PASSWORD (หรือ App Password) ก่อนส่งจริง")
        ctx = ssl.create_default_context()
        with (smtplib.SMTP_SSL(host, port, timeout=15, context=ctx) if use_ssl else smtplib.SMTP(host, port, timeout=15)) as srv:
            if not use_ssl: srv.starttls(context=ctx)
            srv.login(user, pw)
            srv.send_message(msg)
        print(f"[ส่งสำเร็จ] ส่งอีเมลแจ้งเตือนไปยัง {msg['To']} เรียบร้อยแล้ว")
    (LAST_DRY_RUN_TIME if dry_run else LAST_ALERT_TIME)[cam] = now
    log_file.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "epoch_time": round(now, 3), "timestamp_th": ts_th, "timestamp_iso": ts_iso, "timestamp_utc": now_dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "camera_id": cam, "location": _clean(r_loc) if r_loc else "",
        "lat": round(r_lat, 6) if r_lat is not None else None, "lon": round(r_lon, 6) if r_lon is not None else None, "maps_url": maps_url, "accident_type": _clean(accident_type), "confidence": round(float(confidence), 4),
        "stage1_conf": round(s1, 4) if (s1 := _num(stage1_conf)) is not None else None, "video_timecode": _clean(video_timecode) if video_timecode else None, "frame_index": int(frame_index) if frame_index is not None else None, "to_email": msg["To"], "attachment": attached, "dry_run": dry_run,
    }
    with os.fdopen(os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as fh: fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    with suppress(OSError): os.chmod(log_file, 0o600)
    return True

# โหมด Standalone CLI สำหรับทดสอบแจ้งเตือนแยกจากโมเดล AI
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ส่งอีเมลแจ้งเตือนอุบัติเหตุ CCTV พร้อมสถานที่และเวลาไทย")
    for fl, kw in (
        ("--to", dict(dest="to_email", default=os.environ.get("ALERT_EMAIL") or None, help="อีเมลผู้รับ (.env)")), ("--type", dict(dest="accident_type", default="accident", help="ประเภทอุบัติเหตุ")), ("--confidence", dict(type=float, default=0.90, help="ความมั่นใจ Stage 2")), ("--stage1-conf", dict(type=float, default=None, help="ความมั่นใจ Stage 1")),
        ("--camera", dict(dest="camera_id", default="cam_01", help="รหัสกล้อง")), ("--location", dict(default=None, help="ชื่อสถานที่เอง")), ("--lat", dict(type=float, default=None, help="ละติจูด GPS")), ("--lon", dict(type=float, default=None, help="ลองจิจูด GPS")),
        ("--cameras", dict(dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธ cameras.json")), ("--video-timecode", dict(default=None, help="เวลาในวิดีโอ")), ("--frame-index", dict(type=int, default=None, help="หมายเลขเฟรม")), ("--image", dict(dest="image_path", default=None, help="พาธภาพหลักฐาน")),
        ("--smtp-host", dict(default=None, help="เซิร์ฟเวอร์ SMTP")), ("--smtp-port", dict(type=int, default=None, help="พอร์ต SMTP (587/465)")), ("--smtp-user", dict(default=None, help="อีเมลผู้ส่ง SMTP")), ("--ssl", dict(dest="use_ssl", action="store_true", help="ใช้ SMTPS (465)")),
        ("--cooldown", dict(dest="cooldown_sec", type=float, default=15.0, help="เวลารอส่งซ้ำ")), ("--log-path", dict(type=Path, default=None, help="พาธ log JSONL")), ("--dry-run", dict(action="store_true", help="โหมดทดสอบ")),
    ): p.add_argument(fl, **kw)
    args = p.parse_args()
    if not args.to_email: p.error("กรุณาระบุ --to หรือตั้งค่าตัวแปร ALERT_EMAIL ในไฟล์ .env")
    send_email_alert(**vars(args))
