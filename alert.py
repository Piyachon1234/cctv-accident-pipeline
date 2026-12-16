"""ระบบแจ้งเตือนอุบัติเหตุทางถนนทางอีเมล พร้อมพิกัดสถานที่และเวลาประเทศไทย (Alerting & Audit Logging Module)

บทบาทในระบบ (Pipeline Role):
    เป็นโมดูลปลายน้ำ (Downstream Alerting Service) ที่ถูกเรียกใช้งานจาก `detect.py`
    เมื่อระบบ AI ยืนยันว่าเกิดอุบัติเหตุ และยังสามารถรันแบบเดี่ยว (Standalone CLI) เพื่อทดสอบการส่งอีเมลได้ด้วย
    จุดเด่นคือใช้เฉพาะ **Python Standard Library** ทั้งหมด ไม่ต้องติดตั้งไลบรารีภายนอกเพิ่มเติม

อินพุตหลัก (Inputs):
    - ข้อมูลเหตุการณ์จาก `detect.py` หรือ CLI: ประเภทอุบัติเหตุ, ความมั่นใจ Stage 2 (และ Stage 1 ถ้ามี),
      รหัสกล้อง CCTV, ตำแหน่งในวิดีโอ (Timecode / Frame Index) และพาธภาพหลักฐาน (Snapshot)
    - ไฟล์ทะเบียนกล้อง `cameras.json` (ชื่อสถานที่, ถนน, จังหวัด, พิกัดละติจูด/ลองจิจูด)
    - ไฟล์ตั้งค่าความลับ `.env` หรือตัวแปรแวดล้อมของระบบ (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL`)

เอาต์พุตหลัก (Outputs):
    - อีเมลภาษาไทยเข้ารหัส UTF-8 ครบโครงสร้าง WHAT / WHERE / WHEN พร้อมลิงก์ Google Maps และแนบภาพหลักฐาน
    - ไฟล์ประวัติการแจ้งเตือนแบบ JSON Lines (`results/alerts_log.jsonl`) สำหรับตรวจสอบย้อนหลังและคุม Cooldown ข้ามการรัน

การออกแบบด้านความปลอดภัยและความเสถียร (Security & Reliability Design):
    1. ป้องกัน Email Header Injection ด้วยการกรองอักขระควบคุม C0 และ DEL (`\\x00-\\x1f`, `\\x7f`) ออกจากทุก Header
    2. ตรวจสอบพิกัด GPS อย่างเข้มงวด (กัน `bool`, `NaN`, `Inf` และค่าเกินช่วง `±90°`/`±180°`)
       และล้างพิกัดกล้องเดิมทิ้งเมื่อผู้ใช้ระบุชื่อสถานที่ใหม่ (`--location`) เพื่อป้องกันพิกัดไม่ตรงสถานที่
    3. ป้องกันสแปมอีเมลด้วย Per-Camera Cooldown 2 ชั้น (RAM + JSONL) แยกโหมดทดสอบ `dry-run` ออกจากการส่งจริง
       และทนทานต่อไฟล์ Log ที่มี UTF-8 หรือบรรทัด JSON เสียหาย
    4. เข้ารหัสการส่งเมลแบบ Verified TLS (`ssl.create_default_context()`) รองรับทั้ง STARTTLS (587) และ SMTPS/SSL (465)
       พร้อมกำหนด Timeout ป้องกันโปรแกรมค้างเมื่อเครือข่ายขัดข้อง
    5. สร้างไฟล์ Log ด้วยสิทธิ์ `0o600` แบบ Atomic (`os.open`) และไม่บันทึกรหัสผ่าน SMTP ลง Log เด็ดขาด
"""

# --- นำเข้าไลบรารีมาตรฐานของ Python (Standard Library Only: ไม่พึ่งพาไลบรารีภายนอก) ---
import argparse                                  # รับและแปลงอาร์กิวเมนต์จาก Command Line (โหมด Standalone CLI)
import json                                      # อ่านทะเบียนกล้อง cameras.json และบันทึกประวัติลง alerts_log.jsonl
import math                                      # ตรวจความสมบูรณ์ของตัวเลขทศนิยมด้วย math.isfinite() กัน NaN/Inf
import os                                        # อ่านตัวแปรแวดล้อม (os.environ) และสร้างไฟล์ Log สิทธิ์ 0o600 แบบ Atomic
import re                                        # Regular Expression สำหรับล้างอักขระควบคุมออกจากหัวอีเมล
import smtplib                                   # โปรโตคอลส่งอีเมล SMTP (STARTTLS พอร์ต 587 / SMTPS พอร์ต 465)
import ssl                                       # สร้างบริบท TLS/SSL ที่ตรวจสอบใบรับรองเซิร์ฟเวอร์ (Verified TLS)
import time                                      # ดึงเวลา Unix Epoch ปัจจุบันเพื่อคำนวณระยะ Cooldown
from datetime import datetime, timedelta, timezone  # จัดการวัน-เวลา และสร้างเขตเวลา UTC+7 สำรอง
from email.message import EmailMessage           # สร้างข้อความอีเมล MIME UTF-8 และแนบไฟล์ภาพอย่างถูกต้องตาม RFC
from pathlib import Path                         # จัดการพาธไฟล์ข้ามระบบปฏิบัติการ (macOS / Linux / Windows)
from zoneinfo import ZoneInfo                    # โหลดฐานข้อมูลเขตเวลา IANA (Asia/Bangkok)


def _load_bangkok_tz():
    """โหลดเขตเวลาประเทศไทย (`Asia/Bangkok`) พร้อมกลไกสำรองเป็น UTC+7 คงที่เมื่อระบบไม่มี `tzdata`

    หน้าที่หลัก:
        ใช้ `ZoneInfo("Asia/Bangkok")` เป็นค่าหลักเพื่อให้สอดคล้องกับมาตรฐาน IANA
        แต่หากรันบนเครื่องที่ไม่มีฐานข้อมูลเขตเวลา (เช่น Windows ที่ยังไม่ได้ลงแพ็กเกจ `tzdata`)
        จะสลับมาใช้ `timezone(timedelta(hours=7), name="ICT")` แทนเพื่อไม่ให้โปรแกรมล่ม

    ค่าที่คืนกลับ (Returns):
        tzinfo: อ็อบเจกต์เขตเวลาประเทศไทย (UTC+7 / ICT)
    """
    try:
        # พยายามโหลดเขตเวลาตามฐานข้อมูล IANA ของระบบปฏิบัติการก่อน
        return ZoneInfo("Asia/Bangkok")
    except Exception:
        # หากระบบไม่มีฐานข้อมูล tzdata ให้ใช้เขตเวลา UTC+7 คงที่ (ประเทศไทยไม่มี Daylight Saving Time)
        return timezone(timedelta(hours=7), name="ICT")


# --- ค่าคงที่หลักของระบบแจ้งเตือน (Paths, Timezone, Cooldown State & Sanitization) ---
ENV_PATH = Path(".env")                      # ไฟล์เก็บรหัสผ่าน SMTP และอีเมลในเครื่อง (กันไว้ใน .gitignore ห้าม commit)
LOG_PATH = Path("results/alerts_log.jsonl")  # ไฟล์ Audit Log บันทึกประวัติแจ้งเตือนแบบ JSON Lines (1 บรรทัด = 1 เหตุการณ์)
CAMERAS_PATH = Path("cameras.json")          # ไฟล์ทะเบียนกล้อง CCTV (จับคู่ camera_id -> ชื่อสถานที่ ถนน จังหวัด พิกัด GPS)
BANGKOK_TZ = _load_bangkok_tz()              # เขตเวลาประเทศไทย (UTC+7 พร้อม fallback ข้ามแพลตฟอร์ม, detect.py นำไปใช้ร่วมด้วย)
LAST_ALERT_TIME: dict[str, float] = {}       # แคชใน RAM จำเวลาแจ้งเตือน "จริง" ล่าสุดแยกตามรหัสกล้อง (ไม่ปะปนกับ dry-run)
LAST_DRY_RUN_TIME: dict[str, float] = {}     # แคชใน RAM จำเวลาแจ้งเตือนโหมด "dry-run" แยกต่างหาก เพื่อไม่ให้การทดสอบบล็อกการส่งจริง
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")   # Regex จับอักขระควบคุม C0 (0x00-0x1F เช่น \r, \n, \t, \0) และ DEL (0x7F)
# ตารางแปลงนามสกุลไฟล์ภาพเป็น MIME subtype มาตรฐานสำหรับแนบไฟล์ใน EmailMessage
IMAGE_MIME_SUBTYPES = {".png": "png", ".webp": "webp", ".bmp": "bmp", ".gif": "gif", ".jpg": "jpeg", ".jpeg": "jpeg"}


def load_env_file(env_path: Path | None = None) -> None:
    """อ่านค่าตัวแปรตั้งค่า (เช่น `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL`) จากไฟล์ `.env` เข้าสู่ `os.environ`

    หมายเหตุสำคัญ:
        ใช้ `os.environ.setdefault(key, val)` จึง **ไม่เขียนทับ** ตัวแปรแวดล้อมที่ถูกกำหนดไว้แล้วใน OS/Shell/Docker
        ทำให้สามารถส่งค่าความลับผ่านระบบ Environment ของ Production ทับไฟล์ `.env` ได้อย่างปลอดภัย

    พารามิเตอร์ (Args):
        env_path: พาธของไฟล์ `.env` ที่ต้องการโหลด (หากเป็น `None` จะใช้ค่าเริ่มต้น `ENV_PATH`)
    """
    path = ENV_PATH if env_path is None else Path(env_path)
    # หากไม่มีไฟล์ .env ให้จบอย่างเงียบๆ (ผู้ใช้อาจส่งค่าผ่านตัวแปรแวดล้อมของ OS หรือ CLI flag แทน)
    if not path.is_file():
        return
    # อ่านไฟล์ .env ทีละบรรทัดด้วย UTF-8
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        # ข้ามบรรทัดว่าง บรรทัดคอมเมนต์ (#) และบรรทัดที่ไม่มีเครื่องหมาย "="
        if not line or line.startswith("#") or "=" not in line:
            continue
        # แยก key และ value ที่เครื่องหมาย "=" ตัวแรกเท่านั้น (เผื่อรหัสผ่านมี "=" อยู่ข้างใน)
        key, val = line.split("=", 1)
        # รองรับรูปแบบ shell ที่เขียนนำหน้าว่า "export KEY=VAL" และตัดช่องว่างหัว-ท้าย
        key, val = key.strip().removeprefix("export ").strip(), val.strip()
        # ลอกเครื่องหมายคำพูดเดี่ยว ('...') หรือคู่ ("...") ที่ครอบหัว-ท้ายค่าออก (ถ้ามี)
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            # บันทึกลง os.environ เฉพาะเมื่อตัวแปรนี้ยังไม่เคยถูกตั้งค่ามาก่อน (ไม่ override ค่าจาก Shell)
            os.environ.setdefault(key, val)


# โหลดไฟล์ .env อัตโนมัติทันทีตอน import โมดูลนี้
# เพื่อให้ทั้ง CLI ของ alert.py และ detect.py สามารถอ่านค่า default เช่น os.environ.get("ALERT_EMAIL") ได้ทันที
load_env_file()


def _clean_header(text: str) -> str:
    """ลบอักขระควบคุม C0 และ DEL (รวม CR `\\r` และ LF `\\n`) เพื่อป้องกันช่องโหว่ Email Header Injection

    หน้าที่หลัก:
        หากอินพุตภายนอก (เช่น ชื่อกล้อง หรือชื่อสถานที่) มีอักขระขึ้นบรรทัดใหม่แฝงอยู่
        อาจทำให้แทรก Header อีเมลปลอม (เช่น `Bcc: attacker@...`) ได้
        ฟังก์ชันนี้แทนที่อักขระควบคุมทั้งหมดด้วยช่องว่างและยุบช่องว่างซ้ำให้เหลือช่องเดียว

    พารามิเตอร์ (Args):
        text: ข้อความดิบที่ต้องการทำความสะอาด

    ค่าที่คืนกลับ (Returns):
        str: ข้อความบรรทัดเดียวที่ปลอดอักขระควบคุม
    """
    return " ".join(_CTRL_RE.sub(" ", str(text)).split())


def _safe_coord(val, limit: float = 180.0) -> float | None:
    """ตรวจสอบและแปลงค่าพิกัด GPS เป็น `float` ที่สมบูรณ์และอยู่ในช่วงพิกัดโลกที่ถูกต้อง

    เหตุผลในการออกแบบ:
        - ใน Python `bool` เป็น subclass ของ `int` (`float(True) == 1.0`) จึงต้องตัด `bool` ทิ้งก่อน
        - ใช้ `math.isfinite()` เพื่อกรอง `NaN`, `+Inf`, `-Inf` ซึ่งทำให้ลิงก์แผนที่และ JSON เสียหาย
        - ตรวจขอบเขต `|num| <= limit` (ละติจูดไม่เกิน 90°, ลองจิจูดไม่เกิน 180°)

    พารามิเตอร์ (Args):
        val: ค่าพิกัดดิบ (อาจเป็น float, int, str, None หรือค่าผิดรูป)
        limit: ขอบเขตค่าสัมบูรณ์สูงสุด (`90.0` สำหรับละติจูด, `180.0` สำหรับลองจิจูด)

    ค่าที่คืนกลับ (Returns):
        float | None: ค่าพิกัดที่ผ่านการตรวจสอบ หรือ `None` หากค่าไม่ถูกต้อง
    """
    # ปฏิเสธค่า boolean และ None ทันที (ป้องกัน True/False ถูกแปลงเป็น 1.0/0.0 โดยไม่ตั้งใจ)
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
        # คืนค่าเฉพาะตัวเลขจำกัดค่า (finite) ที่อยู่ในช่วง [-limit, +limit]
        return num if (math.isfinite(num) and abs(num) <= limit) else None
    except (TypeError, ValueError):
        return None


def load_camera_info(camera_id: str, cameras_path: str | Path | None = CAMERAS_PATH) -> dict:
    """ค้นหาข้อมูลสถานที่และพิกัด GPS ของกล้องจากไฟล์ทะเบียน `cameras.json`

    พารามิเตอร์ (Args):
        camera_id: รหัสกล้อง CCTV (เช่น `"cam_01"`)
        cameras_path: พาธไฟล์ทะเบียนกล้อง (ค่าเริ่มต้น `CAMERAS_PATH`)

    ค่าที่คืนกลับ (Returns):
        dict: พจนานุกรมข้อมูลกล้อง (`location`, `road`, `province`, และ `lat`/`lon` เฉพาะเมื่อครบคู่และถูกต้อง)
              คืน `{}` หากไม่พบไฟล์ ไฟล์เสีย หรือไม่มีรหัสกล้องนี้ในทะเบียน
    """
    path = Path(CAMERAS_PATH if cameras_path is None else cameras_path)
    # Fallback: หากใช้พาธเริ่มต้น "cameras.json" แล้วหาไม่เจอใน Current Working Directory
    # ให้ลองค้นหาไฟล์ "cameras.json" ที่วางอยู่ข้างไฟล์ alert.py แทน (รองรับการรันจากโฟลเดอร์อื่น)
    if not path.is_file() and path == Path("cameras.json"):
        path = Path(__file__).resolve().parent / "cameras.json"
    try:
        # อ่านและแปลง JSON อย่างปลอดภัย (หากไม่มีไฟล์หรืออ่านไม่สำเร็จให้คืน dict ว่าง)
        registry = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}
    # ทำความสะอาดรหัสกล้องก่อนค้นหาในทะเบียน และตรวจให้แน่ใจว่าโครงสร้างเป็น dict
    entry = registry.get(_clean_header(camera_id)) if isinstance(registry, dict) else None
    if not isinstance(entry, dict):
        return {}
    # คัดเฉพาะฟิลด์สถานที่ที่มีข้อความจริง (ข้ามค่าว่าง/None)
    info = {k: entry[k] for k in ("location", "road", "province") if entry.get(k)}
    # ตรวจความถูกต้องของทั้งละติจูด (±90°) และลองจิจูด (±180°) ต้องสมบูรณ์ทั้งคู่จึงจะแนบพิกัด
    lat_v, lon_v = _safe_coord(entry.get("lat"), 90.0), _safe_coord(entry.get("lon"), 180.0)
    return info | ({"lat": lat_v, "lon": lon_v} if (lat_v is not None and lon_v is not None) else {})


def format_bangkok_time(dt: datetime | None = None) -> tuple[str, str]:
    """แปลงวัน-เวลาเป็นเขตเวลาประเทศไทย (`Asia/Bangkok`, UTC+7) ใน 2 รูปแบบพร้อมกัน

    พารามิเตอร์ (Args):
        dt: อ็อบเจกต์ `datetime` ต้นทาง (หากเป็น `None` จะใช้เวลาปัจจุบัน;
            หากไม่มี tzinfo จะถือว่าเป็นเวลาไทย; หากมี tzinfo อื่นเช่น UTC จะแปลงเป็นเวลาไทย)

    ค่าที่คืนกลับ (Returns):
        tuple[str, str]:
            - สมาชิกตัวที่ 1: รูปแบบ พ.ศ. ภาษาไทย (`DD/MM/YYYY HH:MM:SS น. (UTC+7)`) โดยปี พ.ศ. = ค.ศ. + 543
            - สมาชิกตัวที่ 2: มาตรฐานสากล ISO-8601 ระดับวินาที (เช่น `2026-04-12T14:30:05+07:00`) สำหรับบันทึก Log
    """
    # แปลงเวลาให้มีเขตเวลา BANGKOK_TZ เสมอ (รองรับทั้ง None, naive datetime, และ aware datetime)
    local_dt = datetime.now(BANGKOK_TZ) if dt is None else (
        dt.replace(tzinfo=BANGKOK_TZ) if dt.tzinfo is None else dt.astimezone(BANGKOK_TZ)
    )
    # แปลงปี ค.ศ. เป็น พ.ศ. (+543) เพื่อความคุ้นเคยของเจ้าหน้าที่ไทยในอีเมลแจ้งเตือน
    thai_be = f"{local_dt.day:02d}/{local_dt.month:02d}/{local_dt.year + 543} {local_dt:%H:%M:%S} น. (UTC+7)"
    return thai_be, local_dt.isoformat(timespec="seconds")


def build_maps_url(lat: float | None, lon: float | None) -> str | None:
    """สร้างลิงก์ Google Maps แบบคลิกเปิดนำทางได้ทันทีจากพิกัดละติจูดและลองจิจูด

    พารามิเตอร์ (Args):
        lat: ละติจูด (ต้องอยู่ในช่วง `[-90, 90]`)
        lon: ลองจิจูด (ต้องอยู่ในช่วง `[-180, 180]`)

    ค่าที่คืนกลับ (Returns):
        str | None: URL ของ Google Maps (ทศนิยม 6 ตำแหน่ง ~ ความละเอียด 0.11 เมตร) หรือ `None` หากพิกัดไม่ครบ/ผิดรูป
    """
    a, b = _safe_coord(lat, 90.0), _safe_coord(lon, 180.0)
    return f"https://maps.google.com/?q={a:.6f},{b:.6f}" if (a is not None and b is not None) else None


def resolve_location_fields(
    camera_id: str, location: str | None = None, lat: float | None = None, lon: float | None = None,
    cameras_path: str | Path | None = CAMERAS_PATH,
) -> tuple[str | None, float | None, float | None, str | None]:
    """รวมข้อมูลสถานที่ พิกัด GPS และลิงก์แผนที่ ตามลำดับความสำคัญ พร้อมกลไกกันพิกัดผิดสถานที่

    กฎการตัดสินใจ (Resolution Rules):
        1. ค่าที่ผู้ใช้ส่งตรง (CLI/พารามิเตอร์) มีความสำคัญสูงกว่าค่าใน `cameras.json`
        2. **GPS Mismatch Guard**: หากผู้ใช้ระบุ `--location` เองเป็นชื่อสถานที่อื่นที่ไม่ตรงกับกล้องใน `cameras.json`
           และไม่ได้ส่ง `--lat`/`--lon` ใหม่มาด้วย ระบบจะ **ล้างพิกัดเป็น `None`** แทนที่จะดึงพิกัดของกล้องเดิมมาแปะปน
           เพื่อป้องกันเจ้าหน้าที่กู้ภัยเดินทางไปผิดจุด!
        3. พิกัดต้องสมบูรณ์ครบทั้ง `lat` และ `lon` หากขาดข้างใดข้างหนึ่งจะล้างเป็น `None` ทั้งคู่

    พารามิเตอร์ (Args):
        camera_id: รหัสกล้อง CCTV
        location: ชื่อสถานที่ที่ระบุทับเอง (ถ้ามี)
        lat: ละติจูดที่ระบุทับเอง (ถ้ามี)
        lon: ลองจิจูดที่ระบุทับเอง (ถ้ามี)
        cameras_path: พาธไฟล์ `cameras.json`

    ค่าที่คืนกลับ (Returns):
        tuple[str | None, float | None, float | None, str | None]: `(location, lat, lon, google_maps_url)`
    """
    # โหลดข้อมูลจาก cameras.json เฉพาะเมื่อมีฟิลด์ที่ไม่ได้ส่งมาครบ (ประหยัด I/O)
    cam = load_camera_info(camera_id, cameras_path) if (location is None or (lat is None and lon is None)) else {}
    cam_loc = cam.get("location")
    # ตรวจสอบว่าผู้ใช้ตั้งใจ override ชื่อสถานที่ให้ต่างจากชื่อประจำกล้องใน cameras.json หรือไม่
    custom_loc = location is not None and _clean_header(location) != _clean_header(cam_loc or "")
    res_loc = location if location is not None else cam_loc

    # เลือกแหล่งที่มาของพิกัด GPS ตามลำดับความสำคัญ:
    if lat is not None or lon is not None:
        # กรณีที่ 1: ผู้ใช้ส่งพิกัดมาเอง -> ใช้ค่าที่ส่งมา (ผ่านการตรวจ _safe_coord)
        res_lat, res_lon = _safe_coord(lat, 90.0), _safe_coord(lon, 180.0)
    elif custom_loc:
        # กรณีที่ 2: ผู้ใช้เปลี่ยนชื่อสถานที่เองโดยไม่ใส่พิกัดใหม่ -> ล้างพิกัดทิ้งเพื่อไม่ให้พิกัดกล้องเก่าหลุดไปปน
        res_lat = res_lon = None
    else:
        # กรณีที่ 3: ใช้พิกัดประจำกล้องจาก cameras.json
        res_lat, res_lon = _safe_coord(cam.get("lat"), 90.0), _safe_coord(cam.get("lon"), 180.0)

    # บังคับกฎ "มีครบคู่หรือไม่มีเลย" (ป้องกันกรณีส่งมาเฉพาะ lat หรือข้างหนึ่งผิดช่วง)
    if res_lat is None or res_lon is None:
        res_lat = res_lon = None
    return res_loc, res_lat, res_lon, build_maps_url(res_lat, res_lon)


def get_last_alert_time(camera_id: str, log_path: Path | None = None, include_dry_run: bool = False) -> float:
    """อ่านเวลาแจ้งเตือนล่าสุด (Unix Epoch) ของกล้องนี้จาก 2 แหล่ง: แคชใน RAM และไฟล์ Log JSONL

    การออกแบบเพื่อความเสถียร (Cooldown Isolation & Fault Tolerance):
        - **แยก Cooldown ของ `dry-run` ออกจากการส่งจริง**: เมื่อส่งจริง (`include_dry_run=False`)
          จะไม่นับเวลาจากการทดสอบ `dry-run` เพื่อไม่ให้การทดสอบไปบล็อกการแจ้งเตือนอุบัติเหตุจริง!
        - **Cross-Process Cooldown**: อ่านไฟล์ JSONL ย้อนหลังจากบรรทัดท้ายสุด (`reversed`)
          ทำให้ระบบยังจำเวลา Cooldown ได้แม้สคริปต์ถูกปิดและรันกระบวนการใหม่
        - **Resilience**: ใช้ `errors="replace"` กันไบต์ UTF-8 เสีย และข้ามบรรทัด JSON พัง/ค่า `epoch_time` ผิดรูป

    พารามิเตอร์ (Args):
        camera_id: รหัสกล้อง CCTV ที่ต้องการตรวจสอบ
        log_path: พาธไฟล์ JSONL (หากเป็น `None` ใช้ `LOG_PATH`)
        include_dry_run: `True` เมื่อเรียกจากโหมด `dry_run` (รวมประวัติทั้งจริงและ dry-run),
                         `False` เมื่อเรียกจากการส่งจริง (นับเฉพาะประวัติการส่งจริงเท่านั้น)

    ค่าที่คืนกลับ (Returns):
        float: เวลา Unix timestamp ล่าสุดที่กล้องนี้แจ้งเตือน (คืน `0.0` หากยังไม่เคยแจ้งเตือน)
    """
    clean_cam = _clean_header(camera_id)
    # ชั้นที่ 1: ตรวจสอบจากแคชในหน่วยความจำ (RAM) เพื่อความเร็วสูงสุดในการรันแบบต่อเนื่อง
    cache = LAST_DRY_RUN_TIME if include_dry_run else LAST_ALERT_TIME
    last_t = max(cache.get(camera_id, 0.0), cache.get(clean_cam, 0.0))
    if include_dry_run:
        # ในโหมด dry-run ให้เทียบกับเวลาส่งจริงล่าสุดด้วย เพื่อจำลองพฤติกรรม cooldown ให้สมจริง
        last_t = max(last_t, LAST_ALERT_TIME.get(camera_id, 0.0), LAST_ALERT_TIME.get(clean_cam, 0.0))

    # ชั้นที่ 2: ตรวจสอบย้อนหลังจากไฟล์ Audit Log JSONL (รองรับ Cooldown ข้ามการรันคนละโปรเซส)
    log_file = LOG_PATH if log_path is None else Path(log_path)
    try:
        # ใช้ errors="replace" เพื่อให้ยังอ่านไฟล์ได้แม้มีอักขระ UTF-8 เสียหายบางจุด
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines() if log_file.is_file() else []
    except OSError:
        return last_t

    # วนอ่านจากบรรทัดล่าสุดย้อนขึ้นไปหาบรรทัดแรก (เจอเหตุล่าสุดของกล้องนี้แล้วคืนค่าทันที)
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            # ข้ามบรรทัดที่ไม่ใช่ JSON object หรือเป็นของกล้องอื่น
            if not isinstance(rec, dict) or rec.get("camera_id") not in (camera_id, clean_cam):
                continue
            # สำคัญ: ในโหมดส่งจริง ห้ามให้รายการ dry_run ในไฟล์ Log มาขวาง Cooldown ของเหตุจริง
            if not include_dry_run and bool(rec.get("dry_run", False)):
                continue
            raw_t = rec.get("epoch_time")
            # ปฏิเสธ bool และ None ก่อนแปลงเป็น float
            if isinstance(raw_t, bool) or raw_t is None:
                continue
            epoch_t = float(raw_t)
            if math.isfinite(epoch_t):
                return max(last_t, epoch_t)
        except (json.JSONDecodeError, TypeError, ValueError):
            # ข้ามบรรทัดที่ JSON พังหรือชนิดข้อมูลผิดรูปโดยไม่ทำให้ระบบล่ม
            continue
    return last_t


def build_alert_message(
    sender: str, to_email: str, accident_type: str, confidence: float, camera_id: str, timestamp: str,
    image_path: str | Path | None = None, location: str | None = None, lat: float | None = None,
    lon: float | None = None, cameras_path: str | Path | None = CAMERAS_PATH,
    video_timecode: str | None = None, frame_index: int | None = None,
    stage1_conf: float | None = None, timestamp_iso: str | None = None,
) -> tuple[EmailMessage, str]:
    """สร้างอ็อบเจกต์ `EmailMessage` ภาษาไทย (UTF-8) ครบโครงสร้าง WHAT / WHERE / WHEN พร้อมภาพหลักฐาน

    พารามิเตอร์ (Args):
        sender: อีเมลผู้ส่ง (Header `From`)
        to_email: อีเมลผู้รับ (Header `To` — ผ่านการตรวจสอบรูปแบบและป้องกัน Injection)
        accident_type: ชื่อประเภทอุบัติเหตุ (เช่น `"ชนท้าย (Rear-End)"`)
        confidence: ความมั่นใจจากโมเดล Stage 2 (ช่วง 0.0-1.0)
        camera_id: รหัสกล้อง CCTV
        timestamp: ข้อความเวลาประเทศไทย (รูปแบบ พ.ศ.)
        image_path: พาธไฟล์ภาพหลักฐานสำหรับแนบในอีเมล (ถ้ามี)
        location, lat, lon, cameras_path: ข้อมูลสถานที่และพิกัด GPS
        video_timecode, frame_index: ตำแหน่งเวลาและเลขเฟรมในวิดีโอ (ถ้ามาจากวิดีโอ/สตรีม)
        stage1_conf: ความมั่นใจจากโมเดล Stage 1 YOLO (ถ้ามี)
        timestamp_iso: เวลาในรูปแบบ ISO-8601 (ถ้ามี)

    ค่าที่คืนกลับ (Returns):
        tuple[EmailMessage, str]: `(อ็อบเจกต์อีเมลพร้อมส่ง, ชื่อไฟล์ภาพที่แนบจริงหรือสตริงว่าง)`

    ข้อยกเว้น (Raises):
        ValueError: หากรูปแบบอีเมลผู้รับไม่ถูกต้อง หรือค่า `confidence` เป็น NaN/Inf
    """
    # 1) ตรวจสอบและทำความสะอาดอีเมลผู้รับ (ต้องมี "@" ตัวเดียว ไม่มีช่องว่าง/จุลภาค/เซมิโคลอน/วงเล็บแหลม กันการแอบเพิ่มผู้รับ)
    clean_to = _clean_header(to_email)
    if clean_to.count("@") != 1 or any(ch in clean_to for ch in " ,;<>") or not all(clean_to.split("@")):
        raise ValueError(f"รูปแบบอีเมลผู้รับไม่ถูกต้อง: {to_email!r}")
    # 2) ตรวจสอบความสมบูรณ์ของค่าความมั่นใจ Stage 2 และ Stage 1
    conf_val = float(confidence)
    if not math.isfinite(conf_val):
        raise ValueError(f"ค่าความมั่นใจไม่ถูกต้อง: {confidence!r}")
    s1_val = float(stage1_conf) if stage1_conf is not None else None
    if s1_val is not None and not math.isfinite(s1_val):
        s1_val = None
    # 3) ล้างอักขระควบคุมออกจากทุกสตริงก่อนนำไปใส่ใน Header และเนื้อหาอีเมล
    clean_type, clean_cam, clean_ts = _clean_header(accident_type), _clean_header(camera_id), _clean_header(timestamp)
    clean_iso = _clean_header(timestamp_iso) if timestamp_iso else None
    clean_tc = _clean_header(video_timecode) if video_timecode else None

    # 4) รวมชื่อสถานที่ พิกัด GPS และลิงก์ Google Maps (เชื่อมกับ cameras.json + กฎ GPS Mismatch Guard)
    res_loc, res_lat, res_lon, maps_url = resolve_location_fields(clean_cam, location, lat, lon, cameras_path)
    clean_loc = _clean_header(res_loc) if res_loc else ""

    # 5) จัดหัวข้อ (Subject) และเนื้อหาอีเมลครบ 3 ส่วนสำคัญสำหรับการแจ้งเหตุฉุกเฉิน (WHAT / WHERE / WHEN)
    msg = EmailMessage()
    msg["From"], msg["To"] = _clean_header(sender) or clean_to, clean_to
    where_tag = f"{clean_loc} ({clean_cam})" if clean_loc else clean_cam
    msg["Subject"] = f"[CCTV Alert] ตรวจพบอุบัติเหตุ: {clean_type} ({conf_val:.1%}) | {where_tag}"

    # ส่วนที่ 1: WHAT — เกิดเหตุอะไร ความมั่นใจเท่าไหร่
    lines = [
        "แจ้งเตือนตรวจพบอุบัติเหตุทางถนนจากระบบกล้อง CCTV อัตโนมัติ", "",
        "[เกิดอะไรขึ้น / WHAT]",
        f"- ประเภทเหตุการณ์: {clean_type}",
        f"- ความมั่นใจ Stage 2 (ยืนยันอุบัติเหตุ): {conf_val:.2%}",
    ]
    if s1_val is not None:
        lines.append(f"- ความมั่นใจ Stage 1 (YOLO26m): {s1_val:.2%}")

    # ส่วนที่ 2: WHERE — เกิดที่ไหน รหัสกล้องอะไร พิกัด GPS และลิงก์ Google Maps
    lines.extend(["", "[สถานที่เกิดเหตุ / WHERE]", f"- สถานที่: {clean_loc or f'ไม่ระบุสถานที่ ({clean_cam})'}", f"- รหัสกล้อง: {clean_cam}"])
    if res_lat is not None and res_lon is not None and maps_url:
        lines.extend([f"- พิกัด GPS: {res_lat:.6f}, {res_lon:.6f}", f"- แผนที่ Google Maps: {maps_url}"])
    else:
        lines.append("- พิกัด GPS: ไม่ระบุ")

    # ส่วนที่ 3: WHEN — ตรวจพบเมื่อไหร่ (เวลาไทย พ.ศ., ISO-8601 และตำแหน่งเฟรมในวิดีโอ)
    lines.extend(["", "[วัน-เวลาที่ตรวจพบ / WHEN]", f"- เวลาประเทศไทย: {clean_ts}"])
    if clean_iso:
        lines.append(f"- มาตรฐาน ISO-8601: {clean_iso}")
    if clean_tc or frame_index is not None:
        pos = f"{clean_tc} (เฟรม #{int(frame_index)})" if (clean_tc and frame_index is not None) else (clean_tc or f"เฟรม #{int(frame_index)}")
        lines.append(f"- ตำแหน่งในวิดีโอ: {pos}")
    # กำหนดเนื้อหาเป็น Plain Text เข้ารหัส UTF-8 เพื่อให้แสดงภาษาไทยได้ถูกต้องทุกโปรแกรมอีเมล
    msg.set_content("\n".join(lines) + "\n", subtype="plain", charset="utf-8")

    # 6) แนบไฟล์ภาพหลักฐาน (Snapshot) หากไฟล์มีอยู่จริง พร้อมระบุ MIME subtype ตามนามสกุลไฟล์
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
    """ส่งอีเมลแจ้งเตือนอุบัติเหตุพร้อมสถานที่ เวลาประเทศไทย ภาพหลักฐาน และบันทึกประวัติลง JSONL

    ขั้นตอนการทำงานหลัก:
        1. ตรวจ Per-Camera Cooldown (ค่าเริ่มต้น 15.0 วินาที) หากยังไม่ครบเวลาให้ข้ามและคืน `False`
        2. โหลดค่า SMTP จากพารามิเตอร์ / `os.environ` / `.env` (รองรับ STARTTLS พอร์ต 587 และ SMTPS พอร์ต 465)
        3. สร้างเวลาไทย (พ.ศ. + ISO-8601 + UTC) รวมพิกัดกล้อง และประกอบข้อความอีเมลด้วย `build_alert_message`
        4. ส่งเมลจริงผ่าน Verified TLS (`timeout=15` วินาที) หรือพิมพ์ตัวอย่างออกหน้าจอเมื่อ `dry_run=True`
        5. อัปเดตแคช Cooldown ใน RAM (แยกโหมดจริงกับ dry-run) และบันทึก Log JSONL สิทธิ์ `0o600` (ไม่เก็บรหัสผ่าน)

    พารามิเตอร์ (Args):
        to_email: อีเมลผู้รับปลายทาง
        accident_type: ชื่อประเภทอุบัติเหตุ
        confidence: ความมั่นใจ Stage 2 (0.0-1.0)
        camera_id: รหัสกล้อง CCTV (ใช้คุม Cooldown และค้นหาใน `cameras.json`)
        image_path: พาธไฟล์ภาพหลักฐานที่จะแนบ
        smtp_host, smtp_port, smtp_user, smtp_password: ค่าเชื่อมต่อ SMTP (ถ้าไม่ใส่จะอ่านจาก `.env`/`os.environ`)
        use_ssl: `True` เพื่อใช้ SMTPS/SSL (พอร์ต 465), `False` เพื่อใช้ STARTTLS (พอร์ต 587)
        cooldown_sec: ระยะเวลารอขั้นต่ำก่อนส่งซ้ำสำหรับกล้องเดิม (วินาที, ค่าเริ่มต้น `15.0`)
        dry_run: `True` เพื่อจำลองการส่ง (พิมพ์ตัวอย่าง + บันทึก Log โดยไม่ต่อ SMTP)
        log_path: พาธไฟล์ JSONL (ค่าเริ่มต้น `results/alerts_log.jsonl`)
        location, lat, lon, cameras_path: ข้อมูลสถานที่และพิกัด GPS
        video_timecode, frame_index, stage1_conf: ข้อมูลเสริมจากวิดีโอและ Stage 1 YOLO

    ค่าที่คืนกลับ (Returns):
        bool: `True` หากดำเนินการส่ง (หรือจำลองส่งใน dry-run) สำเร็จ, `False` หากถูกข้ามเพราะติด Cooldown
    """
    # ขั้นที่ 1: ตรวจสอบ Cooldown ต่อกล้อง (แยกโหมดจริงกับ dry-run ไม่ให้ตีกัน)
    clean_cam = _clean_header(camera_id)
    log_file = LOG_PATH if log_path is None else Path(log_path)
    now = time.time()
    last_time = get_last_alert_time(clean_cam, log_file, include_dry_run=dry_run)
    if cooldown_sec > 0 and now - last_time < cooldown_sec:
        print(f"[ข้าม] กล้อง {clean_cam} เพิ่งแจ้งเตือนไปเมื่อ {now - last_time:.1f} วินาทีก่อน (cooldown={cooldown_sec}s)")
        return False

    # ขั้นที่ 2: อ่านค่า SMTP จากพารามิเตอร์หรือ .env/os.environ (ค่าเริ่มต้น Gmail STARTTLS 587 / SSL 465)
    load_env_file()
    host = (smtp_host or os.environ.get("SMTP_HOST", "")).strip() or "smtp.gmail.com"
    env_port = os.environ.get("SMTP_PORT", "").strip()
    # หากผู้ใช้เปิด --ssl แต่ใน .env ตั้งพอร์ต 587 (STARTTLS) ไว้ ให้สลับเป็นพอร์ต 465 (SMTPS) อัตโนมัติเพื่อกันต่อพอร์ตผิด
    default_port = 465 if (use_ssl and env_port in ("", "587")) else (int(env_port) if env_port.isdigit() else (465 if use_ssl else 587))
    port = int(smtp_port) if smtp_port is not None else default_port
    user = (smtp_user or os.environ.get("SMTP_USER", "")).strip()
    password = smtp_password or os.environ.get("SMTP_PASSWORD", "")

    # ขั้นที่ 3: สร้างเวลาประเทศไทย (พ.ศ. UTC+7 + ISO-8601 + UTC สำหรับ Audit) และรวมพิกัดกล้องจาก cameras.json
    now_dt = datetime.now(BANGKOK_TZ)
    ts_th, ts_iso = format_bangkok_time(now_dt)
    ts_utc = now_dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    res_loc, res_lat, res_lon, maps_url = resolve_location_fields(clean_cam, location, lat, lon, cameras_path)

    # ขั้นที่ 4: ประกอบข้อความอีเมล UTF-8 พร้อมแนบภาพหลักฐาน
    msg, attached = build_alert_message(
        sender=user or to_email, to_email=to_email, accident_type=accident_type, confidence=confidence,
        camera_id=clean_cam, timestamp=ts_th, image_path=image_path, location=res_loc, lat=res_lat, lon=res_lon,
        cameras_path=cameras_path, video_timecode=video_timecode, frame_index=frame_index,
        stage1_conf=stage1_conf, timestamp_iso=ts_iso,
    )

    # ขั้นที่ 5: ดำเนินการส่งอีเมล (หรือพิมพ์ตัวอย่างเมื่ออยู่ในโหมดทดสอบ dry-run)
    if dry_run:
        # โหมดทดสอบ: แสดงหัวข้อ ผู้รับ ไฟล์แนบ และเนื้อหาอีเมลทางหน้าจอโดยไม่เชื่อมต่อเซิร์ฟเวอร์ SMTP
        body_part = msg.get_body(preferencelist=("plain",))
        print(f"=== [DRY RUN] ตัวอย่างอีเมลแจ้งเตือน ===\nTo: {msg['To']}\nSubject: {msg['Subject']}\nAttachment: {attached or 'ไม่มี'}")
        if body_part is not None:
            print(body_part.get_content().strip())
    else:
        # โหมดส่งจริง: บังคับว่าต้องมีชื่อผู้ใช้และรหัสผ่าน (App Password) ครบก่อนเริ่มเชื่อมต่อ
        if not user or not password:
            raise ValueError("กรุณาระบุ --smtp-user และตั้งค่าตัวแปรแวดล้อม SMTP_PASSWORD (หรือ App Password) ก่อนส่งจริง")
        # สร้าง SSLContext มาตรฐานที่ตรวจสอบใบรับรอง CA และ Hostname (Verified TLS ป้องกัน MITM)
        ctx = ssl.create_default_context()
        # เลือกการเชื่อมต่อแบบ Implicit SSL (465) หรือ STARTTLS (587) พร้อม timeout=15 วินาทีป้องกันการค้าง
        conn = smtplib.SMTP_SSL(host, port, timeout=15, context=ctx) if use_ssl else smtplib.SMTP(host, port, timeout=15)
        with conn as srv:
            if not use_ssl:
                # อัปเกรดการเชื่อมต่อธรรมดาให้เป็นช่องทางเข้ารหัส TLS ก่อนส่งรหัสผ่านและเนื้อหาอีเมล
                srv.starttls(context=ctx)
            srv.login(user, password)
            srv.send_message(msg)
        print(f"[ส่งสำเร็จ] ส่งอีเมลแจ้งเตือนไปยัง {msg['To']} เรียบร้อยแล้ว")

    # ขั้นที่ 6: อัปเดตแคช Cooldown ใน RAM แยกโหมดจริงกับ dry-run และเตรียมบันทึก Audit Log ลงไฟล์ JSONL
    # (หมายเหตุความปลอดภัย: ห้ามบันทึก SMTP_PASSWORD หรือข้อมูลลับลงใน record เด็ดขาด)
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
    # ขั้นที่ 7: เปิด/สร้างไฟล์ Log แบบ Atomic ด้วยสิทธิ์ 0o600 (เฉพาะเจ้าของอ่าน/เขียนได้ ลด Race Condition ของ umask)
    fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        # ใช้ ensure_ascii=False เพื่อให้อ่านภาษาไทยใน Log ได้ตรงๆ และ allow_nan=False เพื่อให้เป็น JSON มาตรฐาน 100%
        fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    try:
        # บังคับสิทธิ์ 0o600 ซ้ำกรณีไฟล์ Log เคยถูกสร้างไว้ก่อนหน้าด้วยสิทธิ์อื่น
        os.chmod(log_file, 0o600)
    except OSError:
        # ยอมรับได้บนระบบไฟล์บางชนิด (เช่น Windows/mount พิเศษ) ที่ไม่รองรับ POSIX chmod
        pass
    return True


# --- ส่วนรันแบบ Standalone CLI (ใช้ทดสอบระบบแจ้งเตือนแยกจากโมเดล AI ได้โดยตรง) ---
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ส่งอีเมลแจ้งเตือนอุบัติเหตุจากกล้อง CCTV พร้อมสถานที่และเวลาประเทศไทย")
    # กลุ่มที่ 1: ผู้รับและข้อมูลเหตุการณ์ (WHAT)
    p.add_argument("--to", dest="to_email", default=os.environ.get("ALERT_EMAIL"), help="อีเมลผู้รับ (อ่านจาก ALERT_EMAIL ใน .env อัตโนมัติ)")
    p.add_argument("--type", dest="accident_type", default="accident", help="ประเภทอุบัติเหตุ")
    p.add_argument("--confidence", type=float, default=0.90, help="ความมั่นใจ Stage 2 (0.0-1.0)")
    p.add_argument("--stage1-conf", type=float, default=None, help="ความมั่นใจ Stage 1 YOLO (0.0-1.0)")
    # กลุ่มที่ 2: ข้อมูลกล้อง สถานที่ และพิกัด GPS (WHERE)
    p.add_argument("--camera", dest="camera_id", default="cam_01", help="รหัสกล้อง CCTV (จับคู่พิกัดจาก cameras.json)")
    p.add_argument("--location", default=None, help="ระบุสถานที่เอง (แทนค่าใน cameras.json)")
    p.add_argument("--lat", type=float, default=None, help="ละติจูด GPS")
    p.add_argument("--lon", type=float, default=None, help="ลองจิจูด GPS")
    p.add_argument("--cameras", dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธไฟล์ cameras.json")
    # กลุ่มที่ 3: ตำแหน่งในวิดีโอและภาพหลักฐาน (WHEN & Evidence)
    p.add_argument("--video-timecode", default=None, help="เวลาในวิดีโอ (เช่น 00:12.40)")
    p.add_argument("--frame-index", type=int, default=None, help="หมายเลขเฟรมวิดีโอ")
    p.add_argument("--image", dest="image_path", default=None, help="พาธไฟล์ภาพหลักฐาน (.jpg/.png)")
    # กลุ่มที่ 4: การตั้งค่าเซิร์ฟเวอร์ SMTP, Cooldown, Log และโหมดทดสอบ
    p.add_argument("--smtp-host", default=None, help="เซิร์ฟเวอร์ SMTP (ค่าเริ่มต้น smtp.gmail.com)")
    p.add_argument("--smtp-port", type=int, default=None, help="พอร์ต SMTP (587 STARTTLS / 465 SSL)")
    p.add_argument("--smtp-user", default=None, help="อีเมลผู้ส่ง SMTP")
    p.add_argument("--ssl", dest="use_ssl", action="store_true", help="ใช้การเชื่อมต่อ SMTPS (พอร์ต 465)")
    p.add_argument("--cooldown", dest="cooldown_sec", type=float, default=15.0, help="เวลารอขั้นต่ำก่อนส่งซ้ำ (วินาที)")
    p.add_argument("--log-path", type=Path, default=None, help="พาธไฟล์ log ประวัติแจ้งเตือน")
    p.add_argument("--dry-run", action="store_true", help="โหมดทดสอบ (จำลองส่งเมลและบันทึก log)")
    args = p.parse_args()
    # บังคับว่าต้องมีอีเมลผู้รับ (จาก --to หรือ ALERT_EMAIL ใน .env) ก่อนเรียกส่ง
    if not args.to_email:
        p.error("กรุณาระบุ --to หรือตั้งค่าตัวแปร ALERT_EMAIL ในไฟล์ .env")
    send_email_alert(**vars(args))
