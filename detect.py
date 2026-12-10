"""สคริปต์ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือนพร้อมสถานที่-เวลา (YOLO26m + Stage 2A/2B + alert.py)"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from alert import BANGKOK_TZ, CAMERAS_PATH, resolve_location_fields, send_email_alert
from train_classifier import build_model, get_transforms, select_device

# --- ค่าคงที่ของพาธโมเดลและป้ายแสดงผลแต่ละประเภทการชน ---
YOLO_WEIGHTS = Path("models/yolo26m_best.pt")                         # โมเดล Stage 1 (หาตำแหน่งกรอบอุบัติเหตุ)
CLS_WEIGHTS = Path("models/shufflenet_v2_best.pt")                    # โมเดล Stage 2A (ยืนยันอุบัติเหตุความแม่นยำสูง)
SUBTYPE_CLS_WEIGHTS = Path("models/multiclass/shufflenet_v2_best.pt") # โมเดล Stage 2B เสริม (แยกประเภทการชน 3 แบบ)
SNAPSHOT_DIR = Path("results/alert_snapshots")                        # โฟลเดอร์บันทึกภาพหลักฐานพร้อมแถบข้อมูล
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_LABELS = {"1_rear_end": "REAR-END", "2_t_bone": "T-BONE", "3_sideswipe": "SIDESWIPE", "1_accident": "ACCIDENT"}
EMAIL_LABELS = {
    "1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)",
    "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)",
}


def default_cls_conf(classes: list[str]) -> float:
    """เกณฑ์ความมั่นใจเริ่มต้นของ Stage 2 (0.60 สำหรับหลายคลาส 4 ประเภท / 0.70 สำหรับ 2 คลาส)"""
    return 0.60 if len(classes) > 2 else 0.70


def read_image_bgr(path: Path) -> np.ndarray | None:
    """อ่านภาพด้วย numpy+imdecode เพื่อรองรับพาธภาษาไทย/Unicode บนทุก OS"""
    data = np.fromfile(str(path), dtype=np.uint8) if path.is_file() else np.empty(0, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def write_image_bgr(path: Path, image_bgr: np.ndarray) -> bool:
    """บันทึกภาพด้วย imencode เพื่อรองรับพาธภาษาไทย/Unicode บนทุก OS"""
    ok, buf = cv2.imencode(path.suffix or ".jpg", image_bgr)
    if ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.tobytes())
    return bool(ok)


def format_video_timecode(frame_index: int, fps: float) -> str:
    """แปลงหมายเลขเฟรมและ FPS เป็นรหัสเวลาวิดีโอ mm:ss.ss"""
    safe_fps = float(fps) if (fps and np.isfinite(fps) and fps > 0) else 30.0
    mins, cs = divmod(max(0, int(round((max(0, int(frame_index)) / safe_fps) * 100.0))), 6000)
    return f"{mins:02d}:{cs / 100.0:05.2f}"


def _ascii_safe(text: str, fallback: str = "CCTV") -> str:
    """กรองเฉพาะอักขระ ASCII ที่พิมพ์ได้เพื่อไม่ให้ OpenCV แสดงสัญลักษณ์ ????"""
    return "".join(ch for ch in str(text) if 32 <= ord(ch) < 127).strip() or fallback


def add_evidence_footer(
    frame_bgr: np.ndarray, camera_id: str, box_tag: str, confidence: float,
    lat: float | None = None, lon: float | None = None, timestamp_ict: str | None = None,
    video_timecode: str | None = None, frame_index: int | None = None,
) -> np.ndarray:
    """เพิ่มแถบหลักฐานสีเข้มด้านล่างภาพ (ASCII ล้วน) แสดงรหัสกล้อง เวลา ICT พิกัด GPS และประเภทการชน"""
    _, img_w = frame_bgr.shape[:2]
    ts_text = _ascii_safe(timestamp_ict or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"), "ICT")
    parts = [f"CAM: {_ascii_safe(camera_id, 'CCTV')}", ts_text]
    if lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon):
        parts.append(f"GPS: {float(lat):.4f},{float(lon):.4f}")
    parts.append(f"{_ascii_safe(box_tag, 'ACCIDENT')} {float(confidence):.1%}")
    vid_tag = " ".join(p for p in (f"T={_ascii_safe(video_timecode, '00:00.00')}" if video_timecode else "", f"F#{int(frame_index)}" if frame_index is not None else "") if p)
    if vid_tag:
        parts.append(vid_tag)

    font, pad_x = cv2.FONT_HERSHEY_SIMPLEX, max(10, int(round(img_w * 0.015)))
    max_w = max(80, img_w - 2 * pad_x)
    lines = [" | ".join(parts)]
    scale = max(0.42, min(0.75, img_w / 1450.0))
    thick = 2 if scale >= 0.58 else 1
    (tw, th), base = cv2.getTextSize(lines[0], font, scale, thick)

    # ย่อฟอนต์หรือแบ่ง 2 บรรทัดอัตโนมัติเมื่อภาพแคบเพื่อไม่ให้ข้อความหลุดขอบ
    if tw > max_w:
        fit = scale * (max_w / max(1, tw))
        if fit >= 0.36:
            scale, thick = fit, (2 if fit >= 0.58 else 1)
        else:
            mid = max(1, len(parts) // 2)
            lines = [" | ".join(parts[:mid]), " | ".join(parts[mid:])]
            widest = max(cv2.getTextSize(ln, font, 0.38, 1)[0][0] for ln in lines)
            scale, thick = max(0.28, min(0.45, 0.38 * (max_w / max(1, widest)))), 1
        (_, th), base = cv2.getTextSize(lines[0], font, scale, thick)

    gap = max(8, int(round(th * 0.65)))
    bar_h = max(36, 2 * max(10, gap) + len(lines) * th + (len(lines) - 1) * gap + base)
    bar = np.full((bar_h, img_w, 3), (24, 28, 36), dtype=np.uint8)
    cv2.rectangle(bar, (0, 0), (img_w, 2), (0, 0, 220), -1)  # เส้นขอบแดงคั่นระหว่างเฟรมกับแถบหลักฐาน
    y = (bar_h - (len(lines) * th + (len(lines) - 1) * gap)) // 2 + th
    for ln in lines:
        cv2.putText(bar, ln, (pad_x, y), font, scale, (245, 245, 245), thick, cv2.LINE_AA)
        y += th + gap
    return np.vstack([frame_bgr, bar])


def load_classifier(ckpt_path: Path, device: str):
    """โหลดโมเดล Stage 2 จากไฟล์ .pt พร้อม transform รายชื่อคลาส และ best_threshold (ถ้ามี)"""
    if not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_name, classes = str(ckpt["model_name"]), list(ckpt["classes"])
    if len(classes) < 2:
        raise ValueError(f"โมเดล Stage 2 ต้องมีอย่างน้อย 2 คลาส (พบ {classes})")
    best_th = float(ckpt["best_threshold"]) if ckpt.get("best_threshold") is not None else None
    model = build_model(model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), get_transforms(model_name, is_train=False), classes, best_th


def _unpack_classifier(loaded) -> tuple:
    """รองรับทั้งผลคืนค่าแบบ 3 ค่า (mock เดิม) และ 4 ค่า (พร้อม best_threshold)"""
    return loaded if len(loaded) == 4 else (*loaded, None)


def _resolve_subtype_path(subtype_cls_weights: str | Path | None, primary_classes: list[str]) -> Path | None:
    """เลือกโมเดล Stage 2B อัตโนมัติเมื่อ Stage 2A เป็น 2 คลาสและพบ models/multiclass/shufflenet_v2_best.pt"""
    if subtype_cls_weights is not None:
        raw = str(subtype_cls_weights).strip()
        if not raw or raw.lower() in {"none", "off", "false"}:
            return None
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2B (Subtype): {path}")
        return path
    return SUBTYPE_CLS_WEIGHTS if (len(primary_classes) == 2 and SUBTYPE_CLS_WEIGHTS.is_file()) else None


def summarize_probs(probs: np.ndarray, classes: list[str]) -> tuple[float, str, float]:
    """สรุปเวกเตอร์ softmax เป็น (โอกาสรวมเกิดอุบัติเหตุ, คลาสการชนเด่นสุด, ความมั่นใจคลาสนั้น)"""
    idx = int(np.argmax(probs[1:]))
    return float(1.0 - probs[0]), classes[1 + idx], float(probs[1 + idx])


@torch.no_grad()
def predict_crop_probs(crop_bgr, cls_model, cls_tf, device: str) -> np.ndarray:
    """คำนวณเวกเตอร์ความน่าจะเป็น softmax ของภาพครอป 1 ภาพด้วย Stage 2"""
    tensor = cls_tf(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
    return torch.softmax(cls_model(tensor), dim=1)[0].cpu().numpy()


@torch.no_grad()
def classify_crop(crop_bgr, cls_model, cls_tf, classes: list[str], device: str) -> tuple[float, str, float]:
    """จำแนกภาพครอป 1 ภาพ คืนค่า (โอกาสรวมเกิดอุบัติเหตุ, ชื่อคลาส, ความมั่นใจคลาสนั้น)"""
    return summarize_probs(predict_crop_probs(crop_bgr, cls_model, cls_tf, device), classes)


@torch.no_grad()
def check_frame(
    frame_bgr, yolo_model, cls_model, cls_tf, classes: list[str], device: str,
    yolo_conf: float = 0.40, cls_conf: float | None = None, return_probs: bool = False,
    subtype_model=None, subtype_tf=None, subtype_classes: list[str] | None = None, return_details: bool = False,
):
    """ตรวจ 1 เฟรม: Stage 1 หากกรอบ -> ตัดครอป +20% -> Stage 2A ยืนยัน -> Stage 2B แยกประเภทการชน (ถ้ามี)"""
    img_h, img_w = frame_bgr.shape[:2]
    annotated = frame_bgr.copy()
    threshold = default_cls_conf(classes) if cls_conf is None else cls_conf
    results = yolo_model.predict(frame_bgr, conf=yolo_conf, device=device, verbose=False)

    found, best_prob, best_cls = False, 0.0, (classes[1] if len(classes) == 2 else "1_accident")
    best_probs = best_sub_probs = best_s1_conf = None

    for box in (results[0].boxes if (results and results[0].boxes is not None) else ()):
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        raw_conf = getattr(box, "conf", None)
        yolo_box_conf = float(raw_conf[0].item()) if raw_conf is not None else None

        # ตัดภาพเฉพาะจุดชนพร้อมขยายขอบบริบทเพิ่มด้านละ 20% ให้ Stage 2 ตรวจสอบ
        cx1, cy1 = max(0, int(x1 - 0.20 * bw)), max(0, int(y1 - 0.20 * bh))
        cx2, cy2 = min(img_w, int(x2 + 0.20 * bw)), min(img_h, int(y2 + 0.20 * bh))
        crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16:
            continue

        probs = predict_crop_probs(crop_bgr, cls_model, cls_tf, device)
        acc_prob, pred_cls, _ = summarize_probs(probs, classes)
        if acc_prob < threshold:
            continue

        found, sub_probs = True, None
        if subtype_model is not None and subtype_tf is not None and subtype_classes:
            sub_probs = predict_crop_probs(crop_bgr, subtype_model, subtype_tf, device)
            _, pred_cls, _ = summarize_probs(sub_probs, subtype_classes)
        if acc_prob > best_prob:
            best_prob, best_cls, best_probs, best_sub_probs, best_s1_conf = acc_prob, pred_cls, probs, sub_probs, yolo_box_conf

        # วาดกรอบแดงพร้อมป้ายพื้นแดงตัวอักษรขาวให้อ่านชัดทุกสภาพแสง
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        lbl = f"{_ascii_safe(BOX_LABELS.get(pred_cls, pred_cls.upper()), 'ACCIDENT')} {acc_prob:.1%}"
        (lw, lh), base = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        lx1, ly2 = max(0, min(x1, img_w - lw - 10)), max(lh + base + 8, y1)
        cv2.rectangle(annotated, (lx1, ly2 - lh - base - 8), (min(img_w, lx1 + lw + 10), ly2), (0, 0, 220), -1)
        cv2.putText(annotated, lbl, (lx1 + 5, ly2 - base - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    email_label = EMAIL_LABELS.get(best_cls, best_cls)
    box_tag = _ascii_safe(BOX_LABELS.get(best_cls, best_cls.upper()), "ACCIDENT")
    if return_details:
        return {
            "found": found, "prob": best_prob, "cls_key": best_cls, "box_tag": box_tag, "label": email_label,
            "annotated": annotated, "probs": best_probs, "subtype_probs": best_sub_probs, "stage1_conf": best_s1_conf,
        }
    res = (found, best_prob, email_label, annotated)
    return (*res, best_probs) if return_probs else res


def run_detect(
    source: str, email_to: str | None = None, camera_id: str = "cam_01",
    yolo_weights: Path | None = None, cls_weights: Path | None = None,
    yolo_conf: float = 0.40, cls_conf: float | None = None, confirm_frames: int = 3,
    cooldown_sec: float = 15.0, smtp_user: str | None = None, use_ssl: bool = False,
    dry_run: bool = False, device: str | None = None, output_dir: Path | None = None,
    subtype_cls_weights: str | Path | None = None, location: str | None = None,
    lat: float | None = None, lon: float | None = None,
    cameras_path: str | Path = CAMERAS_PATH, log_path: str | Path | None = None,
) -> dict:
    """โหลดโมเดล Stage 1 + 2A (+ 2B เสริม) ตรวจจับ แปะแถบหลักฐาน และส่งแจ้งเตือนพร้อมสถานที่-เวลา"""
    yolo_path = YOLO_WEIGHTS if yolo_weights is None else Path(yolo_weights)
    cls_path = CLS_WEIGHTS if cls_weights is None else Path(cls_weights)
    snap_dir = SNAPSHOT_DIR if output_dir is None else Path(output_dir)
    confirm_n, src_path = max(1, int(confirm_frames)), Path(source)
    is_stream = source.isdigit() or "://" in source
    if not is_stream and not src_path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์หรือโฟลเดอร์อินพุต: {source}")
    for path, name in ((yolo_path, "Stage 1 (YOLO)"), (cls_path, "Stage 2 (Classifier)")):
        if not path.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล {name}: {path}")

    dev = select_device(device)
    yolo_model = YOLO(str(yolo_path))
    cls_model, cls_tf, classes, ckpt_th = _unpack_classifier(load_classifier(cls_path, dev))
    threshold = cls_conf if cls_conf is not None else (ckpt_th if ckpt_th is not None else default_cls_conf(classes))

    sub_path = _resolve_subtype_path(subtype_cls_weights, classes)
    sub_model, sub_tf, sub_classes = _unpack_classifier(load_classifier(sub_path, dev))[:3] if sub_path else (None, None, None)
    res_loc, res_lat, res_lon, _ = resolve_location_fields(camera_id, location, lat, lon, cameras_path)
    safe_cam = "".join("_" if c in '/\\:\r\n\t' else c for c in camera_id).replace("..", "_").strip() or "cam"
    snap_dir.mkdir(parents=True, exist_ok=True)

    def _inspect(frame):
        return check_frame(
            frame, yolo_model, cls_model, cls_tf, classes, dev, yolo_conf, threshold,
            subtype_model=sub_model, subtype_tf=sub_tf, subtype_classes=sub_classes, return_details=True,
        )

    def _trigger(frame_img, prob: float, acc_type: str, box_tag: str, tag: str, tc: str | None = None, f_idx: int | None = None, s1: float | None = None) -> None:
        ts_ict = datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT")
        snap_path = snap_dir / f"{safe_cam}_{tag}.jpg"
        write_image_bgr(snap_path, add_evidence_footer(frame_img, camera_id, box_tag, prob, res_lat, res_lon, ts_ict, tc, f_idx))
        print(f"[ตรวจพบอุบัติเหตุ!] ประเภท: {acc_type} | ความมั่นใจ {prob:.2%}{f' | สถานที่: {res_loc}' if res_loc else ''} | บันทึกภาพที่ {snap_path}")
        if email_to:
            send_email_alert(
                to_email=email_to, accident_type=acc_type, confidence=prob, camera_id=camera_id,
                image_path=snap_path, smtp_user=smtp_user, use_ssl=use_ssl, cooldown_sec=cooldown_sec,
                dry_run=dry_run, log_path=log_path, location=res_loc, lat=res_lat, lon=res_lon,
                cameras_path=cameras_path, video_timecode=tc, frame_index=f_idx, stage1_conf=s1,
            )

    # กรณีที่ 1-2: ภาพนิ่งเดี่ยว หรือ โฟลเดอร์ภาพ (รองรับพาธภาษาไทย)
    if not is_stream and (src_path.is_dir() or (src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS)):
        is_dir = src_path.is_dir()
        files = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if is_dir else [src_path]
        if not files:
            raise FileNotFoundError(f"ไม่พบไฟล์ภาพในโฟลเดอร์: {src_path}")
        detected = 0
        for img_file in files:
            frame = read_image_bgr(img_file)
            if frame is None:
                if not is_dir:
                    raise FileNotFoundError(f"ไม่สามารถอ่านไฟล์ภาพได้: {img_file}")
                print(f"[ข้าม] ไม่สามารถอ่านไฟล์ภาพได้: {img_file.name}")
                continue
            info = _inspect(frame)
            if info["found"]:
                _trigger(info["annotated"], info["prob"], info["label"], info["box_tag"], img_file.stem, s1=info["stage1_conf"])
                detected += 1
            else:
                print(f"[ปกติ] ไม่พบอุบัติเหตุในภาพ {img_file.name}")
        if is_dir:
            print(f"ประมวลผลโฟลเดอร์เสร็จสิ้น: {len(files)} ภาพ | พบอุบัติเหตุ {detected} ภาพ")
        return {"mode": "directory" if is_dir else "image", "processed": len(files), "detections": detected, "alerts": detected, "cls_conf": threshold, "subtype_enabled": sub_model is not None}

    # กรณีที่ 3: วิดีโอ / กล้อง / RTSP พร้อมเฉลี่ยความน่าจะเป็นข้ามเฟรมยืนยันและคำนวณรหัสเวลาวิดีโอ
    cap = cv2.VideoCapture(int(source) if source.isdigit() else str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"ไม่สามารถเปิดวิดีโอได้: {source}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(raw_fps) if (raw_fps and np.isfinite(raw_fps) and raw_fps > 0) else 30.0
    frame_idx = streak = detections = alerts_sent = 0
    s_probs, s_sub, s_s1 = [], [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            info = _inspect(frame)
            if info["found"] and info["probs"] is not None:
                detections += 1
                streak += 1
                if len(s_probs) < confirm_n:
                    s_probs.append(info["probs"])
                    if info["subtype_probs"] is not None:
                        s_sub.append(info["subtype_probs"])
                    if info["stage1_conf"] is not None:
                        s_s1.append(info["stage1_conf"])
                if streak == confirm_n:
                    avg_prob, avg_cls, _ = summarize_probs(np.mean(s_probs, axis=0), classes)
                    if sub_classes and s_sub:
                        _, avg_cls, _ = summarize_probs(np.mean(s_sub, axis=0), sub_classes)
                    _trigger(
                        info["annotated"], avg_prob, EMAIL_LABELS.get(avg_cls, avg_cls),
                        _ascii_safe(BOX_LABELS.get(avg_cls, avg_cls.upper()), "ACCIDENT"),
                        f"frame{frame_idx:05d}", format_video_timecode(frame_idx, fps), frame_idx,
                        float(np.mean(s_s1)) if s_s1 else None,
                    )
                    alerts_sent += 1
            else:
                streak, s_probs, s_sub, s_s1 = 0, [], [], []
    finally:
        cap.release()
    print(f"ประมวลผลวิดีโอเสร็จสิ้น: {frame_idx} เฟรม | แจ้งเตือน {alerts_sent} ครั้ง")
    return {"mode": "video", "processed": frame_idx, "detections": detections, "alerts": alerts_sent, "cls_conf": threshold, "subtype_enabled": sub_model is not None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือนพร้อมสถานที่-เวลา")
    p.add_argument("--source", required=True, help="ไฟล์ภาพ โฟลเดอร์ภาพ วิดีโอ (.mp4) หรือ 0 สำหรับเว็บแคม")
    p.add_argument("--email", dest="email_to", default=os.environ.get("ALERT_EMAIL"), help="อีเมลผู้รับ (อ่านจาก .env อัตโนมัติ)")
    p.add_argument("--camera", dest="camera_id", default="cam_01", help="รหัสกล้อง CCTV (ดึงพิกัดจาก cameras.json)")
    p.add_argument("--location", default=None, help="ระบุชื่อสถานที่เอง")
    p.add_argument("--lat", type=float, default=None, help="ละติจูด GPS")
    p.add_argument("--lon", type=float, default=None, help="ลองจิจูด GPS")
    p.add_argument("--cameras", dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธไฟล์ cameras.json")
    p.add_argument("--yolo", dest="yolo_weights", type=Path, default=YOLO_WEIGHTS, help="โมเดล Stage 1 (.pt)")
    p.add_argument("--cls", dest="cls_weights", type=Path, default=CLS_WEIGHTS, help="โมเดล Stage 2A (.pt)")
    p.add_argument("--subtype-cls", dest="subtype_cls_weights", default=None, help="โมเดล Stage 2B (อัตโนมัติถ้ามี multiclass หรือใส่ none เพื่อปิด)")
    p.add_argument("--yolo-conf", type=float, default=0.40, help="เกณฑ์ความมั่นใจ Stage 1 YOLO")
    p.add_argument("--cls-conf", type=float, default=None, help="เกณฑ์ความมั่นใจ Stage 2 (อัตโนมัติ: best_threshold หรือ 0.60/0.70)")
    p.add_argument("--confirm-frames", type=int, default=3, help="จำนวนเฟรมติดกันที่ต้องยืนยันก่อนแจ้งเตือน (วิดีโอ)")
    p.add_argument("--cooldown", dest="cooldown_sec", type=float, default=15.0, help="เวลารอขั้นต่ำก่อนส่งซ้ำ (วินาที)")
    p.add_argument("--output-dir", type=Path, default=None, help="โฟลเดอร์เก็บภาพหลักฐาน")
    p.add_argument("--log-path", type=Path, default=None, help="พาธไฟล์ log ประวัติแจ้งเตือน")
    p.add_argument("--smtp-user", default=None, help="อีเมลผู้ส่ง SMTP")
    p.add_argument("--ssl", dest="use_ssl", action="store_true", help="ใช้ SMTPS (พอร์ต 465)")
    p.add_argument("--dry-run", action="store_true", help="โหมดทดสอบ (จำลองส่งเมล ไม่ต่อ SMTP จริง)")
    p.add_argument("--device", default=None, help="อุปกรณ์ประมวลผล เช่น mps, cuda, cpu")
    args = p.parse_args()
    if args.email_to is None and args.dry_run:
        args.email_to = "dry-run@example.com"
    run_detect(**vars(args))
