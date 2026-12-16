# ไปป์ไลน์ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือน (YOLO26m -> Stage 2A Binary -> Stage 2B 4-Class)
import argparse, os, smtplib, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from alert import BANGKOK_TZ, CAMERAS_PATH, resolve_location_fields, send_email_alert
from classifier_core import build_model, get_transforms, select_device

# ค่าคงที่พาธโมเดล ค่าเกณฑ์ Stage 1 จาก Val และป้ายข้อความ ASCII (บนภาพ) / ไทย (ในอีเมล)
YOLO_WEIGHTS, CLS_WEIGHTS = Path("models/yolo26m_best.pt"), Path("models/shufflenet_v2_best.pt")
SUBTYPE_CLS_WEIGHTS, SNAPSHOT_DIR = Path("models/multiclass/shufflenet_v2_best.pt"), Path("results/alert_snapshots")
DEFAULT_YOLO_CONF, IMAGE_EXTS = 0.30, {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_LABELS = {"1_rear_end": "REAR-END", "2_t_bone": "T-BONE", "3_sideswipe": "SIDESWIPE", "1_accident": "ACCIDENT"}
EMAIL_LABELS = {"1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)", "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)"}
_ascii = lambda text, fb="CCTV": "".join(c for c in str(text) if 32 <= ord(c) < 127).strip() or fb
_to_bgr = lambda f: cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) if f.ndim == 2 else (cv2.cvtColor(f, cv2.COLOR_BGRA2BGR) if (f.ndim == 3 and f.shape[2] == 4) else f)

# ตรวจค่าเกณฑ์ความมั่นใจ [0.0, 1.0] และอ่าน/เขียนภาพรองรับพาธ Unicode พร้อมปรับช่องสีเป็น BGR 3 ช่อง
def _check_conf(name: str, val: float | None) -> float | None:
    if val is None: return None
    if isinstance(val, bool) or not np.isfinite(v := float(val)) or not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} ต้องอยู่ในช่วง 0.0 ถึง 1.0 (ได้รับ {val!r})")
    return v

def read_bgr(path: str | Path) -> np.ndarray | None:
    p = Path(path)
    return _to_bgr(img) if (p.is_file() and (d := np.fromfile(str(p), dtype=np.uint8)).size > 0 and (img := cv2.imdecode(d, cv2.IMREAD_COLOR)) is not None) else None

def write_bgr(path: str | Path, image_bgr: np.ndarray) -> bool:
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0: return False
    p = Path(path)
    ok, buf = cv2.imencode(p.suffix or ".jpg", _to_bgr(image_bgr))
    if ok: p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(buf.tobytes())
    return bool(ok)

# วาดกรอบสีแดงพร้อมป้ายแคปซูล ASCII และต่อแถบหลักฐานด้านล่างแบบปรับขนาดอัตโนมัติ (กันล้นขอบบนภาพ 960px)
def annotate_frame(canvas: np.ndarray, boxes: list[tuple[int, int, int, int]], box_tag: str, prob: float) -> np.ndarray:
    img_w, lbl = canvas.shape[1], f"{_ascii(box_tag, 'ACCIDENT')} {float(prob):.1%}"
    (lw, lh), base = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
        lx1, ly2 = max(0, min(x1, img_w - lw - 10)), max(lh + base + 8, y1)
        cv2.rectangle(canvas, (lx1, ly2 - lh - base - 8), (min(img_w, lx1 + lw + 10), ly2), (0, 0, 220), -1)
        cv2.putText(canvas, lbl, (lx1 + 5, ly2 - base - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas

def add_footer(frame_bgr: np.ndarray, camera_id: str, box_tag: str, confidence: float, lat: float | None = None, lon: float | None = None, timestamp_ict: str | None = None, video_timecode: str | None = None, frame_index: int | None = None) -> np.ndarray:
    frame_bgr = _to_bgr(frame_bgr)
    img_w = frame_bgr.shape[1]
    vid = " ".join(p for p in (f"T={_ascii(video_timecode, '00:00.00')}" if video_timecode else "", f"F#{int(frame_index)}" if frame_index is not None else "") if p)
    parts = [f"CAM: {_ascii(camera_id, 'CCTV')}", _ascii(timestamp_ict or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"), "ICT"),
             *([f"GPS: {float(lat):.4f},{float(lon):.4f}"] if (lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon)) else []),
             f"{_ascii(box_tag, 'ACCIDENT')} {float(confidence):.1%}", *([vid] if vid else [])]
    font, pad_x = cv2.FONT_HERSHEY_SIMPLEX, max(10, int(round(img_w * 0.015)))
    max_w, lines, scale = max(80, img_w - 2 * pad_x), [" | ".join(parts)], max(0.42, min(0.75, img_w / 1450.0))
    thick = 2 if scale >= 0.58 else 1
    (tw, th), base = cv2.getTextSize(lines[0], font, scale, thick)
    # วนตรวจความกว้างจริงสูงสุด 4 รอบ (หรือแบ่ง 2 บรรทัด) เพื่อไม่ให้ป้ายท้ายเช่น F#6 ถูกตัดขอบ
    if tw > max_w:
        if (fit := scale * (max_w / max(1, tw))) >= 0.36:
            scale, thick = fit, (2 if fit >= 0.58 else 1)
        else:
            mid = max(1, len(parts) // 2)
            lines = [" | ".join(parts[:mid]), " | ".join(parts[mid:])]
            scale, thick = max(0.28, min(0.45, 0.38 * (max_w / max(1, max(cv2.getTextSize(ln, font, 0.38, 1)[0][0] for ln in lines))))), 1
        for _ in range(4):
            if (cur_w := max(cv2.getTextSize(ln, font, scale, thick)[0][0] for ln in lines)) <= max_w or scale <= 0.25: break
            scale = max(0.25, scale * (max_w / cur_w) * 0.97)
            thick = 2 if (len(lines) == 1 and scale >= 0.58) else 1
        (_, th), base = cv2.getTextSize(lines[0], font, scale, thick)
    gap = max(8, int(round(th * 0.65)))
    bar_h = max(36, 2 * max(10, gap) + len(lines) * th + (len(lines) - 1) * gap + base)
    bar = np.full((bar_h, img_w, 3), (24, 28, 36), dtype=np.uint8)
    cv2.rectangle(bar, (0, 0), (img_w, 2), (0, 0, 220), -1)
    y = (bar_h - (len(lines) * th + (len(lines) - 1) * gap)) // 2 + th
    for ln in lines:
        cv2.putText(bar, ln, (pad_x, y), font, scale, (245, 245, 245), thick, cv2.LINE_AA); y += th + gap
    return np.vstack([frame_bgr, bar])

# โหลดโมเดล Stage 2 (weights_only=True) และตรวจความถูกต้องของโมเดล Stage 2B (>2 คลาส)
def load_classifier(ckpt_path: Path, device: str):
    if not Path(ckpt_path).is_file(): raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    name, classes = str(ck["model_name"]), list(ck["classes"])
    if len(classes) < 2: raise ValueError(f"โมเดล Stage 2 ต้องมีอย่างน้อย 2 คลาส (พบ {classes})")
    thr = float(ck["best_threshold"]) if ck.get("best_threshold") is not None else None
    model = build_model(name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), get_transforms(name, is_train=False), classes, thr

def _resolve_subtype(subtype_weights: str | Path | None, primary_classes: list[str]) -> Path | None:
    def _peek(p: Path) -> list[str] | None:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            return list(ck["classes"]) if (isinstance(ck, dict) and isinstance(ck.get("classes"), (list, tuple))) else None
        except Exception: return None
    if subtype_weights is not None:
        if not (raw := str(subtype_weights).strip()) or raw.lower() in {"none", "off", "false"}: return None
        if not (p := Path(raw)).is_file(): raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2B (Subtype): {p}")
        if (sc := _peek(p)) is not None and len(sc) <= 2: raise ValueError(f"โมเดล Stage 2B (Subtype) ต้องมีมากกว่า 2 คลาส (พบ {sc})")
        return p
    return SUBTYPE_CLS_WEIGHTS if (len(primary_classes) == 2 and SUBTYPE_CLS_WEIGHTS.is_file() and ((sc := _peek(SUBTYPE_CLS_WEIGHTS)) is None or len(sc) > 2)) else None

# รัน Softmax โมเดล Stage 2 และสรุปโอกาสรวมเกิดอุบัติเหตุ (1 - P[0_normal]) พร้อมคลาสเด่นสุด
def summarize_probs(probs: np.ndarray, classes: list[str]) -> tuple[float, str, float]:
    idx = int(np.argmax(probs[1:]))
    return float(1.0 - probs[0]), classes[1 + idx], float(probs[1 + idx])

@torch.no_grad()
def predict_probs(img_bgr: np.ndarray, cls_model, cls_tf, device: str) -> np.ndarray:
    t = cls_tf(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
    return torch.softmax(cls_model(t), dim=1)[0].cpu().numpy()

# ตรวจจับ 1 เฟรมแบบ Cascade: Stage 1 YOLO26m -> ครอป +20% Stage 2A -> ภาพเต็มเฟรม Stage 2B (ครั้งเดียวต่อเฟรม)
@torch.no_grad()
def check_frame(frame_bgr, yolo_model, cls_model, cls_tf, classes: list[str], device: str, yolo_conf: float = DEFAULT_YOLO_CONF, cls_conf: float | None = None, return_probs: bool = False, subtype_model=None, subtype_tf=None, subtype_classes: list[str] | None = None, return_details: bool = False):
    yolo_conf, cls_conf = _check_conf("yolo_conf", yolo_conf), _check_conf("cls_conf", cls_conf)
    found, best_prob, best_cls = False, 0.0, (classes[1] if len(classes) == 2 else "1_accident")
    best_probs = best_sub = best_s1 = sub_frame = None
    boxes, annotated = [], frame_bgr
    if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0 and frame_bgr.ndim >= 2:
        frame_bgr = _to_bgr(frame_bgr)
        img_h, img_w, annotated = *frame_bgr.shape[:2], frame_bgr.copy()
        thr = (0.60 if len(classes) > 2 else 0.70) if cls_conf is None else cls_conf
        results = yolo_model.predict(frame_bgr, conf=yolo_conf, device=device, verbose=False)
        for box in (results[0].boxes if (results and results[0].boxes is not None) else ()):
            x1, y1, x2, y2 = (max(0, int(v)) if i < 2 else min((img_w, img_h)[i - 2], int(v)) for i, v in enumerate(box.xyxy[0].tolist()))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0: continue
            s1_c = float(rc[0]) if ((rc := getattr(box, "conf", None)) is not None and len(rc) > 0) else None
            crop = frame_bgr[max(0, int(y1 - 0.20 * bh)):min(img_h, int(y2 + 0.20 * bh)), max(0, int(x1 - 0.20 * bw)):min(img_w, int(x2 + 0.20 * bw))]
            if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16: continue
            probs = predict_probs(crop, cls_model, cls_tf, device)
            acc_prob, pred_cls, _ = summarize_probs(probs, classes)
            if acc_prob < thr: continue
            found, sub_p = True, None
            boxes.append((x1, y1, x2, y2))
            if subtype_model is not None and subtype_tf is not None and subtype_classes and len(subtype_classes) >= 2:
                sub_p = sub_frame = (predict_probs(frame_bgr, subtype_model, subtype_tf, device) if sub_frame is None else sub_frame)
                _, pred_cls, _ = summarize_probs(sub_p, subtype_classes)
            # ใช้ best_probs is None เพื่อให้รองรับเกณฑ์ threshold == 0.0 ได้ถูกต้อง
            if best_probs is None or acc_prob > best_prob:
                best_prob, best_cls, best_probs, best_sub, best_s1 = acc_prob, pred_cls, probs, sub_p, s1_c
            annotate_frame(annotated, [(x1, y1, x2, y2)], BOX_LABELS.get(pred_cls, pred_cls.upper()), acc_prob)
    lbl, tag = EMAIL_LABELS.get(best_cls, best_cls), _ascii(BOX_LABELS.get(best_cls, best_cls.upper()), "ACCIDENT")
    if return_details:
        return {"found": found, "prob": best_prob, "cls_key": best_cls, "box_tag": tag, "label": lbl, "annotated": annotated, "boxes": boxes, "probs": best_probs, "subtype_probs": best_sub, "stage1_conf": best_s1}
    return (found, best_prob, lbl, annotated, best_probs) if return_probs else (found, best_prob, lbl, annotated)

# ตัวควบคุมหลักของไปป์ไลน์ รองรับภาพเดี่ยว โฟลเดอร์ภาพ และวิดีโอ/เว็บแคม/RTSP พร้อมยืนยัน N เฟรมติดกัน
def run_detect(
    source: str, email_to: str | None = None, camera_id: str = "cam_01", yolo_weights: Path | None = None, cls_weights: Path | None = None,
    yolo_conf: float = DEFAULT_YOLO_CONF, cls_conf: float | None = None, confirm_frames: int = 3, cooldown_sec: float = 15.0,
    smtp_user: str | None = None, use_ssl: bool = False, dry_run: bool = False, device: str | None = None, output_dir: Path | None = None,
    subtype_cls_weights: str | Path | None = None, location: str | None = None, lat: float | None = None, lon: float | None = None, cameras_path: str | Path = CAMERAS_PATH, log_path: str | Path | None = None,
) -> dict:
    yolo_conf, cls_conf = _check_conf("yolo_conf", yolo_conf), _check_conf("cls_conf", cls_conf)
    yolo_p, cls_p = (YOLO_WEIGHTS if yolo_weights is None else Path(yolo_weights)), (CLS_WEIGHTS if cls_weights is None else Path(cls_weights))
    snap_dir, src_str, confirm_n = (SNAPSHOT_DIR if output_dir is None else Path(output_dir)), str(source), max(1, int(confirm_frames))
    src_p, is_stream = Path(src_str), (src_str.isdigit() or "://" in src_str)
    if not is_stream and not src_p.exists(): raise FileNotFoundError(f"ไม่พบไฟล์หรือโฟลเดอร์อินพุต: {src_str}")
    for p, nm in ((yolo_p, "Stage 1 (YOLO)"), (cls_p, "Stage 2 (Classifier)")):
        if not p.is_file(): raise FileNotFoundError(f"ไม่พบไฟล์โมเดล {nm}: {p}")

    dev, yolo_model = select_device(device), YOLO(str(yolo_p))
    cls_model, cls_tf, classes, ckpt_th = (ld if len(ld := load_classifier(cls_p, dev)) == 4 else (*ld, None))
    thr = _check_conf("cls_conf", cls_conf if cls_conf is not None else (ckpt_th if ckpt_th is not None else (0.60 if len(classes) > 2 else 0.70)))
    sub_model, sub_tf, sub_classes = (load_classifier(sub_p, dev)[:3] if (sub_p := _resolve_subtype(subtype_cls_weights, classes)) else (None, None, None))
    if sub_classes is not None and len(sub_classes) <= 2: raise ValueError(f"โมเดล Stage 2B (Subtype) ต้องมีมากกว่า 2 คลาส (พบ {sub_classes})")

    res_loc, res_lat, res_lon, _ = resolve_location_fields(camera_id, location, lat, lon, cameras_path)
    safe_cam = "".join("_" if (ord(c) < 32 or ord(c) == 127 or c in '<>:"/\\|?*') else c for c in str(camera_id)).replace("..", "_").strip(". ") or "cam"
    snap_dir.mkdir(parents=True, exist_ok=True)
    _inspect = lambda fr: check_frame(fr, yolo_model, cls_model, cls_tf, classes, dev, yolo_conf, thr, subtype_model=sub_model, subtype_tf=sub_tf, subtype_classes=sub_classes, return_details=True)

    # บันทึกภาพหลักฐานพร้อมแถบข้อมูลและส่งอีเมล (ดัก SMTPException/OSError ไม่ให้สตรีมวิดีโอล่ม)
    def _trigger(img, prob: float, acc_type: str, box_tag: str, tag: str, tc: str | None = None, f_idx: int | None = None, s1: float | None = None) -> bool:
        snap = snap_dir / f"{safe_cam}_{tag}.jpg"
        write_bgr(snap, add_footer(img, camera_id, box_tag, prob, res_lat, res_lon, datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"), tc, f_idx))
        print(f"[ตรวจพบอุบัติเหตุ!] ประเภท: {acc_type} | ความมั่นใจ {prob:.2%}{f' | สถานที่: {res_loc}' if res_loc else ''} | บันทึกภาพที่ {snap}")
        if not email_to: return False
        try: return bool(send_email_alert(email_to, acc_type, prob, camera_id, snap, smtp_user=smtp_user, use_ssl=use_ssl, cooldown_sec=cooldown_sec, dry_run=dry_run, log_path=log_path, location=location, lat=lat, lon=lon, cameras_path=cameras_path, video_timecode=tc, frame_index=f_idx, stage1_conf=s1))
        except (smtplib.SMTPException, OSError) as exc:
            print(f"[คำเตือน] ส่งอีเมลแจ้งเตือนไม่สำเร็จ ({type(exc).__name__}: {exc}) — ทำงานตรวจจับต่อ"); return False

    processed = detections = alerts = 0
    t0 = time.perf_counter()
    # แยกโหมดภาพเดี่ยว/โฟลเดอร์ภาพ (กันชื่อไฟล์ชน) กับโหมดวิดีโอ/เว็บแคม/RTSP (ยืนยัน N เฟรม + finally release)
    if not is_stream and (src_p.is_dir() or (src_p.is_file() and src_p.suffix.lower() in IMAGE_EXTS)):
        is_dir, mode = src_p.is_dir(), ("directory" if src_p.is_dir() else "image")
        files = sorted(p for p in src_p.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if is_dir else [src_p]
        if not files: raise FileNotFoundError(f"ไม่พบไฟล์ภาพในโฟลเดอร์: {src_p}")
        stems, used = Counter(p.stem.lower() for p in files), set()
        for f in files:
            if (frame := read_bgr(f)) is None:
                if not is_dir: raise FileNotFoundError(f"ไม่สามารถอ่านไฟล์ภาพได้: {f}")
                print(f"[ข้าม] ไม่สามารถอ่านไฟล์ภาพได้: {f.name}"); continue
            processed += 1
            if (info := _inspect(frame))["found"]:
                detections += 1
                base = f"{f.stem}_{f.suffix.lstrip('.').lower()}" if stems[f.stem.lower()] > 1 else f.stem
                tag, idx = base, 2
                while tag.lower() in used: tag, idx = f"{base}_{idx}", idx + 1
                used.add(tag.lower())
                alerts += int(_trigger(info["annotated"], info["prob"], info["label"], info["box_tag"], tag, s1=info["stage1_conf"]))
            else: print(f"[ปกติ] ไม่พบอุบัติเหตุในภาพ {f.name}")
    else:
        mode, cap = "video", cv2.VideoCapture(int(src_str) if src_str.isdigit() else src_str)
        streak, s_probs, s_sub, s_s1 = 0, [], [], []
        try:
            if not cap.isOpened(): raise FileNotFoundError(f"ไม่สามารถเปิดวิดีโอได้: {src_str}")
            fps = float(raw_fps) if ((raw_fps := cap.get(cv2.CAP_PROP_FPS)) and np.isfinite(raw_fps) and raw_fps > 0) else 30.0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0: break
                processed += 1
                if (info := _inspect(frame))["found"] and info["probs"] is not None:
                    detections, streak = detections + 1, streak + 1
                    if len(s_probs) < confirm_n:
                        s_probs.append(info["probs"])
                        if info["subtype_probs"] is not None: s_sub.append(info["subtype_probs"])
                        if info["stage1_conf"] is not None: s_s1.append(info["stage1_conf"])
                    if streak == confirm_n:
                        avg_prob, avg_cls, _ = summarize_probs(np.mean(s_probs, axis=0), classes)
                        if sub_classes and s_sub: _, avg_cls, _ = summarize_probs(np.mean(s_sub, axis=0), sub_classes)
                        avg_tag = _ascii(BOX_LABELS.get(avg_cls, avg_cls.upper()), "ACCIDENT")
                        snap_img = annotate_frame(frame.copy(), info["boxes"], avg_tag, avg_prob) if info.get("boxes") else info["annotated"]
                        mins, cs = divmod(max(0, int(round((processed / fps) * 100.0))), 6000)
                        alerts += int(_trigger(snap_img, avg_prob, EMAIL_LABELS.get(avg_cls, avg_cls), avg_tag, f"frame{processed:05d}", f"{mins:02d}:{cs / 100.0:05.2f}", processed, float(np.mean(s_s1)) if s_s1 else None))
                else: streak, s_probs, s_sub, s_s1 = 0, [], [], []
        finally:
            cap.release()

    el = max(1e-9, time.perf_counter() - t0)
    avg_ms, avg_fps, unit = (el * 1000.0 / processed if processed else 0.0), (processed / el if processed else 0.0), ("เฟรม" if mode == "video" else "ภาพ")
    print(f"ประมวลผลเสร็จสิ้น ({mode}): {processed} {unit} | พบอุบัติเหตุ {detections} | แจ้งเตือน {alerts} ครั้ง | เฉลี่ย {avg_ms:.1f} ms/{unit} ({avg_fps:.1f} FPS)")
    return {"mode": mode, "processed": processed, "detections": detections, "alerts": alerts, "cls_conf": thr, "subtype_enabled": sub_model is not None, "avg_ms": round(avg_ms, 2), "fps": round(avg_fps, 2)}

# ส่วนรับคำสั่ง Command Line Interface (CLI)
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือนพร้อมสถานที่-เวลา")
    for fl, kw in (
        ("--source", dict(required=True, help="ไฟล์ภาพ โฟลเดอร์ วิดีโอ หรือ 0 เว็บแคม")), ("--email", dict(dest="email_to", default=os.environ.get("ALERT_EMAIL") or None, help="อีเมลผู้รับ (.env)")),
        ("--camera", dict(dest="camera_id", default="cam_01", help="รหัสกล้อง")), ("--location", dict(default=None, help="ชื่อสถานที่เอง")),
        ("--lat", dict(type=float, default=None, help="ละติจูด GPS")), ("--lon", dict(type=float, default=None, help="ลองจิจูด GPS")),
        ("--cameras", dict(dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธ cameras.json")), ("--yolo", dict(dest="yolo_weights", type=Path, default=YOLO_WEIGHTS, help="โมเดล Stage 1")),
        ("--cls", dict(dest="cls_weights", type=Path, default=CLS_WEIGHTS, help="โมเดล Stage 2A")), ("--subtype-cls", dict(dest="subtype_cls_weights", default=None, help="โมเดล Stage 2B หรือ none")),
        ("--yolo-conf", dict(type=float, default=DEFAULT_YOLO_CONF, help="เกณฑ์ Stage 1 YOLO (ค่าเริ่มต้น 0.30)")), ("--cls-conf", dict(type=float, default=None, help="เกณฑ์ Stage 2 (อัตโนมัติ)")),
        ("--confirm-frames", dict(type=int, default=3, help="เฟรมติดกันก่อนแจ้งเตือน")), ("--cooldown", dict(dest="cooldown_sec", type=float, default=15.0, help="เวลารอส่งซ้ำ")),
        ("--output-dir", dict(type=Path, default=None, help="โฟลเดอร์ภาพหลักฐาน")), ("--log-path", dict(type=Path, default=None, help="พาธไฟล์ log")),
        ("--smtp-user", dict(default=None, help="อีเมลผู้ส่ง SMTP")), ("--ssl", dict(dest="use_ssl", action="store_true", help="ใช้ SMTPS (465)")),
        ("--dry-run", dict(action="store_true", help="โหมดทดสอบ")), ("--device", dict(default=None, help="อุปกรณ์ (mps/cuda/cpu)")),
    ): p.add_argument(fl, **kw)
    args = p.parse_args()
    if not args.email_to and args.dry_run: args.email_to = "dry-run@example.com"
    run_detect(**vars(args))
