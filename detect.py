# ไปป์ไลน์ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือน (YOLO26m -> Stage 2A -> Stage 2B)
import argparse, math, os, smtplib, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from alert import BANGKOK_TZ, CAMERAS_PATH, _num, resolve_location_fields, send_email_alert
from classifier_core import build_model, get_transforms, select_device

YOLO_WEIGHTS, CLS_WEIGHTS, SUBTYPE_CLS_WEIGHTS, SNAPSHOT_DIR = Path("models/yolo26m_best.pt"), Path("models/shufflenet_v2_best.pt"), Path("models/multiclass/shufflenet_v2_best.pt"), Path("results/alert_snapshots")
DEFAULT_YOLO_CONF, IMAGE_EXTS = 0.30, {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_LABELS = {"1_rear_end": "REAR-END", "2_t_bone": "T-BONE", "3_sideswipe": "SIDESWIPE", "1_accident": "ACCIDENT"}
EMAIL_LABELS = {"1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)", "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)"}

# ฟังก์ชันช่วยกรอง ASCII แปลง BGR ตรวจเกณฑ์/อุณหภูมิ และอ่าน-เขียนภาพรองรับพาธ Unicode
def _ascii(t, fb: str = "CCTV") -> str: return "".join(c for c in str(t) if 32 <= ord(c) < 127).strip() or fb
def _to_bgr(f: np.ndarray) -> np.ndarray: return cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) if f.ndim == 2 else (cv2.cvtColor(f, cv2.COLOR_BGRA2BGR) if f.ndim == 3 and f.shape[2] == 4 else f)
def _safe_temp(v) -> float: return t if (t := _num(v)) is not None and math.isfinite(t) and t > 0.0 else 1.0
def _check_conf(name: str, val: float | None) -> float | None:
    if val is None or ((v := _num(val)) is not None and 0.0 <= v <= 1.0): return None if val is None else v
    raise ValueError(f"{name} ต้องอยู่ในช่วง 0.0 ถึง 1.0 (ได้รับ {val!r})")
def read_bgr(path: str | Path) -> np.ndarray | None: return _to_bgr(img) if (p := Path(path)).is_file() and (d := np.fromfile(str(p), dtype=np.uint8)).size > 0 and (img := cv2.imdecode(d, cv2.IMREAD_COLOR)) is not None else None
def write_bgr(path: str | Path, image_bgr: np.ndarray) -> bool:
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0: return False
    if not (enc := cv2.imencode((p := Path(path)).suffix or ".jpg", _to_bgr(image_bgr)))[0]: return False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(enc[1].tobytes())
    return True

# วาดกรอบสีแดงพร้อมป้ายแคปซูล ASCII และต่อแถบหลักฐานด้านล่างแบบปรับขนาดอัตโนมัติ (กันล้นขอบบน 960px)
def annotate_frame(canvas: np.ndarray, boxes: list[tuple[int, int, int, int]], box_tag: str, prob: float) -> np.ndarray:
    w, lbl, f = canvas.shape[1], f"{_ascii(box_tag, 'ACCIDENT')} {float(prob):.1%}", cv2.FONT_HERSHEY_SIMPLEX
    (lw, lh), b = cv2.getTextSize(lbl, f, 0.72, 2)
    for x1, y1, x2, y2 in boxes:
        lx, ly = max(0, min(x1, w - lw - 10)), max(lh + b + 8, y1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.rectangle(canvas, (lx, ly - lh - b - 8), (min(w, lx + lw + 10), ly), (0, 0, 220), -1)
        cv2.putText(canvas, lbl, (lx + 5, ly - b - 4), f, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas
def add_footer(frame_bgr: np.ndarray, camera_id: str, box_tag: str, confidence: float, lat: float | None = None, lon: float | None = None, timestamp_ict: str | None = None, video_timecode: str | None = None, frame_index: int | None = None) -> np.ndarray:
    w, font = (frame_bgr := _to_bgr(frame_bgr)).shape[1], cv2.FONT_HERSHEY_SIMPLEX
    vid = " ".join(p for p in (f"T={_ascii(video_timecode, '00:00.00')}" if video_timecode else "", f"F#{int(frame_index)}" if frame_index is not None else "") if p)
    parts = [f"CAM: {_ascii(camera_id, 'CCTV')}", _ascii(timestamp_ict or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"), "ICT"), *([f"GPS: {float(lat):.4f},{float(lon):.4f}"] if _num(lat) is not None and _num(lon) is not None else []), f"{_ascii(box_tag, 'ACCIDENT')} {float(confidence):.1%}", *([vid] if vid else [])]
    pad_x, lines, scale = max(10, int(round(w * 0.015))), [" | ".join(parts)], max(0.42, min(0.75, w / 1450.0))
    (cur_w, th), base = cv2.getTextSize(lines[0], font, scale, thick := 2 if scale >= 0.58 else 1)
    if cur_w > (max_w := max(80, w - 2 * pad_x)):
        if (fit := scale * (max_w / max(1, cur_w))) >= 0.36: scale = fit
        else:
            lines = [" | ".join(parts[:(m := max(1, len(parts) // 2))]), " | ".join(parts[m:])]
            scale = max(0.28, min(0.45, 0.38 * (max_w / max(1, max(cv2.getTextSize(ln, font, 0.38, 1)[0][0] for ln in lines)))))
        for i in range(5):
            thick = 2 if len(lines) == 1 and scale >= 0.58 else 1
            if i == 4 or (cur_w := max(cv2.getTextSize(ln, font, scale, thick)[0][0] for ln in lines)) <= max_w or scale <= 0.25: break
            scale = max(0.25, scale * (max_w / cur_w) * 0.97)
        (_, th), base = cv2.getTextSize(lines[0], font, scale, thick)
    gap, n = max(8, int(round(th * 0.65))), len(lines)
    bar = np.full((bar_h := max(36, 2 * max(10, gap) + n * th + (n - 1) * gap + base), w, 3), (24, 28, 36), dtype=np.uint8)
    bar[:3], y = (0, 0, 220), (bar_h - (n * th + (n - 1) * gap)) // 2 + th
    for i, ln in enumerate(lines): cv2.putText(bar, ln, (pad_x, y + i * (th + gap)), font, scale, (245, 245, 245), thick, cv2.LINE_AA)
    return np.vstack([frame_bgr, bar])

# โหลดโมเดล Stage 2 (weights_only=True + Temperature Scaling ของ Guo et al. 2017) และคำนวณ Softmax
def load_classifier(ckpt_path: Path, device: str):
    if not Path(ckpt_path).is_file(): raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if len(classes := list(ck["classes"])) < 2: raise ValueError(f"โมเดล Stage 2 ต้องมีอย่างน้อย 2 คลาส (พบ {classes})")
    (model := build_model(name := str(ck["model_name"]), num_classes=len(classes), pretrained=False)).load_state_dict(ck["state_dict"])
    return model.to(device).eval(), get_transforms(name, is_train=False), classes, (float(ck["best_threshold"]) if ck.get("best_threshold") is not None else None), _safe_temp(ck.get("temperature", 1.0))
def _resolve_subtype(subtype_weights: str | Path | None, primary_classes: list[str]) -> Path | None:
    def _ok(p: Path) -> bool:
        try: return not (isinstance(ck := torch.load(p, map_location="cpu", weights_only=True), dict) and isinstance(ck.get("classes"), (list, tuple)) and len(ck["classes"]) <= 2)
        except Exception: return True
    if subtype_weights is None: return SUBTYPE_CLS_WEIGHTS if len(primary_classes) == 2 and SUBTYPE_CLS_WEIGHTS.is_file() and _ok(SUBTYPE_CLS_WEIGHTS) else None
    if not (raw := str(subtype_weights).strip()) or raw.lower() in {"none", "off", "false"}: return None
    if not (p := Path(raw)).is_file(): raise FileNotFoundError(f"ไม่พบไฟล์โมเดล Stage 2B (Subtype): {p}")
    if not _ok(p): raise ValueError(f"โมเดล Stage 2B (Subtype) ต้องมีมากกว่า 2 คลาส: {p}")
    return p
def summarize_probs(probs: np.ndarray, classes: list[str]) -> tuple[float, str, float]: return float(1.0 - probs[0]), classes[1 + (i := int(np.argmax(probs[1:])))], float(probs[1 + i])
@torch.no_grad()
def predict_probs(img_bgr: np.ndarray, cls_model, cls_tf, device: str, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(cls_model(cls_tf(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)) / _safe_temp(temperature), dim=1)[0].cpu().numpy()

# ตรวจจับ 1 เฟรมแบบ Cascade: Stage 1 YOLO26m -> ครอป +20% Stage 2A -> ภาพเต็มเฟรม Stage 2B (ครั้งเดียวต่อเฟรม)
@torch.no_grad()
def check_frame(frame_bgr, yolo_model, cls_model, cls_tf, classes: list[str], device: str, yolo_conf: float = DEFAULT_YOLO_CONF, cls_conf: float | None = None, return_probs: bool = False, subtype_model=None, subtype_tf=None, subtype_classes: list[str] | None = None, return_details: bool = False, temperature: float = 1.0, subtype_temperature: float = 1.0):
    yolo_conf, cls_conf = _check_conf("yolo_conf", yolo_conf), _check_conf("cls_conf", cls_conf)
    best_prob, best_cls, boxes, annotated, best_probs, best_s1, sub_frame = 0.0, (classes[1] if len(classes) == 2 else "1_accident"), [], frame_bgr, None, None, None
    if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0 and frame_bgr.ndim >= 2:
        h, w, annotated, thr = *(frame_bgr := _to_bgr(frame_bgr)).shape[:2], frame_bgr.copy(), ((0.60 if len(classes) > 2 else 0.70) if cls_conf is None else cls_conf)
        for box in (res[0].boxes if (res := yolo_model.predict(frame_bgr, conf=yolo_conf, device=device, verbose=False)) and res[0].boxes is not None else ()):
            x1, y1, x2, y2 = (max(0, int(v)) if i < 2 else min((w, h)[i - 2], int(v)) for i, v in enumerate(box.xyxy[0].tolist()))
            crop = frame_bgr[max(0, int(y1 - 0.2 * (bh := y2 - y1))):min(h, int(y2 + 0.2 * bh)), max(0, int(x1 - 0.2 * (bw := x2 - x1))):min(w, int(x2 + 0.2 * bw))] if x2 > x1 and y2 > y1 else np.empty((0, 0, 3))
            if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16: continue
            acc_prob, pred_cls, _ = summarize_probs(probs := predict_probs(crop, cls_model, cls_tf, device, temperature), classes)
            if acc_prob < thr: continue
            boxes.append((x1, y1, x2, y2))
            if subtype_model is not None and subtype_tf is not None and subtype_classes and len(subtype_classes) >= 2:
                pred_cls = summarize_probs(sub_frame := (predict_probs(frame_bgr, subtype_model, subtype_tf, device, subtype_temperature) if sub_frame is None else sub_frame), subtype_classes)[1]
            if best_probs is None or acc_prob > best_prob:
                best_prob, best_cls, best_probs, best_s1 = acc_prob, pred_cls, probs, (float(rc[0]) if (rc := getattr(box, "conf", None)) is not None and len(rc) > 0 else None)
            annotate_frame(annotated, [(x1, y1, x2, y2)], BOX_LABELS.get(pred_cls, pred_cls.upper()), acc_prob)
    found, lbl, tag = bool(boxes), EMAIL_LABELS.get(best_cls, best_cls), _ascii(BOX_LABELS.get(best_cls, best_cls.upper()), "ACCIDENT")
    if return_details: return {"found": found, "prob": best_prob, "cls_key": best_cls, "box_tag": tag, "label": lbl, "annotated": annotated, "boxes": boxes, "probs": best_probs, "subtype_probs": sub_frame, "stage1_conf": best_s1}
    return (found, best_prob, lbl, annotated, best_probs) if return_probs else (found, best_prob, lbl, annotated)

# ตัวควบคุมหลัก: รองรับภาพเดี่ยว โฟลเดอร์ภาพ และวิดีโอ/เว็บแคม/RTSP (ยืนยัน N เฟรมติดกัน)
def run_detect(source: str, email_to: str | None = None, camera_id: str = "cam_01", yolo_weights: Path | None = None, cls_weights: Path | None = None, yolo_conf: float = DEFAULT_YOLO_CONF, cls_conf: float | None = None, confirm_frames: int = 3, cooldown_sec: float = 15.0, smtp_user: str | None = None, use_ssl: bool = False, dry_run: bool = False, device: str | None = None, output_dir: Path | None = None, subtype_cls_weights: str | Path | None = None, location: str | None = None, lat: float | None = None, lon: float | None = None, cameras_path: str | Path = CAMERAS_PATH, log_path: str | Path | None = None) -> dict:
    yolo_conf, cls_conf = _check_conf("yolo_conf", yolo_conf), _check_conf("cls_conf", cls_conf)
    yolo_p, cls_p, snap_dir = (YOLO_WEIGHTS if yolo_weights is None else Path(yolo_weights)), (CLS_WEIGHTS if cls_weights is None else Path(cls_weights)), (SNAPSHOT_DIR if output_dir is None else Path(output_dir))
    src_str, confirm_n, src_p, is_stream = str(source), max(1, int(confirm_frames)), Path(str(source)), (str(source).isdigit() or "://" in str(source))
    for p, must_f, nm in ((src_p, False, "ไฟล์หรือโฟลเดอร์อินพุต"), (yolo_p, True, "ไฟล์โมเดล Stage 1 (YOLO)"), (cls_p, True, "ไฟล์โมเดล Stage 2 (Classifier)")):
        if (must_f or not is_stream) and not (p.is_file() if must_f else p.exists()): raise FileNotFoundError(f"ไม่พบ{nm}: {p}")
    dev, yolo_model = select_device(device), YOLO(str(yolo_p))
    cls_model, cls_tf, classes, *crest = load_classifier(cls_p, dev)
    thr = _check_conf("cls_conf", cls_conf if cls_conf is not None else (crest[0] if crest and crest[0] is not None else (0.60 if len(classes) > 2 else 0.70)))
    sub_model, sub_tf, sub_classes, *srest = load_classifier(sub_p, dev) if (sub_p := _resolve_subtype(subtype_cls_weights, classes)) else (None, None, None)
    cls_temp, sub_temp = _safe_temp(crest[1] if len(crest) > 1 else 1.0), _safe_temp(srest[1] if len(srest) > 1 else 1.0)
    if sub_classes is not None and len(sub_classes) <= 2: raise ValueError(f"โมเดล Stage 2B (Subtype) ต้องมีมากกว่า 2 คลาส (พบ {sub_classes})")
    res_loc, res_lat, res_lon, _ = resolve_location_fields(camera_id, location, lat, lon, cameras_path)
    safe_cam = "".join("_" if ord(c) < 32 or ord(c) == 127 or c in '<>:"/\\|?*' else c for c in str(camera_id)).replace("..", "_").strip(". ") or "cam"
    snap_dir.mkdir(parents=True, exist_ok=True)
    def _inspect(fr): return check_frame(fr, yolo_model, cls_model, cls_tf, classes, dev, yolo_conf, thr, subtype_model=sub_model, subtype_tf=sub_tf, subtype_classes=sub_classes, return_details=True, temperature=cls_temp, subtype_temperature=sub_temp)
    def _trigger(img, prob: float, acc_type: str, box_tag: str, tag: str, tc: str | None = None, f_idx: int | None = None, s1: float | None = None) -> bool:
        snap = snap_dir / f"{safe_cam}_{tag}.jpg"
        write_bgr(snap, add_footer(img, camera_id, box_tag, prob, res_lat, res_lon, datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"), tc, f_idx))
        print(f"[ตรวจพบอุบัติเหตุ!] ประเภท: {acc_type} | ความมั่นใจ {prob:.2%}{f' | สถานที่: {res_loc}' if res_loc else ''} | บันทึกภาพที่ {snap}")
        if not email_to: return False
        try: return bool(send_email_alert(email_to, acc_type, prob, camera_id, snap, smtp_user=smtp_user, use_ssl=use_ssl, cooldown_sec=cooldown_sec, dry_run=dry_run, log_path=log_path, location=location, lat=lat, lon=lon, cameras_path=cameras_path, video_timecode=tc, frame_index=f_idx, stage1_conf=s1))
        except (smtplib.SMTPException, OSError) as exc:
            print(f"[คำเตือน] ส่งอีเมลแจ้งเตือนไม่สำเร็จ ({type(exc).__name__}: {exc}) — ทำงานตรวจจับต่อ")
            return False
    processed, detections, alerts, t0 = 0, 0, 0, time.perf_counter()
    if not is_stream and (src_p.is_dir() or (src_p.is_file() and src_p.suffix.lower() in IMAGE_EXTS)):
        mode, files = ("directory", sorted(p for p in src_p.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)) if (is_dir := src_p.is_dir()) else ("image", [src_p])
        if not files: raise FileNotFoundError(f"ไม่พบไฟล์ภาพในโฟลเดอร์: {src_p}")
        stems, used = Counter(p.stem.lower() for p in files), set()
        for f in files:
            if (frame := read_bgr(f)) is None:
                if not is_dir: raise FileNotFoundError(f"ไม่สามารถอ่านไฟล์ภาพได้: {f}")
                print(f"[ข้าม] ไม่สามารถอ่านไฟล์ภาพได้: {f.name}")
                continue
            processed += 1
            if (info := _inspect(frame))["found"]:
                detections += 1
                base = f"{f.stem}_{f.suffix.lstrip('.').lower()}" if stems[f.stem.lower()] > 1 else f.stem
                used.add((tag := next(t for t in (base, *(f"{base}_{i}" for i in range(2, len(used) + 3))) if t.lower() not in used)).lower())
                alerts += int(_trigger(info["annotated"], info["prob"], info["label"], info["box_tag"], tag, s1=info["stage1_conf"]))
            else: print(f"[ปกติ] ไม่พบอุบัติเหตุในภาพ {f.name}")
    else:
        mode, cap, streak, s_probs, s_sub, s_s1 = "video", cv2.VideoCapture(int(src_str) if src_str.isdigit() else src_str), 0, [], [], []
        try:
            if not cap.isOpened(): raise FileNotFoundError(f"ไม่สามารถเปิดวิดีโอได้: {src_str}")
            fps = float(raw_fps) if (raw_fps := cap.get(cv2.CAP_PROP_FPS)) and np.isfinite(raw_fps) and raw_fps > 0 else 30.0
            while (rd := cap.read())[0] and rd[1] is not None and rd[1].size > 0:
                processed += 1
                if (info := _inspect(frame := rd[1]))["found"] and info["probs"] is not None:
                    detections, streak = detections + 1, streak + 1
                    if len(s_probs) < confirm_n:
                        s_probs.append(info["probs"])
                        if info["subtype_probs"] is not None: s_sub.append(info["subtype_probs"])
                        if info["stage1_conf"] is not None: s_s1.append(info["stage1_conf"])
                    if streak == confirm_n:
                        avg_prob, avg_cls, _ = summarize_probs(np.mean(s_probs, axis=0), classes)
                        avg_cls = summarize_probs(np.mean(s_sub, axis=0), sub_classes)[1] if sub_classes and s_sub else avg_cls
                        avg_tag, (mins, cs) = _ascii(BOX_LABELS.get(avg_cls, avg_cls.upper()), "ACCIDENT"), divmod(max(0, int(round((processed / fps) * 100.0))), 6000)
                        alerts += int(_trigger(annotate_frame(frame.copy(), info["boxes"], avg_tag, avg_prob) if info.get("boxes") else info["annotated"], avg_prob, EMAIL_LABELS.get(avg_cls, avg_cls), avg_tag, f"frame{processed:05d}", f"{mins:02d}:{cs / 100.0:05.2f}", processed, float(np.mean(s_s1)) if s_s1 else None))
                else: streak, s_probs, s_sub, s_s1 = 0, [], [], []
        finally: cap.release()
    el = max(1e-9, time.perf_counter() - t0)
    avg_ms, avg_fps, unit = (el * 1000.0 / processed if processed else 0.0), (processed / el if processed else 0.0), ("เฟรม" if mode == "video" else "ภาพ")
    print(f"ประมวลผลเสร็จสิ้น ({mode}): {processed} {unit} | พบอุบัติเหตุ {detections} | แจ้งเตือน {alerts} ครั้ง | เฉลี่ย {avg_ms:.1f} ms/{unit} ({avg_fps:.1f} FPS)")
    return {"mode": mode, "processed": processed, "detections": detections, "alerts": alerts, "cls_conf": thr, "subtype_enabled": sub_model is not None, "avg_ms": round(avg_ms, 2), "fps": round(avg_fps, 2)}

# ส่วนรับคำสั่ง Command Line Interface (CLI)
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ตรวจจับ ยืนยันอุบัติเหตุ แยกประเภทการชน และแจ้งเตือนพร้อมสถานที่-เวลา")
    for fl, kw in (
        ("--source", dict(required=True, help="ไฟล์ภาพ โฟลเดอร์ วิดีโอ หรือ 0 เว็บแคม")), ("--email", dict(dest="email_to", default=os.environ.get("ALERT_EMAIL") or None, help="อีเมลผู้รับ (.env)")), ("--camera", dict(dest="camera_id", default="cam_01", help="รหัสกล้อง")), ("--location", dict(default=None, help="ชื่อสถานที่เอง")), ("--lat", dict(type=float, default=None, help="ละติจูด GPS")),
        ("--lon", dict(type=float, default=None, help="ลองจิจูด GPS")), ("--cameras", dict(dest="cameras_path", type=Path, default=CAMERAS_PATH, help="พาธ cameras.json")), ("--yolo", dict(dest="yolo_weights", type=Path, default=YOLO_WEIGHTS, help="โมเดล Stage 1")), ("--cls", dict(dest="cls_weights", type=Path, default=CLS_WEIGHTS, help="โมเดล Stage 2A")), ("--subtype-cls", dict(dest="subtype_cls_weights", default=None, help="โมเดล Stage 2B หรือ none")),
        ("--yolo-conf", dict(type=float, default=DEFAULT_YOLO_CONF, help="เกณฑ์ Stage 1 YOLO (0.30)")), ("--cls-conf", dict(type=float, default=None, help="เกณฑ์ Stage 2 (อัตโนมัติ)")), ("--confirm-frames", dict(type=int, default=3, help="เฟรมติดกันก่อนแจ้งเตือน")), ("--cooldown", dict(dest="cooldown_sec", type=float, default=15.0, help="เวลารอส่งซ้ำ")), ("--output-dir", dict(type=Path, default=None, help="โฟลเดอร์ภาพหลักฐาน")),
        ("--log-path", dict(type=Path, default=None, help="พาธไฟล์ log")), ("--smtp-user", dict(default=None, help="อีเมลผู้ส่ง SMTP")), ("--ssl", dict(dest="use_ssl", action="store_true", help="ใช้ SMTPS (465)")), ("--dry-run", dict(action="store_true", help="โหมดทดสอบ")), ("--device", dict(default=None, help="อุปกรณ์ (mps/cuda/cpu)")),
    ): p.add_argument(fl, **kw)
    args = p.parse_args()
    if not args.email_to and args.dry_run: args.email_to = "dry-run@example.com"
    run_detect(**vars(args))
