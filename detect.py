# ตรวจจับอุบัติเหตุและแยกประเภทการชน (YOLO26m -> Stage 2A -> Stage 2B) พร้อมแจ้งเตือนอีเมล
import argparse, os
from pathlib import Path
import cv2, torch
from PIL import Image
from ultralytics import YOLO
from alert import load_env, send_email_alert
from classifier_core import build_model, get_transforms, select_device

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_LABELS = {"1_rear_end": "REAR-END", "2_t_bone": "T-BONE", "3_sideswipe": "SIDESWIPE", "1_accident": "ACCIDENT"}
EMAIL_LABELS = {"1_rear_end": "ชนท้าย (Rear-End)", "2_t_bone": "ชนข้างกลางลำ (T-Bone)", "3_sideswipe": "เฉี่ยวชนด้านข้าง (Sideswipe)", "1_accident": "อุบัติเหตุ (Accident)"}

def load_cls(path: Path, dev: str):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_model(ck["model_name"], num_classes=len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), get_transforms(ck["model_name"], False), list(ck["classes"]), float(ck.get("best_threshold") or 0.51), float(ck.get("temperature") or 1.0)

@torch.no_grad()
def predict_probs(bgr, model, tf, dev: str, temp: float):
    return torch.softmax(model(tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(dev)) / temp, dim=1)[0].cpu().numpy()

def detect_frame(frame, yolo, m2a, tf2a, thr2a, t2a, m2b, tf2b, cls2b, t2b, dev: str, yolo_conf: float):
    h, w, vis, best_prob, best_key, sub_key = *frame.shape[:2], frame.copy(), 0.0, "1_accident", None
    res = yolo.predict(frame, conf=yolo_conf, device=dev, verbose=False)[0]
    for box in (res.boxes if res.boxes is not None else ()):
        x1, y1, x2, y2 = (max(0, int(v)) if i < 2 else min((w, h)[i - 2], int(v)) for i, v in enumerate(box.xyxy[0].tolist()))
        crop = frame[max(0, int(y1 - 0.2 * (bh := y2 - y1))):min(h, int(y2 + 0.2 * bh)), max(0, int(x1 - 0.2 * (bw := x2 - x1))):min(w, int(x2 + 0.2 * bw))]
        if crop.shape[0] < 16 or crop.shape[1] < 16 or (prob := float(1.0 - predict_probs(crop, m2a, tf2a, dev, t2a)[0])) < thr2a:
            continue
        sub_key = sub_key or cls2b[1 + int(predict_probs(frame, m2b, tf2b, dev, t2b)[1:].argmax())]
        if prob > best_prob:
            best_prob, best_key = prob, sub_key
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(vis, f"{BOX_LABELS.get(sub_key, 'ACCIDENT')} {prob:.1%}", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return best_prob > 0.0, best_prob, EMAIL_LABELS.get(best_key, best_key), vis

def run(source: str, email_to: str | None = None, camera_id: str = "cam_01", yolo_conf: float = 0.35, confirm_frames: int = 3) -> None:
    dev, yolo, out = select_device(), YOLO("models/yolo26m_best.pt"), Path("results/alert_snapshots")
    m2a, tf2a, _, thr2a, t2a = load_cls(Path("models/shufflenet_v2_best.pt"), dev)
    m2b, tf2b, cls2b, _, t2b = load_cls(Path("models/multiclass/shufflenet_v2_best.pt"), dev)
    out.mkdir(parents=True, exist_ok=True)
    def _alert(vis, prob: float, label: str, tag: str) -> None:
        cv2.imwrite(str(snap := out / f"{camera_id}_{tag}.jpg"), vis)
        print(f"[ตรวจพบอุบัติเหตุ] {label} ({prob:.2%}) -> {snap}")
        if email_to:
            send_email_alert(email_to, label, prob, camera_id, snap)
    if (p := Path(source)).is_file() and p.suffix.lower() in IMAGE_EXTS:
        found, prob, label, vis = detect_frame(cv2.imread(str(p)), yolo, m2a, tf2a, thr2a, t2a, m2b, tf2b, cls2b, t2b, dev, yolo_conf)
        _alert(vis, prob, label, p.stem) if found else print(f"[ปกติ] {p.name}")
        return
    cap, streak, idx = cv2.VideoCapture(int(source) if source.isdigit() else source), 0, 0
    try:
        while (rd := cap.read())[0]:
            idx += 1
            found, prob, label, vis = detect_frame(rd[1], yolo, m2a, tf2a, thr2a, t2a, m2b, tf2b, cls2b, t2b, dev, yolo_conf)
            if (streak := streak + 1 if found else 0) == confirm_frames:
                _alert(vis, prob, label, f"frame{idx:05d}")
    finally:
        cap.release()

if __name__ == "__main__":
    load_env()
    ap = argparse.ArgumentParser(description="ตรวจจับอุบัติเหตุและส่งอีเมลแจ้งเตือน")
    ap.add_argument("--source", required=True)
    ap.add_argument("--camera", default="cam_01")
    ap.add_argument("--email", default=os.environ.get("ALERT_EMAIL") or None)
    ap.add_argument("--yolo-conf", type=float, default=0.35)
    ap.add_argument("--confirm-frames", type=int, default=3)
    a = ap.parse_args()
    run(a.source, a.email, a.camera, a.yolo_conf, a.confirm_frames)
