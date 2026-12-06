"""สคริปต์ตรวจจับ ยืนยัน และส่งอีเมลแจ้งเตือนอุบัติเหตุจากภาพนิ่งหรือวิดีโอ (เชื่อม Stage 1 + Stage 2 + alert.py)"""

import argparse
import os
from pathlib import Path

import cv2
import torch
from PIL import Image
from ultralytics import YOLO

from alert import send_email_alert
from train_classifier import build_model, get_transforms, select_device

# --- ค่าคงที่ของพาธโมเดลและโฟลเดอร์เก็บภาพหลักฐาน ---
YOLO_WEIGHTS = Path("models/yolo26m_best.pt")          # โมเดล Stage 1 (หาตำแหน่งกรอบอุบัติเหตุ)
CLS_WEIGHTS = Path("models/shufflenet_v2_best.pt")     # โมเดล Stage 2 ค่าเริ่มต้น (ยืนยันซ้ำ เร็วและแม่นที่สุด)
SNAPSHOT_DIR = Path("results/alert_snapshots")         # โฟลเดอร์เซฟภาพหลักฐานที่ตีกรอบแดงแล้ว
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_classifier(ckpt_path: Path, device: str):
    """โหลดโมเดล Stage 2 จากไฟล์ .pt พร้อมชุดแปลงภาพ (transform) ของโมเดลนั้น"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)          # อ่านไฟล์ checkpoint .pt
    model_name = str(ckpt["model_name"])                                         # ชื่อสถาปัตยกรรม เช่น shufflenet_v2
    model = build_model(model_name, num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])                                    # โหลดค่าน้ำหนักที่เทรนไว้แล้ว
    model.to(device).eval()
    tf = get_transforms(model_name, is_train=False)                              # ชุดแปลงภาพ 224x224
    return model, tf


@torch.no_grad()
def check_frame(frame_bgr, yolo_model, cls_model, cls_tf, device: str, yolo_conf: float = 0.40, cls_conf: float = 0.70):
    """ตรวจ 1 เฟรม: Stage 1 หากกรอบ -> ตัดภาพครอป -> Stage 2 ยืนยัน -> คืนค่า (เจอหรือไม่, ความมั่นใจสูงสุด, ภาพที่ตีกรอบแล้ว)"""
    img_h, img_w = frame_bgr.shape[:2]                         # ความสูงและความกว้างของภาพ (px)
    annotated = frame_bgr.copy()                               # สำเนาภาพสำหรับวาดกรอบสีแดง
    results = yolo_model.predict(frame_bgr, conf=yolo_conf, device=device, verbose=False)

    found = False       # ธงระบุว่าพบอุบัติเหตุที่ผ่านการยืนยันแล้วหรือไม่
    best_prob = 0.0     # ค่าความมั่นใจสูงสุดจาก Stage 2 ในเฟรมนี้

    if not results or results[0].boxes is None:
        return False, 0.0, annotated

    for box in results[0].boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())  # พิกัดกรอบที่ Stage 1 ตรวจเจอ
        bw, bh = x2 - x1, y2 - y1                                 # กว้าง/สูงของกรอบ

        # ตัดภาพเฉพาะจุดเกิดเหตุพร้อมขยายขอบบริบทเพิ่มด้านละ 20% ให้ Stage 2 ตรวจสอบ
        cx1, cy1 = max(0, int(x1 - 0.20 * bw)), max(0, int(y1 - 0.20 * bh))
        cx2, cy2 = min(img_w, int(x2 + 0.20 * bw)), min(img_h, int(y2 + 0.20 * bh))
        crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16:
            continue

        # ส่งภาพครอปเข้า Stage 2 เพื่อคำนวณความน่าจะเป็นของคลาส 1 (1_accident)
        crop_rgb = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        tensor = cls_tf(crop_rgb).unsqueeze(0).to(device)
        acc_prob = float(torch.softmax(cls_model(tensor), dim=1)[0, 1].item())

        if acc_prob >= cls_conf:
            found = True
            best_prob = max(best_prob, acc_prob)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"ACCIDENT {acc_prob:.1%}"
            cv2.putText(annotated, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)

    return found, best_prob, annotated


def run_detect(
    source: str,
    email_to: str | None = None,
    camera_id: str = "cam_01",
    yolo_weights: Path = YOLO_WEIGHTS,
    cls_weights: Path = CLS_WEIGHTS,
    yolo_conf: float = 0.40,
    cls_conf: float = 0.70,
    confirm_frames: int = 3,
    cooldown_sec: float = 15.0,
    smtp_user: str | None = None,
    use_ssl: bool = False,
    dry_run: bool = False,
    device: str | None = None,
) -> None:
    """โหลดโมเดลทั้ง 2 ขั้นตอน แล้วตรวจจับจากไฟล์ภาพนิ่งหรือวิดีโอ พร้อมแจ้งเตือนทางอีเมลเมื่อพบอุบัติเหตุ"""
    dev = select_device(device)                                # อุปกรณ์ประมวลผล (cuda / mps / cpu)
    yolo_model = YOLO(str(yolo_weights))                       # โหลด Stage 1 YOLO26m
    cls_model, cls_tf = load_classifier(cls_weights, dev)      # โหลด Stage 2 Classifier
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    src_path = Path(source)

    def _trigger_alert(frame_img, prob: float, tag: str) -> None:
        """เซฟภาพหลักฐานและส่งอีเมลแจ้งเตือน (ถ้ามีการระบุ --email)"""
        snap_path = SNAPSHOT_DIR / f"{camera_id}_{tag}.jpg"    # พาธภาพหลักฐานที่จะบันทึกและแนบเมล
        cv2.imwrite(str(snap_path), frame_img)
        print(f"[ตรวจพบอุบัติเหตุ!] ความมั่นใจ {prob:.2%} | บันทึกภาพที่ {snap_path}")
        if email_to:
            send_email_alert(
                to_email=email_to,
                accident_type="accident",
                confidence=prob,
                camera_id=camera_id,
                image_path=snap_path,
                smtp_user=smtp_user,
                use_ssl=use_ssl,
                cooldown_sec=cooldown_sec,
                dry_run=dry_run,
            )

    # กรณีที่ 1: อินพุตเป็นไฟล์ภาพนิ่ง (.jpg / .png)
    if src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"ไม่สามารถอ่านไฟล์ภาพได้: {src_path}")
        found, prob, annotated = check_frame(frame, yolo_model, cls_model, cls_tf, dev, yolo_conf, cls_conf)
        if found:
            _trigger_alert(annotated, prob, src_path.stem)
        else:
            print(f"[ปกติ] ไม่พบอุบัติเหตุในภาพ {src_path.name}")
        return

    # กรณีที่ 2: อินพุตเป็นคลิปวิดีโอ (.mp4 / กล้อง / RTSP)
    cap = cv2.VideoCapture(0 if source == "0" else str(source))  # ตัวอ่านเฟรมวิดีโอ OpenCV
    if not cap.isOpened():
        raise FileNotFoundError(f"ไม่สามารถเปิดวิดีโอได้: {source}")

    frame_idx = 0   # ลำดับเฟรมที่อ่านไปแล้ว
    streak = 0      # จำนวนเฟรมต่อเนื่องที่พบอุบัติเหตุ (ใช้กันเฟรมหลุด/แจ้งเตือนลวง)
    alerts_sent = 0 # จำนวนครั้งที่ตรวจพบและแจ้งเตือนในคลิปนี้
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            found, prob, annotated = check_frame(frame, yolo_model, cls_model, cls_tf, dev, yolo_conf, cls_conf)
            if found:
                streak += 1
                if streak == confirm_frames:                   # ยืนยันติดกันครบตามจำนวนเฟรมที่กำหนดจึงแจ้งเตือน
                    _trigger_alert(annotated, prob, f"frame{frame_idx:05d}")
                    alerts_sent += 1
            else:
                streak = 0
    finally:
        cap.release()
    print(f"ประมวลผลวิดีโอเสร็จสิ้น: {frame_idx} เฟรม | แจ้งเตือน {alerts_sent} ครั้ง")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ตรวจจับอุบัติเหตุ (YOLO26m + ShuffleNetV2) และส่งอีเมลแจ้งเตือน")
    parser.add_argument("--source", required=True, help="พาธไฟล์ภาพ (.jpg/.png), วิดีโอ (.mp4) หรือ 0 สำหรับเว็บแคม")
    parser.add_argument("--email", default=os.environ.get("ALERT_EMAIL"), help="อีเมลผู้รับแจ้งเตือน (อ่านจาก .env อัตโนมัติถ้าไม่ระบุ)")
    parser.add_argument("--camera", default="cam_01", help="รหัสกล้อง CCTV")
    parser.add_argument("--yolo", type=Path, default=YOLO_WEIGHTS, help="พาธไฟล์โมเดล Stage 1 (.pt)")
    parser.add_argument("--cls", type=Path, default=CLS_WEIGHTS, help="พาธไฟล์โมเดล Stage 2 (.pt)")
    parser.add_argument("--yolo-conf", type=float, default=0.40, help="เกณฑ์ความมั่นใจ Stage 1 YOLO")
    parser.add_argument("--cls-conf", type=float, default=0.70, help="เกณฑ์ความมั่นใจ Stage 2 Classifier")
    parser.add_argument("--confirm-frames", type=int, default=3, help="จำนวนเฟรมติดกันที่ต้องยืนยันก่อนแจ้งเตือน (สำหรับวิดีโอ)")
    parser.add_argument("--cooldown", type=float, default=15.0, help="เวลารอขั้นต่ำก่อนส่งอีเมลซ้ำ (วินาที)")
    parser.add_argument("--smtp-user", default=None, help="อีเมลผู้ส่ง SMTP (เช่น Gmail ของคุณ)")
    parser.add_argument("--ssl", action="store_true", help="ใช้การเชื่อมต่อ SMTPS (พอร์ต 465)")
    parser.add_argument("--dry-run", action="store_true", help="โหมดทดสอบ (จำลองส่งเมล ไม่ต่อ SMTP จริง)")
    parser.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    args = parser.parse_args()

    run_detect(
        source=args.source,
        email_to=args.email,
        camera_id=args.camera,
        yolo_weights=args.yolo,
        cls_weights=args.cls,
        yolo_conf=args.yolo_conf,
        cls_conf=args.cls_conf,
        confirm_frames=args.confirm_frames,
        cooldown_sec=args.cooldown,
        smtp_user=args.smtp_user,
        use_ssl=args.ssl,
        dry_run=args.dry_run,
        device=args.device,
    )
