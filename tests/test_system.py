"""ชุดทดสอบอัตโนมัติ (CPU-only) สำหรับระบบตรวจจับ จำแนกประเภทการชน และแจ้งเตือนอุบัติเหตุ"""

from datetime import datetime, timedelta, timezone
from email.header import decode_header
import json
import os
from pathlib import Path
import random
import smtplib
import subprocess
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfoNotFoundError

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import alert
import detect
import train_classifier
import train_yolo


def _make_dummy_image(
    path: Path,
    color: tuple[int, int, int],
    size: tuple[int, int] = (120, 120),
    pattern_seed: int | None = None,
) -> Path:
    """สร้างไฟล์ภาพทดสอบในโฟลเดอร์ชั่วคราว (รองรับลวดลายเฉพาะ seed เพื่อแยก 64-bit dHash ได้ชัดเจน)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if pattern_seed is None:
        img = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    else:
        rng = np.random.default_rng(pattern_seed)
        grid = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        textured = cv2.resize(grid, (size[0], size[1]), interpolation=cv2.INTER_NEAREST)
        tint = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        img = cv2.addWeighted(textured, 0.75, tint, 0.25, 0)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())
    return path


class _ConstantLogitsModel(nn.Module):
    """โมเดลจำลองที่คืนค่า logits คงที่สำหรับทดสอบ Stage 2 โดยไม่ต้องโหลดน้ำหนักใหญ่"""

    def __init__(self, logits: list[float]):
        super().__init__()
        self._logits = torch.tensor([logits], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._logits.to(x.device).repeat(x.shape[0], 1)


class _SequenceLogitsModel(nn.Module):
    """โมเดลจำลองที่คืนค่า logits ทีละเฟรมตามลำดับ เพื่อทดสอบการเฉลี่ยความน่าจะเป็นในวิดีโอ"""

    def __init__(self, seq_logits: list[list[float]]):
        super().__init__()
        self._seq = [torch.tensor([row], dtype=torch.float32) for row in seq_logits]
        self._idx = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return out.to(x.device).repeat(x.shape[0], 1)


class _FakeYolo:
    """โมเดล YOLO จำลองที่คืนกรอบ Bounding Box ตามที่กำหนด"""

    def __init__(self, boxes_xyxy: list[list[float]]):
        self._boxes_xyxy = boxes_xyxy

    def predict(self, frame_bgr, conf=0.40, device="cpu", verbose=False):
        if not self._boxes_xyxy:
            return [SimpleNamespace(boxes=None)]
        fake_boxes = [SimpleNamespace(xyxy=torch.tensor([b], dtype=torch.float32)) for b in self._boxes_xyxy]
        return [SimpleNamespace(boxes=fake_boxes)]


# =====================================================================
# 1. ทดสอบฟังก์ชันเตรียมข้อมูลและ Reproducibility (train_yolo & train_classifier)
# =====================================================================


def test_seed_everything_reproducible():
    train_classifier.seed_everything(123)
    seq1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    train_classifier.seed_everything(123)
    seq2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert seq1 == seq2


def test_crop_yolo_box_padding_bounds_and_tiny():
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    # กรอบปกติกลางภาพพร้อมขยายขอบ 20%
    crop = train_classifier.crop_yolo_box(img, xc=0.5, yc=0.5, w=0.25, h=0.25, pad=0.20)
    assert crop is not None
    assert crop.shape[:2] == (70, 140)  # bh=50 -> 50*(1+0.4)=70, bw=100 -> 100*(1+0.4)=140

    # กรอบชิดมุมภาพต้องไม่หลุดขอบ
    edge_crop = train_classifier.crop_yolo_box(img, xc=0.05, yc=0.05, w=0.20, h=0.25, pad=0.20)
    assert edge_crop is not None
    assert edge_crop.shape[0] >= 32 and edge_crop.shape[1] >= 32

    # กรอบเล็กเกิน 32px หรือภาพว่าง ต้องคืน None
    assert train_classifier.crop_yolo_box(img, xc=0.5, yc=0.5, w=0.02, h=0.02) is None
    assert train_classifier.crop_yolo_box(np.empty((0, 0, 3), dtype=np.uint8), 0.5, 0.5, 0.2, 0.2) is None


def test_prepare_yolo_dataset_dedup_and_no_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw_dir = tmp_path / "raw"
    yolo_dir = tmp_path / "yolo_dataset"
    src_dir = raw_dir / "hf_cctv_accidents"
    (src_dir / "images").mkdir(parents=True)
    (src_dir / "labels").mkdir(parents=True)

    meta_lines = []
    # สร้าง 10 วิดีโอ วิดีโอละ 2 เฟรมที่ไม่ซ้ำกัน (สีต่างกัน) + 1 เฟรมที่ซ้ำ MD5 เป๊ะ
    for v in range(10):
        for f in range(2):
            sid = f"vid{v:02d}_f{f}"
            img_p = _make_dummy_image(src_dir / "images" / f"{sid}.jpg", (v * 20, f * 100, 50), pattern_seed=100 + v * 10 + f)
            lbl_p = src_dir / "labels" / f"{sid}.txt"
            # คลาส 5 ต้องถูกแปลงเป็นคลาส 0 ส่วนคลาสอื่นต้องถูกกรองออก
            if v % 2 == 0:
                lbl_p.write_text("5 0.5 0.5 0.3 0.3\n0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
            else:
                lbl_p.write_text("0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
            meta_lines.append(
                json.dumps({
                    "sample_id": sid,
                    "video_id": f"video_{v:02d}",
                    "image_path": str(img_p),
                    "label_path": str(lbl_p),
                })
            )
    # เพิ่มไฟล์ซ้ำ MD5 เหมือน vid00_f0 เป๊ะ ต้องถูกตัดทิ้ง
    dup_img = _make_dummy_image(src_dir / "images" / "dup_f0.jpg", (0, 0, 50), pattern_seed=100)
    meta_lines.append(json.dumps({"sample_id": "dup_f0", "video_id": "video_99", "image_path": str(dup_img), "label_path": ""}))
    (src_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(train_yolo, "RAW_DIR", raw_dir)
    monkeypatch.setattr(train_yolo, "YOLO_DIR", yolo_dir)

    data_yaml = train_yolo.prepare_yolo_dataset(rebuild=True, seed=42)
    assert data_yaml.is_file()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["nc"] == 1 and cfg["names"] == {0: "accident"}

    # ตรวจว่าไม่มี video_id รั่วข้าม train/val/test และภาพซ้ำ MD5 ถูกตัดออกแล้ว (เหลือ 20 ภาพ)
    split_vids = {}
    total_imgs = 0
    for sp in ("train", "val", "test"):
        imgs = sorted((yolo_dir / "images" / sp).glob("*.jpg"))
        total_imgs += len(imgs)
        split_vids[sp] = {p.stem.split("_")[0] for p in imgs}
        for img_f in imgs:
            lbl_f = yolo_dir / "labels" / sp / f"{img_f.stem}.txt"
            lines = [ln for ln in lbl_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in lines:
                assert ln.startswith("0 ")
    assert total_imgs == 20
    assert split_vids["train"].isdisjoint(split_vids["val"])
    assert split_vids["train"].isdisjoint(split_vids["test"])
    assert split_vids["val"].isdisjoint(split_vids["test"])


def test_prepare_yolo_dataset_missing_raw_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(train_yolo, "RAW_DIR", tmp_path / "empty_raw")
    monkeypatch.setattr(train_yolo, "YOLO_DIR", tmp_path / "yolo_out")
    with pytest.raises(FileNotFoundError):
        train_yolo.prepare_yolo_dataset(rebuild=True)


def test_prepare_multiclass_dataset_stratified_zero_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mc_raw = tmp_path / "caviar_nexar_multiclass"
    cls_dir = tmp_path / "cls_multiclass"
    (mc_raw / "images").mkdir(parents=True)

    classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]
    meta = []
    idx = 0
    for c_idx, cls_name in enumerate(classes):
        for v in range(6):
            vid = f"nexar_{c_idx}{v:03d}"
            tag = "n00" if cls_name == "0_normal" else "c04"
            sid = f"{vid}_{tag}"
            img_p = _make_dummy_image(mc_raw / "images" / f"{sid}.jpg", (c_idx * 50, v * 35, idx % 250), pattern_seed=500 + idx)
            meta.append(json.dumps({"sample_id": sid, "video_id": vid, "image_path": str(img_p), "collision_class": cls_name}))
            idx += 1
            # เพิ่ม tag ที่ไม่อยู่ใน keep_tags เพื่อตรวจว่าถูกกรองออก
            skip_p = _make_dummy_image(mc_raw / "images" / f"{vid}_c01.jpg", (255, c_idx * 30, v * 20), pattern_seed=900 + idx)
            meta.append(json.dumps({"sample_id": f"{vid}_c01", "video_id": vid, "image_path": str(skip_p), "collision_class": cls_name}))
    (mc_raw / "metadata.jsonl").write_text("\n".join(meta) + "\n", encoding="utf-8")

    monkeypatch.setattr(train_classifier, "MULTICLASS_RAW", mc_raw)
    monkeypatch.setattr(train_classifier, "CLS_DIR", cls_dir)

    out = train_classifier.prepare_multiclass_dataset(rebuild=True, seed=42)
    summary = json.loads((out / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["classes"] == classes
    assert all(summary["videos_per_split"][s] > 0 for s in ("train", "val", "test"))

    # ตรวจว่าไม่มี video_id ซ้ำข้ามชุด train/val/test
    split_vids = {}
    for sp in ("train", "val", "test"):
        vids = {p.stem.rsplit("_", 1)[0] for p in (out / sp).rglob("*.jpg")}
        split_vids[sp] = vids
    assert split_vids["train"].isdisjoint(split_vids["val"])
    assert split_vids["train"].isdisjoint(split_vids["test"])
    assert split_vids["val"].isdisjoint(split_vids["test"])


def test_prepare_binary_dataset_crops_and_zero_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw_dir = tmp_path / "raw"
    bin_dir = tmp_path / "cls_binary"
    src_dir = raw_dir / "hf_cctv_accidents"
    (src_dir / "images").mkdir(parents=True)
    (src_dir / "labels").mkdir(parents=True)

    meta = []
    for v in range(8):
        sid = f"bin_vid{v:02d}_f0"
        img_p = _make_dummy_image(src_dir / "images" / f"{sid}.jpg", (v * 30, 80, 120), (200, 200), pattern_seed=1200 + v)
        lbl_p = src_dir / "labels" / f"{sid}.txt"
        is_acc = v % 2 == 0
        lbl_p.write_text("5 0.5 0.5 0.4 0.4\n" if is_acc else "0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        meta.append(
            json.dumps({
                "sample_id": sid,
                "video_id": f"bvid_{v:02d}",
                "image_path": str(img_p),
                "label_path": str(lbl_p),
                "accident_class": "1_rear_end" if is_acc else "0_normal_traffic",
            })
        )
    (src_dir / "metadata.jsonl").write_text("\n".join(meta) + "\n", encoding="utf-8")

    monkeypatch.setattr(train_classifier, "RAW_DIR", raw_dir)
    monkeypatch.setattr(train_classifier, "BINARY_CLS_DIR", bin_dir)

    out = train_classifier.prepare_binary_dataset(rebuild=True, seed=42)
    counts = json.loads((out / "split_summary.json").read_text(encoding="utf-8"))
    total_crops = sum(counts[s]["0_normal"] + counts[s]["1_accident"] for s in ("train", "val", "test"))
    assert total_crops == 8
    split_vids = {sp: {"_".join(p.stem.split("_")[:2]) for p in (out / sp).rglob("*.jpg")} for sp in ("train", "val", "test")}
    assert split_vids["train"].isdisjoint(split_vids["val"])
    assert split_vids["train"].isdisjoint(split_vids["test"])
    assert split_vids["val"].isdisjoint(split_vids["test"])


def test_build_model_freeze_bn_and_eval_guards(tmp_path: Path):
    for num_cls in (2, 4):
        model = train_classifier.build_model("shufflenet_v2", num_classes=num_cls, pretrained=False)
        model.train()
        train_classifier.freeze_batchnorm(model)
        # ชั้น stage2 ถูกแช่แข็งไว้ BatchNorm ต้องอยู่ในโหมด eval()
        for m in model.stage2.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                assert not m.training
        # ชั้น stage4 ไม่ถูกแช่แข็ง BatchNorm ต้องยังอยู่ในโหมด train()
        for m in model.stage4.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                assert m.training
        out = model(torch.randn(2, 3, 224, 224))
        assert out.shape == (2, num_cls)

    with pytest.raises(FileNotFoundError):
        train_yolo.evaluate_yolo(weights=tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        train_classifier.eval_one_model("shufflenet_v2", data_dir=tmp_path, models_dir=tmp_path)


def test_evaluate_loader_video_level_grouping():
    classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]

    class _FakeDataset:
        def __init__(self):
            self.samples = [
                ("nexar_00001_pre00.jpg", 0),
                ("nexar_00001_pre01.jpg", 0),
                ("nexar_00002_c04.jpg", 1),
                ("nexar_00002_c05.jpg", 1),
                ("nexar_00003_c04.jpg", 2),
                ("nexar_00004_c04.jpg", 3),
            ]
            self.classes = classes

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return torch.zeros(3, 8, 8), self.samples[idx][1]

    seq_logits = [
        [5.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0],
        [0.0, 5.0, 0.0, 0.0],
        [0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 5.0, 0.0],
        [0.0, 0.0, 0.0, 5.0],
    ]
    model = _SequenceLogitsModel(seq_logits)
    loader = DataLoader(_FakeDataset(), batch_size=1, shuffle=False)
    y_true, y_prob, metrics = train_classifier.evaluate_loader(model, loader, "cpu", classes)
    assert y_true.shape == (6,) and y_prob.shape == (6, 4)
    assert metrics["accuracy"] == 1.0
    assert metrics["false_alarm_rate"] == 0.0
    assert metrics["video_level"]["n_clips"] == 4
    assert metrics["video_level"]["accuracy"] == 1.0
    assert metrics["video_level"]["grouped_3cls_acc"] == 1.0


def test_eval_one_model_rejects_class_mismatch(tmp_path: Path):
    # จำลองชุดข้อมูล 2 คลาส แต่ checkpoint มี 4 คลาส ต้องแจ้ง ValueError ชัดเจน
    data_dir = tmp_path / "binary_ds"
    _make_dummy_image(data_dir / "test" / "0_normal" / "a.jpg", (10, 20, 30))
    _make_dummy_image(data_dir / "test" / "1_accident" / "b.jpg", (200, 10, 10))
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    m4 = train_classifier.build_model("shufflenet_v2", num_classes=4, pretrained=False)
    torch.save(
        {"model_name": "shufflenet_v2", "classes": ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"], "state_dict": m4.state_dict()},
        models_dir / "shufflenet_v2_best.pt",
    )
    with pytest.raises(ValueError, match="binary_backup"):
        train_classifier.eval_one_model("shufflenet_v2", data_dir=data_dir, device="cpu", models_dir=models_dir)


# =====================================================================
# 2. ทดสอบ Stage 1 + Stage 2 Detection (detect.py)
# =====================================================================


def test_default_cls_conf_and_classify_crop_multiclass_and_binary():
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]
    bin_classes = ["0_normal", "1_accident"]
    assert detect.default_cls_conf(mc_classes) == 0.60
    assert detect.default_cls_conf(bin_classes) == 0.70

    crop = np.full((64, 64, 3), 120, dtype=np.uint8)
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)

    mc_model = _ConstantLogitsModel([0.1, 3.0, 0.5, 0.2])
    acc_p, cls_name, sub_p = detect.classify_crop(crop, mc_model, tf, mc_classes, "cpu")
    assert acc_p > 0.85 and cls_name == "1_rear_end" and sub_p > 0.75

    bin_model = _ConstantLogitsModel([0.0, 3.5])
    b_acc, b_cls, b_sub = detect.classify_crop(crop, bin_model, tf, bin_classes, "cpu")
    assert b_acc > 0.95 and b_cls == "1_accident" and abs(b_acc - b_sub) < 1e-6


def test_check_frame_positive_negative_and_tiny_box():
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]

    # กรณีพบอุบัติเหตุ (T-Bone)
    yolo_pos = _FakeYolo([[60, 60, 180, 180]])
    cls_pos = _ConstantLogitsModel([-1.0, 0.2, 2.5, 0.1])
    found, prob, label, annotated = detect.check_frame(frame, yolo_pos, cls_pos, tf, mc_classes, "cpu")
    assert found is True
    assert prob >= 0.60
    assert label == "ชนข้างกลางลำ (T-Bone)"
    assert not np.array_equal(frame, annotated)  # มีการวาดกรอบแดงลงบนภาพสำเนา

    # กรณี return_probs=True ต้องคืน 5 ค่าพร้อมเวกเตอร์ความน่าจะเป็นรวมเท่ากับ 1
    found2, _, _, _, probs = detect.check_frame(frame, yolo_pos, cls_pos, tf, mc_classes, "cpu", return_probs=True)
    assert found2 is True and probs is not None and probs.shape == (4,)
    assert abs(float(probs.sum()) - 1.0) < 1e-5

    # กรณีปกติ (ต่ำกว่าเกณฑ์) และกรณีกรอบเล็กเกิน 16px
    cls_norm = _ConstantLogitsModel([4.0, 0.0, 0.0, 0.0])
    f_norm, p_norm, _, _ = detect.check_frame(frame, yolo_pos, cls_norm, tf, mc_classes, "cpu")
    assert f_norm is False and p_norm == 0.0

    yolo_tiny = _FakeYolo([[10, 10, 15, 15]])
    f_tiny, _, _, _ = detect.check_frame(frame, yolo_tiny, cls_pos, tf, mc_classes, "cpu")
    assert f_tiny is False


def test_thai_unicode_path_io_and_directory_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    thai_dir = tmp_path / "โฟลเดอร์ภาพอุบัติเหตุ"
    img1 = _make_dummy_image(thai_dir / "เชียงใหม่_01.jpg", (50, 100, 150), (320, 240))
    img2 = _make_dummy_image(thai_dir / "กรุงเทพ_02.png", (60, 120, 180), (320, 240))
    out_dir = tmp_path / "ผลลัพธ์_ภาษาไทย"
    log_file = tmp_path / "alerts.jsonl"

    loaded = detect.read_image_bgr(img1)
    assert loaded is not None and loaded.shape == (240, 320, 3)

    # Mock โมเดลและไฟล์น้ำหนัก เพื่อให้รันเร็วบน CPU
    fake_w = tmp_path / "dummy.pt"
    fake_w.write_bytes(b"pt")
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)

    monkeypatch.setattr(detect, "YOLO", lambda *a, **k: _FakeYolo([[50, 50, 200, 200]]))
    monkeypatch.setattr(detect, "load_classifier", lambda *a, **k: (_ConstantLogitsModel([0.0, 3.0, 0.0, 0.0]), tf, mc_classes))
    monkeypatch.setattr(alert, "LOG_PATH", log_file)
    monkeypatch.setattr(alert, "ENV_PATH", tmp_path / "no.env")
    alert.LAST_ALERT_TIME.clear()

    summary = detect.run_detect(
        source=str(thai_dir),
        email_to="tester@example.com",
        camera_id="กล้องแยกอโศก",
        yolo_weights=fake_w,
        cls_weights=fake_w,
        cooldown_sec=0.0,
        dry_run=True,
        device="cpu",
        output_dir=out_dir,
    )
    assert summary["mode"] == "directory"
    assert summary["processed"] == 2
    assert summary["detections"] == 2
    assert (out_dir / f"กล้องแยกอโศก_{img1.stem}.jpg").is_file()
    assert (out_dir / f"กล้องแยกอโศก_{img2.stem}.jpg").is_file()


def test_video_multiframe_probability_averaging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # สร้างคลิปวิดีโอทดสอบ 4 เฟรม
    vid_path = tmp_path / "test_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((120, 160, 3), 40 + i * 20, dtype=np.uint8))
    writer.release()

    # เฟรม 1-2 มั่นใจสูงว่าเป็น 1_rear_end, เฟรม 3 สวิงไป 3_sideswipe เล็กน้อย
    # เมื่อเฉลี่ยความน่าจะเป็นข้าม 3 เฟรมยืนยัน ต้องยังคงได้ "ชนท้าย (Rear-End)" และแจ้งเตือนเพียง 1 ครั้ง
    seq_model = _SequenceLogitsModel([
        [-1.0, 3.2, 0.0, 0.0],   # Frame 1: REAR-END เด่นชัด
        [-1.0, 3.0, 0.0, 0.0],   # Frame 2: REAR-END เด่นชัด
        [-1.0, 1.3, 0.0, 1.4],   # Frame 3: SIDESWIPE เฉือนเล็กน้อย
        [-1.0, 3.0, 0.0, 0.0],   # Frame 4: streak=4 ต้องไม่แจ้งเตือนซ้ำ
    ])
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]
    fake_w = tmp_path / "dummy.pt"
    fake_w.write_bytes(b"pt")

    captured_alerts = []
    monkeypatch.setattr(detect, "YOLO", lambda *a, **k: _FakeYolo([[20, 20, 140, 100]]))
    monkeypatch.setattr(detect, "load_classifier", lambda *a, **k: (seq_model, tf, mc_classes))
    monkeypatch.setattr(detect, "send_email_alert", lambda **kw: captured_alerts.append(kw) or True)

    summary = detect.run_detect(
        source=str(vid_path),
        email_to="tester@example.com",
        camera_id="cam_vid",
        yolo_weights=fake_w,
        cls_weights=fake_w,
        confirm_frames=3,
        dry_run=True,
        device="cpu",
        output_dir=tmp_path / "vid_snaps",
    )
    assert summary["mode"] == "video"
    assert summary["processed"] == 4
    assert summary["alerts"] == 1
    assert len(captured_alerts) == 1
    assert captured_alerts[0]["accident_type"] == "ชนท้าย (Rear-End)"


@pytest.mark.skipif(
    not (REPO_ROOT / "models/yolo26m_best.pt").is_file()
    or not (REPO_ROOT / "models/shufflenet_v2_best.pt").is_file()
    or not (REPO_ROOT / "results/thai_curated/thai_scene_03.jpg").is_file(),
    reason="ต้องการไฟล์น้ำหนัก .pt และภาพทดสอบจริงของโปรเจกต์",
)
def test_real_models_multiclass_binary_and_cli_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    thai_acc = REPO_ROOT / "results/thai_curated/thai_scene_03.jpg"
    thai_norm = REPO_ROOT / "results/thai_curated/normal/normal_01.jpg"
    yolo_w = REPO_ROOT / "models/yolo26m_best.pt"
    primary_w = REPO_ROOT / "models/shufflenet_v2_best.pt"
    mc_sub_w = REPO_ROOT / "models/multiclass/shufflenet_v2_best.pt"
    bin_w = REPO_ROOT / "models/binary_backup/shufflenet_v2_best.pt"

    monkeypatch.setattr(alert, "LOG_PATH", tmp_path / "alerts.jsonl")
    monkeypatch.setattr(alert, "ENV_PATH", tmp_path / "no.env")
    alert.LAST_ALERT_TIME.clear()

    def _expected_thresh(w_path: Path) -> float:
        ck = torch.load(w_path, map_location="cpu", weights_only=True)
        return float(ck["best_threshold"]) if ck.get("best_threshold") is not None else detect.default_cls_conf(list(ck["classes"]))

    # 1) โมเดล Stage 2 ค่าเริ่มต้นต้องตรวจเจอ thai_scene_03.jpg (ใช้ best_threshold ถ้ามี) และไม่แจ้งเตือนผิดบนภาพปกติ
    res_primary = detect.run_detect(
        source=str(thai_acc),
        email_to="defense-test@example.com",
        camera_id="cam_01",
        yolo_weights=yolo_w,
        cls_weights=primary_w,
        cooldown_sec=0.0,
        dry_run=True,
        device="cpu",
        output_dir=tmp_path / "snaps_primary",
    )
    assert res_primary["detections"] == 1
    assert res_primary["cls_conf"] == pytest.approx(_expected_thresh(primary_w), abs=1e-6)
    snap_primary = tmp_path / "snaps_primary" / "cam_01_thai_scene_03.jpg"
    assert snap_primary.is_file()
    orig_img = detect.read_image_bgr(thai_acc)
    saved_img = detect.read_image_bgr(snap_primary)
    assert orig_img is not None and saved_img is not None
    assert saved_img.shape[0] > orig_img.shape[0] and saved_img.shape[1] == orig_img.shape[1]

    if thai_norm.is_file():
        res_norm = detect.run_detect(
            source=str(thai_norm),
            email_to=None,
            yolo_weights=yolo_w,
            cls_weights=primary_w,
            dry_run=True,
            device="cpu",
            output_dir=tmp_path / "snaps_norm",
        )
        assert res_norm["detections"] == 0

    # 2) ตรวจความเข้ากันได้กับโมเดล 4 คลาส (models/multiclass) หรือ 2 คลาสสำรอง (binary_backup) ที่มีอยู่ในเครื่อง
    for alt_tag, alt_w in (("multiclass", mc_sub_w), ("bin", bin_w)):
        if alt_w.is_file():
            res_alt = detect.run_detect(
                source=str(thai_acc),
                email_to="defense-test@example.com",
                camera_id=f"test_{alt_tag}",
                yolo_weights=yolo_w,
                cls_weights=alt_w,
                cooldown_sec=0.0,
                dry_run=True,
                device="cpu",
                output_dir=tmp_path / f"snaps_{alt_tag}",
            )
            assert res_alt["detections"] == 1
            assert res_alt["cls_conf"] == pytest.approx(_expected_thresh(alt_w), abs=1e-6)

    # 3) ทดสอบรัน CLI `detect.py --camera cam_01 --dry-run` จริงผ่าน subprocess และตรวจสถานที่/เวลาไทย/Google Maps ทั้งอีเมลและ JSONL
    cli_log = tmp_path / "cli_detect_alerts.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "detect.py"),
            "--source",
            str(thai_acc),
            "--camera",
            "cam_01",
            "--email",
            "cli-detect@example.com",
            "--cooldown",
            "0",
            "--dry-run",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path / "cli_snaps"),
            "--log-path",
            str(cli_log),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[ตรวจพบอุบัติเหตุ!]" in proc.stdout
    assert "[DRY RUN]" in proc.stdout
    assert "แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร" in proc.stdout
    assert "https://maps.google.com/?q=13.840300,100.576600" in proc.stdout
    assert "น. (UTC+7)" in proc.stdout and "+07:00" in proc.stdout
    cli_snap = tmp_path / "cli_snaps" / "cam_01_thai_scene_03.jpg"
    assert cli_snap.is_file()
    cli_snap_img = detect.read_image_bgr(cli_snap)
    assert cli_snap_img is not None and cli_snap_img.shape[0] > orig_img.shape[0]

    assert cli_log.is_file()
    rec = json.loads(cli_log.read_text(encoding="utf-8").strip())
    assert rec["camera_id"] == "cam_01"
    assert rec["location"] == "แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร"
    assert rec["lat"] == pytest.approx(13.8403, abs=1e-4)
    assert rec["lon"] == pytest.approx(100.5766, abs=1e-4)
    assert rec["maps_url"] == "https://maps.google.com/?q=13.840300,100.576600"
    assert "น. (UTC+7)" in rec["timestamp_th"] and "+07:00" in rec["timestamp_iso"]
    assert rec["stage1_conf"] is not None and rec["stage1_conf"] > 0.0
    assert rec["dry_run"] is True


def test_video_timecode_and_evidence_footer_overlay():
    # ทดสอบแปลงเฟรมและ FPS เป็นรหัสเวลา mm:ss.ss รวมถึงกรณีขอบและ FPS ผิดปกติ
    assert detect.format_video_timecode(372, 30.0) == "00:12.40"
    assert detect.format_video_timecode(0, 30.0) == "00:00.00"
    assert detect.format_video_timecode(1800, 30.0) == "01:00.00"
    assert detect.format_video_timecode(15, 0.0) == "00:00.50"  # fallback 30fps

    # ทดสอบวาดแถบหลักฐานบนภาพขนาดมาตรฐาน (1280x720) — ต้องเพิ่มความสูงและคงพิกเซลภาพต้นฉบับครบ 100%
    hd_frame = np.full((720, 1280, 3), (40, 80, 120), dtype=np.uint8)
    hd_out = detect.add_evidence_footer(
        hd_frame,
        camera_id="cam_01",
        box_tag="REAR-END",
        confidence=0.987,
        lat=13.8403,
        lon=100.5766,
        timestamp_ict="2026-12-10 07:45:29 ICT",
        video_timecode="00:12.40",
        frame_index=372,
    )
    assert hd_out.shape[1] == 1280
    assert hd_out.shape[0] >= 720 + 36
    assert np.array_equal(hd_out[:720], hd_frame)
    # แถบด้านล่างต้องมีตัวอักษรสีสว่าง (ไม่ใช่แถบพื้นดำล้วน)
    footer_strip = hd_out[720:]
    assert int(footer_strip.max()) > 200

    # ทดสอบภาพแคบมาก (160x120), พิกัด NaN และรหัสกล้องภาษาไทย (ต้องแปลงเป็น ASCII ปลอดภัยไม่พัง)
    narrow_frame = np.full((120, 160, 3), 50, dtype=np.uint8)
    narrow_out = detect.add_evidence_footer(
        narrow_frame,
        camera_id="กล้องแยกเกษตร",
        box_tag="T-BONE",
        confidence=0.912,
        lat=float("nan"),
        lon=100.5766,
        video_timecode="00:05.00",
        frame_index=150,
    )
    assert narrow_out.shape[1] == 160
    assert narrow_out.shape[0] >= 120 + 36
    assert np.array_equal(narrow_out[:120], narrow_frame)


def test_dual_binary_gate_with_subtype_tagging_and_checkpoint_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1) ทดสอบอ่าน best_threshold จากไฟล์ checkpoint จริง (และ fallback เป็น None เมื่อไม่มีคีย์นี้)
    m2 = train_classifier.build_model("shufflenet_v2", num_classes=2, pretrained=False)
    ckpt_with_th = tmp_path / "bin_with_th.pt"
    torch.save(
        {"model_name": "shufflenet_v2", "classes": ["0_normal", "1_accident"], "best_threshold": 0.63, "state_dict": m2.state_dict()},
        ckpt_with_th,
    )
    _, _, loaded_cls, loaded_th = detect.load_classifier(ckpt_with_th, "cpu")
    assert loaded_cls == ["0_normal", "1_accident"]
    assert loaded_th == pytest.approx(0.63, abs=1e-6)

    ckpt_no_th = tmp_path / "bin_no_th.pt"
    torch.save({"model_name": "shufflenet_v2", "classes": ["0_normal", "1_accident"], "state_dict": m2.state_dict()}, ckpt_no_th)
    _, _, _, missing_th = detect.load_classifier(ckpt_no_th, "cpu")
    assert missing_th is None

    # 2) ทดสอบ Stage 2A Binary Gate + Stage 2B Subtype Classifier ระดับเฟรม
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)
    bin_classes = ["0_normal", "1_accident"]
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]

    class _FakeYoloWithConf:
        def predict(self, frame_bgr, conf=0.40, device="cpu", verbose=False):
            box = SimpleNamespace(xyxy=torch.tensor([[40, 40, 200, 200]], dtype=torch.float32), conf=torch.tensor([0.84], dtype=torch.float32))
            return [SimpleNamespace(boxes=[box])]

    called_subtype = {"count": 0}

    class _CountingSubtypeModel(_ConstantLogitsModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            called_subtype["count"] += 1
            return super().forward(x)

    sub_model = _CountingSubtypeModel([-1.0, 0.2, 3.0, 0.1])  # ทำนายเป็น 2_t_bone
    # กรณี Stage 2A ปฏิเสธ (ปกติ) ต้องไม่เรียก Stage 2B เลย
    bin_norm = _ConstantLogitsModel([3.5, -1.0])
    det_norm = detect.check_frame(
        frame, _FakeYoloWithConf(), bin_norm, tf, bin_classes, "cpu", cls_conf=0.63,
        subtype_model=sub_model, subtype_tf=tf, subtype_classes=mc_classes, return_details=True,
    )
    assert det_norm["found"] is False
    assert called_subtype["count"] == 0

    # กรณี Stage 2A ยืนยันอุบัติเหตุ ต้องเรียก Stage 2B จำแนกประเภทเป็น T-Bone และเก็บค่า stage1_conf ได้
    bin_pos = _ConstantLogitsModel([-2.0, 3.5])
    det_pos = detect.check_frame(
        frame, _FakeYoloWithConf(), bin_pos, tf, bin_classes, "cpu", cls_conf=0.63,
        subtype_model=sub_model, subtype_tf=tf, subtype_classes=mc_classes, return_details=True,
    )
    assert det_pos["found"] is True
    assert det_pos["prob"] > 0.99
    assert det_pos["label"] == "ชนข้างกลางลำ (T-Bone)"
    assert det_pos["box_tag"] == "T-BONE"
    assert det_pos["stage1_conf"] == pytest.approx(0.84, abs=1e-4)
    assert called_subtype["count"] == 1

    # 3) ทดสอบ run_detect โหมดวิดีโอแบบ Dual Stage 2A + 2B พร้อมส่งพิกัดและเวลาวิดีโอเข้า send_email_alert
    vid_path = tmp_path / "dual_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((120, 160, 3), 30 + i * 25, dtype=np.uint8))
    writer.release()

    fake_bin_w = tmp_path / "fake_bin.pt"
    fake_sub_w = tmp_path / "fake_sub.pt"
    fake_bin_w.write_bytes(b"pt")
    fake_sub_w.write_bytes(b"pt")

    def _mock_load(path, dev):
        if Path(path) == fake_bin_w:
            return _ConstantLogitsModel([-2.0, 3.0]), tf, bin_classes, 0.63
        return _ConstantLogitsModel([-1.0, 0.1, 0.2, 3.5]), tf, mc_classes, 0.55  # 3_sideswipe

    captured = []
    monkeypatch.setattr(detect, "YOLO", lambda *a, **k: _FakeYoloWithConf())
    monkeypatch.setattr(detect, "load_classifier", _mock_load)
    monkeypatch.setattr(detect, "send_email_alert", lambda **kw: captured.append(kw) or True)

    summary = detect.run_detect(
        source=str(vid_path),
        email_to="ops@example.com",
        camera_id="cam_02",
        yolo_weights=fake_bin_w,
        cls_weights=fake_bin_w,
        subtype_cls_weights=fake_sub_w,
        confirm_frames=3,
        dry_run=True,
        device="cpu",
        output_dir=tmp_path / "dual_snaps",
        cameras_path=REPO_ROOT / "cameras.json",
    )
    assert summary["cls_conf"] == pytest.approx(0.63, abs=1e-6)
    assert summary["subtype_enabled"] is True
    assert summary["alerts"] == 1
    assert len(captured) == 1
    evt = captured[0]
    assert evt["accident_type"] == "เฉี่ยวชนด้านข้าง (Sideswipe)"
    assert evt["location"] == "ถนนวิภาวดีรังสิต ขาออก ใกล้ ม.เกษตรศาสตร์"
    assert evt["lat"] == pytest.approx(13.8476, abs=1e-4)
    assert evt["lon"] == pytest.approx(100.5612, abs=1e-4)
    assert evt["video_timecode"] == "00:00.30"
    assert evt["frame_index"] == 3
    assert evt["stage1_conf"] == pytest.approx(0.84, abs=1e-4)
    snap_vid = detect.read_image_bgr(tmp_path / "dual_snaps" / "cam_02_frame00003.jpg")
    assert snap_vid is not None and snap_vid.shape[0] > 120


# =====================================================================
# 3. ทดสอบระบบแจ้งเตือนอีเมล ความปลอดภัย MIME/UTF-8 และ Cooldown (alert.py)
# =====================================================================


def test_alert_env_loader_and_mime_thai_subject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        '# comment\nexport TEST_ALERT_KEY="quoted_value"\nTEST_SINGLE=\'single_val\'\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_ALERT_KEY", raising=False)
    monkeypatch.delenv("TEST_SINGLE", raising=False)
    alert.load_env_file(env_file)
    assert os.environ["TEST_ALERT_KEY"] == "quoted_value"
    assert os.environ["TEST_SINGLE"] == "single_val"

    # ตรวจ MIME UTF-8 ภาษาไทย + แนบภาพ .png + ป้องกัน Header Injection
    png_img = _make_dummy_image(tmp_path / "evidence.png", (10, 200, 10))
    msg, attached = alert.build_alert_message(
        sender="sender@example.com",
        to_email="receiver@example.com",
        accident_type="ชนท้าย (Rear-End)\r\nBcc: evil@example.com",
        confidence=0.875,
        camera_id="กล้อง_เชียงใหม่",
        timestamp="2026-12-08 03:00:00 UTC",
        image_path=png_img,
    )
    assert attached == "evidence.png"
    raw = msg.as_bytes()
    assert b"=?utf-8?" in raw
    assert b"\r\nBcc:" not in raw
    decoded_subj = "".join(
        part.decode(enc or "utf-8") if isinstance(part, bytes) else part
        for part, enc in decode_header(msg["Subject"])
    )
    assert "ชนท้าย (Rear-End)" in decoded_subj and "87.5%" in decoded_subj
    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1 and attachments[0].get_content_type() == "image/png"

    for bad_addr in ("invalid-email", "@", "bad addr@example.com"):
        with pytest.raises(ValueError):
            alert.build_alert_message("s@x.com", bad_addr, "accident", 0.9, "cam1", "now")


def test_alert_cooldown_dry_run_and_no_secret_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    log_file = tmp_path / "alerts_log.jsonl"
    monkeypatch.setattr(alert, "LOG_PATH", log_file)
    monkeypatch.setattr(alert, "ENV_PATH", tmp_path / "no.env")
    alert.LAST_ALERT_TIME.clear()

    secret_pw = "ULTRA_SECRET_APP_PASSWORD_9999"
    # ครั้งที่ 1: ส่งแบบ dry_run สำเร็จ และห้ามมีรหัสผ่านหลุดใน stdout หรือไฟล์ log
    sent1 = alert.send_email_alert(
        to_email="ops@example.com",
        accident_type="ชนข้างกลางลำ (T-Bone)",
        confidence=0.81,
        camera_id="cam_alpha",
        smtp_user="bot@example.com",
        smtp_password=secret_pw,
        cooldown_sec=30.0,
        dry_run=True,
    )
    assert sent1 is True
    out = capsys.readouterr().out
    log_text = log_file.read_text(encoding="utf-8")
    assert "[DRY RUN]" in out
    assert secret_pw not in out
    assert secret_pw not in log_text

    # ครั้งที่ 2 บนกล้องเดิมภายใน cooldown ต้องถูกข้าม
    sent2 = alert.send_email_alert(to_email="ops@example.com", camera_id="cam_alpha", cooldown_sec=30.0, dry_run=True)
    assert sent2 is False

    # ล้าง RAM cache จำลองการรัน CLI คนละโปรเซส: cooldown จากไฟล์ log ต้องยังกันสแปมได้
    alert.LAST_ALERT_TIME.clear()
    alert.LAST_DRY_RUN_TIME.clear()
    sent3 = alert.send_email_alert(to_email="ops@example.com", camera_id="cam_alpha", cooldown_sec=30.0, dry_run=True)
    assert sent3 is False

    # กล้องอีกตัวต้องส่งได้อิสระ
    sent4 = alert.send_email_alert(to_email="ops@example.com", camera_id="cam_beta", cooldown_sec=30.0, dry_run=True)
    assert sent4 is True

    # โหมดส่งจริงถ้าไม่มีรหัสผ่านต้องโยน ValueError ชัดเจนโดยไม่เชื่อมต่อเครือข่าย
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="SMTP_PASSWORD"):
        alert.send_email_alert(to_email="ops@example.com", camera_id="cam_gamma", cooldown_sec=0.0, dry_run=False)

    # ตรวจกรณี SMTP_PORT="" หรือค่าที่ไม่ใช่ตัวเลข และกรณี SMTP_PORT="587" เมื่อเปิด use_ssl=True ต้องไม่พังและเลือกพอร์ต 465 ให้ถูก
    monkeypatch.setenv("SMTP_PORT", "invalid_port")
    assert alert.send_email_alert(to_email="ops@example.com", camera_id=" cam_empty_port ", cooldown_sec=30.0, dry_run=True) is True
    assert alert.send_email_alert(to_email="ops@example.com", camera_id="cam_empty_port", cooldown_sec=30.0, dry_run=True) is False
    monkeypatch.setenv("SMTP_PORT", "")
    assert alert.send_email_alert(to_email="ops@example.com", camera_id="cam_empty_port2", cooldown_sec=0.0, dry_run=True) is True
    called_ports = []

    class _FakeSMTPSSL:
        def __init__(self, host, port, timeout=15, context=None):
            called_ports.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, u, p):
            pass

        def send_message(self, m):
            pass

    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setattr(alert.smtplib, "SMTP_SSL", _FakeSMTPSSL)
    assert alert.send_email_alert(
        to_email="ops@example.com",
        camera_id="cam_ssl",
        smtp_user="bot@example.com",
        smtp_password="fake",
        use_ssl=True,
        cooldown_sec=0.0,
        dry_run=False,
    ) is True
    assert called_ports == [("smtp.gmail.com", 465)]


def test_alert_cli_dry_run_isolated(tmp_path: Path):
    cli_log = tmp_path / "cli_alerts.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "alert.py"),
            "--to",
            "cli-test@example.com",
            "--type",
            "เฉี่ยวชนด้านข้าง (Sideswipe)",
            "--confidence",
            "0.78",
            "--stage1-conf",
            "0.83",
            "--camera",
            "cam_cli",
            "--location",
            "ทางด่วนศรีรัช กม.12",
            "--lat",
            "13.7600",
            "--lon",
            "100.5400",
            "--cameras",
            str(REPO_ROOT / "cameras.json"),
            "--video-timecode",
            "00:19.25",
            "--frame-index",
            "578",
            "--log-path",
            str(cli_log),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY RUN]" in proc.stdout
    assert "ทางด่วนศรีรัช กม.12" in proc.stdout
    assert "https://maps.google.com/?q=13.760000,100.540000" in proc.stdout
    assert "00:19.25 (เฟรม #578)" in proc.stdout
    assert cli_log.is_file()
    rec = json.loads(cli_log.read_text(encoding="utf-8").strip())
    assert rec["camera_id"] == "cam_cli" and rec["dry_run"] is True
    assert rec["location"] == "ทางด่วนศรีรัช กม.12"
    assert rec["maps_url"] == "https://maps.google.com/?q=13.760000,100.540000"
    assert rec["video_timecode"] == "00:19.25" and rec["frame_index"] == 578
    assert rec["stage1_conf"] == pytest.approx(0.83, abs=1e-4)


def test_cameras_json_lookup_and_override(tmp_path: Path):
    cams_file = REPO_ROOT / "cameras.json"
    assert cams_file.is_file()
    expected = {
        "cam_01": ("แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร", 13.8403, 100.5766),
        "cam_02": ("ถนนวิภาวดีรังสิต ขาออก ใกล้ ม.เกษตรศาสตร์", 13.8476, 100.5612),
        "cam_03": ("แยกอโศกมนตรี ถนนสุขุมวิท กรุงเทพมหานคร", 13.7367, 100.5603),
        "thai_cm_03": ("ทางหลวงแผ่นดินหมายเลข 11 จ.เชียงใหม่", 18.7883, 98.9853),
        "thai_hw_11": ("ทางหลวงสายหลัก ประเทศไทย", 14.3532, 100.5689),
    }
    for cam_id, (loc, lat, lon) in expected.items():
        info = alert.load_camera_info(cam_id, cams_file)
        assert info["location"] == loc
        assert info["lat"] == pytest.approx(lat, abs=1e-4)
        assert info["lon"] == pytest.approx(lon, abs=1e-4)
        assert info.get("road") and info.get("province")

    # กล้องไม่มีในทะเบียนหรือไฟล์ไม่ถูกต้องต้องคืน dict ว่างอย่างปลอดภัย
    assert alert.load_camera_info("unknown_cam", cams_file) == {}
    assert alert.load_camera_info("cam_01", tmp_path / "missing.json") == {}
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{invalid", encoding="utf-8")
    assert alert.load_camera_info("cam_01", bad_json) == {}

    # ทดสอบ override ค่า location/lat/lon ทับค่าจาก cameras.json
    loc, lat, lon, url = alert.resolve_location_fields(
        "cam_01", location="แยกพระราม 9", lat=13.7580, lon=100.5655, cameras_path=cams_file
    )
    assert loc == "แยกพระราม 9"
    assert lat == pytest.approx(13.7580, abs=1e-6)
    assert lon == pytest.approx(100.5655, abs=1e-6)
    assert url == "https://maps.google.com/?q=13.758000,100.565500"


def test_bangkok_time_buddhist_era_and_maps_url():
    utc_dt = datetime(2026, 12, 10, 0, 45, 29, tzinfo=timezone.utc)
    thai_be, iso_str = alert.format_bangkok_time(utc_dt)
    assert thai_be == "10/12/2569 07:45:29 น. (UTC+7)"
    assert iso_str == "2026-12-10T07:45:29+07:00"

    now_th, now_iso = alert.format_bangkok_time()
    assert "น. (UTC+7)" in now_th and "+07:00" in now_iso

    assert alert.build_maps_url(13.8403, 100.5766) == "https://maps.google.com/?q=13.840300,100.576600"
    assert alert.build_maps_url(None, 100.5766) is None
    assert alert.build_maps_url(13.8403, None) is None
    assert alert.build_maps_url(float("nan"), 100.5766) is None
    assert alert.build_maps_url(13.8403, float("inf")) is None
    assert alert.load_camera_info(" cam_01 ", None)["location"] == "แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร"


def test_alert_message_what_where_when_and_video_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cams_file = REPO_ROOT / "cameras.json"
    msg, _ = alert.build_alert_message(
        sender="bot@example.com",
        to_email="ops@example.com",
        accident_type="ชนท้าย (Rear-End)",
        confidence=0.987,
        camera_id="cam_01",
        timestamp="10/12/2569 07:45:29 น. (UTC+7)",
        timestamp_iso="2026-12-10T07:45:29+07:00",
        cameras_path=cams_file,
        video_timecode="00:12.40",
        frame_index=372,
        stage1_conf=0.812,
    )
    decoded_subj = "".join(
        part.decode(enc or "utf-8") if isinstance(part, bytes) else part
        for part, enc in decode_header(msg["Subject"])
    )
    body = msg.get_body(preferencelist=("plain",)).get_content()
    assert "แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร" in decoded_subj
    assert "98.7%" in decoded_subj
    for expected_piece in (
        "[เกิดอะไรขึ้น / WHAT]",
        "ชนท้าย (Rear-End)",
        "98.70%",
        "81.20%",
        "[สถานที่เกิดเหตุ / WHERE]",
        "แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร",
        "13.840300, 100.576600",
        "https://maps.google.com/?q=13.840300,100.576600",
        "[วัน-เวลาที่ตรวจพบ / WHEN]",
        "10/12/2569 07:45:29 น. (UTC+7)",
        "2026-12-10T07:45:29+07:00",
        "00:12.40 (เฟรม #372)",
    ):
        assert expected_piece in body

    # ตรวจป้องกัน Header Injection ผ่าน location ด้วย
    inj_msg, _ = alert.build_alert_message(
        sender="bot@example.com",
        to_email="ops@example.com",
        accident_type="accident",
        confidence=0.9,
        camera_id="cam_99",
        timestamp="10/12/2569 07:45:29 น. (UTC+7)",
        location="แยกทดสอบ\r\nBcc: evil@example.com",
        cameras_path=cams_file,
    )
    assert b"\r\nBcc:" not in inj_msg.as_bytes()

    # ตรวจส่ง dry_run พร้อมบันทึกฟิลด์ location/lat/lon/maps_url/time/video ลง JSONL ครบถ้วน
    log_file = tmp_path / "loc_alerts.jsonl"
    monkeypatch.setattr(alert, "LOG_PATH", log_file)
    monkeypatch.setattr(alert, "ENV_PATH", tmp_path / "no.env")
    alert.LAST_ALERT_TIME.clear()
    ok = alert.send_email_alert(
        to_email="ops@example.com",
        accident_type="ชนท้าย (Rear-End)",
        confidence=0.955,
        camera_id="thai_cm_03",
        cameras_path=cams_file,
        video_timecode="00:08.50",
        frame_index=255,
        stage1_conf=0.77,
        cooldown_sec=0.0,
        dry_run=True,
    )
    assert ok is True
    rec = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert rec["camera_id"] == "thai_cm_03"
    assert rec["location"] == "ทางหลวงแผ่นดินหมายเลข 11 จ.เชียงใหม่"
    assert rec["lat"] == pytest.approx(18.7883, abs=1e-4)
    assert rec["lon"] == pytest.approx(98.9853, abs=1e-4)
    assert rec["maps_url"] == "https://maps.google.com/?q=18.788300,98.985300"
    assert "น. (UTC+7)" in rec["timestamp_th"] and "+07:00" in rec["timestamp_iso"]
    assert rec["video_timecode"] == "00:08.50" and rec["frame_index"] == 255
    assert rec["stage1_conf"] == pytest.approx(0.77, abs=1e-4)


# =====================================================================
# 4. ทดสอบสุขอนามัยความปลอดภัย (.gitignore, .env, requirements.txt)
# =====================================================================


def test_gitignore_secret_hygiene_and_requirements():
    gitignore_lines = {ln.strip() for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines() if ln.strip()}
    for required_rule in (".env", ".env.*", "data/", "models", "results/"):
        assert required_rule in gitignore_lines

    # ยืนยันกับ git โดยไม่อ่านเนื้อหาไฟล์ .env เด็ดขาด
    chk = subprocess.run(["git", "check-ignore", ".env"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert chk.returncode == 0
    tracked = subprocess.run(["git", "ls-files", ".env"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert tracked.stdout.strip() == ""

    # ตรวจว่า requirements.txt ครอบคลุมไลบรารีที่ทั้ง 4 สคริปต์และชุดทดสอบ import จริง และไม่เหลือแพ็กเกจไม่ได้ใช้
    assert "models/" in gitignore_lines and "!.env.example" in gitignore_lines
    tracked_models = subprocess.run(["git", "ls-files", "models"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert tracked_models.stdout.strip() == ""
    env_example = REPO_ROOT / ".env.example"
    assert env_example.is_file()
    env_example_text = env_example.read_text(encoding="utf-8")
    for k in ("SMTP_HOST=", "SMTP_PORT=", "SMTP_USER=", "SMTP_PASSWORD=", "ALERT_EMAIL="):
        assert k in env_example_text

    req_pkgs = {ln.strip().split("==")[0].split(">=")[0].split("<")[0].lower() for ln in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    for pkg in ("torch", "torchvision", "timm", "ultralytics", "opencv-python", "pillow", "numpy", "scikit-learn", "pyyaml", "tzdata", "pytest"):
        assert pkg in req_pkgs
    assert "matplotlib" not in req_pkgs


# =====================================================================
# 5. ทดสอบการเสริมความแข็งแกร่งระดับ IEEE (alert.py & detect.py)
# =====================================================================


def test_alert_zoneinfo_fallback_c0_strip_and_location_gps_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1) หากระบบไม่มี tzdata จน ZoneInfo โยน ZoneInfoNotFoundError ต้อง fallback เป็น UTC+7 คงที่และจัดรูปเวลาไทยได้ตรงเดิม
    monkeypatch.setattr(alert, "ZoneInfo", lambda _name: (_ for _ in ()).throw(ZoneInfoNotFoundError("no tzdata")))
    fb_tz = alert._load_bangkok_tz()
    assert fb_tz.utcoffset(None) == timedelta(hours=7)
    monkeypatch.setattr(alert, "BANGKOK_TZ", fb_tz)
    thai_be, iso_str = alert.format_bangkok_time(datetime(2026, 12, 10, 0, 45, 29, tzinfo=timezone.utc))
    assert thai_be == "10/12/2569 07:45:29 น. (UTC+7)"
    assert iso_str == "2026-12-10T07:45:29+07:00"

    # 2) _clean_header ต้องลบอักขระควบคุม C0 และ DEL ทุกตัว (\x00-\x1f, \x7f) แต่คงภาษาไทยครบ
    cleaned = alert._clean_header("ชนท้าย\x00\x07\x1b[31m\r\n\t\x7fแยกเกษตร")
    assert all(ord(ch) >= 32 and ord(ch) != 127 for ch in cleaned)
    assert "ชนท้าย" in cleaned and "แยกเกษตร" in cleaned

    # 3) เมื่อระบุ --location เองที่ไม่ตรงกับ cam_01 โดยไม่ให้ --lat/--lon ต้องล้าง GPS ของ cam_01 ไม่ให้ติดไปผิดสถานที่
    cams_file = REPO_ROOT / "cameras.json"
    loc, lat, lon, url = alert.resolve_location_fields("cam_01", location="สี่แยกบางนา ชลบุรี", cameras_path=cams_file)
    assert loc == "สี่แยกบางนา ชลบุรี"
    assert lat is None and lon is None and url is None

    # หากระบุ location เดียวกับ cam_01 หรือไม่ระบุ location เลย ต้องยังดึง GPS ของ cam_01 ได้ปกติ
    loc_same, lat_same, lon_same, url_same = alert.resolve_location_fields(
        "cam_01", location="แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร", cameras_path=cams_file
    )
    assert loc_same == "แยกเกษตร ถนนพหลโยธิน กรุงเทพมหานคร"
    assert lat_same == pytest.approx(13.8403, abs=1e-4) and lon_same == pytest.approx(100.5766, abs=1e-4)
    assert url_same == "https://maps.google.com/?q=13.840300,100.576600"

    # ตรวจผ่าน build_alert_message ด้วยว่าไม่มีลิงก์ Google Maps ของกรุงเทพฯ ติดมากับสถานที่อื่น
    msg, _ = alert.build_alert_message(
        sender="bot@example.com", to_email="ops@example.com", accident_type="accident",
        confidence=0.91, camera_id="cam_01", timestamp=thai_be, location="สี่แยกบางนา ชลบุรี", cameras_path=cams_file,
    )
    body = msg.get_body(preferencelist=("plain",)).get_content()
    assert "สี่แยกบางนา ชลบุรี" in body and "พิกัด GPS: ไม่ระบุ" in body and "13.840300" not in body


def test_alert_malformed_jsonl_oserror_0600_and_dry_run_cooldown_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1) ทดสอบ get_last_alert_time กับบรรทัด JSONL พังหลายแบบ: non-dict, epoch_time: null/bool/nan, และ OSError
    bad_log = tmp_path / "malformed.jsonl"
    bad_log.write_text(
        "\n".join([
            json.dumps({"camera_id": "cam_m", "epoch_time": 1234.5, "dry_run": False}),
            "null",
            "[1, 2, 3]",
            '"just a string"',
            "{broken json",
            json.dumps({"camera_id": "cam_m", "epoch_time": None, "dry_run": False}),
            json.dumps({"camera_id": "cam_m", "epoch_time": True, "dry_run": False}),
            json.dumps({"camera_id": "cam_m", "epoch_time": "not-a-num", "dry_run": False}),
            json.dumps({"camera_id": "cam_m", "epoch_time": 9999.0, "dry_run": True}),
        ]) + "\n",
        encoding="utf-8",
    )
    alert.LAST_ALERT_TIME.clear()
    alert.LAST_DRY_RUN_TIME.clear()
    # โหมดส่งจริง (include_dry_run=False) ต้องข้าม dry_run:true (9999.0) และบรรทัดพัง แล้วคืน 1234.5
    assert alert.get_last_alert_time("cam_m", bad_log, include_dry_run=False) == pytest.approx(1234.5)
    # โหมด dry_run (include_dry_run=True) อ่านค่าล่าสุดรวม dry_run (9999.0) ได้
    assert alert.get_last_alert_time("cam_m", bad_log, include_dry_run=True) == pytest.approx(9999.0)

    # ทดสอบ OSError (เช่น อ่านไฟล์ไม่ได้) ต้องไม่ crash และคืน 0.0
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("perm denied")))
    assert alert.get_last_alert_time("cam_m", bad_log) == 0.0
    monkeypatch.undo()

    # 2) ทดสอบ dry_run=True ไม่ทำให้ live cooldown สกปรก + สิทธิ์ไฟล์ log เป็น 0600
    iso_log = tmp_path / "isolated_alerts.jsonl"
    monkeypatch.setattr(alert, "LOG_PATH", iso_log)
    monkeypatch.setattr(alert, "ENV_PATH", tmp_path / "no.env")
    alert.LAST_ALERT_TIME.clear()
    alert.LAST_DRY_RUN_TIME.clear()

    assert alert.send_email_alert(to_email="ops@example.com", camera_id="cam_iso", cooldown_sec=60.0, dry_run=True) is True
    assert "cam_iso" not in alert.LAST_ALERT_TIME
    if os.name == "posix":
        assert (iso_log.stat().st_mode & 0o777) == 0o600

    # ส่งจริงทันทีหลัง dry_run บนกล้องเดิมภายใน cooldown 60s ต้องส่งผ่านได้ (ไม่ถูก dry_run บล็อก)
    sent_live = []

    class _FakeSMTP:
        def __init__(self, host, port, timeout=15):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self, context=None):
            pass

        def login(self, u, p):
            pass

        def send_message(self, m):
            sent_live.append(m["To"])

    monkeypatch.setattr(alert.smtplib, "SMTP", _FakeSMTP)
    assert alert.send_email_alert(
        to_email="ops@example.com", camera_id="cam_iso", smtp_user="bot@example.com",
        smtp_password="fake", cooldown_sec=60.0, dry_run=False,
    ) is True
    assert sent_live == ["ops@example.com"]
    assert "cam_iso" in alert.LAST_ALERT_TIME

    # ส่งจริงซ้ำทันทีภายใน cooldown 60s ต้องถูกบล็อก (ทั้งจาก RAM และหลังล้าง RAM cache จาก JSONL)
    assert alert.send_email_alert(
        to_email="ops@example.com", camera_id="cam_iso", smtp_user="bot@example.com",
        smtp_password="fake", cooldown_sec=60.0, dry_run=False,
    ) is False
    alert.LAST_ALERT_TIME.clear()
    assert alert.send_email_alert(
        to_email="ops@example.com", camera_id="cam_iso", smtp_user="bot@example.com",
        smtp_password="fake", cooldown_sec=60.0, dry_run=False,
    ) is False


def test_detect_smtp_survival_alert_counting_collision_and_conf_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert detect.DEFAULT_YOLO_CONF == pytest.approx(0.35)
    img_dir = tmp_path / "collide_dir"
    # สร้างไฟล์ชื่อเดียวกันคนละนามสกุล (scene.jpg และ scene.png) เพื่อตรวจการกันชื่อ snapshot ชนกัน
    _make_dummy_image(img_dir / "scene.jpg", (40, 80, 120), (240, 180))
    _make_dummy_image(img_dir / "scene.png", (90, 120, 60), (240, 180))
    fake_w = tmp_path / "dummy.pt"
    fake_w.write_bytes(b"pt")
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]

    monkeypatch.setattr(detect, "YOLO", lambda *a, **k: _FakeYolo([[30, 30, 180, 150]]))
    monkeypatch.setattr(detect, "load_classifier", lambda *a, **k: (_ConstantLogitsModel([0.0, 3.0, 0.0, 0.0]), tf, mc_classes))

    # 1) ตรวจการ validate ช่วงค่า yolo_conf และ cls_conf
    for bad_val in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            detect.run_detect(source=str(img_dir), yolo_weights=fake_w, cls_weights=fake_w, yolo_conf=bad_val, device="cpu")
        with pytest.raises(ValueError):
            detect.run_detect(source=str(img_dir), yolo_weights=fake_w, cls_weights=fake_w, cls_conf=bad_val, device="cpu")

    # 2) กรณี SMTPException และ OSError ต้องไม่ crash ลูป และต้องนับ alerts = 0 ขณะที่ detections = 2 + ชื่อไฟล์ไม่ทับกัน
    for exc_obj in (smtplib.SMTPServerDisconnected("conn dropped"), OSError("network unreachable")):
        out_dir = tmp_path / f"snaps_{type(exc_obj).__name__}"
        monkeypatch.setattr(detect, "send_email_alert", lambda **kw: (_ for _ in ()).throw(exc_obj))
        res = detect.run_detect(
            source=str(img_dir), email_to="ops@example.com", camera_id="cam_net",
            yolo_weights=fake_w, cls_weights=fake_w, dry_run=False, device="cpu", output_dir=out_dir,
        )
        assert res["processed"] == 2 and res["detections"] == 2 and res["alerts"] == 0
        assert res["avg_ms"] >= 0.0 and res["fps"] >= 0.0
        assert (out_dir / "cam_net_scene_jpg.jpg").is_file()
        assert (out_dir / "cam_net_scene_png.jpg").is_file()

    # 3) กรณี email_to=None ต้องได้ detections = 2 แต่ alerts = 0
    res_no_email = detect.run_detect(
        source=str(img_dir), email_to=None, camera_id="cam_no_mail",
        yolo_weights=fake_w, cls_weights=fake_w, device="cpu", output_dir=tmp_path / "snaps_no_mail",
    )
    assert res_no_email["detections"] == 2 and res_no_email["alerts"] == 0

    # 4) กรณี cooldown บล็อกภาพที่ 2 ต้องได้ detections = 2 แต่ alerts = 1
    cd_log = tmp_path / "cd_detect.jsonl"
    monkeypatch.setattr(alert, "LOG_PATH", cd_log)
    monkeypatch.setattr(alert, "ENV_PATH", tmp_path / "no.env")
    monkeypatch.setattr(detect, "send_email_alert", alert.send_email_alert)
    alert.LAST_ALERT_TIME.clear()
    alert.LAST_DRY_RUN_TIME.clear()
    res_cd = detect.run_detect(
        source=str(img_dir), email_to="ops@example.com", camera_id="cam_cd",
        yolo_weights=fake_w, cls_weights=fake_w, cooldown_sec=60.0, dry_run=True,
        device="cpu", output_dir=tmp_path / "snaps_cd", log_path=cd_log,
    )
    assert res_cd["detections"] == 2 and res_cd["alerts"] == 1

    # 5) กรณีโหมดวิดีโอเกิด SMTPException ระหว่างยืนยันเฟรมต้องไม่ crash ลูป และประมวลผลจนจบคลิป
    vid_path = tmp_path / "smtp_err.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.full((120, 160, 3), 70, dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(detect, "send_email_alert", lambda **kw: (_ for _ in ()).throw(smtplib.SMTPException("smtp down")))
    res_vid_err = detect.run_detect(
        source=str(vid_path), email_to="ops@example.com", camera_id="cam_vid_err",
        yolo_weights=fake_w, cls_weights=fake_w, confirm_frames=2, dry_run=False,
        device="cpu", output_dir=tmp_path / "snaps_vid_err",
    )
    assert res_vid_err["mode"] == "video" and res_vid_err["processed"] == 4
    assert res_vid_err["detections"] == 4 and res_vid_err["alerts"] == 0


def test_detect_stage2b_full_frame_parity_and_subtype_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1) ตรวจว่า Stage 2A ได้รับภาพครอป +20% (112x112) ส่วน Stage 2B ได้รับภาพเต็มเฟรม (320x240)
    frame = np.full((240, 320, 3), (255, 0, 0), dtype=np.uint8)  # พื้นหลังน้ำเงิน
    frame[90:170, 120:200] = (0, 0, 255)                        # กรอบอุบัติเหตุ 80x80 สีแดง
    seen_s2a_sizes, seen_s2b_sizes = [], []
    base_tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)

    def _rec_s2a(pil_img):
        seen_s2a_sizes.append(pil_img.size)
        return base_tf(pil_img)

    def _rec_s2b(pil_img):
        seen_s2b_sizes.append(pil_img.size)
        return base_tf(pil_img)

    yolo_two_boxes = _FakeYolo([[120, 90, 200, 170], [125, 95, 205, 175]])
    bin_model = _ConstantLogitsModel([-2.0, 3.5])
    sub_model = _ConstantLogitsModel([-1.0, 0.1, 3.2, 0.2])  # 2_t_bone
    info = detect.check_frame(
        frame, yolo_two_boxes, bin_model, _rec_s2a, ["0_normal", "1_accident"], "cpu",
        subtype_model=sub_model, subtype_tf=_rec_s2b,
        subtype_classes=["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"],
        return_details=True,
    )
    assert info["found"] is True and info["cls_key"] == "2_t_bone"
    assert len(seen_s2a_sizes) == 2 and all(sz == (112, 112) for sz in seen_s2a_sizes)
    assert seen_s2b_sizes == [(320, 240)]  # ส่งภาพเต็มเฟรมและรันครั้งเดียวต่อเฟรม

    # 2) ตรวจ _resolve_subtype_path ปฏิเสธ checkpoint 2 คลาส (ต้องมี >2 คลาส)
    m2 = train_classifier.build_model("shufflenet_v2", num_classes=2, pretrained=False)
    bad_sub = tmp_path / "binary_not_subtype.pt"
    torch.save({"model_name": "shufflenet_v2", "classes": ["0_normal", "1_accident"], "state_dict": m2.state_dict()}, bad_sub)
    with pytest.raises(ValueError, match="มากกว่า 2 คลาส"):
        detect._resolve_subtype_path(bad_sub, ["0_normal", "1_accident"])

    # กรณี auto-discovery พบไฟล์ 2 คลาสต้องไม่เลือกมาเป็น Stage 2B
    monkeypatch.setattr(detect, "SUBTYPE_CLS_WEIGHTS", bad_sub)
    assert detect._resolve_subtype_path(None, ["0_normal", "1_accident"]) is None


def test_detect_video_snapshot_bbox_pill_parity_on_avg_cls_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # จำลองคลิป 3 เฟรมที่เฟรม 1-2 เป็น REAR-END ชัด แต่เฟรม 3 สวิงไป SIDESWIPE
    # ป้ายบนกรอบสีแดงในภาพ snapshot ที่บันทึกต้องถูกวาดใหม่เป็น REAR-END (ตรงกับค่าเฉลี่ย) ไม่ค้างคำว่า SIDESWIPE
    vid_path = tmp_path / "parity_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (200, 140))
    assert writer.isOpened()
    for i in range(3):
        writer.write(np.full((140, 200, 3), 50 + i * 20, dtype=np.uint8))
    writer.release()

    # อ่านเฟรม 3 จริงจากไฟล์วิดีโอเพื่อใช้วาดภาพเปรียบเทียบแบบ pixel-exact
    cap = cv2.VideoCapture(str(vid_path))
    decoded_frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        decoded_frames.append(fr)
    cap.release()
    assert len(decoded_frames) == 3
    frame3 = decoded_frames[2]

    seq_logits = [
        [-2.0, 4.0, 0.0, 0.0],  # เฟรม 1: REAR-END
        [-2.0, 4.0, 0.0, 0.0],  # เฟรม 2: REAR-END
        [-2.0, 1.0, 0.0, 3.0],  # เฟรม 3: SIDESWIPE เด่นในเฟรมเดี่ยว แต่ค่าเฉลี่ย 3 เฟรมยังเป็น REAR-END
    ]
    seq_model = _SequenceLogitsModel(seq_logits)
    tf = train_classifier.get_transforms("shufflenet_v2", is_train=False)
    mc_classes = ["0_normal", "1_rear_end", "2_t_bone", "3_sideswipe"]
    fake_w = tmp_path / "dummy.pt"
    fake_w.write_bytes(b"pt")

    saved_uncompressed = []
    real_write = detect.write_image_bgr

    def _capture_write(path: Path, img_bgr: np.ndarray) -> bool:
        saved_uncompressed.append(img_bgr.copy())
        return real_write(path, img_bgr)

    monkeypatch.setattr(detect, "YOLO", lambda *a, **k: _FakeYolo([[20, 30, 170, 120]]))
    monkeypatch.setattr(detect, "load_classifier", lambda *a, **k: (seq_model, tf, mc_classes))
    monkeypatch.setattr(detect, "write_image_bgr", _capture_write)
    monkeypatch.setattr(detect, "send_email_alert", lambda **kw: True)

    res = detect.run_detect(
        source=str(vid_path), email_to="ops@example.com", camera_id="cam_par",
        yolo_weights=fake_w, cls_weights=fake_w, confirm_frames=3, dry_run=True,
        device="cpu", output_dir=tmp_path / "parity_snaps",
    )
    assert res["alerts"] == 1 and len(saved_uncompressed) == 1

    # คำนวณ avg_prob และเปรียบเทียบส่วนบนของภาพ ([:140]) กับภาพที่วาดป้าย REAR-END vs SIDESWIPE
    probs_list = [torch.softmax(torch.tensor(row, dtype=torch.float32), dim=0).numpy() for row in seq_logits]
    avg_prob, avg_cls, _ = detect.summarize_probs(np.mean(probs_list, axis=0), mc_classes)
    f3_prob, f3_cls, _ = detect.summarize_probs(probs_list[2], mc_classes)
    assert avg_cls == "1_rear_end" and f3_cls == "3_sideswipe"

    expected_top = frame3.copy()
    detect._draw_bbox_pill(expected_top, (20, 30, 170, 120), "REAR-END", avg_prob)
    wrong_top = frame3.copy()
    detect._draw_bbox_pill(wrong_top, (20, 30, 170, 120), "SIDESWIPE", f3_prob)

    actual_top = saved_uncompressed[0][:140]
    assert np.array_equal(actual_top, expected_top)
    assert not np.array_equal(actual_top, wrong_top)
