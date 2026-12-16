"""สคริปต์เทรนและทดสอบโมเดล YOLO26m สำหรับตรวจจับอุบัติเหตุบนถนน (1 คลาส: accident)"""

import argparse
import gc
import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

# นำเข้าชุดเครื่องมือกันข้อมูลรั่ว 3 ชั้นและการจัดการอุปกรณ์จาก train_classifier (Single Source of Truth)
from train_classifier import (
    DHASH_THRESHOLD,
    SEED,
    _check_split_pairs,
    _clear_device_cache,
    _summary_verified,
    cluster_zero_leakage_records,
    compute_md5_and_dhash,
    group_split_70_15_15,
    load_dedup_records,
    seed_everything,
    select_device,
)

# --- ค่าคงที่ของพาธและพารามิเตอร์หลัก ---
RAW_DIR = Path("data/raw")
YOLO_DIR = Path("data/yolo_dataset")
BASE_WEIGHTS = Path("models/base/yolo26m.pt")
BEST_WEIGHTS = Path("models/yolo26m_best.pt")
RESULTS_DIR = Path("results")
RAW_SOURCES = ("bmd45_normal_cctv", "hf_cctv_accidents", "hf_hien_accidents")
VAL_CONF_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)  # ช่วงกวาดเกณฑ์ความมั่นใจบนชุด val


def audit_yolo_splits(yolo_dir: Path, sample_to_vid: dict[str, str], threshold: int = DHASH_THRESHOLD) -> dict:
    """ตรวจสอบการรั่วไหลหลังแบ่งข้อมูลจริงบนดิสก์ครบ 3 ชั้น: video_id, Exact MD5 และ dHash<=6"""
    split_rows = {
        sp: [(sample_to_vid.get(p.stem, p.stem), fp[0], fp[1])
             for p in sorted((yolo_dir / "images" / sp).glob("*.jpg")) if (fp := compute_md5_and_dhash(p)) is not None]
        for sp in ("train", "val", "test")
    }
    audit = _check_split_pairs(split_rows, threshold=threshold)
    if not audit["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้ามชุดข้อมูล YOLO หลังการแบ่ง: {json.dumps(audit, ensure_ascii=False)}")
    return audit


def backfill_yolo_split_manifest(yolo_dir: Path = YOLO_DIR, raw_dir: Path = RAW_DIR) -> dict:
    """เติมตาราง vid_to_split/sample_to_split ลงใน split_summary.json จากไฟล์ที่มีอยู่โดยไม่แตะต้องภาพหรือเลเบล"""
    summary_file = yolo_dir / "split_summary.json"
    if not summary_file.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ {summary_file} สำหรับเติมข้อมูลแมปปิ้ง split")
    raw_s2v: dict[str, str] = {}
    for src in RAW_SOURCES:
        mf = raw_dir / src / "metadata.jsonl"
        if not mf.is_file():
            continue
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                item = json.loads(ln)
                raw_s2v[item["sample_id"]] = item.get("video_id", item["sample_id"])

    sample_to_split, sample_to_vid, vid_to_split = {}, {}, {}
    for sp in ("train", "val", "test"):
        for img_p in sorted((yolo_dir / "images" / sp).glob("*.jpg")):
            sid = img_p.stem
            vid = raw_s2v.get(sid, sid)
            if vid in vid_to_split and vid_to_split[vid] != sp:
                raise RuntimeError(f"พบ video_id={vid} ซ้ำข้าม split ({vid_to_split[vid]} vs {sp}) ใน {yolo_dir}")
            sample_to_split[sid], sample_to_vid[sid], vid_to_split[vid] = sp, vid, sp

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summary.update({"vid_to_split": vid_to_split, "sample_to_split": sample_to_split, "sample_to_vid": sample_to_vid})
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def prepare_yolo_dataset(rebuild: bool = False, seed: int = SEED) -> Path:
    """เตรียมชุดข้อมูล YOLO แบบกันข้อมูลรั่ว 3 ชั้น (MD5 + 64-bit dHash Union-Find + Post-Split Audit)"""
    data_yaml, summary_file = YOLO_DIR / "data.yaml", YOLO_DIR / "split_summary.json"
    if not rebuild and data_yaml.exists() and _summary_verified(summary_file):
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        if not ("vid_to_split" in existing and "sample_to_split" in existing and "sample_to_vid" in existing):
            backfill_yolo_split_manifest(YOLO_DIR, RAW_DIR)
            print(f"เติมแมปปิ้ง vid_to_split/sample_to_split ลงใน {summary_file} เรียบร้อย (ไม่เปลี่ยนแปลงภาพ/เลเบล)")
        print(f"พบชุดข้อมูล YOLO ที่ผ่านการตรวจสอบการรั่วแล้วที่ {YOLO_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return data_yaml

    # ชั้นที่ 1-2: โหลดตัดซ้ำ MD5 + จัดกลุ่ม video_id/dHash<=6 เป็น cluster_id แล้วแบ่ง 70/15/15
    records, raw_loaded, md5_dups = load_dedup_records([RAW_DIR / s / "metadata.jsonl" for s in RAW_SOURCES])
    if not records:
        raise FileNotFoundError(f"ไม่พบข้อมูลภาพดิบสำหรับสร้างชุดข้อมูล YOLO ใน {RAW_DIR} ({', '.join(RAW_SOURCES)})")
    records, cluster_stats = cluster_zero_leakage_records(records, threshold=DHASH_THRESHOLD)
    split_map = group_split_70_15_15(records, seed=seed)

    # คัดลอกภาพและแปลงเฉพาะกรอบอุบัติเหตุ (คลาส 5 -> คลาส 0, ภาพปกติ = ไฟล์ว่าง)
    for sp in ("train", "val", "test"):
        for sub in ("images", "labels"):
            shutil.rmtree(YOLO_DIR / sub / sp, ignore_errors=True)
            (YOLO_DIR / sub / sp).mkdir(parents=True, exist_ok=True)

    counts, sample_to_vid, sample_to_split, vid_to_split = {}, {}, {}, {}
    for sp, items in split_map.items():
        acc_imgs = 0
        for item in items:
            sid, vid = item["sample_id"], item["video_id"]
            sample_to_vid[sid], sample_to_split[sid], vid_to_split[vid] = vid, sp, sp
            shutil.copy2(item["image_path"], YOLO_DIR / "images" / sp / f"{sid}.jpg")
            acc_lines = []
            if item["label_path"] and item["label_path"].exists():
                for ln in item["label_path"].read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) == 5 and int(float(parts[0])) == 5:
                        acc_lines.append("0 " + " ".join(parts[1:]))
            acc_imgs += bool(acc_lines)
            (YOLO_DIR / "labels" / sp / f"{sid}.txt").write_text("\n".join(acc_lines) + ("\n" if acc_lines else ""), encoding="utf-8")
        counts[sp] = {"total": len(items), "accident_frames": acc_imgs, "normal_frames": len(items) - acc_imgs}

    # ชั้นที่ 3: ตรวจสอบการรั่วไหลหลังเขียนไฟล์จริง (ต้องเป็น 0/0/0) และบันทึก split_summary.json + data.yaml
    post_audit = audit_yolo_splits(YOLO_DIR, sample_to_vid, threshold=DHASH_THRESHOLD)
    summary = {
        "seed": seed, "counts": counts,
        "videos_per_split": {s: len({r["video_id"] for r in items}) for s, items in split_map.items()},
        "clusters_per_split": {s: len({r["cluster_id"] for r in items}) for s, items in split_map.items()},
        "leakage_audit": {"raw_records_loaded": raw_loaded, "md5_duplicates_removed": md5_dups, **cluster_stats, **post_audit},
        "vid_to_split": vid_to_split, "sample_to_split": sample_to_split, "sample_to_vid": sample_to_vid,
    }
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    yaml_cfg = {"path": str(YOLO_DIR.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "nc": 1, "names": {0: "accident"}}
    data_yaml.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")
    print(f"เตรียมชุดข้อมูล YOLO เสร็จสิ้น (0/0/0 Leakage Verified): {json.dumps(counts, ensure_ascii=False)}")
    return data_yaml


def _extract_curve_at_conf(res, conf_val: float) -> tuple[float, float, float]:
    """อ่านค่า Precision, Recall, F1 ณ เกณฑ์ conf_val จากเส้นโค้งของ Ultralytics"""
    px, pc, rc = (np.asarray(getattr(res.box, k, []), dtype=np.float64) for k in ("px", "p_curve", "r_curve"))
    if not (px.size and pc.size and rc.size):
        p, r = float(np.nan_to_num(res.box.mp)), float(np.nan_to_num(res.box.mr))
    else:
        p = float(np.nan_to_num(np.interp(conf_val, px, pc.mean(axis=0) if pc.ndim > 1 else pc)))
        r = float(np.nan_to_num(np.interp(conf_val, px, rc.mean(axis=0) if rc.ndim > 1 else rc)))
    return p, r, 2 * p * r / max(1e-9, p + r)


def _run_yolo_val(model: YOLO, yaml_path: Path, split: str, imgsz: int, batch: int, dev: str, name: str):
    """รันการประเมิน YOLO บน split ที่ระบุแล้วลบโฟลเดอร์ชั่วคราวทันที (รวมกรณีเกิดข้อยกเว้น)"""
    try:
        return model.val(
            data=str(yaml_path), split=split, imgsz=imgsz, batch=batch, device=dev, workers=0,
            project=str(RESULTS_DIR.resolve()), name=name, exist_ok=True, plots=False,
        )
    finally:
        shutil.rmtree(RESULTS_DIR / name, ignore_errors=True)


def evaluate_yolo(
    weights: Path | None = None, data_yaml: Path | None = None, imgsz: int = 640, batch: int = 8,
    device: str | None = None, epochs: int | None = None, seed: int = SEED,
    close_mosaic: int | None = None, warmup_epochs: float | None = None,
) -> dict:
    """กวาดหาเกณฑ์ conf ดีที่สุดบนชุด Val (0.20..0.60) แล้ววัดผลจริงบนชุด Held-Out Test อย่างเคร่งครัด"""
    weights_path = BEST_WEIGHTS if weights is None else Path(weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักโมเดล YOLO: {weights_path}")
    seed_everything(seed)

    yaml_path, dev = data_yaml or prepare_yolo_dataset(rebuild=False, seed=seed), select_device(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # คงค่า epochs/hyperparams เดิมจากไฟล์เมตริกหากรัน --eval-only โดยไม่ระบุค่าใหม่
    metrics_path = RESULTS_DIR / "yolo_metrics.json"
    prev_meta = {}
    if metrics_path.is_file():
        try:
            prev_meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            prev_meta = {}
    resolved_epochs = epochs if epochs is not None else prev_meta.get("epochs")
    resolved_close_mosaic = close_mosaic if close_mosaic is not None else prev_meta.get("close_mosaic")
    resolved_warmup = warmup_epochs if warmup_epochs is not None else prev_meta.get("warmup_epochs")
    best_model = YOLO(str(weights_path))

    try:
        # 1) กวาดเกณฑ์ conf บนชุด Validation เท่านั้น (ไม่แอบจูนบนชุด Test)
        val_res = _run_yolo_val(best_model, yaml_path, "val", imgsz, batch, dev, "yolo_val_eval")
        conf_sweep, best_val_conf, best_val_f1 = [], 0.40, -1.0
        for c in VAL_CONF_GRID:
            vp, vr, vf1 = _extract_curve_at_conf(val_res, c)
            conf_sweep.append({"conf": round(c, 2), "precision": round(vp, 4), "recall": round(vr, 4), "f1": round(vf1, 4)})
            if vf1 > best_val_f1 + 1e-12:
                best_val_f1, best_val_conf = vf1, c
        vp, vr, vf1 = _extract_curve_at_conf(val_res, best_val_conf)
        val_ms = float((getattr(val_res, "speed", {}) or {}).get("inference", 0.0))
        val_ms = val_ms if math.isfinite(val_ms) and val_ms > 0 else 0.0
        val_metrics = {
            "best_val_conf": round(best_val_conf, 2), "precision": round(vp, 4), "recall": round(vr, 4), "f1": round(vf1, 4),
            "map50": round(float(np.nan_to_num(val_res.box.map50)), 4), "map50_95": round(float(np.nan_to_num(val_res.box.map)), 4),
            "inference_ms": round(val_ms, 2), "fps": round(1000.0 / val_ms, 1) if val_ms > 0 else 0.0, "conf_sweep": conf_sweep,
        }

        # 2) วัดผลบนชุด Held-Out Test ณ เกณฑ์ best_val_conf ที่จูนจาก Val
        test_res = _run_yolo_val(best_model, yaml_path, "test", imgsz, batch, dev, "yolo_test")
        precision, recall, f1 = _extract_curve_at_conf(test_res, best_val_conf)
        raw_mp, raw_mr = float(np.nan_to_num(test_res.box.mp)), float(np.nan_to_num(test_res.box.mr))
        infer_ms = float((getattr(test_res, "speed", {}) or {}).get("inference", 0.0))
        infer_ms = infer_ms if math.isfinite(infer_ms) and infer_ms > 0 else 0.0
        summary_file = yaml_path.parent / "split_summary.json"
        leakage_audit = json.loads(summary_file.read_text(encoding="utf-8")).get("leakage_audit", {}) if summary_file.is_file() else {}

        metrics = {
            "weights": str(weights_path), "device": dev, "epochs": resolved_epochs, "seed": seed, "imgsz": imgsz, "batch": batch,
            **({"close_mosaic": resolved_close_mosaic} if resolved_close_mosaic is not None else {}),
            **({"warmup_epochs": resolved_warmup} if resolved_warmup is not None else {}),
            "best_val_conf": round(best_val_conf, 2), "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "map50": round(float(np.nan_to_num(test_res.box.map50)), 4), "map50_95": round(float(np.nan_to_num(test_res.box.map)), 4),
            "inference_ms": round(infer_ms, 2), "fps": round(1000.0 / infer_ms, 1) if infer_ms > 0 else 0.0,
            "test_max_f1_reference": {"precision": round(raw_mp, 4), "recall": round(raw_mr, 4), "f1": round(2 * raw_mp * raw_mr / max(1e-9, raw_mp + raw_mr), 4)},
            "val_metrics": val_metrics, "leakage_audit": leakage_audit,
        }
    finally:
        del best_model
        gc.collect()
        _clear_device_cache(dev)

    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ผลทดสอบ YOLO26m บนชุด Test:", json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def train_and_eval_yolo(
    epochs: int = 10, imgsz: int = 640, batch: int = 8, device: str | None = None, rebuild: bool = False,
    seed: int = SEED, close_mosaic: int = 2, warmup_epochs: float = 1.0, resume: bool = False,
) -> dict:
    """เทรน YOLO26m (LHT Zero-Flip + Cosine LR + ปิด Mosaic ช่วงท้าย) และวัดผลชุด Test"""
    if epochs < 1 or batch < 1 or imgsz < 32:
        raise ValueError("จำนวน epochs, batch ต้อง >= 1 และ imgsz ต้อง >= 32")
    if close_mosaic < 0 or not math.isfinite(warmup_epochs) or warmup_epochs < 0.0:
        raise ValueError("close_mosaic และ warmup_epochs ต้องเป็นจำนวนที่ไม่ติดลบ")
    seed_everything(seed)
    data_yaml, dev = prepare_yolo_dataset(rebuild=rebuild, seed=seed), select_device(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    train_run_dir = RESULTS_DIR / "yolo_train"
    resume_ckpt = train_run_dir / "weights" / "last.pt"
    if resume:
        if not resume_ckpt.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์ checkpoint สำหรับ --resume ที่ {resume_ckpt}")
        print(f"สานต่อการเทรน YOLO26m จาก {resume_ckpt} | device={dev}")
        trainer = YOLO(str(resume_ckpt))
    else:
        if not BASE_WEIGHTS.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักตั้งต้น YOLO: {BASE_WEIGHTS}")
        # ล้างผลเทรนเดิมก่อนเริ่มเพื่อไม่ให้คัดลอก best.pt ค้างจากรอบเก่าหากรอบใหม่ไม่เขียนทับ
        shutil.rmtree(train_run_dir, ignore_errors=True)
        print(
            f"เริ่มเทรน YOLO26m | device={dev} | epochs={epochs} | close_mosaic={close_mosaic} | "
            f"warmup_epochs={warmup_epochs} | imgsz={imgsz} | batch={batch} | seed={seed}"
        )
        trainer = YOLO(str(BASE_WEIGHTS))
    try:
        if resume:
            trainer.train(resume=True, device=dev)
        else:
            trainer.train(
                data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=dev,
                workers=0 if dev in ("mps", "cpu") else 4, project=str(RESULTS_DIR.resolve()), name="yolo_train",
                exist_ok=True, freeze=10, cos_lr=True, close_mosaic=close_mosaic, warmup_epochs=warmup_epochs,
                fliplr=0.0, flipud=0.0,  # ห้ามกลับภาพซ้าย-ขวา (คงทิศเลนซ้าย LHT)
                seed=seed, deterministic=(dev != "mps"), plots=True,  # ปิด deterministic เฉพาะ MPS เพื่อเลี่ยง CPU fallback
            )
    finally:
        del trainer
        gc.collect()
        _clear_device_cache(dev)

    trained_best, trained_last = train_run_dir / "weights" / "best.pt", train_run_dir / "weights" / "last.pt"
    src_weights = trained_best if trained_best.exists() else trained_last
    if not src_weights.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักหลังเทรนที่ {trained_best}")
    shutil.copy2(src_weights, BEST_WEIGHTS)
    return evaluate_yolo(
        weights=BEST_WEIGHTS, data_yaml=data_yaml, imgsz=imgsz, batch=batch, device=dev,
        epochs=epochs, seed=seed, close_mosaic=close_mosaic, warmup_epochs=warmup_epochs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="เทรนและทดสอบโมเดลตรวจจับอุบัติเหตุ YOLO26m")
    p.add_argument("--epochs", type=int, default=None, help="จำนวนรอบการเทรน (ค่าเริ่มต้น 10 สำหรับการเทรน)")
    p.add_argument("--close-mosaic", type=int, default=2, help="ปิด Mosaic augmentation ช่วง N รอบสุดท้าย (ค่าเริ่มต้น 2)")
    p.add_argument("--warmup-epochs", type=float, default=1.0, help="จำนวนรอบ Warmup ช่วงเริ่มต้น (ค่าเริ่มต้น 1.0)")
    p.add_argument("--imgsz", type=int, default=640, help="ขนาดภาพอินพุต (พิกเซล)")
    p.add_argument("--batch", type=int, default=8, help="ขนาด batch ต่อรอบ (ค่าเริ่มต้น 8 ปลอดภัยบน Apple M4 16GB)")
    p.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    p.add_argument("--weights", type=Path, default=None, help="ระบุไฟล์น้ำหนัก .pt เฉพาะสำหรับ --eval-only")
    p.add_argument("--seed", type=int, default=SEED, help="ค่าสุ่มคงที่ (ค่าเริ่มต้น 42)")
    p.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    p.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล models/yolo26m_best.pt บนชุด Test")
    p.add_argument("--rebuild", action="store_true", help="สร้างชุดข้อมูลใหม่ทับของเดิม")
    p.add_argument("--resume", action="store_true", help="สานต่อการเทรนจาก results/yolo_train/weights/last.pt")
    args = p.parse_args()

    if args.prepare_only:
        seed_everything(args.seed)
        prepare_yolo_dataset(rebuild=args.rebuild, seed=args.seed)
    elif args.eval_only:
        evaluate_yolo(weights=args.weights, imgsz=args.imgsz, batch=args.batch, device=args.device, epochs=args.epochs, seed=args.seed)
    else:
        train_and_eval_yolo(
            epochs=10 if args.epochs is None else args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
            rebuild=args.rebuild, seed=args.seed, close_mosaic=args.close_mosaic, warmup_epochs=args.warmup_epochs, resume=args.resume,
        )
