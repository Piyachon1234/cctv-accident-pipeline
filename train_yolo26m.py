# สคริปต์เตรียมข้อมูล เทรน และประเมินโมเดลตรวจจับอุบัติเหตุ YOLO26m (Stage 1 — 1 คลาส: accident)
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

from classifier_core import (
    DHASH_THRESHOLD, SEED, check_split_leakage, clear_cache, cluster_records,
    group_split_70_15_15, image_fingerprint, load_dedup_records, seed_everything, select_device, summary_verified,
)

RAW_DIR, YOLO_DIR = Path("data/raw"), Path("data/yolo_dataset")
BASE_WEIGHTS, BEST_WEIGHTS, RESULTS_DIR = Path("models/base/yolo26m.pt"), Path("models/yolo26m_best.pt"), Path("results")
RAW_SOURCES = ("bmd45_normal_cctv", "hf_cctv_accidents", "hf_hien_accidents")
VAL_CONF_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def prepare_yolo_dataset(rebuild: bool = False, seed: int = SEED) -> Path:
    # เตรียมชุดข้อมูล YOLO (คลาส 5 -> 0: accident, ภาพปกติ = ไฟล์ว่าง) พร้อม backfill manifest และตรวจ 0/0/0
    data_yaml, sf = YOLO_DIR / "data.yaml", YOLO_DIR / "split_summary.json"
    if not rebuild and data_yaml.exists() and summary_verified(sf):
        ex = json.loads(sf.read_text(encoding="utf-8"))
        if not all(k in ex for k in ("vid_to_split", "sample_to_split", "sample_to_vid")):
            raw_s2v = {
                it["sample_id"]: it.get("video_id", it["sample_id"])
                for s in RAW_SOURCES if (mf := RAW_DIR / s / "metadata.jsonl").is_file()
                for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip() for it in (json.loads(ln),)
            }
            s2sp, s2v, v2sp = {}, {}, {}
            for sp in ("train", "val", "test"):
                for p in sorted((YOLO_DIR / "images" / sp).glob("*.jpg")):
                    vid = raw_s2v.get(p.stem, p.stem)
                    if vid in v2sp and v2sp[vid] != sp:
                        raise RuntimeError(f"พบ video_id={vid} ซ้ำข้าม split ({v2sp[vid]} vs {sp})")
                    s2sp[p.stem], s2v[p.stem], v2sp[vid] = sp, vid, sp
            ex.update({"vid_to_split": v2sp, "sample_to_split": s2sp, "sample_to_vid": s2v})
            sf.write_text(json.dumps(ex, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"พบชุดข้อมูล YOLO ที่ผ่านตรวจ 0/0/0 แล้วที่ {YOLO_DIR} (ข้ามการเตรียมข้อมูล)")
        return data_yaml

    records, raw_n, dups = load_dedup_records([RAW_DIR / s / "metadata.jsonl" for s in RAW_SOURCES])
    if not records:
        raise FileNotFoundError(f"ไม่พบข้อมูลดิบสำหรับชุด YOLO ใน {RAW_DIR}")
    records, cstats = cluster_records(records, threshold=DHASH_THRESHOLD)
    split_map = group_split_70_15_15(records, seed=seed)

    counts, s2v, s2sp, v2sp = {}, {}, {}, {}
    for sp, items in split_map.items():
        for sub in ("images", "labels"):
            shutil.rmtree(YOLO_DIR / sub / sp, ignore_errors=True)
            (YOLO_DIR / sub / sp).mkdir(parents=True, exist_ok=True)
        acc = 0
        for it in items:
            sid, vid = it["sample_id"], it["video_id"]
            s2v[sid], s2sp[sid], v2sp[vid] = vid, sp, sp
            shutil.copy2(it["image_path"], YOLO_DIR / "images" / sp / f"{sid}.jpg")
            lns = it["label_path"].read_text(encoding="utf-8").splitlines() if (it["label_path"] and it["label_path"].exists()) else ()
            lines = ["0 " + " ".join(p[1:]) for ln in lns if len(p := ln.strip().split()) == 5 and int(float(p[0])) == 5]
            acc += bool(lines)
            (YOLO_DIR / "labels" / sp / f"{sid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[sp] = {"total": len(items), "accident_frames": acc, "normal_frames": len(items) - acc}

    disk = {sp: [(s2v.get(p.stem, p.stem), fp[0], fp[1]) for p in sorted((YOLO_DIR / "images" / sp).glob("*.jpg")) if (fp := image_fingerprint(p)) is not None] for sp in ("train", "val", "test")}
    post = check_split_leakage(disk, threshold=DHASH_THRESHOLD)
    if not post["zero_leakage_verified"]:
        raise RuntimeError(f"พบข้อมูลรั่วไหลข้ามชุดข้อมูล YOLO: {json.dumps(post, ensure_ascii=False)}")
    sf.write_text(json.dumps({
        "seed": seed, "counts": counts, "videos_per_split": {s: len({r["video_id"] for r in it}) for s, it in split_map.items()},
        "clusters_per_split": {s: len({r["cluster_id"] for r in it}) for s, it in split_map.items()},
        "leakage_audit": {"raw_records_loaded": raw_n, "md5_duplicates_removed": dups, **cstats, **post},
        "vid_to_split": v2sp, "sample_to_split": s2sp, "sample_to_vid": s2v,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    data_yaml.write_text(yaml.safe_dump({"path": str(YOLO_DIR.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "nc": 1, "names": {0: "accident"}}, sort_keys=False), encoding="utf-8")
    print(f"เตรียมชุดข้อมูล YOLO เสร็จสิ้น (0/0/0 Verified): {json.dumps(counts, ensure_ascii=False)}")
    return data_yaml


def evaluate_yolo(
    weights: Path | None = None, data_yaml: Path | None = None, imgsz: int = 640, batch: int = 8,
    device: str | None = None, epochs: int | None = None, seed: int = SEED, close_mosaic: int | None = None, warmup_epochs: float | None = None,
) -> dict:
    # จูน conf บนชุด Val เท่านั้นแล้วล็อกค่า best_val_conf ไปวัดผลบน Held-Out Test
    wpath = BEST_WEIGHTS if weights is None else Path(weights)
    if not wpath.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักโมเดล YOLO: {wpath}")
    seed_everything(seed)
    ypath, dev = data_yaml or prepare_yolo_dataset(rebuild=False, seed=seed), select_device(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mpath = RESULTS_DIR / "yolo_metrics.json"
    try:
        prev = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    except (json.JSONDecodeError, OSError):
        prev = {}

    def _eval_split(model: YOLO, split: str, name: str, locked_conf: float | None = None):
        try:
            res = model.val(data=str(ypath), split=split, imgsz=imgsz, batch=batch, device=dev, workers=0, project=str(RESULTS_DIR.resolve()), name=name, exist_ok=True, plots=False)
        finally:
            shutil.rmtree(RESULTS_DIR / name, ignore_errors=True)
        px, pc, rc = (np.asarray(getattr(res.box, k, []), dtype=np.float64) for k in ("px", "p_curve", "r_curve"))
        rmp, rmr = float(np.nan_to_num(res.box.mp)), float(np.nan_to_num(res.box.mr))
        at = lambda c: (
            (p := float(np.nan_to_num(np.interp(c, px, pc.mean(axis=0) if pc.ndim > 1 else pc))) if (px.size and pc.size) else rmp),
            (r := float(np.nan_to_num(np.interp(c, px, rc.mean(axis=0) if rc.ndim > 1 else rc))) if (px.size and rc.size) else rmr),
            2 * p * r / max(1e-9, p + r),
        )
        sweep, conf = None, locked_conf
        if conf is None:
            sweep, conf, bf1 = [], 0.40, -1.0
            for c in VAL_CONF_GRID:
                vp, vr, vf1 = at(c)
                sweep.append({"conf": round(c, 2), "precision": round(vp, 4), "recall": round(vr, 4), "f1": round(vf1, 4)})
                if vf1 > bf1 + 1e-12:
                    bf1, conf = vf1, c
        p, r, f1 = at(conf)
        ms = float((getattr(res, "speed", {}) or {}).get("inference", 0.0))
        ms = ms if math.isfinite(ms) and ms > 0 else 0.0
        out = {
            "best_val_conf": round(conf, 2), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "map50": round(float(np.nan_to_num(res.box.map50)), 4), "map50_95": round(float(np.nan_to_num(res.box.map)), 4),
            "inference_ms": round(ms, 2), "fps": round(1000.0 / ms, 1) if ms > 0 else 0.0, **({"conf_sweep": sweep} if sweep is not None else {}),
        }
        return out, conf, (rmp, rmr)

    best_model = YOLO(str(wpath))
    try:
        val_m, best_conf, _ = _eval_split(best_model, "val", "yolo_val_eval")
        test_m, _, (rmp, rmr) = _eval_split(best_model, "test", "yolo_test", locked_conf=best_conf)
        sf = ypath.parent / "split_summary.json"
        rcm, rwu = (close_mosaic if close_mosaic is not None else prev.get("close_mosaic")), (warmup_epochs if warmup_epochs is not None else prev.get("warmup_epochs"))
        metrics = {
            "weights": str(wpath), "device": dev, "epochs": epochs if epochs is not None else prev.get("epochs"), "seed": seed, "imgsz": imgsz, "batch": batch,
            **({"close_mosaic": rcm} if rcm is not None else {}), **({"warmup_epochs": rwu} if rwu is not None else {}), **test_m,
            "test_max_f1_reference": {"precision": round(rmp, 4), "recall": round(rmr, 4), "f1": round(2 * rmp * rmr / max(1e-9, rmp + rmr), 4)},
            "val_metrics": val_m, "leakage_audit": json.loads(sf.read_text(encoding="utf-8")).get("leakage_audit", {}) if sf.is_file() else {},
        }
    finally:
        del best_model
        clear_cache(dev)
    mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ผลทดสอบ YOLO26m บนชุด Test:", json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def train_and_eval_yolo(
    epochs: int = 10, imgsz: int = 640, batch: int = 8, device: str | None = None, rebuild: bool = False,
    seed: int = SEED, close_mosaic: int = 2, warmup_epochs: float = 1.0, resume: bool = False,
) -> dict:
    # เทรน YOLO26m (freeze=10, LHT zero-flip, cos_lr, close_mosaic) คัดลอก best.pt แล้วประเมิน Val/Test
    if epochs < 1 or batch < 1 or imgsz < 32 or close_mosaic < 0 or not math.isfinite(warmup_epochs) or warmup_epochs < 0.0:
        raise ValueError("พารามิเตอร์ epochs/batch/imgsz/close_mosaic/warmup_epochs ไม่ถูกต้อง")
    seed_everything(seed)
    data_yaml, dev = prepare_yolo_dataset(rebuild=rebuild, seed=seed), select_device(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    run_dir, last_ckpt = RESULTS_DIR / "yolo_train", RESULTS_DIR / "yolo_train" / "weights" / "last.pt"
    src_init = last_ckpt if resume else BASE_WEIGHTS
    if not src_init.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักตั้งต้น/resume: {src_init}")
    if not resume:
        shutil.rmtree(run_dir, ignore_errors=True)
    trainer = YOLO(str(src_init))
    try:
        if resume:
            trainer.train(resume=True, device=dev)
        else:
            trainer.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=dev, workers=0 if dev in ("mps", "cpu") else 4, project=str(RESULTS_DIR.resolve()), name="yolo_train", exist_ok=True, freeze=10, cos_lr=True, close_mosaic=close_mosaic, warmup_epochs=warmup_epochs, fliplr=0.0, flipud=0.0, seed=seed, deterministic=(dev != "mps"), plots=True)
    finally:
        del trainer
        clear_cache(dev)
    src = (run_dir / "weights" / "best.pt") if (run_dir / "weights" / "best.pt").exists() else last_ckpt
    if not src.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์น้ำหนักหลังเทรนที่ {run_dir / 'weights'}")
    shutil.copy2(src, BEST_WEIGHTS)
    return evaluate_yolo(BEST_WEIGHTS, data_yaml, imgsz, batch, dev, epochs, seed, close_mosaic, warmup_epochs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="เทรนและทดสอบโมเดลตรวจจับอุบัติเหตุ YOLO26m")
    for fl, kw in (
        ("--epochs", dict(type=int, default=None)), ("--close-mosaic", dict(type=int, default=2)), ("--warmup-epochs", dict(type=float, default=1.0)),
        ("--imgsz", dict(type=int, default=640)), ("--batch", dict(type=int, default=8)), ("--device", dict(default=None)),
        ("--weights", dict(type=Path, default=None)), ("--seed", dict(type=int, default=SEED)), ("--prepare-only", dict(action="store_true")),
        ("--eval-only", dict(action="store_true")), ("--rebuild", dict(action="store_true")), ("--resume", dict(action="store_true")),
    ):
        p.add_argument(fl, **kw)
    args = p.parse_args()
    if args.prepare_only:
        seed_everything(args.seed)
        prepare_yolo_dataset(rebuild=args.rebuild, seed=args.seed)
    elif args.eval_only:
        evaluate_yolo(args.weights, imgsz=args.imgsz, batch=args.batch, device=args.device, epochs=args.epochs, seed=args.seed)
    else:
        train_and_eval_yolo(10 if args.epochs is None else args.epochs, args.imgsz, args.batch, args.device, args.rebuild, args.seed, args.close_mosaic, args.warmup_epochs, args.resume)
