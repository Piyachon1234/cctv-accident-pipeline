"""Unified Stage 1 + Stage 2 3-fold Cross-Model DML & Nested-CV Meta-Stacker trainer."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.common import STAGE2_CLASS_NAMES, load_jsonl
from src.models import (
    CropDataset,
    DualViewTeacherDataset,
    LogitAdjustedLoss,
    ModelEMA,
    TemperatureScaler,
    build_balanced_sampler,
    build_stage2_model,
    build_stage2_transforms,
    compute_ece,
    get_model_spec,
    seed_everything,
    select_device,
    set_frozen_batchnorm_eval,
    train_stage1_yolo,
    tune_per_class_thresholds,
)


def _clear_cache(dev: str) -> None:
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()


def _amp(dev: str, bf16: bool) -> Any:
    return torch.autocast(device_type=dev, dtype=torch.bfloat16) if (bf16 and dev in ("mps", "cuda")) else contextlib.nullcontext()


def probs_from_logits(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(float(temp), 0.1)  # z: ค่า logits หลังปรับสเกลด้วยอุณหภูมิ temp เพื่อ calibrate ความมั่นใจ
    e = np.exp(z - z.max(axis=1, keepdims=True))  # e: ค่า exp แบบเลื่อนแกนลบค่าสูงสุดเพื่อป้องกัน numerical overflow
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def compute_dml_kd_loss(
    student_logits: torch.Tensor, targets: torch.Tensor, crit: nn.Module,
    peer_logits: Optional[torch.Tensor] = None, teacher_logits: Optional[torch.Tensor] = None,
    alpha_dml: float = 0.25, alpha_kd: float = 0.20, temp: float = 3.0,
) -> torch.Tensor:
    loss = crit(student_logits, targets)  # loss: ค่า loss หลักเทียบกับเฉลยจริง (LogitAdjustedLoss)
    ls = F.log_softmax(student_logits / temp, dim=-1)  # ls: log-probability ที่ทำให้นุ่มลงด้วยอุณหภูมิ temp สำหรับ KL divergence
    if peer_logits is not None and alpha_dml > 0:  # เสริม Deep Mutual Learning: เรียนรู้แลกเปลี่ยนจากโมเดลเพื่อน (peer)
        loss = loss + alpha_dml * F.kl_div(ls, F.softmax(peer_logits.detach() / temp, dim=-1), reduction="batchmean") * (temp * temp)
    if teacher_logits is not None and alpha_kd > 0:  # เสริม Knowledge Distillation: กลั่นความรู้จากโมเดลครู (teacher)
        loss = loss + alpha_kd * F.kl_div(ls, F.softmax(teacher_logits.detach() / temp, dim=-1), reduction="batchmean") * (temp * temp)
    return loss


@torch.no_grad()
def evaluate_logits(model: nn.Module, loader: DataLoader, dev: str, bf16: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []  # zs: ลิสต์เก็บ raw logits ทุก batch, ys: ลิสต์เก็บคลาสเฉลยทุก batch
    for batch in loader:
        with _amp(dev, bf16):
            z = model(batch[0].to(dev))  # z: ผลลัพธ์ logits ของ batch ปัจจุบัน
        zs.append(z.float().cpu().numpy()); ys.append(batch[1].numpy())
    return np.concatenate(zs), np.concatenate(ys)


@torch.no_grad()
def predict_logits_from_ckpt(ckpt_path: str | Path, samples: Sequence[Tuple[str | Path, int]], dev: str, batch_size: int = 64, scale_temp: bool = True) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)  # ckpt: พจนานุกรม checkpoint (.pt) ที่โหลดขึ้นมาจากดิสก์
    name = str(ckpt["model_name"])  # name: ชื่อสถาปัตยกรรมโมเดลใน checkpoint
    m = build_stage2_model(name, len(STAGE2_CLASS_NAMES), pretrained=False)  # m: ออบเจ็กต์โมเดลพร้อมโหลดน้ำหนัก
    m.load_state_dict(ckpt["state_dict"]); m.to(dev).eval()
    loader = DataLoader(CropDataset(samples, build_stage2_transforms(name, False, bool(ckpt.get("vram_saving", True)))), batch_size=batch_size, shuffle=False)  # loader: ตัวดึงภาพชุดตัวอย่างเป็น batch
    z, _ = evaluate_logits(m, loader, dev, bf16=(dev in ("mps", "cuda")))  # z: raw logits ที่ทำนายได้ทั้งหมด
    return (z / max(float(ckpt.get("temperature", 1.0)), 0.1) if scale_temp else z).astype(np.float32)


def _score_and_update(cands: Sequence[Tuple[str, nn.Module]], loader: DataLoader, dev: str, bf16: bool, ep: int, best: Dict[str, Any]) -> Dict[str, float]:
    # ep_best/ep_m/ep_z/ep_y: เมตริก, โมเดล, logits และ labels ที่ดีที่สุดใน epoch นี้ (คัดระหว่าง raw กับ EMA)
    ep_best, ep_m, ep_z, ep_y = None, None, None, None
    for tag, mod in cands:  # tag: ป้ายชื่อ ("raw"/"ema"), mod: โมเดลที่จะประเมิน
        vl, vy = evaluate_logits(mod, loader, dev, bf16)  # vl/vy: validation logits และคลาสเฉลย
        preds = vl.argmax(1)  # preds: คลาสที่ทำนายได้สูงสุดต่อตัวอย่าง
        acc = float(np.mean(preds == vy))  # acc: ความแม่นยำรวม (Accuracy)
        mf1 = float(f1_score(vy, preds, labels=list(range(len(STAGE2_CLASS_NAMES))), average="macro", zero_division=0))  # mf1: คะแนน Macro-F1 เฉลี่ย 5 คลาส
        far = float(np.mean(preds[vy == 0] != 0)) if np.any(vy == 0) else 0.0  # far: อัตราแจ้งเตือนผิดพลาดบนคลาสจราจรปกติ
        # ms: สรุปเมตริกและคะแนนรวม (ถ่วง Macro-F1 + Accuracy และหักคะแนนหาก FAR เกิน 2.5%)
        ms = {"epoch": ep, "source": tag, "val_acc": round(acc, 5), "val_macro_f1": round(mf1, 5), "val_far": round(far, 5), "score": round(mf1 + 0.35 * acc - 0.15 * max(0.0, far - 0.025), 5)}
        if ep_best is None or ms["score"] > ep_best["score"]:
            ep_best, ep_m, ep_z, ep_y = ms, mod, vl, vy
    assert ep_best is not None and ep_m is not None
    if ep_best["score"] > best["score"]:
        best.update({"score": ep_best["score"], "metrics": dict(ep_best), "logits": ep_z, "labels": ep_y, "state": {k: v.detach().cpu().clone() for k, v in ep_m.state_dict().items()}})
    return ep_best


def _save_ckpt(path: Path, name: str, best: Dict[str, Any]) -> float:
    spec = get_model_spec(name)  # spec: สเปกขนาดภาพและค่า normalize ของโมเดล
    temp = TemperatureScaler().fit(torch.tensor(best["logits"], dtype=torch.float32), torch.tensor(best["labels"], dtype=torch.long))  # temp: ค่าอุณหภูมิ calibrate บน validation
    probs = probs_from_logits(best["logits"], temp)  # probs: ความน่าจะเป็นหลังปรับอุณหภูมิแล้ว ใช้หา ECE และ threshold
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": spec.name, "state_dict": best["state"], "class_names": list(STAGE2_CLASS_NAMES),
        "num_classes": len(STAGE2_CLASS_NAMES), "img_size": spec.vram_img_size, "vram_saving": True,
        "mean": list(spec.mean), "std": list(spec.std), "temperature": float(temp),
        "ece": compute_ece(probs, best["labels"]), "per_class_thresholds": tune_per_class_thresholds(probs, best["labels"], 0.015),
        "best_metrics": best["metrics"],
    }, path)
    return float(temp)


def load_stage2_pool_with_groups(
    data_dir: str | Path = "data/stage2_crops", prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl", splits: Sequence[str] = ("train", "val")
) -> Tuple[List[Tuple[str, int]], List[str]]:
    # cls_i: แผนที่ชื่อคลาส->ดัชนี 0-4, sp_set: เซต split ที่ต้องการ, samples: ลิสต์ (พาธ, คลาส), groups: ลิสต์ video_id สำหรับ GroupKFold
    cls_i, sp_set, samples, groups = {c: i for i, c in enumerate(STAGE2_CLASS_NAMES)}, set(splits), [], []
    for r in load_jsonl(prov_path):
        if r.get("split") in sp_set and r.get("class_name") in cls_i:
            cp = Path(str(r["crop_path"]))  # cp: พาธไฟล์ภาพ crop ของเรคคอร์ดนี้
            if not cp.exists():
                cp = Path(data_dir) / r["split"] / r["class_name"] / cp.name
            if cp.exists():
                samples.append((str(cp), cls_i[r["class_name"]])); groups.append(str(r.get("video_id", cp.stem)))
    if samples:
        return samples, groups
    for sp in splits:
        for ci, c in enumerate(STAGE2_CLASS_NAMES):
            for p in sorted((Path(data_dir) / sp / c).glob("*.jpg")) if (Path(data_dir) / sp / c).exists() else []:
                samples.append((str(p), ci)); groups.append(p.stem.rsplit("_c", 1)[0])
    return samples, groups


def _make_crit(labels: Sequence[int]) -> LogitAdjustedLoss:
    p = np.maximum(np.bincount(labels, minlength=len(STAGE2_CLASS_NAMES)).astype(np.float64), 1.0) ** 0.5  # p: สัดส่วนคลาสแบบถ่วงรากที่สองเพื่อลดความไม่สมดุล
    return LogitAdjustedLoss((p / p.sum()).tolist())


def _train_effnet_fold(fi: int, tr_s: List[Tuple[str, int]], va_s: List[Tuple[str, int]], ckpt_p: Path, dev: str, epochs: int, bs: int, seed: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    seed_everything(seed + fi * 31)
    y_tr = [y for _, y in tr_s]  # y_tr: รหัสคลาสเฉลยทั้งหมดในชุด train ของ fold นี้
    tr_l = DataLoader(CropDataset(tr_s, build_stage2_transforms("efficientnet_b7", True)), batch_size=bs, sampler=build_balanced_sampler(y_tr, len(STAGE2_CLASS_NAMES)))  # DataLoader ชุด train แบบถ่วงสมดุลคลาส
    va_l = DataLoader(CropDataset(va_s, build_stage2_transforms("efficientnet_b7", False)), batch_size=bs * 2)  # DataLoader ชุด validation
    m = build_stage2_model("efficientnet_b7", len(STAGE2_CLASS_NAMES), True).to(dev)  # m: โมเดลครู EfficientNet-B7
    ema, crit = ModelEMA(m), _make_crit(y_tr)  # ema: น้ำหนักเฉลี่ยเคลื่อนที่, crit: LogitAdjustedLoss
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3.5e-4, weight_decay=1.5e-2)  # opt: ตัวปรับน้ำหนัก AdamW เฉพาะชั้นที่ปลดล็อก
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)  # sch: ตัวปรับลด learning rate แบบ Cosine
    best: Dict[str, Any] = {"score": -1e9}  # best: กล่องเก็บน้ำหนักและผลประเมินที่ดีที่สุดของ fold
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter(); m.train(); set_frozen_batchnorm_eval(m)  # t0: เวลาเริ่มต้น epoch เพื่อจับเวลาการเทรน
        for x, y in tr_l:  # x/y: batch ภาพอินพุตและเฉลย
            opt.zero_grad(set_to_none=True)
            with _amp(dev, dev == "cuda"):
                loss = crit(m(x.to(dev)).float(), y.to(dev))  # loss: ค่าสูญเสียของ batch นี้
            loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step(); ema.update(m)
        sch.step()
        em = _score_and_update([("raw", m)] + ([("ema", ema.ema)] if ep >= 2 else []), va_l, dev, dev == "cuda", ep, best)  # em: ผลประเมิน validation ของ epoch นี้
        print(f"[EffNet F{fi} Ep {ep}/{epochs} {time.perf_counter()-t0:.0f}s] acc={em['val_acc']:.4f} mf1={em['val_macro_f1']:.4f}", flush=True)
    temp = _save_ckpt(ckpt_p, "efficientnet_b7", best)  # temp: ค่า temperature ที่บันทึกไปกับ checkpoint
    return best["logits"].astype(np.float32), {"fold": fi, "checkpoint": str(ckpt_p), "temperature": temp, **best["metrics"]}


def _train_dml_fold(fi: int, tr_s: List[Tuple[str, int]], va_s: List[Tuple[str, int]], eff_p: Path, shuf_p: Path, nas_p: Path, dev: str, dml_ep: int, pol_ep: int, bs: int, seed: int) -> Dict[str, Any]:
    seed_everything(seed + fi * 101)
    bf16, y_tr = dev in ("mps", "cuda"), [y for _, y in tr_s]  # bf16: ธงเปิด mixed precision bfloat16, y_tr: เฉลยชุด train
    eff_z = predict_logits_from_ckpt(eff_p, tr_s, dev, batch_size=64, scale_temp=True)  # eff_z: logits จากครู EfficientNet-B7 ใช้กลั่นความรู้ (KD)
    # tf_st/tf_se และ tf_nt/tf_ne: ชุดแปลงภาพ train/eval สำหรับ ShuffleNetV2 และ NASNet-A-Large
    tf_st, tf_se = build_stage2_transforms("shufflenet_v2_x2_0", True), build_stage2_transforms("shufflenet_v2_x2_0", False)
    tf_nt, tf_ne = build_stage2_transforms("nasnetalarge", True), build_stage2_transforms("nasnetalarge", False)
    crit = _make_crit(y_tr)
    dml_l = DataLoader(DualViewTeacherDataset(tr_s, tf_st, tf_nt, eff_z), batch_size=bs, sampler=build_balanced_sampler(y_tr, len(STAGE2_CLASS_NAMES)))  # DataLoader สองมุมมอง + teacher logits
    va_s_l, va_n_l = DataLoader(CropDataset(va_s, tf_se), batch_size=64), DataLoader(CropDataset(va_s, tf_ne), batch_size=32)  # DataLoader validation ของ ShuffleNet และ NASNet

    ms, mn = build_stage2_model("shufflenet_v2_x2_0", 5, True).to(dev), build_stage2_model("nasnetalarge", 5, True).to(dev)  # ms/mn: โมเดล ShuffleNetV2 และ NASNet-A-Large ที่เทรนคู่กันแบบ DML
    es, en = ModelEMA(ms), ModelEMA(mn)  # es/en: น้ำหนัก EMA ของ ShuffleNetV2 และ NASNet
    os_ = torch.optim.AdamW([p for p in ms.parameters() if p.requires_grad], lr=5e-4, weight_decay=1.5e-2)  # os_: optimizer ของ ShuffleNetV2
    on_ = torch.optim.AdamW([p for p in mn.parameters() if p.requires_grad], lr=3.5e-4, weight_decay=1.5e-2)  # on_: optimizer ของ NASNet
    ss, sn = torch.optim.lr_scheduler.CosineAnnealingLR(os_, max(1, dml_ep), 1e-5), torch.optim.lr_scheduler.CosineAnnealingLR(on_, max(1, dml_ep), 1e-5)  # ss/sn: ตัวปรับ lr ของทั้งสองโมเดล
    bs_box: Dict[str, Any] = {"score": -1e9}; bn_box: Dict[str, Any] = {"score": -1e9}  # bs_box/bn_box: กล่องเก็บผลและน้ำหนักดีสุดของ ShuffleNet และ NASNet

    for ep in range(1, dml_ep + 1):
        t0 = time.perf_counter(); ms.train(); mn.train(); set_frozen_batchnorm_eval(ms); set_frozen_batchnorm_eval(mn)
        for xs, xn, y, zt in dml_l:  # xs/xn: ภาพอินพุตของ ShuffleNet/NASNet, y: เฉลย, zt: logits ครู EffNet
            xs, xn, y, zt = xs.to(dev), xn.to(dev), y.to(dev), zt.to(dev)
            os_.zero_grad(set_to_none=True); on_.zero_grad(set_to_none=True)
            with _amp(dev, bf16):
                zs, zn = ms(xs), mn(xn)  # zs/zn: logits ที่ทำนายได้จาก ShuffleNet และ NASNet
            ls = compute_dml_kd_loss(zs.float(), y, crit, zn.float(), zt, 0.25, 0.20)  # ls: loss ของ ShuffleNet (เรียนจากเฉลย + NASNet + EffNet)
            ln = compute_dml_kd_loss(zn.float(), y, crit, zs.float(), zt, 0.25, 0.20)  # ln: loss ของ NASNet (เรียนจากเฉลย + ShuffleNet + EffNet)
            ls.backward(); ln.backward()
            torch.nn.utils.clip_grad_norm_([p for p in ms.parameters() if p.requires_grad], 1.0)
            torch.nn.utils.clip_grad_norm_([p for p in mn.parameters() if p.requires_grad], 1.0)
            os_.step(); on_.step(); es.update(ms); en.update(mn)
        ss.step(); sn.step()
        rs = _score_and_update([("raw", ms)] + ([("ema", es.ema)] if ep >= 2 else []), va_s_l, dev, bf16, ep, bs_box)  # rs: ผล validation ของ ShuffleNet
        rn = _score_and_update([("raw", mn)] + ([("ema", en.ema)] if ep >= 2 else []), va_n_l, dev, bf16, ep, bn_box)  # rn: ผล validation ของ NASNet
        print(f"[DML F{fi} Ep {ep}/{dml_ep} {time.perf_counter()-t0:.0f}s] Shuf={rs['val_macro_f1']:.4f} | NAS={rn['val_macro_f1']:.4f}", flush=True)

    nas_t = _save_ckpt(nas_p, "nasnetalarge", bn_box)  # nas_t: ค่า temperature ของ NASNet หลังบันทึก checkpoint
    del mn, en, on_; _clear_cache(dev)

    if pol_ep > 0:  # ช่วง Polish: ขัดเกลา ShuffleNetV2 เพิ่มด้วยครูคู่ (EffNet-B7 + NASNet)
        dual_z = (0.5 * eff_z + 0.5 * predict_logits_from_ckpt(nas_p, tr_s, dev, 32, True)).astype(np.float32)  # dual_z: ค่าเฉลี่ย logits ของครูทั้งสองตัว
        ms.load_state_dict(bs_box["state"]); ms.to(dev); es = ModelEMA(ms)
        op = torch.optim.AdamW([p for p in ms.parameters() if p.requires_grad], lr=2.2e-4, weight_decay=1.5e-2)  # op: optimizer ช่วง polish
        sp_ = torch.optim.lr_scheduler.CosineAnnealingLR(op, max(1, pol_ep), 1e-5)  # sp_: scheduler ช่วง polish
        pl = DataLoader(DualViewTeacherDataset(tr_s, tf_st, None, dual_z), batch_size=64, sampler=build_balanced_sampler(y_tr, len(STAGE2_CLASS_NAMES)))  # pl: DataLoader สำหรับช่วง polish
        for ep in range(1, pol_ep + 1):
            ms.train(); set_frozen_batchnorm_eval(ms)
            for xs, y, zd in pl:  # zd: dual-teacher logits ประจำ batch
                op.zero_grad(set_to_none=True)
                with _amp(dev, bf16):
                    zs = ms(xs.to(dev))
                compute_dml_kd_loss(zs.float(), y.to(dev), crit, None, zd.to(dev), 0.0, 0.40).backward()
                torch.nn.utils.clip_grad_norm_([p for p in ms.parameters() if p.requires_grad], 1.0)
                op.step(); es.update(ms)
            sp_.step(); _score_and_update([("raw", ms), ("ema", es.ema)], va_s_l, dev, bf16, dml_ep + ep, bs_box)

    shuf_t = _save_ckpt(shuf_p, "shufflenet_v2_x2_0", bs_box)  # shuf_t: ค่า temperature สุดท้ายของ ShuffleNetV2
    return {"shuf_logits": bs_box["logits"].astype(np.float32), "nas_logits": bn_box["logits"].astype(np.float32), "shuf_meta": {"fold": fi, "checkpoint": str(shuf_p), "temperature": shuf_t, **bs_box["metrics"]}, "nas_meta": {"fold": fi, "checkpoint": str(nas_p), "temperature": nas_t, **bn_box["metrics"]}}


# ---------------------------------------------------------------------------
# Strict Leakage-Free Nested-CV Meta-Stacker
# ---------------------------------------------------------------------------

def build_stacking_features(probs_list: Sequence[np.ndarray], logits_list: Sequence[np.ndarray]) -> np.ndarray:
    feats = []  # feats: ลิสต์บล็อกฟีเจอร์สำหรับ meta-learner (logits, probs, entropy, max-prob และผลต่างระหว่างโมเดล)
    for p, z in zip(probs_list, logits_list):
        ent = -np.sum(np.clip(p, 1e-7, 1.0) * np.log(np.clip(p, 1e-7, 1.0)), axis=1, keepdims=True)  # ent: ค่าความไม่แน่นอน (Shannon entropy) ของแต่ละโมเดล
        feats.extend([z, p, ent, p.max(1, keepdims=True)])
    feats.extend(probs_list[i] - probs_list[j] for i in range(len(probs_list)) for j in range(i + 1, len(probs_list)))
    return np.concatenate(feats, axis=1).astype(np.float64)


def fit_nested_cv_meta_stacker(raw_oof: Dict[str, np.ndarray], labels: np.ndarray, groups: Sequence[str], max_far: float = 0.02, seed: int = 42) -> Dict[str, Any]:
    names, k = list(raw_oof), len(raw_oof)  # names: รายชื่อโมเดลสมาชิก, k: จำนวนโมเดลสมาชิก (3)
    folds = list(StratifiedGroupKFold(n_splits=3).split(np.zeros(len(labels)), labels, groups))  # folds: การแบ่ง 3-fold แบบไม่ให้ video_id รั่วข้าม fold
    # ftemps: ค่า temperature ของแต่ละโมเดลที่ฟิตแยกบนชุด train ของแต่ละ nested fold เพื่อป้องกันการรั่วไหล
    ftemps = [{nm: TemperatureScaler().fit(torch.tensor(raw_oof[nm][tr], dtype=torch.float32), torch.tensor(labels[tr], dtype=torch.long)) for nm in names} for tr, _ in folds]

    def _score(probs: np.ndarray) -> Tuple[float, float, float, float]:
        pr = probs.argmax(1)  # pr: คลาสที่ทำนายได้
        acc, mf1 = float(np.mean(pr == labels)), float(f1_score(labels, pr, average="macro", zero_division=0))
        far = float(np.mean(pr[labels == 0] != 0)) if np.any(labels == 0) else 0.0
        return mf1 + 0.35 * acc - 0.25 * max(0.0, far - max_far), acc, mf1, far

    # best_sc/best_nm/best_cfg/best_oof: คะแนน, ชื่อวิธี, คอนฟิก และความน่าจะเป็น OOF ของ meta-learner ที่ดีที่สุด
    best_sc, best_nm, best_cfg, best_oof = -1e9, "convex_blend", {}, np.zeros((len(labels), len(STAGE2_CLASS_NAMES)))
    # grid: ชุดน้ำหนักถ่วง w สำหรับทดสอบ Convex Blend (เท่ากัน + โมเดลเดี่ยว + สุ่ม Dirichlet 80 ชุด)
    grid = [np.ones(k) / k] + [np.eye(k)[i] for i in range(k)] + list(np.random.default_rng(seed).dirichlet(np.ones(k), size=80))
    for w in grid:
        oof = np.zeros_like(best_oof)  # oof: ความน่าจะเป็นรวม out-of-fold ของชุดน้ำหนัก w
        for fi, (_, va) in enumerate(folds):
            ps = sum(w[i] * probs_from_logits(raw_oof[nm][va], ftemps[fi][nm]) for i, nm in enumerate(names))  # ps: ผลรวมความน่าจะเป็นถ่วงน้ำหนัก
            oof[va] = ps / np.maximum(ps.sum(1, keepdims=True), 1e-12)
        sc, acc, mf1, far = _score(oof)
        if sc > best_sc:
            best_sc, best_nm, best_oof, best_cfg = sc, "convex_blend", oof, {"type": "convex_blend", "weights": [round(float(v), 5) for v in w], "oof_acc": round(acc, 5), "oof_macro_f1": round(mf1, 5), "oof_far": round(far, 5)}

    for c_val in (0.05, 0.2, 1.0):  # c_val: ค่า regularization C ของ Logistic Regression ที่ทดลองเทียบกับ Convex Blend
        oof = np.zeros_like(best_oof)
        for fi, (tr, va) in enumerate(folds):
            Xtr = build_stacking_features([probs_from_logits(raw_oof[nm][tr], ftemps[fi][nm]) for nm in names], [raw_oof[nm][tr] / ftemps[fi][nm] for nm in names])  # ฟีเจอร์ train ของ meta-learner
            Xva = build_stacking_features([probs_from_logits(raw_oof[nm][va], ftemps[fi][nm]) for nm in names], [raw_oof[nm][va] / ftemps[fi][nm] for nm in names])  # ฟีเจอร์ val ของ meta-learner
            sc_ = StandardScaler().fit(Xtr)  # sc_: ตัวปรับสเกลมาตรฐานของฟีเจอร์ (ฟิตเฉพาะ train fold)
            oof[va] = LogisticRegression(C=c_val, max_iter=500).fit(sc_.transform(Xtr), labels[tr]).predict_proba(sc_.transform(Xva))
        sc, acc, mf1, far = _score(oof)
        if sc > best_sc:
            best_sc, best_nm, best_oof, best_cfg = sc, f"logreg_C{c_val}", oof, {"type": "logreg", "C": c_val, "oof_acc": round(acc, 5), "oof_macro_f1": round(mf1, 5), "oof_far": round(far, 5)}

    # full_t: ค่า temperature สุดท้ายของแต่ละโมเดล (ฟิตบน OOF เต็มชุดเพื่อนำไปใช้ตอน inference จริง)
    full_t = {nm: round(TemperatureScaler().fit(torch.tensor(raw_oof[nm], dtype=torch.float32), torch.tensor(labels, dtype=torch.long)), 5) for nm in names}
    if best_cfg["type"] == "logreg":
        X = build_stacking_features([probs_from_logits(raw_oof[nm], full_t[nm]) for nm in names], [raw_oof[nm] / full_t[nm] for nm in names])  # X: เมทริกซ์ฟีเจอร์เต็มชุด
        sc_ = StandardScaler().fit(X); clf = LogisticRegression(C=best_cfg["C"], max_iter=500).fit(sc_.transform(X), labels)  # clf: โมเดล Logistic Regression ฉบับสมบูรณ์
        best_cfg.update({"scaler_mean": sc_.mean_.tolist(), "scaler_scale": sc_.scale_.tolist(), "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist()})
    return {"winner_name": best_nm, "member_names": names, "member_temperatures": full_t, "winner_config": best_cfg, "per_class_thresholds": tune_per_class_thresholds(best_oof, labels, max_far)}


def apply_meta_stacker(meta: Dict[str, Any], raw_logits: Dict[str, np.ndarray]) -> np.ndarray:
    # names: รายชื่อโมเดลสมาชิก, temps: ค่า temperature ของแต่ละโมเดล, wcfg: คอนฟิกผู้ชนะจาก meta_stacker.json
    names, temps, wcfg = list(meta["member_names"]), meta["member_temperatures"], meta["winner_config"]
    ps = [probs_from_logits(raw_logits[nm], temps[nm]) for nm in names]  # ps: ความน่าจะเป็นหลัง calibrate ของแต่ละโมเดล
    if wcfg["type"] == "convex_blend":
        f = sum(w * p for w, p in zip(np.asarray(wcfg["weights"], float), ps))  # f: ผลรวมความน่าจะเป็นถ่วงน้ำหนัก
        return f / np.maximum(f.sum(1, keepdims=True), 1e-12)
    X = build_stacking_features(ps, [raw_logits[nm] / max(float(temps[nm]), 0.1) for nm in names])  # X: ฟีเจอร์ stacking ของอินพุตใหม่
    Xs = (X - np.asarray(wcfg["scaler_mean"])) / np.maximum(np.asarray(wcfg["scaler_scale"]), 1e-9)  # Xs: ฟีเจอร์หลัง standardize ด้วยค่าจากตอนเทรน
    return probs_from_logits(Xs @ np.asarray(wcfg["coef"]).T + np.asarray(wcfg["intercept"]), 1.0)


def train_stage2_cross_model(
    data_dir: str | Path = "data/stage2_crops", prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    models_dir: str | Path = "models/stage2", report_path: str | Path = "logs/stage2_training_report.json",
    effnet_epochs: int = 8, dml_epochs: int = 5, polish_epochs: int = 3, batch_size: int = 32,
    device: Optional[str] = None, seed: int = 42, resume: bool = False,
) -> Dict[str, Any]:
    t0, dev, m_dir = time.perf_counter(), select_device(device), Path(models_dir)  # t0: เวลาเริ่มเทรน, dev: อุปกรณ์, m_dir: โฟลเดอร์เก็บโมเดล Stage 2
    m_dir.mkdir(parents=True, exist_ok=True)
    samples, groups = load_stage2_pool_with_groups(data_dir, prov_path, ("train", "val"))  # ชุดภาพและ video_id จาก train+val (ไม่แตะ test)
    labels = np.array([y for _, y in samples], dtype=int)  # labels: อาเรย์เฉลยคลาสทั้งหมดใน pool
    # oof: อาเรย์เก็บ out-of-fold logits ของทั้ง 3 สถาปัตยกรรมเพื่อนำไปเทรน meta-stacker
    oof = {k: np.zeros((len(samples), len(STAGE2_CLASS_NAMES)), np.float32) for k in ("efficientnet_b7", "shufflenet_v2_dml", "nasnetalarge_dml")}
    ckpts: Dict[str, List[str]] = {k: [] for k in oof}  # ckpts: รายการพาธไฟล์ checkpoint (.pt) ทั้ง 3 fold ของแต่ละโมเดล
    fold_logs = []  # fold_logs: สรุปเมตริกของแต่ละ fold สำหรับบันทึกในรายงาน

    def _reload(p: Path, va: List[Tuple[str, int]], fi: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        z = predict_logits_from_ckpt(p, va, dev, 64, False); _clear_cache(dev)
        return z, {"fold": fi, "checkpoint": str(p), "temperature": float(ck.get("temperature", 1.0)), **(ck.get("best_metrics") or {})}

    for fi, (tr, va) in enumerate(StratifiedGroupKFold(n_splits=3).split(np.zeros(len(samples)), labels, groups)):  # fi: หมายเลข fold (0,1,2)
        tr_s, va_s = [samples[i] for i in tr], [samples[i] for i in va]  # tr_s/va_s: ตัวอย่าง train และ val ของ fold นี้
        # ep/sp/np_: พาธไฟล์ checkpoint ของ EfficientNet, ShuffleNet และ NASNet ประจำ fold
        ep, sp, np_ = m_dir / f"efficientnet_b7_fold{fi}.pt", m_dir / f"shufflenet_v2_dml_fold{fi}.pt", m_dir / f"nasnetalarge_dml_fold{fi}.pt"
        ez, em = _reload(ep, va_s, fi) if (resume and ep.exists()) else _train_effnet_fold(fi, tr_s, va_s, ep, dev, effnet_epochs, batch_size, seed)  # ez/em: OOF logits และสรุปของ EffNet
        _clear_cache(dev)
        if resume and sp.exists() and np_.exists():
            sz, sm = _reload(sp, va_s, fi); nz, nm = _reload(np_, va_s, fi)
            dres = {"shuf_logits": sz, "nas_logits": nz, "shuf_meta": sm, "nas_meta": nm}
        else:
            dres = _train_dml_fold(fi, tr_s, va_s, ep, sp, np_, dev, dml_epochs, polish_epochs, batch_size, seed); _clear_cache(dev)  # dres: ผล DML ของ ShuffleNet และ NASNet
        oof["efficientnet_b7"][va], oof["shufflenet_v2_dml"][va], oof["nasnetalarge_dml"][va] = ez, dres["shuf_logits"], dres["nas_logits"]
        ckpts["efficientnet_b7"].append(str(ep)); ckpts["shufflenet_v2_dml"].append(str(sp)); ckpts["nasnetalarge_dml"].append(str(np_))
        fold_logs.append({"fold": fi, "efficientnet_b7": em, "shufflenet_v2_dml": dres["shuf_meta"], "nasnetalarge_dml": dres["nas_meta"]})

    meta = fit_nested_cv_meta_stacker({k: oof[k] for k in ("shufflenet_v2_dml", "nasnetalarge_dml", "efficientnet_b7")}, labels, groups, 0.02, seed)  # meta: คอนฟิก meta-stacker ที่คัดเลือกแล้ว
    meta["member_checkpoints"] = ckpts
    (m_dir / "meta_stacker.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rep = {"device": dev, "elapsed_seconds": round(time.perf_counter() - t0, 1), "pool_size": len(samples), "meta_stacker_path": str(m_dir / "meta_stacker.json"), "folds": fold_logs}  # rep: รายงานสรุปการเทรน Stage 2
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Train Stage 1 YOLO26m and/or Stage 2 3-Arch Cross-Model.")  # p: ตัวแยกพารามิเตอร์ CLI
    p.add_argument("--stage1", action="store_true"); p.add_argument("--stage2", action="store_true")
    p.add_argument("--epochs", type=int, default=10); p.add_argument("--effnet-epochs", type=int, default=8)
    p.add_argument("--dml-epochs", type=int, default=5); p.add_argument("--polish-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32); p.add_argument("--device", default=None); p.add_argument("--resume", action="store_true")
    a = p.parse_args()  # a: ค่าตัวเลือกที่ผู้ใช้ส่งเข้ามา
    out = {}  # out: ผลลัพธ์สรุปการเทรน Stage 1 และ/หรือ Stage 2
    if a.stage1 or not a.stage2:
        out["stage1"] = train_stage1_yolo(epochs=a.epochs, device=a.device)
    if a.stage2 or not a.stage1:
        out["stage2"] = train_stage2_cross_model(effnet_epochs=a.effnet_epochs, dml_epochs=a.dml_epochs, polish_epochs=a.polish_epochs, batch_size=a.batch_size, device=a.device, resume=a.resume)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
