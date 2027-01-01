# เทรนโมเดลตรวจจับ (Stage 1: YOLO26m) และจำแนกอุบัติเหตุ (Stage 2A/2B: 5-Fold Group CV + OOF Calibration)
import argparse, json, shutil
from pathlib import Path
import numpy as np, timm, torch, torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, models, transforms
from ultralytics import YOLO

SEED = 42
IMAGENET_NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
MODELS = {
    "shufflenet_v2": (IMAGENET_NORM, ("stage3.", "stage4.", "conv5.")),
    "efficientnet_b7": (IMAGENET_NORM, ("features.7.", "features.8.")),
    "nasnetalarge": (((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), ("cell_16", "cell_17", "last_linear", "head")),
}

def select_device(dev: str | None = None) -> str:
    return dev or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

def build_model(name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    if name == "shufflenet_v2":
        m = models.shufflenet_v2_x2_0(weights=models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, num_classes))
    elif name == "efficientnet_b7":
        m = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, num_classes))
    else:
        m = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=0.4)
    unfreeze = MODELS[name][1] + ("fc.", "classifier.")
    for k, p in m.named_parameters():
        p.requires_grad = k.startswith(unfreeze)
    return m

def get_transforms(name: str, is_train: bool) -> transforms.Compose:
    mean, std = MODELS[name][0]
    aug = [transforms.RandomAffine(5, translate=(0.05, 0.05), scale=(0.92, 1.08)), transforms.ColorJitter(0.25, 0.25, 0.20)] if is_train else []
    return transforms.Compose([transforms.Resize((224, 224)), *aug, transforms.ToTensor(), transforms.Normalize(mean, std)])

@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, dev: str, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for imgs, lbls in loader:
        ys.append(lbls.numpy())
        ps.append(torch.softmax(model(imgs.to(dev)) / temp, dim=1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps, axis=0)

def fit_one(name: str, ds, targets: np.ndarray, n_cls: int, epochs: int, batch_size: int, lr: float, dev: str, seed: int, val_loader: DataLoader | None = None):
    np.random.seed(seed)
    torch.manual_seed(seed)
    w = torch.tensor(len(targets) / (n_cls * np.maximum(np.bincount(targets, minlength=n_cls).astype(np.float32), 1.0)), dtype=torch.float32, device=dev)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=(len(ds) > batch_size and len(ds) % batch_size == 1), generator=torch.Generator().manual_seed(seed))
    model = build_model(name, n_cls, pretrained=True).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt, crit = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2), nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    sched, avg, best = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)), ("binary" if n_cls == 2 else "macro"), (-1.0, epochs, None)
    for ep in range(1, epochs + 1):
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters(recurse=False)):
                mod.eval()
        for imgs, lbls in loader:
            opt.zero_grad(set_to_none=True)
            crit(model(imgs.to(dev)), lbls.to(dev)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()
        if val_loader is not None:
            vy, vp = predict_loader(model, val_loader, dev)
            if (vf1 := float(f1_score(vy, vp.argmax(1), average=avg, zero_division=0))) > best[0]:
                best = (vf1, ep, vp)
    return model, best[1], best[2]

def train_yolo(epochs: int, batch_size: int, dev: str) -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    data_yaml = Path("data/yolo_dataset/data.yaml").resolve()
    YOLO("models/base/yolo26m.pt").train(data=str(data_yaml), epochs=epochs, imgsz=640, batch=batch_size, device=dev, workers=0 if dev in ("mps", "cpu") else 4, project=str(Path("results").resolve()), name="yolo_train", exist_ok=True, freeze=10, cos_lr=True, close_mosaic=2, warmup_epochs=1.0, fliplr=0.0, flipud=0.0, seed=SEED, deterministic=(dev != "mps"))
    shutil.copy2("results/yolo_train/weights/best.pt", best := Path("models/yolo26m_best.pt"))
    res = YOLO(str(best)).val(data=str(data_yaml), split="test", imgsz=640, batch=batch_size, device=dev, workers=0)
    print(f"YOLO26m Test -> P={res.box.mp:.4f} R={res.box.mr:.4f} mAP50={res.box.map50:.4f} mAP50-95={res.box.map:.4f}")

def train_classifier(name: str, dataset: str, folds: int, epochs: int, batch_size: int, lr: float, dev: str) -> None:
    is_mc = dataset == "multiclass"
    data_dir, out_dir = Path("data/cls_multiclass" if is_mc else "data/cls_dataset"), Path("models/multiclass" if is_mc else "models")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tf, ev_tf = get_transforms(name, True), get_transforms(name, False)
    tr_ds, va_ds = datasets.ImageFolder(data_dir / "train", tr_tf), datasets.ImageFolder(data_dir / "val", tr_tf)
    ev_tr, ev_va = datasets.ImageFolder(data_dir / "train", ev_tf), datasets.ImageFolder(data_dir / "val", ev_tf)
    classes, y_dev = list(tr_ds.classes), np.array(tr_ds.targets + va_ds.targets, dtype=np.int64)
    n_cls, avg = len(classes), ("binary" if len(classes) == 2 else "macro")
    meta = json.loads((data_dir / "split_summary.json").read_text(encoding="utf-8"))
    gmap = meta.get("sample_to_cluster") or meta.get("sample_to_vid") or {}
    groups = [gmap.get(Path(p).stem, Path(p).stem.rsplit("_", 1)[0]) for p, _ in tr_ds.samples + va_ds.samples]
    dev_tr, dev_ev = ConcatDataset([tr_ds, va_ds]), ConcatDataset([ev_tr, ev_va])
    oof, best_eps = np.zeros((len(y_dev), n_cls), dtype=np.float32), []
    for fi, (tri, vai) in enumerate(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED).split(y_dev, y_dev, groups)):
        m, bep, vp = fit_one(name, Subset(dev_tr, tri.tolist()), y_dev[tri], n_cls, epochs, batch_size, lr, dev, SEED + fi, DataLoader(Subset(dev_ev, vai.tolist()), batch_size=batch_size))
        oof[vai] = vp
        best_eps.append(bep)
        del m
        if dev in ("mps", "cuda"):
            getattr(torch, dev).empty_cache()
    logits = np.log(np.clip(oof, 1e-7, 1.0))
    res = minimize_scalar(lambda t: log_loss(y_dev, softmax(logits / t, axis=1), labels=list(range(n_cls))), bounds=(0.1, 10.0), method="bounded")
    temp = float(res.x) if res.success else 1.0
    p_acc = 1.0 - softmax(logits / temp, axis=1)[:, 0]
    thr = float(max(np.linspace(0.25, 0.85, 61), key=lambda t: f1_score(y_dev, (p_acc >= t).astype(int), zero_division=0))) if n_cls == 2 else None
    refit_ep = max(1, int(round(float(np.median(best_eps)))))
    model, _, _ = fit_one(name, dev_tr, y_dev, n_cls, refit_ep, batch_size, lr, dev, SEED)
    ckpt = out_dir / f"{name}_best.pt"
    torch.save({"model_name": name, "classes": classes, "temperature": temp, "best_threshold": thr, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, ckpt)
    ty, tp = predict_loader(model, DataLoader(datasets.ImageFolder(data_dir / "test", ev_tf), batch_size=batch_size), dev, temp)
    pred = ((1.0 - tp[:, 0]) >= thr).astype(int) if thr is not None else tp.argmax(1)
    print(f"[{dataset}] {name} (T*={temp:.3f}, thr={thr}, ep={refit_ep}) -> Test Acc={accuracy_score(ty, pred):.4f} | F1={f1_score(ty, pred, average=avg, zero_division=0):.4f} | saved={ckpt}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="เทรนโมเดลตรวจจับและจำแนกอุบัติเหตุ CCTV")
    ap.add_argument("--model", choices=["yolo26m", *MODELS], required=True)
    ap.add_argument("--dataset", choices=["multiclass", "binary"], default="multiclass")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = select_device(a.device)
    if a.model == "yolo26m":
        train_yolo(a.epochs or 10, a.batch_size or 8, dev)
    else:
        train_classifier(a.model, a.dataset, a.folds, a.epochs or 5, a.batch_size or 32, a.lr, dev)
