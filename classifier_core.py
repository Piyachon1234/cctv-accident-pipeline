# แกนกลางเทรนโมเดล Stage 2A/2B (5-Fold StratifiedGroupKFold + OOF Temperature Scaling + Refit)
import argparse, gc, importlib, json, random
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

SEED = 42
_MODS = {"shufflenet_v2": "train_shufflenet_v2", "efficientnet_b7": "train_efficientnet_b7", "nasnetalarge": "train_nasnet_a_large"}

def select_device(dev: str | None = None) -> str:
    return dev or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def build_model(name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    return importlib.import_module(_MODS[name]).build_model(num_classes=num_classes, pretrained=pretrained)

def get_transforms(name: str, is_train: bool) -> transforms.Compose:
    mean, std = importlib.import_module(_MODS[name]).NORM_STATS
    aug = [transforms.RandomAffine(5, translate=(0.05, 0.05), scale=(0.92, 1.08)), transforms.ColorJitter(0.25, 0.25, 0.20)] if is_train else []
    return transforms.Compose([transforms.Resize((224, 224)), *aug, transforms.ToTensor(), transforms.Normalize(mean, std)])

class SampleDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform):
        self.samples, self.transform = samples, transform
    def __len__(self) -> int:
        return len(self.samples)
    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        return self.transform(datasets.folder.default_loader(path)), label

@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, dev: str, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for imgs, lbls in loader:
        ys.append(lbls.numpy())
        ps.append(torch.softmax(model(imgs.to(dev)) / temp, dim=1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps, axis=0)

def fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> float:
    logits, labels = np.log(np.clip(probs, 1e-7, 1.0)), list(range(probs.shape[1]))
    res = minimize_scalar(lambda t: log_loss(y_true, softmax(logits / t, axis=1), labels=labels), bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0

def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    p_acc = 1.0 - probs[:, 0]
    return float(max(np.linspace(0.25, 0.85, 61), key=lambda t: f1_score(y_true, (p_acc >= t).astype(int), zero_division=0)))

def fit_one(name: str, ds: Dataset, targets: np.ndarray, n_cls: int, epochs: int, batch_size: int, lr: float, dev: str, seed: int, val_loader: DataLoader | None = None):
    seed_everything(seed)
    w = torch.tensor(len(targets) / (n_cls * np.maximum(np.bincount(targets, minlength=n_cls).astype(np.float32), 1.0)), dtype=torch.float32, device=dev)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=(len(ds) > batch_size and len(ds) % batch_size == 1), generator=torch.Generator().manual_seed(seed))
    model = build_model(name, num_classes=n_cls, pretrained=True).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt, crit = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2), nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    sched, best_f1, best_ep, best_probs = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)), -1.0, epochs, None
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
            if (vf1 := float(f1_score(vy, vp.argmax(1), average="binary" if n_cls == 2 else "macro", zero_division=0))) > best_f1:
                best_f1, best_ep, best_probs = vf1, ep, vp
    return model, {k: v.detach().cpu() for k, v in model.state_dict().items()}, best_ep, best_probs

def train_model(name: str, dataset: str = "multiclass", folds: int = 5, epochs: int = 5, batch_size: int = 32, lr: float = 3e-4, device: str | None = None) -> None:
    dev, data_dir = select_device(device), Path("data/cls_multiclass" if dataset == "multiclass" else "data/cls_dataset")
    (out_dir := Path("models/multiclass" if dataset == "multiclass" else "models")).mkdir(parents=True, exist_ok=True)
    tr, va, te = (datasets.ImageFolder(data_dir / s) for s in ("train", "val", "test"))
    classes, dev_samples = list(tr.classes), list(tr.samples) + list(va.samples)
    y_dev = np.array([y for _, y in dev_samples], dtype=np.int64)
    meta = json.loads((data_dir / "split_summary.json").read_text(encoding="utf-8"))
    gmap = meta.get("sample_to_cluster") or meta.get("sample_to_vid") or {}
    groups = [gmap.get(Path(p).stem, Path(p).stem.rsplit("_", 1)[0]) for p, _ in dev_samples]
    dev_tr, dev_ev = SampleDataset(dev_samples, get_transforms(name, True)), SampleDataset(dev_samples, get_transforms(name, False))
    oof, best_eps = np.zeros((len(dev_samples), len(classes)), dtype=np.float32), []
    for fi, (tri, vai) in enumerate(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED).split(y_dev, y_dev, groups)):
        m, _, bep, vp = fit_one(name, Subset(dev_tr, tri.tolist()), y_dev[tri], len(classes), epochs, batch_size, lr, dev, SEED + fi, DataLoader(Subset(dev_ev, vai.tolist()), batch_size=batch_size))
        oof[vai] = vp
        best_eps.append(bep)
        del m
        gc.collect()
        if dev in ("mps", "cuda"):
            getattr(torch, dev).empty_cache()
    temp = fit_temperature(y_dev, oof)
    thr = tune_threshold(y_dev, softmax(np.log(np.clip(oof, 1e-7, 1.0)) / temp, axis=1)) if len(classes) == 2 else None
    refit_ep = max(1, int(round(float(np.median(best_eps)))))
    model, state, _, _ = fit_one(name, dev_tr, y_dev, len(classes), refit_ep, batch_size, lr, dev, SEED)
    torch.save({"model_name": name, "classes": classes, "temperature": temp, "best_threshold": thr, "state_dict": state}, ckpt := out_dir / f"{name}_best.pt")
    ty, tp = predict_loader(model, DataLoader(SampleDataset(te.samples, get_transforms(name, False)), batch_size=batch_size), dev, temp)
    pred = ((1.0 - tp[:, 0]) >= thr).astype(int) if thr is not None else tp.argmax(1)
    print(f"[{dataset}] {name} (T*={temp:.3f}, thr={thr}, ep={refit_ep}) -> Test Acc={accuracy_score(ty, pred):.4f} | F1={f1_score(ty, pred, average='binary' if len(classes) == 2 else 'macro', zero_division=0):.4f} | saved={ckpt}")

def run_cli(default_model: str) -> None:
    ap = argparse.ArgumentParser(description=f"เทรนโมเดล {default_model}")
    ap.add_argument("--dataset", choices=["multiclass", "binary"], default="multiclass")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    train_model(default_model, a.dataset, a.folds, a.epochs, a.batch_size, a.lr, a.device)
