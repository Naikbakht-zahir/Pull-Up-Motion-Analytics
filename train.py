"""Train baseline, improved and final models FROM SCRATCH on the exercise-angle windows.

    python train.py                  # full run
    python train.py --models final   # one model only
    python train.py --quick          # 3-epoch smoke test
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # macOS: tolerate duplicate OpenMP runtimes
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402  (must be imported BEFORE numpy/pandas/sklearn/matplotlib on macOS)
import argparse, copy, json, time
import numpy as np
import torch
import torch.nn as nn
import config as C
import data as D
from models import build_model, count_params


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Raw-degree augmentation: sensor noise + per-window angle offset (body/camera variation)."""
    x = x.clone()
    noise = torch.randn_like(x[..., :5]) * C.AUG_NOISE_DEG
    offset = torch.randn(x.shape[0], 1, 5) * C.AUG_OFFSET_DEG
    x[..., :5] = (x[..., :5] + noise + offset).clamp(0.0, 180.0)
    return x


@torch.no_grad()
def evaluate_loss(model, X, y, criterion, bs=512):
    model.eval()
    tot_loss, correct = 0.0, 0
    for i in range(0, len(X), bs):
        out = model(X[i:i + bs])
        tot_loss += criterion(out, y[i:i + bs]).item() * len(out)
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return tot_loss / len(X), correct / len(X)


def train_one(name: str, sp, epochs_override: int | None = None, seed: int = C.SEED):
    cfg = C.TRAIN_CFG[name]
    set_seed(seed)
    w = sp["windows"]
    Xtr, ytr = torch.from_numpy(w["train"]["X"]), torch.from_numpy(w["train"]["y"])
    Xva, yva = torch.from_numpy(w["val"]["X"]), torch.from_numpy(w["val"]["y"])

    model = build_model(name)
    model.front.fit(Xtr)                                   # standardisation stats: TRAIN only
    n_epochs = epochs_override or cfg["epochs"]

    weights = None
    if cfg["class_weights"]:
        cnt = torch.bincount(ytr, minlength=C.N_CLASSES).float()
        weights = cnt.sum() / (C.N_CLASSES * cnt)
    train_crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"])
    eval_crit = nn.CrossEntropyLoss()                      # plain CE for comparable curves

    opt_cls = torch.optim.AdamW if cfg["optimizer"] == "AdamW" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
             if cfg["scheduler"] != "none" else None)

    hist = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], lr=[])
    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    t0 = time.time()
    print(f"\n=== {name}: {cfg['description']} | params={count_params(model):,} | epochs<={n_epochs}")
    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:
                continue                                    # BatchNorm needs >1 sample
            xb, yb = Xtr[idx], ytr[idx]
            if name == "final":
                xb = augment(xb)
            opt.zero_grad()
            loss = train_crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        tr_loss, tr_acc = evaluate_loss(model, Xtr, ytr, eval_crit)
        va_loss, va_acc = evaluate_loss(model, Xva, yva, eval_crit)
        if sched:
            sched.step(va_loss)
        for k, v in zip(hist, (tr_loss, va_loss, tr_acc, va_acc, opt.param_groups[0]["lr"])):
            hist[k].append(float(v))
        print(f"  ep {ep:02d} | train {tr_loss:.4f}/{tr_acc:.4f} | val {va_loss:.4f}/{va_acc:.4f}")
        if va_loss < best_val - 1e-4:
            best_val, best_epoch, bad = va_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if cfg["early_stopping"] and bad >= cfg["early_stopping"]:
                print(f"  early stop at epoch {ep} (best epoch {best_epoch})")
                break
    if cfg["early_stopping"] and best_state is not None:
        model.load_state_dict(best_state)                  # restore best-val weights
    else:
        best_epoch = len(hist["val_loss"])
    seconds = time.time() - t0

    C.MODEL_DIR.mkdir(exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), name=name, cfg=cfg,
                    class_names=C.CLASS_NAMES, window=C.WINDOW,
                    best_epoch=best_epoch, params=count_params(model),
                    train_seconds=seconds), C.MODEL_DIR / f"{name}.pt")
    C.OUT_DIR.mkdir(exist_ok=True)
    with open(C.OUT_DIR / f"history_{name}.json", "w") as f:
        json.dump(dict(history=hist, best_epoch=best_epoch, params=count_params(model),
                       train_seconds=seconds, epochs_run=len(hist["val_loss"])), f, indent=2)
    print(f"  saved models/{name}.pt  (best epoch {best_epoch}, {seconds:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["baseline", "improved", "final"],
                    choices=["baseline", "improved", "final"])
    ap.add_argument("--quick", action="store_true", help="3 epochs per model (smoke test)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    sp = D.get_splits()
    for m in args.models:
        train_one(m, sp, epochs_override=3 if args.quick else None, seed=args.seed)
    print("\nTraining finished. Next: python evaluate.py")


if __name__ == "__main__":
    main()
