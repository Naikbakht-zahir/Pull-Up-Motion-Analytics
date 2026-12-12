"""Matplotlib figures for the report (architecture, pipeline, curves, confusion matrix, distribution)."""
from __future__ import annotations
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import config as C


def _box(ax, x, y, w, h, text, color="#dbeafe"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="#1e3a8a", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, x1, x2, y):
    ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", lw=1.3))


def _flow(path, labels, title, colors=None, width=2.1):
    fig, ax = plt.subplots(figsize=(1.9 * len(labels) + 1, 3.2))
    ax.set_xlim(0, len(labels) * (width + 0.5)); ax.set_ylim(0, 3); ax.axis("off")
    for i, t in enumerate(labels):
        x = i * (width + 0.5) + 0.2
        _box(ax, x, 0.8, width, 1.4, t, (colors or {}).get(i, "#dbeafe"))
        if i < len(labels) - 1:
            _arrow(ax, x + width + 0.02, x + width + 0.48, 1.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def architecture_diagram(path):
    labels = ["Input window\n60 × 10\n(angles + ground)", "Feature front-end\n+ velocity (60 × 15)\n+ standardise",
              "Conv1D(15→64,k5)\nBN + ReLU", "Conv1D(64→64,k5)\nBN + ReLU\n(+ residual)", "MaxPool(2)\n→ 30 × 64",
              "GRU(64→64)\nlast state ⊕ mean", "Dense 128→64\nReLU + Dropout 0.3", "Dense 64→5\nSoftmax"]
    _flow(path, labels, "Figure 4.1: Final model - Temporal Conv1D + GRU (random init, trained from scratch)",
          colors={0: "#fef9c3", 7: "#dcfce7"}, width=1.9)


def pipeline_diagram(path):
    labels = ["Joint-angle stream\n(CSV upload / replay /\npose angles)", "Ring buffer\n30 frames", "Scratch Temporal\nNet inference",
              "Majority vote\n(last 15 preds)", "Output: class,\nconfidence, pull-up\nrep count, CSV export"]
    _flow(path, labels, "Figure 6.1: Deployment pipeline", colors={0: "#fef9c3", 4: "#dcfce7"})


def curves(path, hist_json, name):
    h = json.load(open(hist_json))
    hist, best = h["history"], h["best_epoch"]
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, hist["train_loss"], label="Train"); ax[0].plot(ep, hist["val_loss"], label="Validation")
    ax[0].set(title=f"{name}: loss", xlabel="Epoch", ylabel="Cross-entropy"); ax[0].legend()
    ax[1].plot(ep, hist["train_acc"], label="Train"); ax[1].plot(ep, hist["val_acc"], label="Validation")
    ax[1].set(title=f"{name}: accuracy", xlabel="Epoch", ylabel="Accuracy"); ax[1].legend()
    for a in ax:
        a.axvline(best, ls="--", c="gray", lw=1); a.grid(alpha=.3)
    fig.suptitle(f"Figure 5.1: Training and validation curves ({name}; dashed = restored best epoch)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def confusion(path, cm, title="Figure 5.2: Confusion matrix (test set)"):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    for a, m, fmt, sub in ((ax[0], cm, "d", "counts"), (ax[1], norm, ".2f", "row-normalised (recall)")):
        im = a.imshow(m, cmap="Blues")
        a.set_xticks(range(C.N_CLASSES)); a.set_yticks(range(C.N_CLASSES))
        a.set_xticklabels(C.CLASS_NAMES, rotation=35, ha="right"); a.set_yticklabels(C.CLASS_NAMES)
        a.set(xlabel="Predicted", ylabel="True", title=sub)
        for i in range(C.N_CLASSES):
            for j in range(C.N_CLASSES):
                v = m[i, j]
                a.text(j, i, format(v, fmt), ha="center", va="center",
                       color="white" if v > m.max() * .6 else "black", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def class_distribution(path, counts: dict):
    fig, ax = plt.subplots(figsize=(7, 4))
    names, vals = list(counts), list(counts.values())
    bars = ax.bar(names, vals, color="#3b82f6")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Class distribution (frames)", ylabel="Frames"); plt.xticks(rotation=20)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def rep_plot(smoothed, rep_end_frames, path=None):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(smoothed, lw=1.2, label="Elbow angle (smoothed)")
    ax.axhline(C.REP_LOW_DEG, ls="--", c="r", lw=.8, label=f"top threshold {C.REP_LOW_DEG:.0f}°")
    ax.axhline(C.REP_HIGH_DEG, ls="--", c="g", lw=.8, label=f"hang threshold {C.REP_HIGH_DEG:.0f}°")
    for f in rep_end_frames:
        ax.axvline(f, c="gray", alpha=.3, lw=.8)
    ax.set(xlabel="Frame", ylabel="Degrees", title=f"Pull-up repetitions detected: {len(rep_end_frames)}")
    ax.legend(loc="upper right", fontsize=7); fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150); plt.close(fig)
    return fig
