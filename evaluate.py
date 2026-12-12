"""Evaluate all trained models on the held-out TEST split and generate every table/figure
needed for the report.  Run after train.py:   python evaluate.py
Everything lands in outputs/ ; outputs/report_numbers.md maps results to template sections."""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # macOS: tolerate duplicate OpenMP runtimes
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402  (must be imported BEFORE numpy/pandas/sklearn/matplotlib on macOS)
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
import config as C
import data as D
import figures as F
from inference import Predictor
from models import build_model, count_params

MODELS = ["baseline", "improved", "final"]
PRETTY = {"baseline": "Baseline (1-hidden-layer MLP, single frame)",
          "improved": "Improved model (3-layer MLP + BN + Dropout)",
          "final": "Final model (Conv1D + GRU, 60-frame window)"}


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    return dict(Accuracy=accuracy_score(y, p), Precision=pr, Recall=rc, F1=f1,
                Precision_w=pw, Recall_w=rw, F1_w=fw)


def md_table(df: pd.DataFrame, floatfmt=4) -> str:
    return df.to_markdown(index=False, floatfmt=f".{floatfmt}f")


def main():
    C.OUT_DIR.mkdir(exist_ok=True)
    sp = D.get_splits()
    w = sp["windows"]
    Xte, yte = w["test"]["X"], w["test"]["y"]
    md = ["# Numbers for the ANN project report (auto-generated)\n"]

    # ---------------- Section 3: dataset ----------------
    summ = D.dataset_summary(sp["df"])
    json.dump(summ, open(C.OUT_DIR / "dataset_summary.json", "w"), indent=2)
    dist = pd.DataFrame({"Class": C.CLASS_NAMES,
                         "Number of Samples": [summ["class_counts"][c] for c in C.CLASS_NAMES],
                         "Percentage (%)": [summ["class_percent"][c] for c in C.CLASS_NAMES]})
    dist.loc[len(dist)] = ["Total", int(dist["Number of Samples"].sum()), 100.0]
    dist.to_csv(C.OUT_DIR / "table_3_1_class_distribution.csv", index=False)
    F.class_distribution(C.OUT_DIR / "fig_class_distribution.png", summ["class_counts"])
    win_tbl, frame_tbl = D.split_tables(sp)
    win_tbl.to_csv(C.OUT_DIR / "table_split_windows.csv", index=False)
    frame_tbl.to_csv(C.OUT_DIR / "table_split_frames.csv", index=False)
    md += ["## 3.2 Data description",
           f"- Rows (frames): **{summ['n_rows']:,}**, columns: {summ['n_columns']}, classes: {summ['n_classes']}, "
           f"missing values: {summ['missing_values']}, duplicate rows: {summ['duplicate_rows']}, "
           f"`Side` values: {summ['side_values']}",
           f"- Raw columns: {', '.join(summ['columns'])}", "", "### Table 3.1", md_table(dist, 2), "",
           "## 3.4 Data split",
           f"- Chunk-based, stratified-per-class split: contiguous chunks of ~{C.CHUNK_LEN} frames are assigned to "
           f"train/val/test ({C.SPLIT}); windows of {C.WINDOW} frames (stride {C.STRIDE}) never cross a chunk border.",
           f"- Seed = {C.SEED}", "", md_table(frame_tbl, 2), "", md_table(win_tbl, 0), ""]

    # ---------------- Section 4: architecture & configuration ----------------
    F.architecture_diagram(C.OUT_DIR / "fig_4_1_architecture.png")
    F.pipeline_diagram(C.OUT_DIR / "fig_6_1_pipeline.png")
    arch_txt = []
    for n in MODELS:
        m = build_model(n)
        arch_txt.append(f"===== {n}: {PRETTY[n]} | trainable parameters: {count_params(m):,} =====\n{m}\n")
    (C.OUT_DIR / "architecture_summary.txt").write_text("\n".join(arch_txt), encoding="utf-8")
    cfg_rows = []
    for k in ["description", "input", "loss", "optimizer", "lr", "weight_decay", "batch_size", "epochs",
              "dropout", "batch_norm", "label_smoothing", "class_weights", "early_stopping", "scheduler", "augmentation"]:
        cfg_rows.append([k] + [str(C.TRAIN_CFG[n][k]) for n in MODELS])
    cfg_df = pd.DataFrame(cfg_rows, columns=["Hyperparameter"] + MODELS)
    cfg_df.to_csv(C.OUT_DIR / "table_4_1_training_config.csv", index=False)
    md += ["## 4.1 Model architecture", "See `fig_4_1_architecture.png` and `architecture_summary.txt`.",
           "", "## 4.2 Training configuration (Table 4.1)", md_table(cfg_df), ""]

    # ---------------- Section 5: results ----------------
    rows, cms, preds = [], {}, {}
    for n in MODELS:
        pr = Predictor(n)
        p = pr.predict_labels(Xte)
        preds[n] = p
        m = metrics(yte, p)
        hist = json.load(open(C.OUT_DIR / f"history_{n}.json"))
        rows.append({"Model / Experiment": PRETTY[n], **{k: m[k] for k in ("Accuracy", "Precision", "Recall", "F1")},
                     "Params": hist["params"], "Best epoch": hist["best_epoch"],
                     "Train time (s)": round(hist["train_seconds"], 1)})
        cms[n] = confusion_matrix(yte, p, labels=range(C.N_CLASSES))
        F.curves(C.OUT_DIR / f"fig_5_1_curves_{n}.png", C.OUT_DIR / f"history_{n}.json", n)
        F.confusion(C.OUT_DIR / f"fig_5_2_confusion_{n}.png", cms[n],
                    title=f"Confusion matrix on test set - {n}")
    res = pd.DataFrame(rows)
    res.to_csv(C.OUT_DIR / "table_5_1_results.csv", index=False)
    md += ["## 5.1 Metrics", "Macro-averaged precision/recall/F1 over the 5 classes (classes are imbalanced: "
           "Push Ups is the largest, Russian Twists the smallest), plus accuracy.", "",
           "## 5.2 Results (Table 5.1, test set, "
           f"{len(yte)} windows)", md_table(res), ""]

    # final-model details
    pf = preds["final"]
    rep = classification_report(yte, pf, target_names=C.CLASS_NAMES, digits=4, zero_division=0)
    (C.OUT_DIR / "classification_report_final.txt").write_text(rep)
    F.confusion(C.OUT_DIR / "fig_5_2_confusion_matrix.png", cms["final"])
    F.curves(C.OUT_DIR / "fig_5_1_learning_curves.png", C.OUT_DIR / "history_final.json", "final")
    md += ["### Per-class report (final model)", "```", rep, "```", ""]

    h = json.load(open(C.OUT_DIR / "history_final.json"))
    hh, be = h["history"], h["best_epoch"] - 1
    gap = hh["train_acc"][be] - hh["val_acc"][be]
    md += ["## 5.3 Learning-curve diagnosis (final model, auto-computed)",
           f"- Best epoch {h['best_epoch']} of {h['epochs_run']} run; at that epoch train acc = {hh['train_acc'][be]:.4f}, "
           f"val acc = {hh['val_acc'][be]:.4f}, gap = {gap:.4f}.",
           f"- Last epoch: train acc = {hh['train_acc'][-1]:.4f}, val acc = {hh['val_acc'][-1]:.4f}, "
           f"train loss = {hh['train_loss'][-1]:.4f}, val loss = {hh['val_loss'][-1]:.4f}.",
           "- Rule of thumb used: train-val accuracy gap > 0.05 or val loss rising while train loss falls = overfitting; "
           "both curves low and flat = underfitting.", ""]

    cm = cms["final"].copy()
    off = [(cm[i, j], C.CLASS_NAMES[i], C.CLASS_NAMES[j]) for i in range(C.N_CLASSES)
           for j in range(C.N_CLASSES) if i != j and cm[i, j] > 0]
    off.sort(reverse=True)
    md += ["## 5.4 Error analysis (final model)", "Most frequent confusions (count, true -> predicted):"]
    md += [f"- {c} windows: **{t}** -> **{p}** ({100 * c / cm[C.CLASS_NAMES.index(t)].sum():.1f}% of true {t})"
           for c, t, p in off[:5]] or ["- no errors"]
    md.append("")

    # ---------------- demo assets for the app ----------------
    sdir = C.OUT_DIR / "sample_inputs"
    sdir.mkdir(exist_ok=True)
    mixed, seen = [], set()
    for cid, (cls, s, e) in enumerate(sp["chunks"]):
        if sp["assignment"][cid] == "test" and cls not in seen:
            seen.add(cls)
            part = sp["df"].iloc[s:e].reset_index(drop=True)
            part.to_csv(sdir / f"sample_{C.CLASS_NAMES[cls].replace(' ', '_').lower()}.csv", index=False)
            mixed.append(part)
    pd.concat(mixed).to_csv(sdir / "sample_mixed_all_classes.csv", index=False)
    np.savez_compressed(C.OUT_DIR / "test_windows.npz", X=Xte, y=yte)

    (C.OUT_DIR / "report_numbers.md").write_text("\n".join(md), encoding="utf-8")
    print(res.to_string(index=False))
    print("\nFinal model per-class report:\n", rep)
    print("Top confusions:", off[:5])
    print(f"\nAll outputs written to {C.OUT_DIR}/  (see report_numbers.md)")


if __name__ == "__main__":
    main()
