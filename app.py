"""Gradio web app for Pull-up Motion Analytics.

    python app.py        ->  http://127.0.0.1:7860

Runs locally only: no external API calls, no sharing link, no analytics.
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # macOS: tolerate duplicate OpenMP runtimes
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402  (must be imported BEFORE numpy/pandas/sklearn/matplotlib on macOS)
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix)

import config as C
import figures as F
from inference import Predictor, prepare_dataframe, sliding_windows, count_reps

EXPORT_DIR = C.OUT_DIR / "exports"
SAMPLE_DIR = C.OUT_DIR / "sample_inputs"
PREDICTORS: dict[str, Predictor] = {}


def get_predictor(name: str) -> Predictor:
    if name not in PREDICTORS:
        PREDICTORS[name] = Predictor(name)
    return PREDICTORS[name]


def sample_choices():
    return ["(none)"] + sorted(p.name for p in SAMPLE_DIR.glob("*.csv")) if SAMPLE_DIR.exists() else ["(none)"]


# ------------------------------------------------------------------ tab 1: sequence classification
def analyse_sequence(file, sample_name, fps):
    empty = ("", None, None, "", None, "", None, None)
    try:
        if file is not None:
            path = file if isinstance(file, str) else getattr(file, "name", str(file))
            df = pd.read_csv(path)
            src = Path(path).name
        elif sample_name and sample_name != "(none)":
            df = pd.read_csv(SAMPLE_DIR / sample_name)
            src = sample_name
        else:
            return ("Upload a CSV or pick a sample first.",) + empty[1:]
        X, y_true = prepare_dataframe(df)
        windows, starts = sliding_windows(X, stride=5)
    except Exception as e:                                       # show a friendly message instead of a stack trace
        return (f"**Input error:** {e}",) + empty[1:]

    fps = float(fps or C.DEFAULT_FPS)
    pred = get_predictor("final")
    t0 = time.perf_counter()
    probs = pred.predict_proba(windows)
    infer_ms = (time.perf_counter() - t0) * 1000
    labels = probs.argmax(1)
    conf = probs.max(1)
    overall = int(np.bincount(labels, minlength=C.N_CLASSES).argmax())
    share = np.bincount(labels, minlength=C.N_CLASSES) / len(labels)

    out = pd.DataFrame({
        "window": np.arange(len(starts)), "start_frame": starts, "end_frame": starts + C.WINDOW - 1,
        "start_time_s": np.round(starts / fps, 2),
        "predicted": [C.CLASS_NAMES[i] for i in labels], "confidence": np.round(conf, 4)})
    for i, n in enumerate(C.CLASS_NAMES):
        out[f"p_{n.replace(' ', '_')}"] = np.round(probs[:, i], 4)

    summary = [f"### Result for `{src}`",
               f"**Predicted exercise: {C.CLASS_NAMES[overall]}** "
               f"({share[overall]:.0%} of {len(labels)} windows; mean confidence {conf[labels == overall].mean():.1%})",
               "", "| Class | Share of windows |", "| --- | --- |"]
    summary += [f"| {n} | {s:.1%} |" for n, s in zip(C.CLASS_NAMES, share)]
    summary += ["", f"Frames: {len(X)} · windows: {len(labels)} · inference time: {infer_ms:.1f} ms total "
                    f"({infer_ms / len(labels):.3f} ms/window) · fps assumed for time axis: {fps:g}"]

    # timeline plot
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.scatter(starts / fps, labels, c=conf, cmap="viridis", s=18, vmin=0.3, vmax=1)
    if y_true is not None:
        wl = np.array([np.bincount(y_true[s:s + C.WINDOW], minlength=C.N_CLASSES).argmax() for s in starts])
        ax.step(starts / fps, wl, where="post", c="red", alpha=.5, lw=1, label="true label")
        ax.legend(fontsize=7)
    ax.set_yticks(range(C.N_CLASSES)); ax.set_yticklabels(C.CLASS_NAMES)
    ax.set(xlabel="Time (s)", title="Predicted exercise per window (colour = confidence)")
    fig.tight_layout()

    # metrics if a Label column was supplied
    metrics_md, cm_fig = "_No `Label` column in the CSV, so no accuracy metrics are shown._", None
    if y_true is not None:
        wl = np.array([np.bincount(y_true[s:s + C.WINDOW], minlength=C.N_CLASSES).argmax() for s in starts])
        p, r, f1, _ = precision_recall_fscore_support(wl, labels, average="macro", zero_division=0)
        metrics_md = (f"### Metrics on this file ({len(wl)} windows)\n"
                      f"Accuracy **{accuracy_score(wl, labels):.4f}** · macro Precision **{p:.4f}** · "
                      f"Recall **{r:.4f}** · F1 **{f1:.4f}**\n\n"
                      "_Caution: if this file came from the training chunks these numbers are optimistic. "
                      "Use `outputs/sample_inputs/` (test chunks) or your own recordings._")
        cm = confusion_matrix(wl, labels, labels=range(C.N_CLASSES))
        cm_fig, ax2 = plt.subplots(figsize=(5.2, 4.4))
        ax2.imshow(cm, cmap="Blues")
        ax2.set_xticks(range(C.N_CLASSES)); ax2.set_yticks(range(C.N_CLASSES))
        ax2.set_xticklabels(C.CLASS_NAMES, rotation=40, ha="right", fontsize=7)
        ax2.set_yticklabels(C.CLASS_NAMES, fontsize=7)
        for i in range(C.N_CLASSES):
            for j in range(C.N_CLASSES):
                ax2.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                         color="white" if cm[i, j] > cm.max() * .6 else "black")
        ax2.set(xlabel="Predicted", ylabel="True", title="Confusion matrix (this file)")
        cm_fig.tight_layout()

    # pull-up analytics
    rep_md, rep_fig = "_Pull-up analytics run only when the dominant prediction is **Pull Ups**._", None
    rep_result = None
    if C.CLASS_NAMES[overall] == "Pull Ups":
        pu = C.CLASS_NAMES.index("Pull Ups")
        mask = np.zeros(len(X), bool)
        for st, l in zip(starts, labels):
            if l == pu:
                mask[st:st + C.WINDOW] = True
        # count reps inside each contiguous run of frames the network labelled "Pull Ups"
        edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
        segs = list(zip(edges[::2], edges[1::2]))
        total, rep_frames_all, rom_all, shown = 0, [], [], None
        for a, b in segs:
            if b - a < C.WINDOW:
                continue
            r = count_reps(X[a:b, 1])
            total += r["reps"]
            if r["mean_rep_frames"]:
                rep_frames_all.append(r["mean_rep_frames"])
            if r["mean_range_of_motion"]:
                rom_all.append(r["mean_range_of_motion"])
            if shown is None or len(r["smoothed"]) > len(shown["smoothed"]):
                shown = r
        rep_result = dict(reps=total, mean_rep_frames=float(np.mean(rep_frames_all)) if rep_frames_all else None,
                          mean_range_of_motion=float(np.mean(rom_all)) if rom_all else None)
        if shown is not None:
            rep_fig = F.rep_plot(shown["smoothed"], shown["rep_end_frames"])
        tempo = (f"{rep_result['mean_rep_frames'] / fps:.2f} s/rep" if rep_result["mean_rep_frames"]
                 else "n/a (needs ≥2 reps)")
        rom = f"{rep_result['mean_range_of_motion']:.0f}°" if rep_result["mean_range_of_motion"] else "n/a"
        rep_md = (f"### Pull-up analytics (rule-based, not a neural network)\n"
                  f"- Repetitions detected: **{total}** (counted only on frames the network labelled Pull Ups; "
                  f"plot shows the longest segment)\n- Average tempo: **{tempo}**\n"
                  f"- Average elbow range of motion (from {C.REP_HIGH_DEG:.0f}° down to peak flexion): **{rom}**\n"
                  f"- Thresholds: top < {C.REP_LOW_DEG:.0f}°, hang > {C.REP_HIGH_DEG:.0f}° on the elbow angle "
                  f"(smoothed over {C.REP_SMOOTH} frames). The rep count is a heuristic and has not been checked "
                  f"against hand-counted ground truth.")

    # exports
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = EXPORT_DIR / f"predictions_{stamp}.csv"
    out.to_csv(csv_path, index=False)
    js_path = EXPORT_DIR / f"summary_{stamp}.json"
    json.dump(dict(source=src, frames=int(len(X)), windows=int(len(labels)), predicted=C.CLASS_NAMES[overall],
                   window_share={n: float(s) for n, s in zip(C.CLASS_NAMES, share)},
                   mean_confidence=float(conf.mean()), inference_ms_total=infer_ms, fps_assumed=fps,
                   pullup=rep_result), open(js_path, "w"), indent=2)
    return ("\n".join(summary), fig, out.head(200), metrics_md, cm_fig, rep_md, rep_fig,
            [str(csv_path), str(js_path)])


# ------------------------------------------------------------------ tab 2: quick tests
def single_frame_test(sh, el, hip, kn, an):
    row = np.array([[sh, el, hip, kn, an, 90, 90, 90, 90, 90]], np.float32)
    window = np.repeat(row[None], C.WINDOW, axis=0)            # single-frame models only read the last frame
    res = {}
    for name in ("baseline", "improved"):
        p = get_predictor(name).predict_proba(window)[0]
        res[name] = {n: float(v) for n, v in zip(C.CLASS_NAMES, p)}
    return res["baseline"], res["improved"]


def sample_window_test(class_name):
    d = np.load(C.OUT_DIR / "test_windows.npz")
    X, y = d["X"], d["y"]
    idx = np.flatnonzero(y == C.CLASS_NAMES.index(class_name))
    i = int(np.random.choice(idx))
    w = X[i:i + 1]
    outs = []
    for name in ("baseline", "improved", "final"):
        p = get_predictor(name).predict_proba(w)[0]
        outs.append({n: float(v) for n, v in zip(C.CLASS_NAMES, p)})
    fig, ax = plt.subplots(figsize=(6, 2.6))
    for k, n in enumerate(C.ANGLE_COLS):
        ax.plot(w[0, :, k], label=n.replace("_Angle", ""))
    ax.set(xlabel="Frame in window", ylabel="Degrees", title=f"Random held-out test window (true: {class_name})")
    ax.legend(fontsize=6, ncol=5); fig.tight_layout()
    return fig, outs[0], outs[1], outs[2]


# ------------------------------------------------------------------ tab 3: stored metrics
def load_report():
    res = C.OUT_DIR / "table_5_1_results.csv"
    table = pd.read_csv(res) if res.exists() else pd.DataFrame({"info": ["Run evaluate.py first"]})
    live = C.OUT_DIR / "live_benchmark.json"
    live_md = ("_Run `python live_benchmark.py` to populate._" if not live.exists() else
               "```json\n" + json.dumps({k: v for k, v in json.load(open(live)).items() if k != "hardware"}, indent=2) + "\n```")
    def img(n):
        p = C.OUT_DIR / n
        return str(p) if p.exists() else None
    return table, live_md, img("fig_5_2_confusion_matrix.png"), img("fig_5_1_learning_curves.png"), img("fig_4_1_architecture.png")


CSS = """
.gradio-container {max-width: 1250px !important; margin: auto !important;}
footer {display: none !important;}
#hero {background: linear-gradient(120deg, #ea580c 0%, #f59e0b 100%); border-radius: 16px;
       padding: 26px 32px; margin-bottom: 14px; color: #fff;}
#hero h1 {margin: 0 0 6px 0; font-size: 2rem; color: #fff;}
#hero p {margin: 0; font-size: 1.02rem; opacity: .95; color: #fff;}
.card {border: 1px solid #e5e7eb !important; border-radius: 14px !important; padding: 14px !important;
       background: #ffffff; box-shadow: 0 1px 3px rgba(0,0,0,.06);}
#analyse-btn {font-size: 1.05rem; font-weight: 600; border-radius: 12px; min-height: 48px;}
.hint {color: #6b7280; font-size: .9rem;}
button[role="tab"] {font-size: 1rem !important; font-weight: 600 !important;}
"""

HERO = """
<div id="hero">
  <h1>🏋️ Pull-up Motion Analytics</h1>
  <p>Recognise Jumping Jacks, Pull Ups, Push Ups, Russian Twists and Squats from body joint angles,
  and count pull-up repetitions.</p>
</div>
"""


def build_ui():
    blocks_kwargs = dict(title="Pull-up Motion Analytics", analytics_enabled=False)
    import inspect
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:      # Gradio 4 / 5
        blocks_kwargs["css"] = CSS
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(HERO)
        with gr.Tabs():
            # ---------------------------------------------------------- tab 1
            with gr.Tab("📊 Analyse a recording"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        with gr.Group(elem_classes="card"):
                            gr.Markdown("### 1 · Choose input")
                            f = gr.File(label="Upload CSV", file_types=[".csv"], height=170)
                            s = gr.Dropdown(sample_choices(), value="(none)", label="…or pick a held-out sample")
                            fps = gr.Number(value=C.DEFAULT_FPS, label="Recording frame rate (fps)",
                                            info="Only used to label the time axis.")
                            btn = gr.Button("Analyse", variant="primary", elem_id="analyse-btn")
                            gr.Markdown("Required columns: `Shoulder_Angle`, `Elbow_Angle`, `Hip_Angle`, "
                                        "`Knee_Angle`, `Ankle_Angle` (min. 60 rows). Optional: `*_Ground_Angle`, `Label`.",
                                        elem_classes="hint")
                        with gr.Group(elem_classes="card"):
                            gr.Markdown("### Export")
                            exports = gr.File(label="Download results (CSV + JSON)", file_count="multiple")
                    with gr.Column(scale=8):
                        with gr.Group(elem_classes="card"):
                            summ = gr.Markdown("### 2 · Results\n_Pick a sample or upload a CSV, then press **Analyse**._")
                            tl = gr.Plot(label="Timeline")
                with gr.Row(equal_height=False):
                    with gr.Column(elem_classes="card"):
                        met = gr.Markdown()
                        cmp_ = gr.Plot(label="Confusion matrix")
                    with gr.Column(elem_classes="card"):
                        rep = gr.Markdown()
                        repp = gr.Plot(label="Pull-up repetitions")
                with gr.Group(elem_classes="card"):
                    tbl = gr.Dataframe(label="Per-window predictions (first 200 rows; full table is in the CSV export)",
                                       wrap=True)
                btn.click(analyse_sequence, [f, s, fps], [summ, tl, tbl, met, cmp_, rep, repp, exports])

            # ---------------------------------------------------------- tab 2
            with gr.Tab("🧪 Quick tests"):
                with gr.Group(elem_classes="card"):
                    gr.Markdown("### Single pose\nSingle-frame models only (less accurate than the temporal model).")
                    with gr.Row():
                        sl = [gr.Slider(0, 180, value=v, label=f"{n} angle (°)") for n, v in
                              zip(["Shoulder", "Elbow", "Hip", "Knee", "Ankle"], [60, 120, 150, 150, 150])]
                    b2 = gr.Button("Predict pose", variant="primary")
                    with gr.Row():
                        o1 = gr.Label(label="Baseline MLP", num_top_classes=3)
                        o2 = gr.Label(label="Improved MLP", num_top_classes=3)
                    b2.click(single_frame_test, sl, [o1, o2])
                with gr.Group(elem_classes="card"):
                    gr.Markdown("### Random held-out test window\nCompare all three models on a 60-frame window.")
                    with gr.Row():
                        cls = gr.Dropdown(C.CLASS_NAMES, value="Pull Ups", label="True class to sample", scale=3)
                        b3 = gr.Button("Draw random window", variant="primary", scale=1)
                    pw = gr.Plot()
                    with gr.Row():
                        q1 = gr.Label(label="Baseline", num_top_classes=3)
                        q2 = gr.Label(label="Improved", num_top_classes=3)
                        q3 = gr.Label(label="Final (Conv1D + GRU)", num_top_classes=3)
                    b3.click(sample_window_test, cls, [pw, q1, q2, q3])

            # ---------------------------------------------------------- tab 3
            with gr.Tab("📈 Model report"):
                b4 = gr.Button("Load stored metrics", variant="primary")
                with gr.Group(elem_classes="card"):
                    rt = gr.Dataframe(label="Test-set results", wrap=True)
                    lv = gr.Markdown()
                with gr.Row():
                    i1 = gr.Image(label="Confusion matrix", elem_classes="card")
                    i2 = gr.Image(label="Learning curves", elem_classes="card")
                i3 = gr.Image(label="Architecture", elem_classes="card")
                b4.click(load_report, None, [rt, lv, i1, i2, i3])
    return demo


def launch():
    """Local-only launch. Works on Gradio 4/5 (show_api, css in Blocks) and Gradio 6 (footer_links, css in launch)."""
    import inspect
    params = inspect.signature(gr.Blocks.launch).parameters
    kwargs = dict(server_name="127.0.0.1", server_port=7860, share=False,
                  allowed_paths=[str(C.OUT_DIR)])
    if "show_api" in params:
        kwargs["show_api"] = False             # Gradio 4/5: hide the "Use via API" footer link
    if "footer_links" in params:
        kwargs["footer_links"] = []            # Gradio 6: no API / settings footer links
    if "css" in params:
        kwargs["css"] = CSS                    # Gradio 6 moved css to launch()
    C.OUT_DIR.mkdir(exist_ok=True)
    build_ui().launch(**kwargs)


if __name__ == "__main__":
    launch()