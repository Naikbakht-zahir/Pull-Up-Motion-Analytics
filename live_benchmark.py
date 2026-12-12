"""Simulated live deployment benchmark (Table 6.1).

The dataset contains joint angles, not video, so a 'live' run here means REPLAYING held-out test
chunks frame-by-frame through the exact causal pipeline used by the app: ring buffer -> scratch
model -> majority vote.  Latency / FPS are real measurements on the machine you run this on.

    python live_benchmark.py
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # macOS: tolerate duplicate OpenMP runtimes
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402  (must be imported BEFORE numpy/pandas/sklearn/matplotlib on macOS)
import json, platform, time
import numpy as np
import torch
import config as C
import data as D
from inference import Predictor, StreamingClassifier


def main():
    sp = D.get_splits()
    pred = Predictor("final")
    stream = StreamingClassifier(pred, smooth=15)
    lat, raw_ok, sm_ok, n_scored, frames_total = [], 0, 0, 0, 0
    warm = np.zeros((C.WINDOW, 10), np.float32)
    for _ in range(20):                                   # warm-up so first-call overhead isn't counted
        pred.predict_proba(warm[None])

    t_all = time.perf_counter()
    for cid, (cls, s, e) in enumerate(sp["chunks"]):
        if sp["assignment"][cid] != "test":
            continue
        stream.reset()                                    # each chunk = a separate live session
        for frame in sp["X"][s:e]:
            t0 = time.perf_counter()
            out = stream.push(frame)
            dt = time.perf_counter() - t0
            frames_total += 1
            if out is None:
                continue
            lat.append(dt * 1000)
            _, raw, smoothed = out
            n_scored += 1
            raw_ok += raw == cls
            sm_ok += smoothed == cls
    wall = time.perf_counter() - t_all

    lat = np.asarray(lat)
    res = dict(
        frames_streamed=frames_total, frames_scored=n_scored,
        warmup_frames_per_session=C.WINDOW - 1,
        inference_fps=round(frames_total / wall, 1),
        mean_latency_ms=round(float(lat.mean()), 3), p95_latency_ms=round(float(np.percentile(lat, 95)), 3),
        live_accuracy_raw=round(raw_ok / n_scored, 4), live_accuracy_smoothed=round(sm_ok / n_scored, 4),
        hardware=dict(cpu=platform.processor() or platform.machine(), system=platform.platform(),
                      python=platform.python_version(), torch=torch.__version__,
                      cuda=torch.cuda.is_available(), threads=torch.get_num_threads()),
        note="Replay of held-out test chunks through the causal streaming pipeline (not a camera run).")
    C.OUT_DIR.mkdir(exist_ok=True)
    json.dump(res, open(C.OUT_DIR / "live_benchmark.json", "w"), indent=2)
    md = ["| Measure | Value |", "| --- | --- |",
          f"| Inference speed (frames per second) | {res['inference_fps']} FPS (mean {res['mean_latency_ms']} ms, "
          f"p95 {res['p95_latency_ms']} ms per frame) |",
          f"| Live accuracy (observed) | {res['live_accuracy_raw']:.2%} raw / {res['live_accuracy_smoothed']:.2%} with majority-vote smoothing |",
          f"| Hardware used | {res['hardware']['cpu']}, {res['hardware']['threads']} threads, CUDA={res['hardware']['cuda']} |"]
    (C.OUT_DIR / "table_6_1_live.md").write_text("\n".join(md))
    print(json.dumps(res, indent=2)); print("\n".join(md))


if __name__ == "__main__":
    main()
