"""Inference helpers shared by evaluate.py, live_benchmark.py and app.py."""
from __future__ import annotations
import collections
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
from models import build_model


def load_model(name: str = "final"):
    path = C.MODEL_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python train.py` first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(name)                       # random init, immediately overwritten by OUR trained weights
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class Predictor:
    def __init__(self, name: str = "final"):
        self.name = name
        self.model, self.ckpt = load_model(name)
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    @torch.no_grad()
    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(windows, dtype=torch.float32)
        out = []
        for i in range(0, len(x), 1024):
            out.append(torch.softmax(self.model(x[i:i + 1024]), dim=1))
        return torch.cat(out).numpy()

    def predict_labels(self, windows: np.ndarray) -> np.ndarray:
        return self.predict_proba(windows).argmax(1)


def prepare_dataframe(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate an uploaded CSV. Returns (N,10) float array and optional label indices."""
    df = df.copy()
    lower = {c.lower(): c for c in df.columns}
    for col in C.FEATURE_COLS + [C.LABEL_COL]:                 # case-insensitive column match
        if col not in df.columns and col.lower() in lower:
            df = df.rename(columns={lower[col.lower()]: col})
    missing = [c for c in C.ANGLE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV must contain the joint-angle columns {C.ANGLE_COLS}. Missing: {missing}")
    for c in C.GROUND_COLS:                                    # optional -> default 90 (upright reference)
        if c not in df.columns:
            df[c] = 90.0
    X = df[C.FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("CSV has non-numeric or missing values in angle columns.")
    y = None
    if C.LABEL_COL in df.columns:
        y = df[C.LABEL_COL].map(lambda s: C.CLASS_NAMES.index(D.canonical_label(s))).to_numpy()
    return X.to_numpy(dtype=np.float32), y


def sliding_windows(X: np.ndarray, stride: int = 5):
    if len(X) < C.WINDOW:
        raise ValueError(f"Need at least {C.WINDOW} frames, got {len(X)}.")
    starts = np.arange(0, len(X) - C.WINDOW + 1, stride)
    return np.stack([X[s:s + C.WINDOW] for s in starts]), starts


def count_reps(elbow: np.ndarray, low: float = C.REP_LOW_DEG, high: float = C.REP_HIGH_DEG,
               smooth: int = C.REP_SMOOTH) -> dict:
    """Rule-based pull-up repetition counter (hysteresis on the smoothed elbow angle).
    A rep = elbow flexes below `low` (chin over bar) then extends above `high` (dead hang).
    This is a heuristic - NOT a neural network and NOT validated against ground-truth rep counts."""
    e = pd.Series(elbow).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    state, top_idx, reps_end, min_in_rep = "hang", None, [], []
    cur_min, cur_top = 1e9, None
    for i, v in enumerate(e):
        if state == "hang" and v < low:
            state, cur_min, cur_top = "top", v, i
        elif state == "top":
            if v < cur_min:
                cur_min, cur_top = v, i
            if v > high:
                reps_end.append(i); top_idx = cur_top
                min_in_rep.append(cur_min); state = "hang"
    rep_frames = np.diff(reps_end) if len(reps_end) > 1 else np.array([])
    return dict(reps=len(reps_end), rep_end_frames=reps_end, smoothed=e,
                min_elbow_per_rep=min_in_rep,
                mean_rep_frames=float(rep_frames.mean()) if len(rep_frames) else None,
                mean_range_of_motion=float(np.mean(high - np.array(min_in_rep))) if min_in_rep else None)


class StreamingClassifier:
    """Causal frame-by-frame classifier: keep the last WINDOW frames in a ring buffer."""
    def __init__(self, predictor: Predictor, smooth: int = 15):
        self.p = predictor
        self.buf = collections.deque(maxlen=C.WINDOW)
        self.votes = collections.deque(maxlen=smooth)

    def reset(self):
        self.buf.clear(); self.votes.clear()

    def push(self, frame: np.ndarray):
        """frame: (10,) raw degrees. Returns (probs, raw_pred, smoothed_pred) or None while warming up."""
        self.buf.append(frame)
        if len(self.buf) < C.WINDOW:
            return None
        probs = self.p.predict_proba(np.asarray(self.buf, dtype=np.float32)[None])[0]
        raw = int(probs.argmax())
        self.votes.append(raw)
        smoothed = collections.Counter(self.votes).most_common(1)[0][0]
        return probs, raw, smoothed
