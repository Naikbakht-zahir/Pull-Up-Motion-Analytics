"""Dataset loading, summary, leakage-safe chunked split and windowing."""
from __future__ import annotations
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import config as C


# ------------------------------------------------------------------ loading
def locate_dataset() -> Path:
    """Find exercise_angles.csv in data/, project root, or inside archive.zip."""
    for p in (C.DATA_DIR / C.CSV_NAME, C.ROOT / C.CSV_NAME):
        if p.exists():
            return p
    for z in (C.ROOT / "archive.zip", C.DATA_DIR / "archive.zip"):
        if z.exists():
            C.DATA_DIR.mkdir(exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                zf.extract(C.CSV_NAME, C.DATA_DIR)
            return C.DATA_DIR / C.CSV_NAME
    raise FileNotFoundError(
        f"Could not find {C.CSV_NAME}. Put it in {C.DATA_DIR}/ or put archive.zip in {C.ROOT}/")


def canonical_label(s: str) -> str:
    key = str(s).strip().lower()
    if key not in C.LABEL_ALIASES:
        raise ValueError(f"Unknown label '{s}'. Known: {sorted(set(C.LABEL_ALIASES.values()))}")
    return C.LABEL_ALIASES[key]


def load_dataframe(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or locate_dataset())
    missing = [c for c in C.FEATURE_COLS + [C.LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df[C.LABEL_COL] = df[C.LABEL_COL].map(canonical_label)
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    counts = df[C.LABEL_COL].value_counts().reindex(C.CLASS_NAMES)
    return dict(
        n_rows=int(len(df)), n_columns=int(df.shape[1]),
        columns=list(df.columns),
        n_classes=int(counts.shape[0]),
        missing_values=int(df.isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        side_values=sorted(df["Side"].unique().tolist()) if "Side" in df else [],
        class_counts={k: int(v) for k, v in counts.items()},
        class_percent={k: round(100 * v / len(df), 2) for k, v in counts.items()},
        angle_stats=df[C.FEATURE_COLS].describe().T.round(3).to_dict(orient="index"),
    )


# ------------------------------------------------------------------ chunking / split
def make_chunks(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Cut every contiguous same-label run into chunks of ~CHUNK_LEN frames.
    Returns (class_idx, start, end) with end exclusive. A short tail is merged
    into the previous chunk so no chunk is shorter than WINDOW."""
    chunks = []
    n = len(labels)
    run_start = 0
    for i in range(1, n + 1):
        if i == n or labels[i] != labels[run_start]:
            cls = int(labels[run_start])
            starts = list(range(run_start, i, C.CHUNK_LEN))
            for j, s in enumerate(starts):
                e = min(s + C.CHUNK_LEN, i)
                if i - s < C.CHUNK_LEN and j > 0:       # tail -> merge into previous chunk
                    chunks[-1] = (cls, chunks[-1][1], i)
                else:
                    chunks.append((cls, s, e))
            run_start = i
    return chunks


def assign_chunks(chunks, seed: int = C.SEED) -> dict[int, str]:
    """Stratified (per-class) random assignment of whole chunks to train/val/test."""
    rng = np.random.default_rng(seed)
    assignment = {}
    for cls in range(C.N_CLASSES):
        ids = [i for i, ch in enumerate(chunks) if ch[0] == cls]
        rng.shuffle(ids)
        n = len(ids)
        n_val = max(1, int(round(C.SPLIT[1] * n)))
        n_test = max(1, int(round(C.SPLIT[2] * n)))
        n_train = n - n_val - n_test
        for k, cid in enumerate(ids):
            assignment[cid] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
    return assignment


def build_windows(X: np.ndarray, chunks, assignment):
    """Sliding windows (WINDOW frames, STRIDE step) that never cross a chunk border."""
    out = {s: dict(X=[], y=[], chunk=[], start=[]) for s in ("train", "val", "test")}
    for cid, (cls, s, e) in enumerate(chunks):
        split = assignment[cid]
        for a in range(s, e - C.WINDOW + 1, C.STRIDE):
            out[split]["X"].append(X[a:a + C.WINDOW])
            out[split]["y"].append(cls)
            out[split]["chunk"].append(cid)
            out[split]["start"].append(a)
    res = {}
    for s, d in out.items():
        res[s] = dict(X=np.asarray(d["X"], dtype=np.float32),
                      y=np.asarray(d["y"], dtype=np.int64),
                      chunk=np.asarray(d["chunk"]), start=np.asarray(d["start"]))
    return res


def get_splits():
    """Everything the other scripts need, deterministic given config.SEED."""
    df = load_dataframe()
    labels = df[C.LABEL_COL].map({n: i for i, n in enumerate(C.CLASS_NAMES)}).to_numpy()
    X = df[C.FEATURE_COLS].to_numpy(dtype=np.float32)
    chunks = make_chunks(labels)
    assignment = assign_chunks(chunks)
    windows = build_windows(X, chunks, assignment)
    return dict(df=df, X=X, labels=labels, chunks=chunks, assignment=assignment, windows=windows)


def split_tables(sp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (window-count table, chunk/frame-count table) used for Section 3.4."""
    w = sp["windows"]
    rows = []
    for s in ("train", "val", "test"):
        counts = np.bincount(w[s]["y"], minlength=C.N_CLASSES)
        row = {"Split": s, "Windows": int(len(w[s]["y"]))}
        row.update({n: int(c) for n, c in zip(C.CLASS_NAMES, counts)})
        rows.append(row)
    win = pd.DataFrame(rows)
    frames = {"train": 0, "val": 0, "test": 0}
    nch = {"train": 0, "val": 0, "test": 0}
    for cid, (cls, s, e) in enumerate(sp["chunks"]):
        frames[sp["assignment"][cid]] += e - s
        nch[sp["assignment"][cid]] += 1
    tot = sum(frames.values())
    fr = pd.DataFrame([{"Split": s, "Chunks": nch[s], "Frames": frames[s],
                        "Frames (%)": round(100 * frames[s] / tot, 2)} for s in frames])
    return win, fr
