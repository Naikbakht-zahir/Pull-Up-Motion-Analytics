"""Central configuration for the Pull-up Motion Analytics ANN project.

Every number that ends up in the report (window length, split ratios, seeds,
hyper-parameters) is defined here so that it is documented in exactly one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
CSV_NAME = "exercise_angles.csv"

# ---------------------------------------------------------------- dataset schema
ANGLE_COLS = ["Shoulder_Angle", "Elbow_Angle", "Hip_Angle", "Knee_Angle", "Ankle_Angle"]
GROUND_COLS = ["Shoulder_Ground_Angle", "Elbow_Ground_Angle", "Hip_Ground_Angle",
               "Knee_Ground_Angle", "Ankle_Ground_Angle"]
FEATURE_COLS = ANGLE_COLS + GROUND_COLS          # 10 raw channels per frame
LABEL_COL = "Label"
CLASS_NAMES = ["Jumping Jacks", "Pull Ups", "Push Ups", "Russian Twists", "Squats"]
LABEL_ALIASES = {                                  # raw CSV label -> canonical name
    "jumping jacks": "Jumping Jacks",
    "pull ups": "Pull Ups", "pull-ups": "Pull Ups", "pullups": "Pull Ups",
    "push ups": "Push Ups", "push-ups": "Push Ups", "pushups": "Push Ups",
    "russian twists": "Russian Twists", "russian twist": "Russian Twists",
    "squats": "Squats", "squat": "Squats",
}
N_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------- windowing / split
SEED = 42
WINDOW = 60            # frames per temporal window (≈2 s at 30 fps; fps is NOT in the data)
STRIDE = 3             # frames between consecutive windows
CHUNK_LEN = 300        # contiguous frames kept together when splitting (prevents leakage)
SPLIT = (0.70, 0.15, 0.15)   # train / validation / test (chunk level, per class)

# ---------------------------------------------------------------- training configs
# One entry per experiment.  "final" is the model that is deployed in app.py.
TRAIN_CFG = {
    "baseline": dict(
        description="Single-frame MLP, 1 hidden layer, no regularisation",
        input="last frame only (10 static channels)",
        loss="CrossEntropy", optimizer="Adam", lr=1e-3, weight_decay=0.0,
        batch_size=128, epochs=30, dropout=0.0, batch_norm=False,
        label_smoothing=0.0, class_weights=False, early_stopping=0,
        scheduler="none", augmentation="none"),
    "improved": dict(
        description="Single-frame MLP, 3 hidden layers + BatchNorm + Dropout",
        input="last frame only (10 static channels)",
        loss="CrossEntropy (class-weighted)", optimizer="AdamW", lr=2e-3, weight_decay=1e-4,
        batch_size=128, epochs=60, dropout=0.3, batch_norm=True,
        label_smoothing=0.05, class_weights=True, early_stopping=10,
        scheduler="ReduceLROnPlateau(0.5, patience=4)", augmentation="none"),
    "final": dict(
        description="Temporal Conv1D + GRU network on 60-frame windows",
        input="60-frame window (10 static + 5 velocity channels)",
        loss="CrossEntropy (class-weighted)", optimizer="AdamW", lr=2e-3, weight_decay=1e-3,
        batch_size=128, epochs=60, dropout=0.3, batch_norm=True,
        label_smoothing=0.05, class_weights=True, early_stopping=10,
        scheduler="ReduceLROnPlateau(0.5, patience=4)",
        augmentation="Gaussian noise (σ=2°) + per-window angle offset (σ=3°)"),
}
AUG_NOISE_DEG = 2.0
AUG_OFFSET_DEG = 3.0

# ---------------------------------------------------------------- pull-up rep counter
REP_SMOOTH = 5          # moving-average length (frames) on the elbow angle
REP_LOW_DEG = 75.0      # elbow flexed  -> top of the pull-up
REP_HIGH_DEG = 150.0    # elbow extended -> dead-hang
DEFAULT_FPS = 30.0      # only used to convert frames -> seconds in the UI
