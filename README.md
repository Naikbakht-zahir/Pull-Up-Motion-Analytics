# Pull-up Motion Analytics - ANN course project

Exercise recognition (Jumping Jacks, Pull Ups, Push Ups, Russian Twists, Squats) from body
joint angles, using neural networks **built and trained from scratch** (random initialisation,
no pre-trained weights, no external model/API anywhere), plus a pull-up repetition counter and a
Gradio web app.

## Files
| File | Purpose |
| --- | --- |
| `config.py` | All constants: columns, classes, window/split sizes, hyper-parameters for the 3 experiments |
| `data.py` | Load CSV, dataset summary, leakage-safe chunked split, windowing |
| `models.py` | Baseline MLP, Improved MLP, Final Conv1D+GRU (all random-init) |
| `train.py` | Trains the three models, saves `models/*.pt` + `outputs/history_*.json` |
| `evaluate.py` | Test-set metrics, curves, confusion matrices, tables, diagrams, `report_numbers.md` |
| `live_benchmark.py` | Streaming-replay benchmark: FPS, latency, live accuracy (Table 6.1) |
| `inference.py` | Predictor, sliding windows, streaming classifier, pull-up rep counter |
| `figures.py` | Matplotlib figures (architecture, pipeline, curves, confusion matrix...) |
| `app.py` | Gradio web app |

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put exercise_angles.csv in data/  (or put archive.zip next to these files - it is auto-extracted)
python train.py            # ~1-3 min on CPU   (python train.py --quick = 3-epoch smoke test)
python evaluate.py         # creates every table/figure in outputs/
python live_benchmark.py   # creates outputs/live_benchmark.json + table_6_1_live.md
python app.py              # open http://127.0.0.1:7860
```
Run the three scripts in this order; `app.py` needs `train.py` and `evaluate.py` to have run first.

## Where each report section comes from (all in `outputs/`)
| Template section | File(s) |
| --- | --- |
| 3.2 Data description / Table 3.1 | `dataset_summary.json`, `table_3_1_class_distribution.csv`, `fig_class_distribution.png` |
| 3.3 Pre-processing | see "Pre-processing" below |
| 3.4 Data split | `table_split_frames.csv`, `table_split_windows.csv` |
| 4.1 Architecture / Figure 4.1 | `fig_4_1_architecture.png`, `architecture_summary.txt` |
| 4.2 Table 4.1 | `table_4_1_training_config.csv` |
| 5.2 Table 5.1 | `table_5_1_results.csv` |
| 5.3 Figure 5.1 | `fig_5_1_learning_curves.png` (+ one per model) |
| 5.4 Figure 5.2 | `fig_5_2_confusion_matrix.png`, `classification_report_final.txt` |
| 6.1 Figure 6.1 | `fig_6_1_pipeline.png` |
| 6.2 Table 6.1 | `live_benchmark.json`, `table_6_1_live.md` |
Everything is also collected in `outputs/report_numbers.md`.

## Pre-processing (Section 3.3)
1. Dropped `Side` (constant "left" in all rows). 2. Normalised label spelling ("Pull ups" -> "Pull Ups").
3. Features per frame: 5 joint angles /180, 5 ground angles /90, plus 5 angular-velocity channels
   (frame-to-frame difference) for the temporal model. 4. Z-score standardisation with mean/std
   computed on the TRAIN split only (stored inside the model). 5. Sliding windows of 60 frames,
   stride 3. 6. Training-time augmentation (final model only): Gaussian noise σ=2° and a per-window
   angle offset σ=3°.

## Assumptions / limitations (state these in Section 7)
* The dataset is **tabular joint angles (31,033 frames), not images/video**. There is no subject, video
  or timestamp column and the frame rate is unknown (30 fps is only used to label the UI time axis).
* Each class is one contiguous block of rows. A random frame-level split would put near-identical
  neighbouring frames in train and test (leakage), so the split is by **chunks of 300 consecutive frames**,
  stratified per class, with windows never crossing chunk borders. Chunks from the same original
  recording can still land in different splits, so test accuracy may still be optimistic for new people.
* Only 15 test chunks exist, so test metrics have high variance (validation accuracy of the final model is
  noticeably higher than test accuracy).
* "Live testing" is a **replay of held-out test chunks** through the streaming pipeline. A real camera run
  needs a pose estimator to produce joint angles; common ones (MediaPipe, MoveNet...) are pre-trained, so
  they are not used here. Check with your instructor if angle extraction from a camera is required.
* The pull-up rep counter is a rule-based heuristic (hysteresis on the elbow angle), not a neural network,
  and was not validated against hand-counted reps.
* Results can differ slightly between machines/PyTorch versions even with fixed seeds.
