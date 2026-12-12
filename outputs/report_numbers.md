# Numbers for the ANN project report (auto-generated)

## 3.2 Data description
- Rows (frames): **31,033**, columns: 12, classes: 5, missing values: 0, duplicate rows: 0, `Side` values: ['left']
- Raw columns: Side, Shoulder_Angle, Elbow_Angle, Hip_Angle, Knee_Angle, Ankle_Angle, Shoulder_Ground_Angle, Elbow_Ground_Angle, Hip_Ground_Angle, Knee_Ground_Angle, Ankle_Ground_Angle, Label

### Table 3.1
| Class          |   Number of Samples |   Percentage (%) |
|:---------------|--------------------:|-----------------:|
| Jumping Jacks  |                5209 |            16.79 |
| Pull Ups       |                6659 |            21.46 |
| Push Ups       |                9764 |            31.46 |
| Russian Twists |                4404 |            14.19 |
| Squats         |                4997 |            16.10 |
| Total          |               31033 |           100.00 |

## 3.4 Data split
- Chunk-based, stratified-per-class split: contiguous chunks of ~300 frames are assigned to train/val/test ((0.7, 0.15, 0.15)); windows of 60 frames (stride 3) never cross a chunk border.
- Seed = 42

| Split   |   Chunks |   Frames |   Frames (%) |
|:--------|---------:|---------:|-------------:|
| train   |       71 |    21665 |        69.81 |
| val     |       15 |     4500 |        14.50 |
| test    |       15 |     4868 |        15.69 |

| Split   |   Windows |   Jumping Jacks |   Pull Ups |   Push Ups |   Russian Twists |   Squats |
|:--------|----------:|----------------:|-----------:|-----------:|-----------------:|---------:|
| train   |      5871 |             927 |       1315 |       1782 |              810 |     1037 |
| val     |      1215 |             243 |        243 |        405 |              162 |      162 |
| test    |      1337 |             243 |        243 |        459 |              230 |      162 |

## 4.1 Model architecture
See `fig_4_1_architecture.png` and `architecture_summary.txt`.

## 4.2 Training configuration (Table 4.1)
| Hyperparameter   | baseline                                            | improved                                                | final                                                  |
|:-----------------|:----------------------------------------------------|:--------------------------------------------------------|:-------------------------------------------------------|
| description      | Single-frame MLP, 1 hidden layer, no regularisation | Single-frame MLP, 3 hidden layers + BatchNorm + Dropout | Temporal Conv1D + GRU network on 60-frame windows      |
| input            | last frame only (10 static channels)                | last frame only (10 static channels)                    | 60-frame window (10 static + 5 velocity channels)      |
| loss             | CrossEntropy                                        | CrossEntropy (class-weighted)                           | CrossEntropy (class-weighted)                          |
| optimizer        | Adam                                                | AdamW                                                   | AdamW                                                  |
| lr               | 0.001                                               | 0.002                                                   | 0.002                                                  |
| weight_decay     | 0.0                                                 | 0.0001                                                  | 0.001                                                  |
| batch_size       | 128                                                 | 128                                                     | 128                                                    |
| epochs           | 30                                                  | 60                                                      | 60                                                     |
| dropout          | 0.0                                                 | 0.3                                                     | 0.3                                                    |
| batch_norm       | False                                               | True                                                    | True                                                   |
| label_smoothing  | 0.0                                                 | 0.05                                                    | 0.05                                                   |
| class_weights    | False                                               | True                                                    | True                                                   |
| early_stopping   | 0                                                   | 10                                                      | 10                                                     |
| scheduler        | none                                                | ReduceLROnPlateau(0.5, patience=4)                      | ReduceLROnPlateau(0.5, patience=4)                     |
| augmentation     | none                                                | none                                                    | Gaussian noise (σ=2°) + per-window angle offset (σ=3°) |

## 5.1 Metrics
Macro-averaged precision/recall/F1 over the 5 classes (classes are imbalanced: Push Ups is the largest, Russian Twists the smallest), plus accuracy.

## 5.2 Results (Table 5.1, test set, 1337 windows)
| Model / Experiment                          |   Accuracy |   Precision |   Recall |     F1 |   Params |   Best epoch |   Train time (s) |
|:--------------------------------------------|-----------:|------------:|---------:|-------:|---------:|-------------:|-----------------:|
| Baseline (1-hidden-layer MLP, single frame) |     0.7741 |      0.7845 |   0.7320 | 0.7152 |      517 |           30 |           0.5000 |
| Improved model (3-layer MLP + BN + Dropout) |     0.7846 |      0.7873 |   0.7451 | 0.7312 |    12357 |           45 |           2.1000 |
| Final model (Conv1D + GRU, 60-frame window) |     0.9043 |      0.9006 |   0.8887 | 0.8840 |    59205 |            3 |          73.1000 |

### Per-class report (final model)
```
                precision    recall  f1-score   support

 Jumping Jacks     0.9812    0.8601    0.9167       243
      Pull Ups     0.7523    1.0000    0.8587       243
      Push Ups     0.9891    0.9913    0.9902       459
Russian Twists     0.9490    0.6478    0.7700       230
        Squats     0.8315    0.9444    0.8844       162

      accuracy                         0.9043      1337
     macro avg     0.9006    0.8887    0.8840      1337
  weighted avg     0.9187    0.9043    0.9022      1337

```

## 5.3 Learning-curve diagnosis (final model, auto-computed)
- Best epoch 3 of 13 run; at that epoch train acc = 0.9935, val acc = 0.9868, gap = 0.0067.
- Last epoch: train acc = 0.9997, val acc = 0.9506, train loss = 0.0399, val loss = 0.1987.
- Rule of thumb used: train-val accuracy gap > 0.05 or val loss rising while train loss falls = overfitting; both curves low and flat = underfitting.

## 5.4 Error analysis (final model)
Most frequent confusions (count, true -> predicted):
- 41 windows: **Russian Twists** -> **Pull Ups** (17.8% of true Russian Twists)
- 34 windows: **Jumping Jacks** -> **Pull Ups** (14.0% of true Jumping Jacks)
- 31 windows: **Russian Twists** -> **Squats** (13.5% of true Russian Twists)
- 8 windows: **Squats** -> **Russian Twists** (4.9% of true Squats)
- 5 windows: **Russian Twists** -> **Push Ups** (2.2% of true Russian Twists)
