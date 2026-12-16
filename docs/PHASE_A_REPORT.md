# Phase A Report — ECG Arrhythmia Detection (MIT-BIH Training & Export)

> **Important Disclaimer:** This project is a **replay of pre-recorded MIT-BIH ECG data** and an academic embedded-AI prototype. It is **NOT a medical device** and **NOT intended for clinical diagnosis or patient monitoring**.

---

## 1. Dataset Summary & Preprocessing

- **Dataset:** MIT-BIH Arrhythmia Database ([data/mit-bih-arrhythmia-database-1.0.0](file:///home/acernitro/X3D/ACDMICS/MCES/proj/data/mit-bih-arrhythmia-database-1.0.0)), read-only.
- **Records used:** **44 non-paced records** from **43 distinct patients** (`201` and `202` come from the same male subject and are kept together).
- **Excluded records:** 4 paced records (`102`, `104`, `107`, `217`, where `102` and `104` also lack lead `MLII`) and the 23 supplementary `x_mitdb/` records.
- **Lead & rate:** Single-lead **`MLII`** selected by channel name (`114` uses channel 1; all other 43 records use channel 0), native **360 Hz** (no resampling).
- **Filtering:** 4th-order zero-phase Butterworth bandpass `0.5–40.0 Hz` (`scipy.signal.sosfiltfilt`) over each continuous record.
- **Beat segmentation & normalization:** Fixed static window of **256 samples** (`-96` to `+160` around each annotated R-peak, ~`0.711 s`), dropping 41 incomplete boundary beats, 15 unclassifiable `Q` beats, and 2,991 non-beat markers. Each beat is normalized individually via per-beat z-score: `(x - mean) / (std + 1e-6)`.
- **Class mapping (binary):**
  - `0 = Normal`: `{N, L, R, e, j}`
  - `1 = Abnormal`: `{A, a, J, S, V, E, F}`

---

## 2. Patient-Wise Split (Zero Patient Leakage)

| Split | Records | Total Beats | Normal (0) | Abnormal (1) | Abnormal % | Static Tensor Shape |
|---|---:|---:|---:|---:|---:|---|
| **Train** | 26 (`101, 105, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 202, 203, 205, 207, 208, 210, 215, 220, 221, 223, 230, 232`) | 59,546 | 52,663 | 6,883 | 11.56% | `(59546, 1, 256)` |
| **Val** | 9 (`100, 111, 117, 121, 209, 212, 219, 228, 233`) | 20,826 | 19,119 | 1,707 | 8.20% | `(20826, 1, 256)` |
| **Test** | 9 (`103, 113, 123, 200, 213, 214, 222, 231, 234`) | 20,305 | 18,304 | 2,001 | 9.85% | `(20305, 1, 256)` |

Full per-record and per-symbol details are recorded in [DATA_CARD.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/processed/DATA_CARD.md) and [data_card.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/processed/data_card.json).

---

## 3. Model & Training Setup

- **Architecture:** `ECGTinyCNN` ([training/model.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/training/model.py)), a 4-block 1D CNN implemented with height-1 `Conv2d` layers for STM32 Neural-ART NPU compatibility:
  - Input `(1, 1, 1, 256)` (`float32`, NCHW)
  - `Conv2d(1→16, 1×7) + BN + ReLU + MaxPool(1×2)`
  - `Conv2d(16→32, 1×5) + BN + ReLU + MaxPool(1×2)`
  - `Conv2d(32→48, 1×5) + BN + ReLU + MaxPool(1×2)`
  - `Conv2d(48→64, 1×3) + BN + ReLU + AvgPool(1×32)`
  - `Flatten → Linear(64→32) + ReLU → Linear(32→2)`
- **Parameters & size:** **22,034** trainable parameters (**21,874** after folding BatchNorm into Conv biases; ~`85.4 KB` in `float32`, ~`21.4 KB` in `int8`).
- **Training hyperparameters:** Seed `42`, `float32` on `NVIDIA GeForce RTX 4050 Laptop GPU` (`torch 2.15.0+cu132`), `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=30)`, batch size `256`, `30` epochs.

### Validation Selection (Test Set Untouched)

| `pos_weight` | Best Epoch | Val Macro-F1 (@ 0.50) | Selected Thr | Val Macro-F1 | Val Abn Recall | Val Abn Precision |
|---:|---:|---:|---:|---:|---:|---:|
| **1.00** | **2** | **0.8294** | **0.45** | **0.8301** | **0.5823** | **0.8283** |
| 2.77 | 2 | 0.7217 | 0.35 | 0.7413 | 0.4083 | 0.7012 |
| 5.00 | 2 | 0.7617 | 0.35 | 0.7755 | 0.5800 | 0.5950 |

Winning setting selected on Validation only: **`pos_weight = 1.0`, `epoch = 2`, `threshold = 0.45`**.

---

## 4. Final Test Evaluation (Unseen Patients, Evaluated Once)

### Overall & Per-Class Metrics (`threshold = 0.45`)
- **Accuracy:** **94.72%** (`19,233 / 20,305`)
- **Macro-F1:** **0.8222**
- **ROC-AUC:** **0.8349** | **PR-AUC:** **0.6535**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| **Normal (0)** | 95.29% | 99.04% | 0.9713 | 18,304 |
| **Abnormal (1)** | 86.32% | **55.17%** | 0.6732 | 2,001 |

### Confusion Matrix (Test)

| True \ Predicted | Normal (0) | Abnormal (1) |
|---|---:|---:|
| **Normal (0)** | **18,129** (99.0%) | 175 (1.0%) |
| **Abnormal (1)** | 897 (44.8%) | **1,104** (55.2%) |

### Per-Symbol Test Recall (Honest Diagnostic)

| Symbol | Mapped Class | Count | Correct | Recall |
|---|---|---:|---:|---:|
| `N` | Normal | 14,838 | 14,838 | 100.00% |
| `L` | Normal | 2,001 | 1,826 | 91.25% |
| `R` | Normal | 1,253 | 1,253 | 100.00% |
| `j` | Normal | 212 | 212 | 100.00% |
| `V` (PVC) | Abnormal | 1,310 | 1,093 | **83.44%** |
| `F` (Fusion) | Abnormal | 365 | 11 | **3.01%** |
| `A` (APC) | Abnormal | 266 | 0 | **0.00%** |
| `J` (Nodal premature) | Abnormal | 51 | 0 | **0.00%** |
| `a` (Aberrated APC) | Abnormal | 9 | 0 | **0.00%** |

### Plots
- [training_curves.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/training_curves.png)
- [confusion_matrix_test.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/confusion_matrix_test.png)
- [roc_pr_curves_test.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/roc_pr_curves_test.png)
- [sample_beats_test.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/sample_beats_test.png)

---

## 5. Plain Assessment of Limitations & Weak Abnormal Recall

- **Abnormal recall is weak overall (`55.17%`) and must be stated plainly:** while the model detects **ventricular ectopic beats (`V`) well at `83.44%` recall**, it fails on **supraventricular premature beats (`A`, `J`, `a`: `0%` recall)** and **fusion beats (`F`: `3.01%` recall)**.
- **Why this happens:**
  1. **Single-beat morphology lacks rhythm timing:** Atrial/nodal premature contractions (`A`, `J`) have nearly normal QRS shape and are primarily distinguished by an **early R-R interval** relative to surrounding beats. Slicing an isolated `256`-sample beat removes R-R context.
  2. **Early cross-patient overfitting:** Validation macro-F1 peaked at **epoch 2**, showing that with 26 training patients and no dropout/augmentation, later epochs overfit individual patients' ECG morphology.
  3. **Rare subclass concentration:** Almost all Test `F` beats (`362 / 365`) come from one unseen patient (`213`), while Train `F` beats are concentrated in `208`.
  4. **Prototype constraints:** Ground-truth R-peak locations come from `.atr` annotations (not a live QRS detector), paced records were excluded, and only lead `MLII` was used.

---

## 6. Exported Artifacts & Verification

- **PyTorch weights:** [export/best_model.pt](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/best_model.pt)
- **Raw ONNX (opset 17, `model.eval()`):** [export/ecg_cnn_fp32.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32.onnx) (`90,829` bytes)
- **Simplified ONNX (`onnxsim`):** [export/ecg_cnn_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32_sim.onnx) (`92,438` bytes)
  - Graph ops: `AveragePool`, `Conv`, `Flatten`, `Gemm`, `MaxPool`, `Relu` (all `BatchNorm2d` layers folded cleanly into `Conv`).
  - ONNX Runtime parity over 1,000 Test beats: max abs logit diff = **`2.38e-6`**, argmax agreement = **`100.0%`**.
- **Calibration set (from Train only, 300 beats = 150 Normal + 150 Abnormal):** [export/calib_beats.npz](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npz) & [export/calib_beats.npy](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npy), shape `(300, 1, 1, 256)`.
- **Held-out board demo set (from unseen Test records `103, 200, 213, 214, 231`; 200 beats = 142 Normal + 58 Abnormal):** [export/demo_test_beats.npz](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/demo_test_beats.npz), shape `(200, 1, 1, 256)`.

---

## 7. Exact Commands to Reproduce Phase A

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python processed/prepare_dataset.py
.venv/bin/python training/train_and_eval.py
```
