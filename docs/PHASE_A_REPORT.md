# Phase A Report — ECG Arrhythmia Detection (v2: 3-Beat + R-R Context, AAMI N/S/V & QAT)

> **Important Disclaimer:** This project is a **replay of pre-recorded MIT-BIH ECG data** and an academic embedded-AI prototype. It is **NOT a medical device** and **NOT intended for clinical diagnosis or patient monitoring**.

---

## 1. Dataset Summary & Preprocessing

- **Dataset:** MIT-BIH Arrhythmia Database ([mit-bih-arrhythmia-database-1.0.0](file:///home/acernitro/X3D/ACDMICS/MCES/proj/data/mit-bih-arrhythmia-database-1.0.0)), read-only.
- **Records used:** **44 non-paced records** from **43 distinct patients** (`201` and `202` come from the same subject and remain together in `train`).
- **Excluded records:** 4 paced records (`102`, `104`, `107`, `217`, where `102` and `104` also lack lead `MLII`) and the 23 supplementary `x_mitdb/` records.
- **Lead & rate:** Single-lead **`MLII`** selected by name (`114` uses channel 1; all others use channel 0), native **360 Hz** (no resampling).
- **Filtering:** 4th-order zero-phase Butterworth bandpass `0.5–40.0 Hz` (`scipy.signal.sosfiltfilt`) over each continuous record.
- **3-beat context segmentation & normalization:**
  - Each beat window spans **256 samples** (`-96` to `+160` around the annotated R-peak, ~`0.711 s`), normalized via per-beat z-score `(x - mean) / (std + 1e-6)`.
  - Stacked within each record as a **3-beat temporal context** `[prev_beat, cur_beat, next_beat]` with static tensor shape `(3, 256)` (`(1, 3, 1, 256)` at NPU inference; edge beats replicate themselves at record start/end).
- **4 R-R interval context features (computed strictly within each record):**
  - Standardized `[pre_rr_ms, post_rr_ms, local_mean_rr_ms, pre_rr / local_mean_rr]` with fixed scaling `[(pre_c - 800)/300, (post_c - 800)/300, (loc_c - 800)/300, (ratio_c - 1.0)/0.25]` so premature atrial/nodal beats (`A`, `J`, `a`) retain timing cues even when their QRS wave looks normal.
- **Class mapping (AAMI 3-class + binary abnormal):**
  - `0 = N` (Normal / bundle-branch): `{N, L, R, e, j}`
  - `1 = S` (Supraventricular ectopic): `{A, a, J, S}`
  - `2 = V` (Ventricular ectopic + Fusion): `{V, E, F}`
  - **Binary alert mapping:** `Abnormal = {S, V}` (`P_abn = P(S) + P(V)`). Unclassifiable `Q` beats (`15`), boundary beats (`41`), and non-beat markers (`2,991`) are dropped.

---

## 2. Patient-Wise Split (Zero Patient Leakage)

| Split | Records | Total Beats | N (0) | S (1) | V+F (2) | Abnormal % | Context Tensor Shape |
|---|---:|---:|---:|---:|---:|---:|---|
| **Train** | 26 (`101, 105, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 202, 203, 205, 207, 208, 210, 215, 220, 221, 223, 230, 232`) | 59,546 | 52,663 | 2,020 | 4,863 | 11.56% | `(59546, 3, 256)` + `(59546, 4)` |
| **Val** | 9 (`100, 111, 117, 121, 209, 212, 219, 228, 233`) | 20,826 | 19,119 | 435 | 1,272 | 8.20% | `(20826, 3, 256)` + `(20826, 4)` |
| **Test** | 9 (`103, 113, 123, 200, 213, 214, 222, 231, 234`) | 20,305 | 18,304 | 326 | 1,675 | 9.85% | `(20305, 3, 256)` + `(20305, 4)` |

Full per-record and per-symbol distributions are saved in [DATA_CARD.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/processed/DATA_CARD.md) and [data_card.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/processed/data_card.json).

---

## 3. Model Architecture, Augmentation & QAT Training

- **Architecture:** Dual-input `ECGTinyCNN` ([model.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/training/model.py)), using height-1 `Conv2d` / `1×1 Conv2d` ops only (zero unsupported Neural-ART ops):
  - **ECG branch `ecg_ctx (1, 3, 1, 256)`:**
    - `Conv2d(3→16, 1×7) + BN + ReLU + MaxPool(1×2)`
    - `Conv2d(16→32, 1×5) + BN + ReLU + MaxPool(1×2)`
    - `Conv2d(32→48, 1×5) + BN + ReLU + MaxPool(1×2)`
    - `Conv2d(48→64, 1×3) + BN + ReLU + AvgPool(1×32)` → `64×1×1`
  - **R-R timing branch `rr_feats (1, 4, 1, 1)`:** `Conv2d(4→16, 1×1) + BN + ReLU` → `16×1×1`
  - **Classifier head:** `Concat(64 + 16 = 80) → Dropout(0.25) → Conv2d(80→32, 1×1) + ReLU → Dropout(0.25) → Conv2d(32→3, 1×1) → Flatten(3)` (`[N, S, V]` logits).
- **Parameters & size:** **22,899** trainable parameters (**22,723** after folding BatchNorm into `Conv2d`; `~88.76 KiB` in `float32`).
- **ECG-safe training augmentations (`AugConfig`):** Random `±4`-sample R-peak shift jitter (`p=0.7`), `±10%` amplitude scaling, random `0.2 Hz` baseline wander drift, Gaussian noise (`std=0.02`), and slight R-R timing jitter (`±1.5%`) + Dropout (`0.25`) to prevent early single-patient memorization.
- **Training setup:** Seed `42`, `float32` on `cuda`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=25)`, batch size `256`, `25` epochs, plus `10` epochs of BN-folded STE **Quantization-Aware Training (QAT)** (`lr=2e-4`, `FakeQuantPerTensor` on activations and per-channel on weights).

### Validation Selection (Test Set Untouched)

| Class Weights `[N, S, V]` | Best Epoch | Val Macro-F1 (@ 0.50) | Selected Thr | Val AAMI Macro-F1 | Val `S` Recall | Val `V` Recall | Val Abn Recall / Prec |
|---|---:|---:|---:|---:|---:|---:|---|
| `[1.0, 2.5, 1.5]` | 22 | 0.8042 | 0.65 | 0.8078 | 33.79% | 98.19% | 82.43% / 93.86% |
| **`[1.0, 5.0, 2.0]`** | **9** | **0.8078** | **0.55** | **0.8092** | **33.56%** | **98.98%** | **82.84% / 93.83%** |
| `[1.0, 8.0, 3.0]` | 24 | 0.7879 | 0.75 | 0.7963 | 32.87% | 97.88% | 82.37% / 92.56% |

- Winning float32 setting selected on Validation only: **`class_weights = [1.0, 5.0, 2.0]`, `best_epoch = 9`, `threshold = 0.55`**.
- Following `10`-epoch QAT fine-tuning (`best_qat_epoch = 5`), `val_qat_fp32` achieved **`aami_accuracy = 98.06%`**, **`aami_macro_f1 = 0.8073`**, **`binary_accuracy = 98.16%`**, **`abn_recall = 82.78%`**, **`abn_precision = 94.07%`** at `thr = 0.65` on Validation.

---

## 4. Final Test Evaluation (Unseen Patients, Evaluated Once)

### Overall & Binary Alert Metrics (`20,305` Unseen Beats)

| Model (`float32`) | Val-Selected Thr | AAMI 3-Class Acc | AAMI Macro-F1 | Binary Acc | Binary Macro-F1 | ROC-AUC | PR-AUC | Abn Recall / Precision | `S` Recall | `V` Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **Baseline `float32`** | `0.55` | **94.33%** | **0.7138** | **94.93%** | **0.8658** | **0.9099** | **0.8452** | **81.51% / 71.19%** | **52.45%** | **79.94%** |
| **QAT `float32`** | `0.65` | **94.35%** | **0.7206** | **94.87%** | **0.8643** | **0.9095** | **0.8440** | **81.21% / 70.93%** | **59.20%** | **79.22%** |

*(Compare with v1 isolated single-beat model: overall Abnormal recall jumped from **`55.17%` → `81.51%` (`+26.34%`)**, ROC-AUC improved from **`0.8349` → `0.9099`**, and PR-AUC improved from **`0.6535` → `0.8452`**.)*

### AAMI 3-Class Confusion Matrix (`float32`, `thr = 0.55`)

| True \ Predicted | N (0) | S (1) | V+F (2) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| **N (0)** | **17,644** | 332 | 328 | 97.95% | 96.39% | 0.9716 | 18,304 |
| **S (1)** | 104 | **171** | 51 | 29.84% | **52.45%** | 0.3804 | 326 |
| **V+F (2)** | 266 | 70 | **1,339** | 77.94% | **79.94%** | 0.7893 | 1,675 |

### Per-Symbol Unseen Test Recall (`float32`, `thr = 0.55`)

| Symbol | AAMI Class | Count | AAMI Exact Recall | Binary Abnormal Alert Recall |
|---|---|---:|---:|---:|
| `N` | `N` | 14,838 | 97.33% (`14,442`) | 97.33% (Normal) |
| `L` | `N` | 2,001 | 87.61% (`1,753`) | 87.61% (Normal) |
| `R` | `N` | 1,253 | 99.20% (`1,243`) | 99.20% (Normal) |
| `j` | `N` | 212 | 97.17% (`206`) | 97.17% (Normal) |
| `A` (APC) | `S` | 266 | **62.03%** (`165`) | **80.83%** (`215`) |
| `a` (Aberrated APC) | `S` | 9 | **66.67%** (`6`) | **77.78%** (`7`) |
| `J` (Nodal premature) | `S` | 51 | **0.00%** (`0`) | **0.00%** (`0`) |
| `V` (PVC) | `V` | 1,310 | **93.44%** (`1,224`) | **98.78%** (`1,294`) |
| `F` (Fusion) | `V` | 365 | **31.51%** (`115`) | **31.51%** (`115`) |

*(Note: After `int8` QAT quantization in Phase B, unseen Test `A` recall improves further to **`79.32%`** exact / **`83.83%`** binary, and overall `S` recall reaches **`66.87%`**.)*

### Evaluation Plots
- [training_curves.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/training_curves.png)
- [confusion_matrix_test.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/confusion_matrix_test.png)
- [sample_beats_test.png](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/figures/sample_beats_test.png)

---

## 5. Honest Limitations

- **`S` precision on unseen patients is still low (`29.84%` `float32`, `25.20%` `int8`):** Normal sinus arrhythmia or slight `L`/`N` rate shifts generate false-positive `S` alerts (`332` `N→S` in `float32`).
- **`J` nodal premature beats (`51` Test beats, mostly `222`) remain `0%` recall** because junctional escapes/premature beats in `222` have regular or variable R-R intervals that overlap normal `N`/`j` rhythms.
- **Fusion (`F`) beats improve from `3.01%` → `31.51%`, still moderate** because `362 / 365` Test `F` beats come from one unseen patient (`213`) and morphologically blend normal QRS complexes with PVCs.
- **Prototype constraints:** Ground-truth `.atr` R-peaks were used for offline dataset creation (`prepare_dataset.py`), paced patients remain excluded, and only lead `MLII` is supported.

---

## 6. Exported Artifacts & Verification

- **PyTorch checkpoint:** [best_model.pt](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/best_model.pt)
- **Raw & simplified `float32` ONNX (opset 17):** [ecg_cnn_fp32.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32.onnx) (`94,024` bytes) & [ecg_cnn_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32_sim.onnx) (`95,582` bytes)
- **Raw & simplified QAT `float32` ONNX (opset 17):** [ecg_cnn_qat_fp32.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_qat_fp32.onnx) (`94,024` bytes) & [ecg_cnn_qat_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_qat_fp32_sim.onnx) (`95,582` bytes)
  - Graph ops: `AveragePool`, `Concat`, `Conv`, `Flatten`, `MaxPool`, `Relu` (BN folded into `Conv2d`).
  - ONNX Runtime parity (`1,000` Test beats): max abs logit diff = **`3.34e-6`** (`fp32`) / **`4.29e-6`** (`qat_fp32`), argmax agreement = **`100.0%`**.
- **Train-only calibration set (`300` beats = `120 N + 90 S + 90 V`):** [calib_beats.npz](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npz) & [calib_beats.npy](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npy) (`X_ctx: (300, 1, 3, 256)`, `rr_feats: (300, 4, 1, 1)`).
- **Held-out board demo set (`200` unseen Test beats from `103, 200, 213, 214, 231`: `142 N`, `2 S`, `56 V`):** [demo_test_beats.npz](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/demo_test_beats.npz).

---

## 7. Exact Commands to Reproduce Phase A

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python processed/prepare_dataset.py
.venv/bin/python training/train_and_eval.py
```
