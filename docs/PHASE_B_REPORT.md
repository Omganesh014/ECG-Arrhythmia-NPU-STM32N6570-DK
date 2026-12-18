# Phase B Report — QAT + Static QDQ `int8` Quantization

> **Important Disclaimer:** This project is a **replay of pre-recorded MIT-BIH ECG data** and an academic embedded-AI prototype. It is **NOT a medical device** and **NOT intended for clinical diagnosis or patient monitoring**.

---

## 1. Quantization Setup

- **Baseline float32 ONNX:** [ecg_cnn_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32_sim.onnx) (`95,582` bytes)
- **Selected source checkpoint ONNX (10-epoch BN-folded QAT):** [ecg_cnn_qat_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_qat_fp32_sim.onnx) (`95,582` bytes), shape-inferred and quantized to dual-input static QDQ `int8`.
- **Output `int8` model:** [ecg_cnn_int8_qdq.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_int8_qdq.onnx) (`41,321` bytes — **56.8% smaller**).
- **Calibration data:** `300` Train-only stratified beats ([calib_beats.npz](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npz): `120 N`, `90 S`, `90 V`), static shapes `ecg_ctx=(1, 3, 1, 256)` and `rr_feats=(1, 4, 1, 1)`.
- **Quantization format:** `QuantFormat.QDQ`, `activation_type=QuantType.QInt8`, `weight_type=QuantType.QInt8`, `per_channel=True`, calibration `MinMax`.
- **Extracted I/O quantization parameters ([quantization_report.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/quantization_report.json)):**
  - `ecg_ctx`: `scale = 0.04486378654837608`, `zero_point = -23`
  - `rr_feats`: `scale = 0.031120283529162407`, `zero_point = -55`
  - `logits`: `scale = 0.07677295804023743`, `zero_point = -20`
- **ONNX graph ops in `ecg_cnn_int8_qdq.onnx`:** `AveragePool`, `Concat`, `Conv`, `DequantizeLinear`, `Flatten`, `MaxPool`, `QuantizeLinear`.

---

## 2. PTQ vs QAT & Calibration Selection (Validation Set Only, `20,826` Beats)

Both `MinMax` and `Entropy` calibration with `per_channel=False` vs `per_channel=True` were evaluated for PTQ and QAT models, with decision threshold swept `[0.35, 0.75]` strictly on Validation:

| Candidate | Val Tuned Thr | Val AAMI Acc | Val AAMI Macro-F1 | Val `S` Recall | Val `V` Recall | Val Abn Recall / Prec | Mean Logit Diff | Val 3-Class Agree |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `ptq_MinMax_per_tensor` | 0.50 | 98.03% | 0.8063 | 33.79% | 98.90% | 82.89% / 92.85% | 0.0886 | 99.89% |
| `ptq_MinMax_per_channel` | 0.45 | 98.06% | 0.8136 | 36.09% | 98.98% | 83.36% / 92.70% | 0.2568 | 99.76% |
| `qat_MinMax_per_tensor` | 0.60 | 98.07% | 0.8079 | 34.48% | 97.64% | 82.95% / 94.21% | 0.6829 | 99.39% |
| **`qat_MinMax_per_channel`** | **0.55** | **98.09%** | **0.8159** | **37.47%** | **97.48%** | **83.77% / 93.89%** | 0.6931 | **99.29%** |

*(Note: `Entropy` candidates produced identical metrics on Validation to `MinMax`; `qat_MinMax_per_channel` achieved the highest Validation AAMI Macro-F1 `0.8159` and highest Validation `S` recall `37.47%` and was selected before touching Test.)*

---

## 3. Final Test Comparison: `float32` vs PTQ Ref vs Selected QAT `int8` (`20,305` Unseen Beats)

| Metric | `float32` ONNX (`thr=0.55`) | PTQ `int8` Ref (`thr=0.55`) | Selected QAT `int8` (`thr=0.55`) | Delta (`QAT int8 - fp32`) |
|---|---:|---:|---:|---:|
| **AAMI 3-Class Accuracy** | 94.33% | 94.34% | **94.13%** | `-0.20%` |
| **AAMI Macro-F1** | 0.7138 | 0.7124 | **0.7231** | **`+0.0093`** |
| **Binary Accuracy** | 94.93% | 94.95% | **94.57%** | `-0.36%` |
| **ROC-AUC** | 0.9099 | 0.9077 | 0.9069 | `-0.0030` |
| **PR-AUC** | 0.8452 | 0.8434 | 0.8371 | `-0.0081` |
| **`S` Precision / Recall** | 29.84% / 52.45% | 30.67% / 50.61% | 25.20% / **66.87%** | `-4.64%` / **`+14.42%`** |
| **`V` Precision / Recall** | 77.94% / 79.94% | 76.96% / 79.76% | **88.69%** / 78.63% | **`+10.75%`** / `-1.31%` |
| **Binary Abn Recall / Prec** | 81.51% / 71.19% | 81.21% / 71.46% | **81.16% / 69.11%** | `-0.35%` / `-2.09%` |
| **ONNX File Size** | 95,582 B | — | **41,321 B** | **`-56.8%`** |

### Test `int8` Confusion Matrix & Per-Symbol Highlights

- **3-class Test Confusion Matrix (`QAT int8`, `thr=0.55`):**
  - `N`: `[17,578 N, 571 S, 155 V]` (`96.03%` recall)
  - `S`: `[95 N, 218 S, 13 V]` (`66.87%` recall)
  - `V`: `[282 N, 76 S, 1,317 V]` (`78.63%` recall)
- **Per-symbol Test `int8` highlights:**
  - `A` (APC): **`79.32%`** AAMI recall (`83.83%` binary alert recall)
  - `a` (Aberrated APC): **`77.78%`** AAMI recall (`88.89%` binary alert recall)
  - `V` (PVC): **`92.75%`** AAMI recall (**`98.55%`** binary alert recall)
  - `F` (Fusion): `27.95%` recall; `J` (Nodal premature): `0.00%` recall
- **Prediction agreement (`int8` vs `fp32` on Test):** **`96.61%`** (`3`-class argmax+threshold agreement).
- **Plain takeaway:** Combining BN-folded QAT with per-channel QDQ quantization cut the quantization accuracy gap from `-0.66%` (v1 PTQ) to **`-0.20%`**, raised Test **AAMI Macro-F1 above `float32` (`0.7231` vs `0.7138`)**, and boosted `V` precision (`88.69%`) and `S` recall (`66.87%`) at the expense of moderate `N→S` false alarms (`571` beats).

---

## 4. Reproduce Phase B

```bash
.venv/bin/python export/quantize_onnx.py
```

Full JSON metrics are saved in [quantization_report.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/quantization_report.json).
