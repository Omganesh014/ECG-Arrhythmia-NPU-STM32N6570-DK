# Phase B Report — Static QDQ `int8` Quantization

> **Important Disclaimer:** This project is a **replay of pre-recorded MIT-BIH ECG data** and an academic embedded-AI prototype. It is **NOT a medical device** and **NOT intended for clinical diagnosis or patient monitoring**.

---

## 1. Quantization Setup

- **Input model:** [export/ecg_cnn_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32_sim.onnx) (`92,438` bytes), preprocessed via `onnxruntime.quantization.shape_inference.quant_pre_process`.
- **Output model:** [export/ecg_cnn_int8_qdq.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_int8_qdq.onnx) (`37,463` bytes — **59.5% smaller**).
- **Calibration data:** `300` Train-only beats ([export/calib_beats.npy](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npy), 150 Normal + 150 Abnormal, static shape `(1, 1, 1, 256)`), using the exact same Phase A preprocessing (`0.5–40 Hz` bandpass + per-beat z-score).
- **Quantization format:** `QuantFormat.QDQ`, `activation_type=QuantType.QInt8`, `weight_type=QuantType.QInt8`.
- **ONNX graph ops in `ecg_cnn_int8_qdq.onnx`:** `AveragePool`, `Conv`, `DequantizeLinear`, `Flatten`, `Gemm`, `MaxPool`, `QuantizeLinear`.

---

## 2. Calibration Method Selection (Validation Set Only)

We compared `MinMax` vs `Entropy` and `per_channel=False` (per-tensor) vs `per_channel=True` on `processed/val.npz` (`20,826` beats) at threshold `0.45`:

| Candidate | Val Acc | Val Macro-F1 | Val Abn Recall | Mean Logit Diff vs FP32 | Agreement vs FP32 |
|---|---:|---:|---:|---:|---:|
| **`MinMax_per_tensor`** | **95.33%** | **0.8252** | **59.34%** | **0.0687** | **99.51%** |
| `Entropy_per_tensor` | 95.33% | 0.8252 | 59.34% | 0.0687 | 99.51% |
| `MinMax_per_channel` | 95.14% | 0.8325 | 66.43% | 0.5611 | 98.20% |
| `Entropy_per_channel` | 95.14% | 0.8325 | 66.43% | 0.5611 | 98.20% |

**Why `MinMax_per_tensor` was selected:** `per_channel=True` caused `8×` larger logit drift (`0.5611` vs `0.0687`) on Validation due to very small per-channel weight/bias scales after BatchNorm folding, whereas **`per_channel=False` (`MinMax_per_tensor`)** preserved `99.51%` agreement with the `float32` model.

---

## 3. Final Test Comparison: `float32` vs Static QDQ `int8` (`20,305` Unseen Beats)

| Metric (at `threshold = 0.45`) | `float32` ONNX | `int8` QDQ ONNX | Delta (`int8 - fp32`) |
|---|---:|---:|---:|
| **Accuracy** | **94.72%** | **94.06%** | `-0.66%` |
| **Macro-F1** | **0.8222** | **0.8086** | `-0.0136` |
| **ROC-AUC** | 0.8349 | **0.8381** | `+0.0032` |
| **PR-AUC** | 0.6535 | 0.6456 | `-0.0079` |
| **Normal Precision / Recall** | 95.29% / 99.04% | 95.32% / 98.24% | `+0.03%` / `-0.81%` |
| **Abnormal Precision / Recall** | 86.32% / **55.17%** | 77.59% / **55.87%** | `-8.73%` / `+0.70%` |
| **ONNX File Size** | 92,438 bytes | **37,463 bytes** | `-54,975` bytes |

* **Prediction agreement (`int8` vs `fp32` on Test):** **99.17%** (`mean_abs_logit_diff = 0.0669`, `max_abs_logit_diff = 0.5721`).
* **Test Confusion Matrices:**
  * `float32`: `TN=18,129, FP=175, FN=897, TP=1,104`
  * `int8 QDQ`: `TN=17,981, FP=323, FN=883, TP=1,118`
* **Plain takeaway:** Static QDQ `int8` quantization preserved `99.17%` of the `float32` predictions with only a `-0.66%` accuracy drop (mostly `148` extra false positives in Normal beats, while Abnormal recall ticked slightly up from `55.17%` to `55.87%`). As in Phase A, overall Abnormal recall remains weak (`55.87%`) due to missing `A`/`J`/`F` subclasses without R-R timing context.

---

## 4. Reproduce Phase B

```bash
.venv/bin/python export/quantize_onnx.py
```

Full JSON metrics are saved in [export/quantization_report.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/quantization_report.json).
