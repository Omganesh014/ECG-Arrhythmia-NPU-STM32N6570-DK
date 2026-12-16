# ECG Arrhythmia Detection & Alert Prototype (`STM32N6570-DK` Neural-ART NPU)

> **Disclaimer:** This project replays pre-recorded ECG beats from the MIT-BIH Arrhythmia Database as an academic embedded-AI prototype. It is **not a medical device** and **not for clinical diagnosis**.

## Folder Layout

- `data/` — Read-only symlink to `mit-bih-arrhythmia-database-1.0.0/` (originals untouched)
- `processed/` — Preprocessing script ([prepare_dataset.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/processed/prepare_dataset.py)), `train.npz` / `val.npz` / `test.npz`, and [DATA_CARD.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/processed/DATA_CARD.md)
- `training/` — Tiny NPU-friendly CNN ([model.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/training/model.py)), training/eval/export script ([train_and_eval.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/training/train_and_eval.py)), and [metrics_summary.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/training/metrics_summary.json)
- `export/` — Saved `best_model.pt`, `fp32` & static QDQ `int8` ONNX models, `300` Train calibration beats, `200` unseen Test demo beats, quantization script ([quantize_onnx.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/quantize_onnx.py)), and C header exporter ([export_demo_header.py](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/export_demo_header.py))
- `firmware/` — ST Edge AI Core C output ([stedgeai_out](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out)) and STM32N6570-DK bare-metal FSBL + App ([ecg_app](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app), [flash.sh](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/flash.sh))
- `docs/` — Reports for Phases A–E ([PHASE_A_REPORT.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/PHASE_A_REPORT.md), [PHASE_B_REPORT.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/PHASE_B_REPORT.md), [PHASE_C_REPORT.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/PHASE_C_REPORT.md), [PHASE_D_REPORT.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/PHASE_D_REPORT.md), [PHASE_E_REPORT.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/PHASE_E_REPORT.md)), [NEXT_STEPS.md](file:///home/acernitro/X3D/ACDMICS/MCES/proj/docs/NEXT_STEPS.md), and `figures/`

## Reproduce End-to-End (Phases A–E)

```bash
# Phase A: Preprocess, train float32, evaluate on unseen patients, export ONNX
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python processed/prepare_dataset.py
.venv/bin/python training/train_and_eval.py

# Phase B: Static QDQ int8 quantization
.venv/bin/python export/quantize_onnx.py

# Phase C: Neural-ART NPU compilation (on-chip npuRAM4/5, 7/7 HW epochs, 0 SW fallbacks)
/opt/ST/STEdgeAI/4.1/Utilities/linux/stedgeai generate \
  --model export/ecg_cnn_int8_qdq.onnx \
  --target stm32n6 \
  --st-neural-art n6-noextmem@/opt/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/user_neuralart.json \
  --output firmware/stedgeai_out --workspace /tmp/stedgeai_ws

# Phases D & E: Build, sign (-hv 2.3 -align), and flash (requires BOOT0=L, BOOT1=H + NRST)
.venv/bin/python export/export_demo_header.py
./firmware/ecg_app/flash.sh
```

## Measured Results Summary

- **Float32 Unseen Test (`20,305` beats):** `94.72%` accuracy, `0.8222` macro-F1, `99.04%` Normal recall, `55.17%` Abnormal recall (`83.44%` on `V`, weak on `A/J/F` without R-R timing context).
- **Static QDQ `int8` Unseen Test:** `94.06%` accuracy (`-0.66%`), `0.8086` macro-F1, `55.87%` Abnormal recall, `99.17%` agreement with `float32`.
- **STM32N6570-DK Neural-ART NPU Live Execution:** `7/7` HW epochs (`0` CPU fallbacks), **`220–227 µs`** per beat (`~0.22 ms`), `800×480` scrolling ECG UI with touch buttons (`PLAY/PAUSE`, `NEXT REC`, `ACK ALERT`, `RESET`), user LEDs, and `115200` baud UART telemetry.
