# ECG Arrhythmia Detection & Alert Prototype on STM32N6570-DK Neural-ART NPU

[![Target](https://img.shields.io/badge/Target-STM32N6570--DK-03234B?style=flat-square&logo=stmicroelectronics)](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html)
[![NPU](https://img.shields.io/badge/NPU-Neural--ART%20(9%2F9%20HW%20Epochs)-0071C5?style=flat-square)](docs/PHASE_C_REPORT.md)
[![Quantization](https://img.shields.io/badge/ONNX-QAT%20INT8%20QDQ%20(41.3%20KB)-005CED?style=flat-square)](docs/PHASE_B_REPORT.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-ECGTinyCNN%20(22.9k%20params)-EE4C2C?style=flat-square&logo=pytorch)](training/model.py)
[![Dataset](https://img.shields.io/badge/Dataset-MIT--BIH%20Arrhythmia-6F42C1?style=flat-square)](processed/DATA_CARD.md)
[![CI](https://img.shields.io/github/actions/workflow/status/Omganesh014/ECG-Arrhythmia-NPU-STM32N6570-DK/ci.yml?branch=main&label=CI%20Sanity&style=flat-square)](.github/workflows/ci.yml)

> [!CAUTION]
> **Academic Prototype Disclaimer:** This project replays pre-recorded single-lead (`MLII`) ECG beats from the MIT-BIH Arrhythmia Database (or host-streamed `360 Hz` telemetry) on an `STM32N6570-DK` development kit. It is **not a medical device** and is **not intended for clinical diagnosis or patient monitoring**.

An end-to-end embedded Edge-AI pipeline—from patient-wise 3-beat + R-R context ECG preprocessing, augmentation, and PyTorch AAMI `N / S / V` training with BN-folded Quantization-Aware Training (QAT), to static `int8` QDQ quantization, ST Edge AI Neural-ART NPU compilation (`9 / 9` pure HW epochs), and bare-metal `STM32N6570-DK` firmware featuring physiological `demo_rr_ms` pacing, an on-board Cortex-M55 `0.5–40 Hz` IIR DSP + Pan-Tompkins QRS live UART streaming mode, `800×480` scrolling LCD waveform monitor, capacitive touch controls, alert LEDs, and `115200` baud UART telemetry.

---

## Highlights (v1 Baseline → v2 Upgrade)

| Stage / Metric | v1 Baseline (Single-Beat, PTQ Binary) | v2 Upgraded (3-Beat + R-R, AAMI `N/S/V`, QAT) | Key Detail |
|---|---|---|---|
| **Classes & Inputs** | 2-class (`Normal/Abn`), `(1, 1, 1, 256)` | **3-class (`N / S / V`), `(1, 3, 1, 256)` + `(1, 4, 1, 1)`** | `[prev, cur, next]` + standardized `[pre_rr, post_rr, local_rr, ratio]` |
| **Float32 Abn Recall / AUC** | `55.17%` / `0.8349` ROC-AUC | **`81.51%` / `0.9099` ROC-AUC** | **`+26.34%`** Abnormal recall; `PR-AUC`: `0.6535 → 0.8452` |
| **Atrial (`A`) / `S` Recall (`int8`)** | `0.00%` (`A`/`J`/`a`) | **`66.87%` `S` (`79.32%` `A`, `83.83%` bin alert)** | R-R interval context + ECG augmentations resolve `A/a` beats |
| **`int8` Quantization Gap** | `-0.66%` acc vs `fp32` (PTQ) | **`-0.20%` AAMI acc (`94.13%`), `+0.0093` Macro-F1** | `qat_MinMax_per_channel` (`41,321 B` ONNX, `0.7231` Macro-F1) |
| **NPU Compilation** | `7 / 7` HW epochs (`40.282 kB`) | **`9 / 9` pure HW epochs (`0` CPU fallbacks)** | `42.173 kB` NPU SRAM (`npuRAM4` + `npuRAM5`), `1.30M` MACCs |
| **Firmware & DSP** | Static `750 ms` replay, `.atr` only | **Physiological RR pacing (`300–1800 ms`) + Live UART DSP** | `0.5–40 Hz` IIR + Pan-Tompkins QRS on Cortex-M55 (`268–279 µs` NPU) |
| **Build Portability & CI** | Hardcoded `/opt/ST` paths | **`STEDGEAI_DIR`/`CUBEPROG_DIR`/`GCC_PATH` + GitHub CI** | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) + [`tests/test_ci_sanity.py`](tests/test_ci_sanity.py) |

---

## End-to-End Pipeline

```mermaid
flowchart LR
    A["MIT-BIH WFDB<br/>(44 records, 360 Hz MLII)"] --> B["0.5-40 Hz Bandpass<br/>3-Beat Context (3x256) + 4 RR Feats"]
    B --> C["PyTorch ECGTinyCNN + Augs + QAT<br/>(AAMI N/S/V, 22.9k params)"]
    C --> D["BN-Folded ONNX + Per-Ch INT8 QDQ<br/>(300 Train Calib, 41.3 KB)"]
    D --> E["ST Edge AI Core v4.1<br/>(9/9 Neural-ART HW Epochs)"]
    E --> F["STM32N6570-DK Firmware<br/>(Physio Replay + UART Pan-Tompkins DSP)"]
```

---

## Dataset & Patient-Wise Split

Data comes from **44 non-paced records** (`43` distinct patients; records `201` and `202` belong to the same patient and remain together in Train) from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). Paced records (`102`, `104`, `107`, `217`) and supplementary `x_mitdb/` records are excluded.

- **Signal & Filtering:** Single-lead `MLII` at native `360 Hz`, filtered with a 4th-order zero-phase Butterworth bandpass (`0.5–40.0 Hz`).
- **3-Beat Windowing & R-R Context:** Fixed `256`-sample windows (`[-96, +160)` around each R-peak), normalized per beat via z-score `(x - mean) / (std + 1e-6)`, stacked within each record as `[prev, cur, next]` `(3, 256)` alongside 4 standardized R-R features `[pre_rr_ms, post_rr_ms, local_mean_rr_ms, pre_rr / local_mean_rr]`.
- **AAMI 3-Class Mapping:**
  - `0 — N` (Normal / bundle-branch): `{N, L, R, e, j}`
  - `1 — S` (Supraventricular ectopic): `{A, a, J, S}`
  - `2 — V` (Ventricular + Fusion): `{V, E, F}` (`Binary Abnormal = {S, V}`)

| Split | Patients / Records | Total Beats | `N` (`0`) | `S` (`1`) | `V+F` (`2`) | Abnormal % | Shapes |
|---|---|---:|---:|---:|---:|---:|---|
| **Train** | 26 (`101..232`, incl. `201+202`) | `59,546` | `52,663` | `2,020` | `4,863` | `11.56%` | `(59546, 3, 256)` + `(59546, 4)` |
| **Validation** | 9 (`100, 111, 117, 121, 209, 212, 219, 228, 233`) | `20,826` | `19,119` | `435` | `1,272` | `8.20%` | `(20826, 3, 256)` + `(20826, 4)` |
| **Test (Unseen)** | 9 (`103, 113, 123, 200, 213, 214, 222, 231, 234`) | `20,305` | `18,304` | `326` | `1,675` | `9.85%` | `(20305, 3, 256)` + `(20305, 4)` |

See [processed/DATA_CARD.md](processed/DATA_CARD.md) and [processed/data_card.json](processed/data_card.json) for full per-record counts.

---

## Model Architecture & Quantization Results

[`ECGTinyCNN`](training/model.py) fuses a 4-block height-1 `Conv2d` morphology backbone with a `1×1 Conv2d` R-R interval branch (`22,899` raw params; `22,723` BN-folded):

```text
ecg_ctx (1, 3, 1, 256) ─► 4x [Conv2d(1xK) + BN + ReLU + Max/AvgPool] ─► (64, 1, 1) ─┐
                                                                                        ├─► Concat(80) ─► Dropout(0.25) ─► 1x1 Conv(80→32→3)
rr_feats (1, 4, 1, 1)  ─► Conv2d(4→16, 1x1) + BN + ReLU ────────────────► (16, 1, 1) ─┘
```

Class weights (`[1.0, 5.0, 2.0]`), ECG-safe augmentations (`±4`-sample shift jitter, `±10%` amplitude scale, `0.2 Hz` baseline wander, Gaussian noise, R-R jitter), `10`-epoch BN-folded STE QAT, calibration (`MinMax`, `per_channel=True`), and threshold (`P(S) + P(V) >= 0.55`) were chosen strictly on Validation before testing once.

### Unseen Test Evaluation (`20,305` Beats @ `threshold = 0.55`)

| Metric | Baseline `float32` (`thr=0.55`) | QAT `int8` QDQ (`thr=0.55`) | Delta (`int8 - fp32`) |
|---|---:|---:|---:|
| **AAMI 3-Class Accuracy** | `94.33%` | **`94.13%`** | `-0.20%` |
| **AAMI Macro-F1** | `0.7138` | **`0.7231`** | **`+0.0093`** |
| **Binary Accuracy / Abn Recall** | `94.93%` / `81.51%` | **`94.57%` / `81.16%`** | `-0.36%` / `-0.35%` |
| **`S` Precision / Recall** | `29.84%` / `52.45%` | `25.20%` / **`66.87%`** (`A = 79.32%`) | `-4.64%` / **`+14.42%`** |
| **`V` Precision / Recall** | `77.94%` / `79.94%` | **`88.69%`** / `78.63%` (`V = 92.75%`) | **`+10.75%`** / `-1.31%` |
| **ROC-AUC / PR-AUC** | `0.9099` / `0.8452` | `0.9069` / `0.8371` | `-0.0030` / `-0.0081` |
| **ONNX File Size** | `95,582 B` | **`41,321 B`** | **`-56.8%`** |

- **`int8` vs `float32` 3-class prediction agreement on Test:** **`96.61%`**

<p align="center">
  <img src="docs/figures/training_curves.png" alt="Training Curves" width="48%" />
  <img src="docs/figures/confusion_matrix_test.png" alt="Test Confusion Matrix" width="48%" />
</p>
<p align="center">
  <img src="docs/figures/sample_beats_test.png" alt="Sample Test Beats" width="60%" />
</p>

---

## Neural-ART NPU Compilation & Memory Map

Compiled using `ST Edge AI Core v4.1.0-20732` (`--target stm32n6`, profile `n6-noextmem`):

- **Execution Mapping:** **`9 / 9` pure hardware (`HW`) epochs**, **`0` CPU fallback (`SW`) epochs**, `0` Epoch Controller blobs, `1,296,027` MACCs.
- **On-Chip SRAM Footprint:**
  - `npuRAM4` (`0x34270000`, activations): **`18.844 kB`** / `448.0 kB` (`4.21%`)
  - `npuRAM5` (`0x342E0000`, weights): **`23.329 kB`** / `448.0 kB` (`5.21%`)
  - Total NPU SRAM: **`42.173 kB`**
- **Quantized I/O Tensors (`CHPos_First`):**
  - Input 0 `ecg_ctx`: `int8[1, 3, 1, 256]` (`scale = 0.044863787`, `zp = -23`)
  - Input 1 `rr_feats`: `int8[1, 4, 1, 1]` (`scale = 0.031120284`, `zp = -55`)
  - Output `logits`: `int8[1, 3]` (`scale = 0.076772958`, `zp = -20`)

---

## Firmware Features, On-Board DSP & Verification

The bare-metal firmware in [`firmware/ecg_app/`](firmware/ecg_app) builds an FSBL (`30,240 B` signed) and Secure Application (`417,408 B` signed, `39.75%` ROM / `3.25%` `AXISRAM1`):

- **Physiological Pacing & Display (`800×480` RGB565 in `AXISRAM2` `0x34100000`):** Steps beat replay using actual `demo_rr_ms` (`300–1800 ms`), color-codes the scrolling trace (`green` `N`, `amber` `S`, `red` `V`), and displays **`NORM(N)` / `SUPR(S)` / `VENT(V)`** badges, `TOT/N/S/V` counters, HR (BPM), NPU `inf_us`, and a latched alert banner (`! ALERT (S/V) !`).
- **Live 360 Hz UART RX Streaming + On-Board Cortex-M55 DSP ([`ecg_dsp.c`](firmware/ecg_app/App/Src/ecg_dsp.c)):** Receives `S:<float_mv>\n` samples via `USART1` RX ring buffer, applies a **4-stage DF2T `0.5–40 Hz` Butterworth bandpass + Pan-Tompkins QRS detector** (`54`-sample MWI, adaptive `spki/npki`, `200 ms` refractory), builds 3-beat z-scored windows + 4 standardized R-R features on-chip, and feeds the NPU in `[STREAM]` mode.
- **Verification Status (v2 Hardware Verified):**
  - **Live flash-boot telemetry (`src=DEMO`, `/dev/ttyACM0`):** **`268–279 µs`** NPU latency (`~0.27 ms` per dual-input 9-epoch beat), live physiological R-R pacing (`hr=79..115 bpm`), `CFSR/HFSR = 0`, `s_ts_ready = 1`.
  - **Live `360 Hz` UART streaming (`src=UART`, `MIT-BIH 200` `10 s` bigeminy):** On-board Cortex-M55 `0.5–40 Hz` IIR + Pan-Tompkins QRS detected `11 / 11` beats cleanly (`V-N-V-N-V-N-V-N-V-N-V` at `99.3%–100.0%` confidence) and returned to `DEMO` on `CMD:DEMO`.
  - **CI Sanity Suite:** All checks in [`tests/test_ci_sanity.py`](tests/test_ci_sanity.py) pass (`pytorch/BN-fold`, `fp32/int8` ONNX demo parity, `quantization_report.json` thresholds).

### Hardware Photos (`docs/assets/`)

> Captured board photos should be saved under `docs/assets/` after flashing v2 (`BOOT0=L, BOOT1=L`):
> - `docs/assets/lcd_normal_103.jpg` — Normal rhythm (`rec=103`, `NORM(N)`, `LED_GREEN`)
> - `docs/assets/lcd_abnormal_alert.jpg` — Arrhythmia alert (`rec=200/214`, `SUPR(S)`/`VENT(V)` banner, `LED_RED`)
> - `docs/assets/lcd_uart_stream.jpg` — Live `360 Hz` UART `[STREAM]` mode with on-board Pan-Tompkins DSP

---

## Honest Limitations

- **`S` precision on unseen patients is low (`25.20%` `int8`, `29.84%` `fp32`):** False-positive `S` predictions on normal beats (`571` in `int8`) still occur when sinus rhythm fluctuates across patients.
- **`J` nodal premature beats (`51` Test beats, mostly `222`) remain at `0%` recall**, and Fusion beats (`F`: `27.95%` `int8` / `31.51%` `fp32`) remain challenging because `362 / 365` Test `F` beats belong to a single unseen patient (`213`).
- **Prototype scope:** Offline training uses `.atr` R-peaks; live Pan-Tompkins QRS detection runs on incoming `360 Hz` UART sample streams; paced patients and non-`MLII` leads are excluded.

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── .github/workflows/ci.yml     # GitHub Actions sanity test on push/PR
├── tests/test_ci_sanity.py      # PyTorch/BN-fold, ONNX parity, & metrics assertions
├── processed/
│   ├── prepare_dataset.py       # 3-beat context + 4 R-R features WFDB builder
│   ├── DATA_CARD.md             # Per-record beat & symbol distribution
│   └── data_card.json
├── training/
│   ├── model.py                 # Dual-input ECGTinyCNN + BN-folded QAT layers
│   ├── train_and_eval.py        # Augmented AAMI N/S/V training + QAT + ONNX export
│   └── metrics_summary.json
├── export/
│   ├── best_model.pt            # Float32 PyTorch checkpoint
│   ├── ecg_cnn_*fp32*.onnx      # Float32 & QAT ONNX exports
│   ├── ecg_cnn_int8_qdq.onnx    # Selected QAT per-channel INT8 QDQ ONNX
│   ├── quantize_onnx.py         # PTQ vs QAT evaluation & threshold tuning
│   ├── export_demo_header.py    # Generates demo_beats.h (Q10 context + R-R feats)
│   └── quantization_report.json
├── scripts/
│   └── stream_ecg_uart.py       # Host 360 Hz MIT-BIH / synthetic UART streamer
├── firmware/
│   ├── stedgeai_out/            # ST Edge AI Core C/NPU output (9/9 HW epochs)
│   └── ecg_app/                 # STM32N6570-DK FSBL + Secure App
│       ├── Makefile             # Portable STEDGEAI_DIR / GCC_PATH / CUBEPROG_DIR
│       ├── flash.sh             # Build, sign (-hv 2.3 -align), and flash via SWD
│       ├── FSBL/
│       ├── App/                 # main.c, ecg_dsp.{h,c}, ui_gfx.c, demo_beats.h
│       ├── Drivers/
│       └── Middlewares/ST/
└── docs/
    ├── PHASE_A_REPORT.md .. PHASE_E_REPORT.md
    └── figures/
```

---

## Reproducing End-to-End

### Prerequisites

- **Python:** `3.10+` with virtual environment (see [`requirements.txt`](requirements.txt); add `pyserial` for UART streaming and `pytest` for running `pytest` directly)
- **Dataset:** Download the [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/) into `data/mit-bih-arrhythmia-database-1.0.0/`
- **ST Tools (Phases C–E, configurable via environment or `make` vars):**
  - `STEdgeAI Core v4.1` (`STEDGEAI_DIR=/opt/ST/STEdgeAI/4.1`)
  - `arm-none-eabi-gcc 13.3.1+` (`GCC_PATH` or `CUBEIDE_GNU_TOOLS`)
  - `STM32CubeProgrammer v2.24.0+` (`CUBEPROG_DIR`)

### Commands

```bash
# 1. Clone with BSP component submodules
git clone --recurse-submodules https://github.com/Omganesh014/ECG-Arrhythmia-NPU-STM32N6570-DK.git
cd ECG-Arrhythmia-NPU-STM32N6570-DK

# 2. Phase A & B: Preprocess MIT-BIH (3-beat + RR), train + QAT, quantize int8
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python processed/prepare_dataset.py
.venv/bin/python training/train_and_eval.py
.venv/bin/python export/quantize_onnx.py
.venv/bin/python tests/test_ci_sanity.py

# 3. Phase C: Compile for STM32N6 Neural-ART NPU (9/9 pure HW epochs)
${STEDGEAI_DIR:-/opt/ST/STEdgeAI/4.1}/Utilities/linux/stedgeai generate \
  --model export/ecg_cnn_int8_qdq.onnx \
  --target stm32n6 \
  --st-neural-art n6-noextmem@${STEDGEAI_DIR:-/opt/ST/STEdgeAI/4.1}/Utilities/scripts/N6_scripts/user_neuralart.json \
  --output firmware/stedgeai_out \
  --workspace /tmp/stedgeai_ws

# 4. Phases D & E: Export demo beats, build, sign (-hv 2.3 -align), and flash
#    (Put board in DEV mode: BOOT0=LEFT, BOOT1=RIGHT, press NRST)
.venv/bin/python export/export_demo_header.py
./firmware/ecg_app/flash.sh
#    (After flashing: set BOOT0=LEFT, BOOT1=LEFT, press NRST)

# 5. Optional: Stream continuous 360 Hz MIT-BIH or synthetic ECG over USB-VCP
.venv/bin/pip install pyserial
.venv/bin/python scripts/stream_ecg_uart.py --port /dev/ttyACM0 --record 200 --seconds 20
```

---

## Phase Reports

- [Phase A — Dataset, Augmentation, 3-Class Training & Eval](docs/PHASE_A_REPORT.md)
- [Phase B — QAT + Static QDQ `int8` Quantization](docs/PHASE_B_REPORT.md)
- [Phase C — ST Edge AI Core NPU Compilation](docs/PHASE_C_REPORT.md)
- [Phase D — `STM32N6570-DK` Firmware, On-Board DSP & Build](docs/PHASE_D_REPORT.md)
- [Phase E — Hardware Deployment & Verification](docs/PHASE_E_REPORT.md)
