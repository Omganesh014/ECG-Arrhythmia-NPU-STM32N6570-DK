# ECG Arrhythmia Detection & Alert Prototype on STM32N6570-DK Neural-ART NPU

[![Target](https://img.shields.io/badge/Target-STM32N6570--DK-03234B?style=flat-square&logo=stmicroelectronics)](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html)
[![NPU](https://img.shields.io/badge/NPU-Neural--ART%20(7%2F7%20HW%20Epochs)-0071C5?style=flat-square)](docs/PHASE_C_REPORT.md)
[![Latency](https://img.shields.io/badge/Inference%20Latency-220--227%20%C2%B5s%2Fbeat-2EA44F?style=flat-square)](docs/PHASE_E_REPORT.md)
[![Quantization](https://img.shields.io/badge/ONNX-Static%20INT8%20QDQ%20(37.5%20KB)-005CED?style=flat-square)](docs/PHASE_B_REPORT.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-ECGTinyCNN%20(22k%20params)-EE4C2C?style=flat-square&logo=pytorch)](training/model.py)
[![Dataset](https://img.shields.io/badge/Dataset-MIT--BIH%20Arrhythmia-6F42C1?style=flat-square)](processed/DATA_CARD.md)

> [!CAUTION]
> **Academic Prototype Disclaimer:** This project replays pre-recorded single-lead (`MLII`) ECG beats from the MIT-BIH Arrhythmia Database on an `STM32N6570-DK` development kit. It is **not a medical device** and is **not intended for clinical diagnosis or patient monitoring**.

An end-to-end embedded Edge-AI pipeline—from patient-wise ECG preprocessing and PyTorch training to static `int8` QDQ quantization, ST Edge AI Neural-ART NPU compilation, and bare-metal `STM32N6570-DK` firmware with a live `800×480` scrolling LCD waveform monitor, capacitive touch controls, alert LEDs, and `115200` baud UART telemetry.

---

## Table of Contents

- [Highlights](#highlights)
- [End-to-End Pipeline](#end-to-end-pipeline)
- [Dataset & Patient-Wise Split](#dataset--patient-wise-split)
- [Model Architecture & Quantization Results](#model-architecture--quantization-results)
- [Neural-ART NPU Compilation & Memory Map](#neural-art-npu-compilation--memory-map)
- [Firmware Features & Live Hardware Verification](#firmware-features--live-hardware-verification)
- [Honest Limitations](#honest-limitations)
- [Repository Structure](#repository-structure)
- [Reproducing End-to-End](#reproducing-end-to-end)
- [Phase Reports](#phase-reports)

---

## Highlights

| Stage | Result | Key Detail |
|---|---|---|
| **Dataset Split** | `100,677` beats (`44` non-paced records) | Strict patient-wise split (`26` Train / `9` Val / `9` Test), zero leakage |
| **Float32 Model** | **`94.72%`** Test accuracy, **`0.8222`** macro-F1 | `22,034` params (`21,874` BN-folded); `83.44%` PVC (`V`) recall |
| **Static `int8` QDQ** | **`94.06%`** Test accuracy (`-0.66%`), **`99.17%`** FP32 agreement | `37,463 B` ONNX (`59.5%` smaller than `92,438 B` simplified FP32) |
| **NPU Compilation** | **`7 / 7` pure HW epochs (`0` CPU fallbacks)** | `40.282 kB` internal NPU SRAM (`npuRAM4` + `npuRAM5`), `1.16M` MACCs |
| **Live Hardware** | **`220–227 µs` per beat** (`~0.22 ms`, mean `221.7 µs`) | `800×480` RGB565 LCD (`AXISRAM2`), `GT911` touch UI, UART stream |

---

## End-to-End Pipeline

```mermaid
flowchart LR
    A["MIT-BIH WFDB<br/>(44 records, 360 Hz MLII)"] --> B["0.5-40 Hz Bandpass<br/>256-sample Beats + Z-Score"]
    B --> C["PyTorch ECGTinyCNN<br/>(Patient-wise Train/Val)"]
    C --> D["ONNX Export + BN Fold<br/>(92.4 KB float32)"]
    D --> E["Static INT8 QDQ<br/>(300 Train Calib Beats, 37.5 KB)"]
    E --> F["ST Edge AI Core v4.1<br/>(7/7 Neural-ART HW Epochs)"]
    F --> G["STM32N6570-DK Firmware<br/>(FSBL + Secure App + LCD UI)"]
```

---

## Dataset & Patient-Wise Split

Data comes from **44 non-paced records** (`43` distinct patients; records `201` and `202` belong to the same patient and remain together in Train) from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). Paced records (`102`, `104`, `107`, `217`) and supplementary `x_mitdb/` records are excluded.

- **Signal & Filtering:** Single-lead `MLII` at native `360 Hz`, filtered with a 4th-order zero-phase Butterworth bandpass (`0.5–40.0 Hz`).
- **Beat Windowing:** Fixed `256`-sample windows (`[-96, +160)` around each R-peak, `~0.711 s`), normalized per beat with z-score `(x - mean) / (std + 1e-6)`.
- **Binary Mapping:**
  - `0 — Normal`: `{N, L, R, e, j}`
  - `1 — Abnormal`: `{A, a, J, S, V, E, F}`

| Split | Patients / Records | Total Beats | Normal (`0`) | Abnormal (`1`) | Abnormal % | Tensor Shape |
|---|---|---:|---:|---:|---:|---|
| **Train** | 26 (`101..232`, incl. `201+202`) | `59,546` | `52,663` | `6,883` | `11.56%` | `(59546, 1, 256)` |
| **Validation** | 9 (`100, 111, 117, 121, 209, 212, 219, 228, 233`) | `20,826` | `19,119` | `1,707` | `8.20%` | `(20826, 1, 256)` |
| **Test (Unseen)** | 9 (`103, 113, 123, 200, 213, 214, 222, 231, 234`) | `20,305` | `18,304` | `2,001` | `9.85%` | `(20305, 1, 256)` |

See [processed/DATA_CARD.md](processed/DATA_CARD.md) and [processed/data_card.json](processed/data_card.json) for full per-record counts.

---

## Model Architecture & Quantization Results

[`ECGTinyCNN`](training/model.py) is a compact 4-block 1D CNN written with height-1 `Conv2d` layers for clean Neural-ART NPU lowering:

```text
Input (1, 1, 1, 256)
  ├─ Conv2d(1→16, 1×7)  + BN + ReLU + MaxPool(1×2)
  ├─ Conv2d(16→32, 1×5) + BN + ReLU + MaxPool(1×2)
  ├─ Conv2d(32→48, 1×5) + BN + ReLU + MaxPool(1×2)
  ├─ Conv2d(48→64, 1×3) + BN + ReLU + AvgPool(1×32)
  └─ Flatten → Linear(64→32) + ReLU → Linear(32→2)
```

Hyperparameters (`pos_weight=1.0`, `epoch=2`, decision threshold `P(Abnormal) >= 0.45`) and quantization calibration (`MinMax`, `per_channel=False`, `300` Train-only calibration beats) were selected strictly on the Validation split before evaluating Test once.

### Unseen Test Evaluation (`20,305` Beats @ `threshold = 0.45`)

| Metric | `float32` ONNX | Static `int8` QDQ ONNX | Delta (`int8 - fp32`) |
|---|---:|---:|---:|
| **Accuracy** | **94.72%** | **94.06%** | `-0.66%` |
| **Macro-F1** | **0.8222** | **0.8086** | `-0.0136` |
| **ROC-AUC** | `0.8349` | **`0.8381`** | `+0.0032` |
| **PR-AUC** | `0.6535` | `0.6456` | `-0.0079` |
| **Normal Precision / Recall** | `95.29%` / `99.04%` | `95.32%` / `98.24%` | `+0.03%` / `-0.81%` |
| **Abnormal Precision / Recall** | `86.32%` / `55.17%` | `77.59%` / `55.87%` | `-8.73%` / `+0.70%` |
| **ONNX File Size** | `92,438 B` | **`37,463 B`** | **`-59.5%`** |

- **`int8` vs `float32` prediction agreement on Test:** **`99.17%`** (`mean_abs_logit_diff = 0.0669`)

<p align="center">
  <img src="docs/figures/training_curves.png" alt="Training Curves" width="48%" />
  <img src="docs/figures/confusion_matrix_test.png" alt="Test Confusion Matrix" width="48%" />
</p>
<p align="center">
  <img src="docs/figures/roc_pr_curves_test.png" alt="ROC and PR Curves" width="48%" />
  <img src="docs/figures/sample_beats_test.png" alt="Sample Test Beats" width="48%" />
</p>

---

## Neural-ART NPU Compilation & Memory Map

Compiled using `ST Edge AI Core v4.1.0-20732` (`--target stm32n6`, profile `n6-noextmem`):

- **Execution Mapping:** **`7 / 7` pure hardware (`HW`) epochs**, **`0` CPU fallback (`SW`) epochs**, `0` Epoch Controller blobs, `1,156,481` MACCs.
- **On-Chip SRAM Footprint (Zero External Flash/RAM NPU Traffic):**
  - `npuRAM4` (`0x34270000`, activations): **`18.250 kB`** / `448.0 kB` (`4.07%`)
  - `npuRAM5` (`0x342E0000`, weights): **`22.032 kB`** / `448.0 kB` (`4.92%`)
  - Total NPU SRAM: **`40.282 kB`**
- **Quantized I/O Tensors:**
  - Input: `int8[1, 1, 1, 256]` (`scale = 0.046061296`, `zp = -19`)
  - Output: `int8[1, 2]` (`scale = 0.039569140`, `zp = -13`)

---

## Firmware Features & Live Hardware Verification

The bare-metal firmware in [`firmware/ecg_app/`](firmware/ecg_app) consists of a RAM-resident **FSBL** (`0x70000000` → `0x34180000`, `600/800 MHz` clocks + `XSPI2` XIP setup) and a Secure **ECG Application** (`0x70100400`, `297,792 B` binary) replaying `200` unseen held-out Test beats (`103, 200, 213, 214, 231`).

- **Display (`800×480` RGB565 LTDC in `AXISRAM2` `0x34100000`):** Scrolling ECG waveform (green for Normal, red for Abnormal), `NORMAL` / `ABNORMAL` classification badge, confidence %, heart rate (BPM), `TOT`/`NORM`/`ABN` counters, beat/record info, NPU latency (`µs`), and latched red `! ARRHYTHMIA ALERT !` banner.
- **Touch Controls (`GT911`):** `PLAY/PAUSE`, `NEXT REC`, `ACK ALERT`, `RESET`.
- **Status LEDs & UART:** `LED_GREEN` (Normal) / latched `LED_RED` (Abnormal); `USART1` (`115200 8N1`) telemetry per beat.

### Measured Live UART Capture (`/dev/ttyACM0`)

```text
BEAT 055/200 rec=200 true=N pred=NORMAL conf=99.6% p_abn=0.004 hr=95.2bpm inf_us=222
BEAT 056/200 rec=200 true=V pred=ABNORMAL conf=87.9% p_abn=0.879 hr=99.6bpm inf_us=222
BEAT 057/200 rec=200 true=N pred=NORMAL conf=99.5% p_abn=0.005 hr=87.5bpm inf_us=222
BEAT 058/200 rec=200 true=V pred=NORMAL conf=72.9% p_abn=0.271 hr=89.2bpm inf_us=220
TOUCH x=481 y=430
BEAT 059/200 rec=200 true=V pred=ABNORMAL conf=78.7% p_abn=0.787 hr=81.9bpm inf_us=226
TOUCH x=322 y=432
BEAT 081/200 rec=213 true=F pred=NORMAL conf=99.8% p_abn=0.002 hr=82.8bpm inf_us=227
BEAT 123/200 rec=214 true=V pred=ABNORMAL conf=99.6% p_abn=0.996 hr=96.1bpm inf_us=223
```

- **Measured NPU latency:** **`220–227 µs`** per beat (mean **`221.7 µs`**)
- **Fault registers via SWD:** `CFSR = 0x00000000`, `HFSR = 0x00000000`

---

## Honest Limitations

- **Overall Abnormal recall is `55.17%` (`float32`) / `55.87%` (`int8`):** While ventricular premature contractions (`V`, `1,310` Test beats) achieve **`83.44%`** recall, supraventricular premature beats (`A`, `J`, `a`: `0%` recall) and fusion beats (`F`: `3.01%` recall) are missed.
- **Root cause:** Isolated `256`-sample windows remove **R-R interval timing context** (essential for distinguishing `A`/`J` beats whose QRS morphology looks nearly normal), and nearly all Test `F` beats (`362 / 365`) come from a single unseen patient (`213`).
- **Prototype scope:** R-peak locations come from MIT-BIH `.atr` annotations rather than a live QRS detector, and paced patients were excluded.

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── processed/
│   ├── prepare_dataset.py       # Patient-wise WFDB preprocessing & .npz generation
│   ├── DATA_CARD.md             # Per-record beat & symbol distribution
│   └── data_card.json
├── training/
│   ├── model.py                 # ECGTinyCNN (height-1 Conv2d NPU-friendly CNN)
│   ├── train_and_eval.py        # Training, val selection, test eval, ONNX export
│   └── metrics_summary.json
├── export/
│   ├── best_model.pt            # PyTorch checkpoint
│   ├── ecg_cnn_fp32*.onnx       # Raw, simplified, and preprocessed float32 ONNX
│   ├── ecg_cnn_int8_qdq.onnx    # Selected static INT8 QDQ model (MinMax per-tensor)
│   ├── quantize_onnx.py         # Static QDQ quantization & val/test evaluation
│   ├── export_demo_header.py    # Generates firmware/ecg_app/App/Inc/demo_beats.h
│   ├── calib_beats.npz          # 300 Train-only calibration beats
│   ├── demo_test_beats.npz      # 200 unseen Test beats for on-board replay
│   └── quantization_report.json
├── firmware/
│   ├── stedgeai_out/            # ST Edge AI Core C/NPU output (n6-noextmem)
│   ├── stedgeai_analyze/        # Initial analyze report artifacts
│   └── ecg_app/                 # STM32N6570-DK FSBL + Secure App
│       ├── Makefile
│       ├── flash.sh             # Build, sign (-hv 2.3 -align), and flash via SWD
│       ├── FSBL/                # First-stage bootloader (SRAM + XSPI2 XIP)
│       ├── App/                 # NPU inference, LTDC UI (ui_gfx.c), GT911 touch, UART
│       ├── Drivers/             # STM32N6xx HAL, CMSIS, BSP (Common/gt911/rk050hr18 submodules)
│       └── Middlewares/ST/      # STM32_ExtMem_Manager & AI headers / ll_aton runtime
└── docs/
    ├── PHASE_A_REPORT.md        # Preprocessing, training, float32 evaluation
    ├── PHASE_B_REPORT.md        # Static QDQ int8 quantization
    ├── PHASE_C_REPORT.md        # ST Edge AI Core NPU mapping
    ├── PHASE_D_REPORT.md        # Firmware architecture & build
    ├── PHASE_E_REPORT.md        # Live STM32N6570-DK hardware verification
    ├── NEXT_STEPS.md
    └── figures/                 # Evaluation plots
```

---

## Reproducing End-to-End

### Prerequisites

- **Python:** `3.10+` with virtual environment (see [`requirements.txt`](requirements.txt))
- **Dataset:** Download the [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/) into `data/mit-bih-arrhythmia-database-1.0.0/`
- **ST Tools (Phases C–E):**
  - `ST Edge AI Core v4.1` (`/opt/ST/STEdgeAI/4.1/`)
  - `arm-none-eabi-gcc` (`13.3.1` via STM32CubeIDE)
  - `STM32CubeProgrammer v2.24.0+` (`STM32_SigningTool_CLI` & `STM32_Programmer_CLI`)
  - `STM32N6570-DK` board

### Commands

```bash
# 1. Clone with BSP component submodules
git clone --recurse-submodules https://github.com/Omganesh014/ECG-Arrhythmia-NPU-STM32N6570-DK.git
cd ECG-Arrhythmia-NPU-STM32N6570-DK

# 2. Phase A: Preprocess MIT-BIH, train float32 model, evaluate, export ONNX
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python processed/prepare_dataset.py
.venv/bin/python training/train_and_eval.py

# 3. Phase B: Static INT8 QDQ quantization & validation/test comparison
.venv/bin/python export/quantize_onnx.py

# 4. Phase C: Compile for STM32N6 Neural-ART NPU (internal SRAM only)
/opt/ST/STEdgeAI/4.1/Utilities/linux/stedgeai generate \
  --model export/ecg_cnn_int8_qdq.onnx \
  --target stm32n6 \
  --st-neural-art n6-noextmem@/opt/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/user_neuralart.json \
  --output firmware/stedgeai_out \
  --workspace /tmp/stedgeai_ws

# 5. Phases D & E: Export demo beats, build, sign (-hv 2.3 -align), and flash
#    (Put board in DEV mode: BOOT0=LEFT, BOOT1=RIGHT, press NRST)
.venv/bin/python export/export_demo_header.py
./firmware/ecg_app/flash.sh
#    (After flashing: set BOOT0=LEFT, BOOT1=LEFT, press NRST; UART on 115200 8N1)
```

---

## Phase Reports

- [Phase A — Dataset, Training & Float32 Evaluation](docs/PHASE_A_REPORT.md)
- [Phase B — Static QDQ `int8` Quantization](docs/PHASE_B_REPORT.md)
- [Phase C — ST Edge AI Core NPU Compilation](docs/PHASE_C_REPORT.md)
- [Phase D — `STM32N6570-DK` Firmware & Build](docs/PHASE_D_REPORT.md)
- [Phase E — Hardware Deployment & Live Verification](docs/PHASE_E_REPORT.md)
