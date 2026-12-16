# Phases B–E Implementation Guide (`STM32N6570-DK` Neural-ART NPU)

> **Status:** Guidance only — **do not run until you say `"go phase B"`**.
> **Important Disclaimer:** This system replays pre-recorded ECG beats as an academic embedded-AI prototype. It is **not a medical device** and **not for clinical diagnosis**.

Steps marked **`[BY HAND]`** require physical action or interactive GUI steps by you (cables, boot switches, STM32CubeProgrammer). Items whose exact filename/offset depends on your installed ST tool or `STM32CubeN6` / `STM32N6-GettingStarted` release are explicitly marked **`[unverified — verify in your installed ST README]`**.

---

## Phase B — Quantise (`float32` ONNX → Static QDQ `int8` ONNX)

### Goal
Quantize [export/ecg_cnn_fp32_sim.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_fp32_sim.onnx) to static QDQ `int8` using the 300 Train calibration beats ([export/calib_beats.npy](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/calib_beats.npy)) — already preprocessed identically (`0.5–40 Hz` bandpass + per-beat z-score, shape `(1, 1, 1, 256)`) — and measure `int8` vs `float32` accuracy/recall/F1 on `processed/test.npz`.

### Exact Commands (to implement and run when you say `"go phase B"`)
Create `export/quantize_onnx.py` using `onnxruntime.quantization` (already installed: `onnxruntime 1.32.0`):
- `QuantFormat.QDQ`
- `activation_type=QuantType.QInt8`, `weight_type=QuantType.QInt8`
- `per_channel=True` (recommended for Conv2d on Neural-ART NPU; fall back to `False` only if an ST Edge AI version rejects it)
- `calibrate_method=CalibrationMethod.MinMax` (or compare `MinMax` vs `Entropy` on `val.npz` first)
- Input reader feeding `{"ecg_beat": calib_x[i:i+1]}` for `i in range(300)`

```bash
.venv/bin/python export/quantize_onnx.py
```

### Expected Result
- Produces `export/ecg_cnn_int8_qdq.onnx` (~25–35 KB).
- `int8` accuracy, macro-F1, and Abnormal recall on `processed/test.npz` should stay within ~`0.5–1.5%` of the `float32` baseline (`94.72%` acc, `0.8222` macro-F1, `55.17%` abnormal recall at `thr=0.45`).

### How to Verify
- Run `onnx.checker.check_model("export/ecg_cnn_int8_qdq.onnx")`.
- Run `onnxruntime.InferenceSession` on both `ecg_cnn_fp32_sim.onnx` and `ecg_cnn_int8_qdq.onnx` over all `20,305` Test beats and print side-by-side Accuracy, Macro-F1, Normal/Abnormal Precision/Recall/F1, and prediction agreement %.

### Common Errors
- **Calibration shape mismatch:** Passing `(300, 1, 256)` instead of `(1, 1, 1, 256)` one sample at a time fails shape inference (`calib_beats.npy` is `(300, 1, 1, 256)` — slice `i:i+1`).
- **Wrong preprocessing:** Never pass raw ADC integers or un-normalized mV beats; calibration beats must match `float32` z-score inputs.

---

## Phase C — NPU Compile (ST Edge AI Core for `STM32N6570-DK`)

### Prerequisites **`[BY HAND]`**
- Download & install **ST Edge AI Core** (CLI `stedgeai`) and **STM32CubeN6** / ST's **`STM32N6-GettingStarted-*`** repository on your PC (no ST tools were found in `/opt` or `~` during Phase A).
- Add `stedgeai` to your `PATH`.

### Goal
Analyze and compile `export/ecg_cnn_int8_qdq.onnx` for the **STM32N6 Neural-ART NPU** using the `STM32N6570-DK` memory-map JSON/pool config.
> **Critical Adaptation Note:** Our input is a **1D ECG beat `(1, 1, 1, 256)` (`float32` input quantized by the QDQ input node to `int8`)**, **not** a camera RGB `uint8` image! Do **not** copy image resizing, YUV/RGB conversion, `/255.0`, or `uint8` camera input flags from ST's vision examples. Our model already uses height-1 `Conv2d` instead of `Conv1d` so layers map natively to the NPU.

### Exact Commands
1. Inspect ST Edge AI CLI and target memory-map file path inside your cloned ST Getting Started repo:
```bash
stedgeai --version
ls <STM32N6-GettingStarted>/Utilities/AI_Resources/   # [unverified — exact subfolder varies by ST repo]
```
2. Analyze the quantized ONNX model first:
```bash
stedgeai analyze \
  --model export/ecg_cnn_int8_qdq.onnx \
  --target stm32n6 \
  --st-neural-art default@<path_to_user_neuralart_STM32N6570-DK.json> \
  --output firmware/stedgeai_analyze
```
3. Generate C code and weight binary for Neural-ART:
```bash
stedgeai generate \
  --model export/ecg_cnn_int8_qdq.onnx \
  --target stm32n6 \
  --st-neural-art default@<path_to_user_neuralart_STM32N6570-DK.json> \
  --output firmware/stedgeai_out
```
*(Exact `.json` filename, e.g. `user_neuralart_STM32N6570-DK.json`, and optional flags such as `--input-data-type` or `--no-inputs-allocation` depend on your ST Edge AI Core version — `[unverified — check stedgeai generate --help and ST repo README]`.)*

### Expected Result
- Generates `network.c`, `network.h`, `network_ecblobs.h` (or equivalent NPU command stream files), `network_atonbuf.xSPI2.raw` / `network_data.xSPI2.bin` (weights for external Octo-SPI flash at `0x70000000+`), and `network_generate_report.txt`.
- Weights (~`21.4 KB`) and activation buffers fit comfortably in internal NPURAM (`AXISRAM3`–`AXISRAM6`) / external flash.

### How to Verify
- Open `firmware/stedgeai_out/network_generate_report.txt`:
  - Check **Epoch table**: confirm `Conv` / `MaxPool` / `AveragePool` / `Gemm` layers run as hardware NPU epochs (`pure_hw` / Neural-ART) and look for any **`-SW-`** CPU fallback epochs.
  - Verify input/output tensor scale & zero-point in `network.h` match `ecg_cnn_int8_qdq.onnx`.

### Common Errors
- **CPU fallbacks (`-SW-`) on `Conv1d` or `Gemm`:** We already reshaped to height-1 `Conv2d`; if `Flatten`+`Gemm` falls back to CPU, it is tiny (`64→32→2`), or you can replace `Linear` with `1×1 Conv2d` and re-export if zero fallbacks are desired.
- **Wrong `.json` memory map:** Using a Nucleo or wrong board `.json` causes SRAM/AXISRAM linker overlap later in Phase D/E.
- **Image uint8 mismatch:** Copying `--input-data-type uint8` from vision demos corrupts signed z-score ECG amplitudes (`-3.0` to `+6.0`).

---

## Phase D — Firmware (`STM32N6570-DK` Application)

### Goal
Start from ST's official **`STM32N6-GettingStarted-*`** project (`STM32N6570-DK` target), remove camera/DCMIPP capture, embed the 200 unseen held-out test beats ([export/demo_test_beats.npz](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/demo_test_beats.npz)), run Neural-ART inference per beat, and drive the LCD, touch UI, LEDs, and UART.

### Hardware Facts Verified from ST Docs
- **LCD:** 5-inch `800×480` RGB LTDC display (`MB1860` / `RK050HR18-CTG` with `ST7262-G4`).
- **Touch controller:** **`GT911`** capacitive touch via BSP (`stm32n6570_discovery_ts.c`).
- **User LEDs:** **2 user LEDs** (`LED1`, `LED2`).
- **UART:** On-board **STLINK-V3EC** USB Virtual COM Port (`VCP`).

### Firmware Changes to Implement (when you say `"go phase D"`)
1. Generate `firmware/Inc/demo_beats.h` from `export/demo_test_beats.npz` containing:
   - `const float demo_beats[200][256]` (~`200 KB`)
   - `const uint8_t demo_labels[200]`, `const char demo_symbols[200]`, `const uint16_t demo_rec_ids[200]`, `const float demo_rr_ms[200]`
2. Replace camera frame input with a beat feeder loop (1 beat every ~700–1000 ms or scaled by `rr_ms` when Playing):
   - Quantize `demo_beats[idx][0..255]` using the `network.h` input `(scale, zero_point)` into `int8` NPU input buffer (or pass float if NPU wrapper handles input quantize).
   - Run `LL_ATON_RT_Main(...)` / ST Edge AI inference (`[unverified — exact API call name depends on ST Edge AI Core version]`).
   - Dequantize 2-class output logits, compute `softmax`, and compare `P(Abnormal) >= 0.45` (winning Phase A threshold).
3. **LCD (`800×480`) UI:**
   - **Scrolling ECG trace** across a waveform plot region (showing normalized `MLII` replay).
   - **Large `NORMAL` / `ABNORMAL` label + confidence %**.
   - **Heart rate (BPM)** from valid `rr_ms` (`60000.0f / rr_ms`, smoothed across recent beats).
   - **Beat counters:** `Total`, `Normal`, `Abnormal` (plus current record ID & true annotation symbol for demo verification).
   - **Red alert banner** latched/shown when an `ABNORMAL` beat is detected (cleared by `Acknowledge` or `Reset`).
   - **Touch buttons (`GT911`):** `Play/Pause`, `Next record`, `Acknowledge`, `Reset`.
4. **LEDs & UART:**
   - **LEDs:** Green LED on `NORMAL`, Red/Alert LED blinking or latched on `ABNORMAL` until `Acknowledge` (`[unverified — check exact BSP_LED_On(LED_GREEN / LED_RED) enum in stm32n6570_discovery.h]`).
   - **UART (STLINK VCP, e.g. 115200 8N1):** Print one CSV/log line per beat:
     `beat=<idx>,rec=<rec_id>,true=<sym>,pred=<NORMAL|ABNORMAL>,p_abn=<0.xxx>,hr_bpm=<xx.x>,inf_us=<xxx>`

### How to Verify
- Build the firmware project cleanly (`0` errors) using STM32CubeIDE or CMake/GCC (`arm-none-eabi-gcc`) per the ST Getting Started README.

---

## Phase E — Build, Sign, and Flash (`STM32N6570-DK`)

### Hardware Setup **`[BY HAND]`**
1. Connect **USB-C cable** from your PC to the **STLINK-V3EC** USB-C port on `STM32N6570-DK` (ensure board power jumper matches USB power; check ST User Manual `UM3300` — `[unverified — confirm port/jumper label on your board silkscreen]`).
2. Set **`BOOT1` switch to HIGH / Dev Mode (position `2-3`)** so STM32CubeProgrammer can connect over SWD (`BOOT0` in `1-2`).

### Exact Build, Sign & Flash Commands
*(Addresses and filenames below follow ST's `STM32N6-GettingStarted` layout using `MX66UW1G45G_STM32N6570-DK.stldr`; **`[unverified — verify exact offsets `0x70000000`, `0x70100000`, `0x70200000` and binary names in your cloned ST repo README before running]`**.)*

1. Build FSBL and Application (`make` / `cmake --build` / STM32CubeIDE).
2. Sign binaries with `STM32_SigningTool_CLI` (from STM32CubeProgrammer `bin/`, note `-hv 2.3` and **`-align`** required for STM32CubeProgrammer `>= v2.21.0`):
```bash
STM32_SigningTool_CLI -bin build/FSBL.bin -nk -of 0x80000000 -t fsbl -o build/fsbl-trusted.bin -hv 2.3 -dump build/fsbl-trusted.bin -align
STM32_SigningTool_CLI -bin build/App.bin  -nk -of 0x80000000 -t fsbl -o build/app-trusted.bin  -hv 2.3 -dump build/app-trusted.bin  -align
```
*(Wait: check your ST repo Makefile/README whether the app uses `-t fsbl` or `-t ssbl` / `-t appli` and its exact `-of` flag — `[unverified]`.)*
3. Flash to external Octo-SPI NOR flash (`MX66UW1G45G_STM32N6570-DK.stldr`) **`[BY HAND if using GUI, or run CLI with board in Dev Mode]`**:
```bash
export DKEL="<STM32CubeProgrammer>/bin/ExternalLoader/MX66UW1G45G_STM32N6570-DK.stldr"

# 1. FSBL at 0x70000000
STM32_Programmer_CLI -c port=SWD mode=HOTPLUG -el "$DKEL" -hardRst -w build/fsbl-trusted.bin 0x70000000

# 2. Signed Application [unverified offset — check ST README, commonly 0x70100000]
STM32_Programmer_CLI -c port=SWD mode=HOTPLUG -el "$DKEL" -hardRst -w build/app-trusted.bin 0x70100000

# 3. Neural-ART Network Weights [unverified offset — check ST README / linker script, commonly 0x70200000]
STM32_Programmer_CLI -c port=SWD mode=HOTPLUG -el "$DKEL" -hardRst -w firmware/stedgeai_out/network_data.hex
```
4. **Switch to Flash Boot Mode `[BY HAND]`:**
   - Unplug USB / power off.
   - Set **`BOOT0 = Low (1-2)`** and **`BOOT1 = Low (1-2)`**.
   - Reconnect USB-C (or press Reset) to boot from external flash.

### Common Errors
- **ST-LINK cannot connect / `DEV_CONNECT_ERR`:** `BOOT1` is still in Flash mode (`1-2`) instead of Dev mode (`2-3`), or wrong USB-C port used.
- **Board flashes OK but black screen after reset:** Forgot `-align` in `STM32_SigningTool_CLI`, forgot to switch `BOOT1` back to `1-2`, or flashed weights/app to an offset that disagrees with FSBL/linker script.
- **Garbled UART output:** Wrong baud rate (check `115200` 8N1) or wrong `/dev/ttyACM*` device.

---

## Final Verification Checklist, Screenshots & Report Outline

### End-to-End Test Checklist
- [ ] Phase B `int8` QDQ ONNX parity matches `float32` within ~1% on `processed/test.npz`.
- [ ] Phase C `network_generate_report.txt` verified (check NPU epochs vs `-SW-` fallbacks).
- [ ] Cold boot from external flash with `BOOT0=0, BOOT1=0` (no debugger attached).
- [ ] LCD (`800×480`) renders scrolling ECG trace, `NORMAL`/`ABNORMAL`, confidence, BPM, and counters.
- [ ] Abnormal beat (`rec 200` or `214`) triggers red alert banner + alert LED.
- [ ] Touch buttons (`Play/Pause`, `Next record`, `Acknowledge`, `Reset`) respond accurately.
- [ ] UART VCP logs 1 clean line per beat matching LCD counters and PC Python test expectations.

### Screenshots / Photos to Collect
1. Phase A plots (`training_curves.png`, `confusion_matrix_test.png`, `roc_pr_curves_test.png`, `sample_beats_test.png`).
2. `stedgeai analyze` / `network_generate_report.txt` summary showing NPU epochs and RAM/Flash usage.
3. Photo of `STM32N6570-DK` LCD showing `NORMAL` state and `ABNORMAL` red alert banner + LEDs.
4. Screenshot of serial terminal showing per-beat UART output lines.

### Final Student Project Report Outline
1. Title & Medical-Device Prototype Disclaimer
2. Problem Statement & Hardware Target (`STM32N6570-DK` + Neural-ART NPU)
3. Dataset & Patient-Wise Split (`MIT-BIH`, zero patient leakage, preprocessing pipeline)
4. Model Design (`ECGTinyCNN`, NPU operator constraints, BN folding)
5. Training, Validation Tuning & Honest Test Results (including weak `A`/`J`/`F` recall analysis)
6. Static INT8 Quantization & ST Edge AI NPU Compilation Report
7. Embedded Firmware Architecture (Replay buffer, LCD/Touch UI, LEDs, UART) & Flashing
8. Live Hardware Verification, Limitations & Future Improvements (e.g., adding R-R timing features)
