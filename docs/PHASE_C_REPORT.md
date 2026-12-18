# Phase C Report — ST Edge AI Core Compilation (`STM32N6570-DK` Neural-ART NPU)

> **Important Disclaimer:** This project is a **replay of pre-recorded MIT-BIH ECG data** and an academic embedded-AI prototype. It is **NOT a medical device** and **NOT intended for clinical diagnosis or patient monitoring**.

---

## 1. Compilation Configuration

* **Toolchain:** `ST Edge AI Core v4.1.0-20732` (`/opt/ST/STEdgeAI/4.1/Utilities/linux/stedgeai`, Neural-ART compiler `1.1.5-11`)
* **Input ONNX model:** [ecg_cnn_int8_qdq.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_int8_qdq.onnx) (dual-input `ecg_ctx` + `rr_feats`, AAMI 3-class `[N, S, V]`)
* **Target & profile:** `--target stm32n6` with `n6-noextmem@/opt/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/user_neuralart.json` (`stm32n6__noextmem.mpool`)
  * *Why internal-SRAM placement is used:* Keeping all `23.33 KiB` NPU weights in `npuRAM5` (`0x342E0000`) and `18.84 KiB` activations in `npuRAM4` (`0x34270000`) executes all 9 epochs purely on the Neural-ART NPU without competing on `XSPI2` external Octo-SPI flash while the Cortex-M55 runs XIP code.
* **Output directory:** [stedgeai_out](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out)

---

## 2. Compilation & NPU Mapping Results

From [network_generate_report.txt](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network_generate_report.txt):

* **Epochs (Hardware vs CPU Fallback):**
  * **Total epochs:** `9`
  * **Pure hardware (`HW`) epochs:** **`9`** (`epoch_1..epoch_6`, `epoch_8..epoch_10`; `0` Epoch Controller blobs)
  * **Pure software (`-SW-` CPU fallback) epochs:** **`0`**
  * **Hybrid epochs:** **`0`**
* **Dual-Input / 3-Class Quantized I/O (`CHPos_First`, verified in `network.c` `LL_ATON_Get_Input_Buffers_Info`):**
  * **Input 0 (`ecg_ctx` / `Input_7_out_0`):** `i8<1x3x1x256>` (`768 Bytes`), `scale = 0.044863787`, `zp = -23`
  * **Input 1 (`rr_feats` / `Input_0_out_0`):** `i8<1x4x1x1>` (`4 Bytes`), `scale = 0.031120284`, `zp = -55`
  * **Output (`logits` / `Quantize_54_out_0`):** `i8<1x3>` (`3 Bytes`, `[N, S, V]`), `scale = 0.076772958`, `zp = -20`
* **Memory Footprint (`stm32n6__noextmem.mpool`):**
  * **`npuRAM4` (`0x34270000 - 0x34274B60`):** **`18.844 kB`** / `448.000 kB` (`4.21%` used, activations)
  * **`npuRAM5` (`0x342E0000 - 0x342E5D60`):** **`23.329 kB`** / `448.000 kB` (`5.21%` used, weights)
  * **`octoFlash` (`0x71000000`):** `0 B`
  * **Total NPU SRAM used:** **`42.173 kB`** (`1,296,027` MACCs)

---

## 3. Generated Files

* [network.c](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network.c) (`174,244 B`) & [network.h](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network.h)
* [stai_network.c](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/stai_network.c) & [stai_network.h](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/stai_network.h)
* [network_atonbuf.AXISRAM5.raw](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network_atonbuf.AXISRAM5.raw) (`23,889 B` raw weights, converted into [network_weights_ram5.h](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/App/Inc/network_weights_ram5.h) and copied to `0x342E0000` at boot)
* [network_c_info.json](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network_c_info.json) & [network_generate_report.txt](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network_generate_report.txt)

---

## 4. Exact Command to Reproduce Phase C

```bash
/opt/ST/STEdgeAI/4.1/Utilities/linux/stedgeai generate \
  --model export/ecg_cnn_int8_qdq.onnx \
  --target stm32n6 \
  --st-neural-art n6-noextmem@/opt/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/user_neuralart.json \
  --output firmware/stedgeai_out \
  --workspace /tmp/stedgeai_ws
```
