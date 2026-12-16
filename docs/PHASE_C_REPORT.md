# Phase C Report — ST Edge AI Core Compilation (`STM32N6570-DK` Neural-ART NPU)

> **Important Disclaimer:** This project is a **replay of pre-recorded MIT-BIH ECG data** and an academic embedded-AI prototype. It is **NOT a medical device** and **NOT intended for clinical diagnosis or patient monitoring**.

---

## 1. Compilation Configuration

* **Toolchain:** `ST Edge AI Core v4.1.0-20732` (`/opt/ST/STEdgeAI/4.1/Utilities/linux/stedgeai`, Neural-ART compiler `1.1.5-11`)
* **Input ONNX model:** [export/ecg_cnn_int8_qdq.onnx](file:///home/acernitro/X3D/ACDMICS/MCES/proj/export/ecg_cnn_int8_qdq.onnx)
* **Target & profile:** `--target stm32n6` with `n6-noextmem@/opt/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/user_neuralart.json` (`stm32n6__noextmem.mpool`)
  * *Why internal-SRAM placement was chosen for deployment:* Placing the `22.03 KiB` weights inside on-chip `npuRAM5` (`0x342E0000`) and activations in `npuRAM4` (`0x34270000`) keeps all `7` layers pure hardware NPU epochs (`0` Epoch Controller blobs) and eliminates `XSPI2` external flash contention while CPU executes XIP code from `0x70100400`.
* **Output directory:** [firmware/stedgeai_out](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out)

---

## 2. Compilation & NPU Mapping Results

From [firmware/stedgeai_out/network_generate_report.txt](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network_generate_report.txt):

* **Epochs (Hardware vs CPU Fallback):**
  * **Total epochs:** `7`
  * **Pure hardware (`HW`) epochs:** **`7`** (`epoch_1` .. `epoch_7`, `0` epoch controller blobs)
  * **Pure software (`-SW-` CPU fallback) epochs:** **`0`**
  * **Hybrid epochs:** **`0`**
* **I/O Quantization & Shapes:**
  * **Input:** `i8<1x1x1x256>` (`256 Bytes`), `QLinear(scale=0.046061296, zp=-19, int8)`
  * **Output:** `i8<1x2>` (`2 Bytes`), `QLinear(scale=0.039569140, zp=-13, int8)`
* **Memory Footprint (`stm32n6__noextmem.mpool`):**
  * **`npuRAM4` (`0x34270000 - 0x34274900`):** **`18.250 kB`** / `448.000 kB` (`4.07%` used, activations)
  * **`npuRAM5` (`0x342E0000 - 0x342E5830`):** **`22.032 kB`** / `448.000 kB` (`4.92%` used, weights)
  * **`octoFlash` (`0x71000000`):** `0 B` (not accessed by NPU during inference)
  * **Total NPU SRAM used:** **`40.282 kB`** (`1,156,481` MACCs)

---

## 3. Generated Files

* [network.c](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network.c) (`133.9 KB`) & [network.h](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network.h) (`1.7 KB`)
* [stai_network.c](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/stai_network.c) (`36.2 KB`) & [stai_network.h](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/stai_network.h) (`43.2 KB`)
* [network_atonbuf.AXISRAM5.raw](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/stedgeai_out/network_atonbuf.AXISRAM5.raw) (`22,561` bytes raw weights, embedded into [network_weights_ram5.h](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/App/Inc/network_weights_ram5.h) and copied to `0x342E0000` at boot)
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
