# Phase E Report — Hardware Deployment & Live Verification (`STM32N6570-DK`)

> **Important Disclaimer:** This system is a **replay of pre-recorded ECG beats from the MIT-BIH Arrhythmia Database** running on an academic embedded-AI prototype (`STM32N6570-DK` Neural-ART NPU). It is **NOT a medical device** and **NOT for diagnosis or clinical monitoring**.

---

## 1. Hardware, Tools & Flash Map Verified

* **Target kit:** `STM32N6570-DK` (`MB1939-N6570-C02`, Silicon `Rev B` / Cut 2.0, `MB1860-RK050HR18C-B01` `800×480` LCD + `GT911` touch, `ST-LINK SN 0035004A3335511835383531`, FW `V3J15M6`)
* **External Flash:** `MX66UW1G45G` 1-Gbit Octo-SPI NOR flash via `STM32_Programmer_CLI v2.24.0` (`MX66UW1G45G_STM32N6570-DK.stldr`)
* **Image signing (`STM32_SigningTool_CLI v2.24.0`):** Signed with `-nk -of 0x80000000 -t fsbl -hv 2.3 -align` (`-hv 2.3` required for `Rev B`; `-align` required in `v2.24+` so the vector table aligns at `+0x400`)

| Image | Signed File | Signed Size | Flash Address | Notes |
|---|---|---:|---|---|
| **FSBL** | [fsbl-trusted.bin](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/build/fsbl-trusted.bin) | `30,240 B` | `0x70000000` | Verified (`-v`) |
| **ECG App + Weights** | [ecg_app-trusted.bin](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/build/ecg_app-trusted.bin) | `298,816 B` | `0x70100000` | Verified (`-v`); embeds `22,561 B` `int8` weights copied to `npuRAM5` (`0x342E0000`) + `200` unseen Test beats |

* **BOOT switch modes verified on kit:**
  * **Programming (`DEV_BOOT`):** `BOOT0 = LEFT (L, 1-2)`, `BOOT1 = RIGHT (H, 2-3)`, press `NRST`
  * **Flash boot (standalone run):** `BOOT0 = LEFT (L, 1-2)`, `BOOT1 = LEFT (L, 1-2)`, press `NRST`
* **One-command build/sign/flash script:** [firmware/ecg_app/flash.sh](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/flash.sh)

---

## 2. Live Hardware Verification Results (`/dev/ttyACM0` & SWD)

### A. Live UART Beat Stream & NPU Latency (`115200 8N1` on `/dev/ttyACM0`)

Measured live from the running board across unseen Test patients (`103, 200, 213, 214, 231`):

```text
BEAT 055/200 rec=200 true=N pred=NORMAL conf=99.6% p_abn=0.004 hr=95.2bpm inf_us=222
BEAT 056/200 rec=200 true=V pred=ABNORMAL conf=87.9% p_abn=0.879 hr=99.6bpm inf_us=222
BEAT 057/200 rec=200 true=N pred=NORMAL conf=99.5% p_abn=0.005 hr=87.5bpm inf_us=222
BEAT 058/200 rec=200 true=V pred=NORMAL conf=72.9% p_abn=0.271 hr=89.2bpm inf_us=220
TOUCH x=481 y=430
BEAT 059/200 rec=200 true=V pred=ABNORMAL conf=78.7% p_abn=0.787 hr=81.9bpm inf_us=226
BEAT 060/200 rec=200 true=N pred=NORMAL conf=99.9% p_abn=0.001 hr=73.9bpm inf_us=223
TOUCH x=322 y=432
BEAT 081/200 rec=213 true=F pred=NORMAL conf=99.8% p_abn=0.002 hr=82.8bpm inf_us=227
BEAT 082/200 rec=213 true=N pred=NORMAL conf=81.2% p_abn=0.188 hr=89.1bpm inf_us=223
TOUCH x=334 y=420
BEAT 121/200 rec=214 true=L pred=NORMAL conf=96.9% p_abn=0.031 hr=88.5bpm inf_us=225
BEAT 123/200 rec=214 true=V pred=ABNORMAL conf=99.6% p_abn=0.996 hr=96.1bpm inf_us=223
...
BEAT 200/200 rec=231 true=R pred=NORMAL conf=98.5% p_abn=0.015 hr=68.3bpm inf_us=225
BEAT 001/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=67.5bpm inf_us=222
```

Steady-state 7-beat capture on Record `103`:

```text
BEAT 023/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=80.2bpm inf_us=221
BEAT 024/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=81.6bpm inf_us=221
BEAT 025/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=81.5bpm inf_us=221
BEAT 026/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=81.6bpm inf_us=221
BEAT 027/200 rec=103 true=N pred=NORMAL conf=99.9% p_abn=0.001 hr=81.6bpm inf_us=223
BEAT 028/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=79.9bpm inf_us=222
BEAT 029/200 rec=103 true=N pred=NORMAL conf=100.0% p_abn=0.000 hr=78.3bpm inf_us=223
```

* **Observed Neural-ART NPU inference time:** **`220–227 µs`** (~`0.22 ms`) per beat (mean `221.7 µs` over steady-state capture).
* **Touchscreen (`GT911`) verified live:** `TOUCH x=481 y=430` (`ACK ALERT`), `TOUCH x=322 y=432` (`NEXT REC` jumping `200 → 213`), `TOUCH x=334 y=420` (`NEXT REC` jumping `213 → 214`).
* **Fault & Display Check (SWD HotPlug):** `CFSR = 0x00000000`, `HFSR = 0x00000000`, `LTDC_L1CFBAR = 0x34100000`.

---

## 3. Verification Checklist (Student Sign-Off)

* **Verified on host & hardware telemetry:**
  - [x] Patient-wise MIT-BIH split (`train=59,546`, `val=20,826`, `test=20,305`, zero leakage)
  - [x] `float32` Test evaluation (`94.72%` acc, `0.8222` macro-F1, `55.17%` abnormal recall — weak `A/J/F` recall documented)
  - [x] Static `int8` QDQ Test evaluation (`94.06%` acc, `99.17%` agreement vs `float32`)
  - [x] ST Edge AI Core NPU compile (`7/7` HW epochs, `0` SW fallbacks)
  - [x] Flashed & verified `0x70000000` (`fsbl-trusted.bin`) and `0x70100000` (`ecg_app-trusted.bin`)
  - [x] Live NPU inference on unseen Test beats (`220–227 µs` / beat via `/dev/ttyACM0`)
  - [x] Touch button coordinates & `NEXT REC` record jumping verified on UART
* **Visual / hands-on checks to confirm & photograph on the board (`[USER CHECK]`):**
  - [ ] LCD shows scrolling green Normal beats on Record `103` and red Abnormal spikes + red `! ARRHYTHMIA ALERT !` banner on Record `200`/`214`
  - [ ] `PLAY/PAUSE` freezes/resumes scrolling trace; `ACK ALERT` clears latched red banner & `LED_RED`; `RESET` returns to Beat `001/200` (`rec=103`)

---

## 4. Screenshots & Report Outline (For Project Submission)

### Photos / Plots to Include
1. **Training curves & Test confusion matrix** (`docs/figures/training_curves.png`, `docs/figures/confusion_matrix.png`, `docs/figures/roc_pr_curves.png`)
2. **ST Edge AI NPU mapping summary** (`firmware/stedgeai_out/network_generate_report.txt`: `7/7` HW epochs, `0` fallbacks, `40.28 kB` NPU SRAM)
3. **Board LCD photos:**
   - Normal rhythm (`rec=103`) showing green ECG trace, `NORMAL`, BPM, `LED_GREEN`
   - Abnormal PVC detection (`rec=200` / `214`) showing red trace spike, `! ARRHYTHMIA ALERT !` banner, `LED_RED`
   - `PAUSED` state after tapping `PLAY/PAUSE`
4. **Live UART terminal capture** showing `BEAT ... inf_us=221..227` and `TOUCH` logs

### Suggested Final Report Outline
1. **Problem Statement & Safety Disclaimer** (academic MIT-BIH replay prototype, not a medical device)
2. **Dataset & Preprocessing** (`44` non-paced MIT-BIH records, `0.5–40 Hz` bandpass, `256`-sample windows, patient-wise split)
3. **Model Design & Quantization** (`ECGTinyCNN`, height-1 `Conv2d`, BN folding, `int8` QDQ calibration)
4. **NPU Compilation & Firmware Architecture** (ST Edge AI Core `n6-noextmem`, `npuRAM4/5`, `AXISRAM2` RGB565 LCD, `GT911` touch UI)
5. **Results & Honest Limitations** (`94.72%` `fp32` / `94.06%` `int8` accuracy, `83.44%` PVC `V` recall vs weak `A/J/F` recall without R-R timing context, `~222 µs` NPU latency on `STM32N6570-DK`)
