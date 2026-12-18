# Phase E Report — Live Hardware Deployment & Verification (`STM32N6570-DK` v2)

> **Important Disclaimer:** This system is a **replay of pre-recorded ECG beats from the MIT-BIH Arrhythmia Database** (or host-streamed `360 Hz` telemetry) running on an academic embedded-AI prototype (`STM32N6570-DK` Neural-ART NPU). It is **NOT a medical device** and **NOT for diagnosis or clinical monitoring**.

---

## 1. Hardware, Tools & Flash Map Verified

* **Target kit:** `STM32N6570-DK` (`MB1939-N6570-C02`, Silicon `Rev B` / Cut 2.0, `MB1860-RK050HR18C-B01` `800×480` LCD + `GT911` touch, `ST-LINK SN 0035004A3335511835383531`, FW `V3J15M6`)
* **External Flash:** `MX66UW1G45G` 1-Gbit Octo-SPI NOR flash via `STM32_Programmer_CLI v2.24.0` (`MX66UW1G45G_STM32N6570-DK.stldr`)
* **Image signing (`STM32_SigningTool_CLI v2.24.0`):** Signed with `-nk -of 0x80000000 -t fsbl -hv 2.3 -align` (`-hv 2.3` required for `Rev B`; `-align` places vector table at `+0x400`)

| Image (v2) | Signed File | Signed Size | Flash Address | Flash Verify Status |
|---|---|---:|---|---|
| **FSBL** | [fsbl-trusted.bin](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/build/fsbl-trusted.bin) | `30,240 B` | `0x70000000` | Verified (`Download verified successfully`) |
| **ECG App v2 (3-class + DSP)** | [ecg_app-trusted.bin](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/build/ecg_app-trusted.bin) | `417,408 B` | `0x70100000` | Verified (`Download verified successfully`; embeds `23,889 B` weights copied to `npuRAM5`) |

* **BOOT switch modes verified on kit:**
  * **Programming (`DEV_BOOT`):** `BOOT0 = LEFT (L, 1-2)`, `BOOT1 = RIGHT (H, 2-3)`, press `NRST`
  * **Flash boot (standalone run):** `BOOT0 = LEFT (L, 1-2)`, `BOOT1 = LEFT (L, 1-2)`, press `NRST`
* **One-command build/sign/flash script:** [flash.sh](file:///home/acernitro/X3D/ACDMICS/MCES/proj/firmware/ecg_app/flash.sh)

---

## 2. Live Hardware Verification Results (`/dev/ttyACM0` & SWD)

### A. Live Embedded Replay (`src=DEMO`, `115200 8N1` on `/dev/ttyACM0`)

Captured live from the flashed v2 board across unseen Test patients (`200, 213, 214, 231`), showing physiological R-R pacing and Fusion (`F`) detection:

```text
BEAT 061/200 src=DEMO rec=200 true=V pred=ABNORMAL(V) conf=100.0% p_abn=1.000 hr=87.0bpm inf_us=272
BEAT 062/200 src=DEMO rec=200 true=N pred=NORMAL(N)   conf=99.9%  p_abn=0.001 hr=79.1bpm inf_us=268
...
BEAT 091/200 src=DEMO rec=213 true=F pred=ABNORMAL(V) conf=99.1%  p_abn=0.992 hr=106.3bpm inf_us=268
BEAT 093/200 src=DEMO rec=213 true=F pred=ABNORMAL(V) conf=92.1%  p_abn=0.921 hr=107.6bpm inf_us=270
BEAT 095/200 src=DEMO rec=213 true=F pred=ABNORMAL(V) conf=99.9%  p_abn=0.999 hr=109.3bpm inf_us=270
BEAT 103/200 src=DEMO rec=213 true=F pred=ABNORMAL(V) conf=100.0% p_abn=1.000 hr=109.2bpm inf_us=274
BEAT 123/200 src=DEMO rec=214 true=V pred=ABNORMAL(V) conf=100.0% p_abn=1.000 hr=102.6bpm inf_us=270
BEAT 128/200 src=DEMO rec=214 true=V pred=ABNORMAL(S) conf=94.7%  p_abn=0.980 hr=91.1bpm  inf_us=269
```

### B. Live 360 Hz UART Streaming + On-Board DSP + Pan-Tompkins QRS (`src=UART`)

Streamed `3,600` raw samples (`10.0 s` of `MIT-BIH 200` `MLII`, ventricular bigeminy alternating `V / N`) via `.venv/bin/python scripts/stream_ecg_uart.py --port /dev/ttyACM0 --record 200 --seconds 10 --speed 1.5`:

```text
BEAT 001/200 src=UART rec=0 true=? pred=ABNORMAL(V) conf=99.4%  p_abn=0.999 hr=81.6bpm inf_us=278
BEAT 002/200 src=UART rec=0 true=? pred=NORMAL(N)   conf=99.9%  p_abn=0.001 hr=80.4bpm inf_us=273
BEAT 003/200 src=UART rec=0 true=? pred=ABNORMAL(V) conf=99.5%  p_abn=1.000 hr=92.3bpm inf_us=277
BEAT 004/200 src=UART rec=0 true=? pred=NORMAL(N)   conf=99.9%  p_abn=0.001 hr=87.0bpm inf_us=275
BEAT 005/200 src=UART rec=0 true=? pred=ABNORMAL(V) conf=99.9%  p_abn=1.000 hr=98.2bpm inf_us=271
BEAT 006/200 src=UART rec=0 true=? pred=NORMAL(N)   conf=99.9%  p_abn=0.001 hr=92.3bpm inf_us=269
BEAT 007/200 src=UART rec=0 true=? pred=ABNORMAL(V) conf=99.4%  p_abn=1.000 hr=99.2bpm inf_us=270
BEAT 008/200 src=UART rec=0 true=? pred=NORMAL(N)   conf=99.7%  p_abn=0.003 hr=94.2bpm inf_us=275
BEAT 009/200 src=UART rec=0 true=? pred=ABNORMAL(V) conf=99.9%  p_abn=1.000 hr=103.6bpm inf_us=270
BEAT 010/200 src=UART rec=0 true=? pred=NORMAL(N)   conf=100.0% p_abn=0.000 hr=95.6bpm inf_us=273
BEAT 011/200 src=UART rec=0 true=? pred=ABNORMAL(V) conf=99.3%  p_abn=1.000 hr=99.2bpm inf_us=271
Returned board to DEMO replay mode.
```

* **Observed Neural-ART NPU inference time (v2, dual-input 9 HW epochs):** **`268–279 µs`** per beat (~`0.27 ms`).
* **On-board DSP + Pan-Tompkins QRS (`src=UART`):** Detected all `11 / 11` bigeminy QRS beats cleanly (`V-N-V-N-V-N-V-N-V-N-V` at `99.3%–100.0%` confidence) and switched back cleanly on `CMD:DEMO`.
* **SWD HotPlug Checks (v2):** `CFSR = 0x00000000`, `HFSR = 0x00000000`, `s_ts_ready = 1`, `s_ram_vtor = 0x34000800`, `uwTick` advancing cleanly.

---

## 3. Verification Checklist (Student Sign-Off)

* **Verified on host & v2 STM32N6570-DK hardware:**
  - [x] Patient-wise MIT-BIH split (`train=59,546`, `val=20,826`, `test=20,305`, zero leakage, `(3, 256)` + `(4,)` R-R features)
  - [x] `float32` & QAT `int8` Test evaluation (`94.13%` AAMI 3-class `int8` acc, `81.16%` Abn recall, `79.32%` `A` recall)
  - [x] ST Edge AI Core NPU compile (`9 / 9` HW epochs, `0` SW fallbacks, `42.173 kB` NPU SRAM)
  - [x] Flashed & verified `0x70000000` (`30,240 B`) and `0x70100000` (`417,408 B`)
  - [x] Live v2 NPU inference on unseen Test beats (`268–279 µs` / beat) & live `360 Hz` UART streaming (`11/11` `MIT-BIH 200` bigeminy beats)
* **Visual / hands-on checks to photograph for `docs/assets/` (`[USER CHECK]`):**
  - [ ] `docs/assets/lcd_normal_103.jpg` — Record `103` showing green ECG trace, `NORM(N)`, BPM, `LED_GREEN`
  - [ ] `docs/assets/lcd_abnormal_alert.jpg` — Record `200`/`214` showing amber/red (`SUPR(S)`/`VENT(V)`) spike, `! ALERT (S/V) !` banner, `LED_RED`
  - [ ] `docs/assets/lcd_uart_stream.jpg` — Live `360 Hz` UART `[STREAM]` mode on LCD
