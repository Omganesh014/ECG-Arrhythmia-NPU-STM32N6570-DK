# MIT-BIH Preprocessed Beat Dataset — Data Card

> **Disclaimer:** Replay of recorded ECG data for academic prototyping only; not a medical device and not for clinical diagnosis.

## Preprocessing Specification
- **Source:** `data/mit-bih-arrhythmia-database-1.0.0` (read-only)
- **Records used:** 44 non-paced records (43 distinct patients; `201` and `202` kept together in `train`; excluded paced `102, 104, 107, 217`)
- **Lead:** Single-lead `MLII` selected by name (`114` uses channel 1; all others use channel 0)
- **Sampling rate:** 360 Hz (native, no resampling)
- **Filter:** 4th-order zero-phase Butterworth bandpass `0.5-40.0 Hz` (`sosfiltfilt`)
- **Beat window:** `256` samples (`-96` to `+160` around R-peak, ~0.711 s), stacked as 3-beat context `[prev, cur, next]` with shape `(3, 256)`
- **R-R interval context (4 features):** standardized `[pre_rr_ms, post_rr_ms, local_mean_rr_ms, pre_rr / local_mean_rr]` computed strictly within each record
- **Normalization:** Per-beat z-score `(x - mean) / (std + 1e-6)`
- **Class mapping (AAMI 3-class + binary):** `0 = N` (`N, L, R, e, j`), `1 = S` (`A, a, J, S`), `2 = V` (`V, E, F`); Binary `Abnormal = {S, V}`; `Q` and non-beat markers dropped

## Split Summary (Patient-Wise)

| Split | Records | Total Beats | N (0) | S (1) | V+F (2) | Abnormal % | Context Shape |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 26 | 59546 | 52663 | 2020 | 4863 | 11.56% | `(59546, 3, 256)` |
| val | 9 | 20826 | 19119 | 435 | 1272 | 8.20% | `(20826, 3, 256)` |
| test | 9 | 20305 | 18304 | 326 | 1675 | 9.85% | `(20305, 3, 256)` |

## Beat Symbol Counts per Split

- **train:** `{'A': 1845, 'E': 106, 'F': 425, 'J': 32, 'L': 3948, 'N': 44505, 'R': 4177, 'S': 2, 'V': 4332, 'a': 141, 'e': 16, 'j': 17}` (skipped: `{'Q_dropped': 13, 'boundary_dropped': 22, 'non_beat_dropped': 1703}`)
- **val:** `{'A': 435, 'F': 12, 'L': 2123, 'N': 15171, 'R': 1825, 'V': 1260}` (skipped: `{'boundary_dropped': 8, 'non_beat_dropped': 408}`)
- **test:** `{'A': 266, 'F': 365, 'J': 51, 'L': 2001, 'N': 14838, 'R': 1253, 'V': 1310, 'a': 9, 'j': 212}` (skipped: `{'Q_dropped': 2, 'boundary_dropped': 11, 'non_beat_dropped': 880}`)
