"""Build the patient-wise MIT-BIH single-lead (MLII) beat dataset.

Reads raw WFDB records from data/mit-bih-arrhythmia-database-1.0.0 (read-only),
applies a 0.5-40 Hz zero-phase Butterworth bandpass filter, slices 256-sample
windows [-96, +160) around each R-peak, computes 3-beat context windows
[prev, cur, next] and 4 normalized R-R interval features, labels both binary
(Normal vs Abnormal) and AAMI 3-class (N / S / V), and saves train/val/test
.npz files plus DATA_CARD.md and data_card.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt
import wfdb

DATA_DIR = Path("data/mit-bih-arrhythmia-database-1.0.0")
OUT_DIR = Path("processed")

FS = 360
PRE_SAMPLES = 96
POST_SAMPLES = 160
WINDOW_LEN = PRE_SAMPLES + POST_SAMPLES  # 256 samples (~0.711 s)
BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 40.0
BANDPASS_ORDER = 4
NORM_EPS = 1e-6

PACED_RECORDS = ["102", "104", "107", "217"]

SPLITS: dict[str, list[str]] = {
    "train": [
        "101", "105", "106", "108", "109", "112", "114", "115", "116",
        "118", "119", "122", "124", "201", "202", "203", "205", "207",
        "208", "210", "215", "220", "221", "223", "230", "232",
    ],
    "val": [
        "100", "111", "117", "121", "209", "212", "219", "228", "233",
    ],
    "test": [
        "103", "113", "123", "200", "213", "214", "222", "231", "234",
    ],
}

# AAMI 3-class grouping (plus F fusion grouped into class 2 Ventricular/Fusion so all abnormal beats alert):
#   0 = N (Normal / bundle branch block / nodal escape): N, L, R, e, j
#   1 = S (Supraventricular ectopic): A, a, J, S
#   2 = V (Ventricular ectopic & Fusion): V, E, F
NORMAL_SYMBOLS = {"N", "L", "R", "e", "j"}
SUPRA_SYMBOLS = {"A", "a", "J", "S"}
VENT_SYMBOLS = {"V", "E", "F"}
ABNORMAL_SYMBOLS = SUPRA_SYMBOLS | VENT_SYMBOLS
BEAT_Q_SYMBOLS = {"Q"}


def bandpass_filter(signal: np.ndarray, fs: int = FS) -> np.ndarray:
    """Apply a zero-phase 4th-order 0.5-40 Hz Butterworth bandpass filter."""
    sos = butter(
        BANDPASS_ORDER,
        [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return sosfiltfilt(sos, signal).astype(np.float64)


def compute_rr_feature_vector(
    pre_rr_ms: float,
    post_rr_ms: float,
    local_mean_rr_ms: float,
) -> np.ndarray:
    """Convert raw R-R intervals (ms) into 4 bounded, standardized float32 features.

    Uses fixed scaling constants identical to the Cortex-M55 C firmware so live
    streaming/Pan-Tompkins inference matches offline preprocessing exactly.
    """
    pre_c = float(np.clip(pre_rr_ms, 200.0, 2500.0))
    post_c = float(np.clip(post_rr_ms, 200.0, 2500.0))
    loc_c = float(np.clip(local_mean_rr_ms, 250.0, 2200.0))
    ratio_c = float(np.clip(pre_c / (loc_c + 1e-6), 0.25, 2.50))
    return np.array(
        [
            (pre_c - 800.0) / 300.0,
            (post_c - 800.0) / 300.0,
            (loc_c - 800.0) / 300.0,
            (ratio_c - 1.0) / 0.25,
        ],
        dtype=np.float32,
    )


def process_record(rec_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract normalized 256-sample MLII beats, 3-beat context, and R-R features for one record."""
    rec_path = str(DATA_DIR / rec_id)
    record = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")

    if "MLII" not in record.sig_name:
        raise ValueError(f"Record {rec_id} does not contain MLII: {record.sig_name}")

    mlii_idx = record.sig_name.index("MLII")
    if record.fs != FS:
        raise ValueError(f"Unexpected sampling rate {record.fs} in {rec_id}")

    sig_filt = bandpass_filter(record.p_signal[:, mlii_idx])

    beats: list[np.ndarray] = []
    labels_bin: list[int] = []
    labels_aami: list[int] = []
    symbols: list[str] = []
    r_peaks: list[int] = []
    raw_beat_samples: list[int] = []

    skipped = Counter()
    symbol_counts = Counter()

    for sample, sym in zip(ann.sample, ann.symbol):
        sample_i = int(sample)
        if sym in NORMAL_SYMBOLS:
            y_bin, y_aami = 0, 0
        elif sym in SUPRA_SYMBOLS:
            y_bin, y_aami = 1, 1
        elif sym in VENT_SYMBOLS:
            y_bin, y_aami = 1, 2
        elif sym in BEAT_Q_SYMBOLS:
            skipped["Q_dropped"] += 1
            raw_beat_samples.append(sample_i)
            continue
        else:
            skipped["non_beat_dropped"] += 1
            continue

        if sample_i - PRE_SAMPLES < 0 or sample_i + POST_SAMPLES > len(sig_filt):
            skipped["boundary_dropped"] += 1
            raw_beat_samples.append(sample_i)
            continue

        seg = sig_filt[sample_i - PRE_SAMPLES : sample_i + POST_SAMPLES]
        seg_norm = (seg - seg.mean()) / (seg.std() + NORM_EPS)

        beats.append(seg_norm.astype(np.float32))
        labels_bin.append(y_bin)
        labels_aami.append(y_aami)
        symbols.append(sym)
        r_peaks.append(sample_i)
        raw_beat_samples.append(sample_i)
        symbol_counts[sym] += 1

    n = len(beats)
    x_single = np.stack(beats, axis=0)  # (N, 256)
    x_ctx = np.empty((n, 3, WINDOW_LEN), dtype=np.float32)
    rr_ms_arr = np.empty(n, dtype=np.float32)
    rr_feats = np.empty((n, 4), dtype=np.float32)

    # Compute causal R-R intervals and 3-beat windows within this record only
    rr_history: list[float] = []
    default_rr = 1000.0 * (r_peaks[1] - r_peaks[0]) / FS if n > 1 else 800.0
    for i in range(n):
        prev_idx = max(0, i - 1)
        next_idx = min(n - 1, i + 1)
        x_ctx[i, 0] = x_single[prev_idx]
        x_ctx[i, 1] = x_single[i]
        x_ctx[i, 2] = x_single[next_idx]

        pre_rr = (
            1000.0 * (r_peaks[i] - r_peaks[i - 1]) / FS
            if i > 0
            else default_rr
        )
        post_rr = (
            1000.0 * (r_peaks[i + 1] - r_peaks[i]) / FS
            if i + 1 < n
            else pre_rr
        )
        # Keep causal running window of recent R-R intervals (clamped to physiological bounds)
        if i > 0 and 200.0 <= pre_rr <= 2500.0:
            rr_history.append(pre_rr)
            if len(rr_history) > 8:
                rr_history.pop(0)
        local_mean_rr = float(np.mean(rr_history)) if rr_history else pre_rr

        rr_ms_arr[i] = float(pre_rr) if i > 0 else 0.0
        rr_feats[i] = compute_rr_feature_vector(pre_rr, post_rr, local_mean_rr)

    arrays = {
        "X": x_single[:, np.newaxis, :],      # (N, 1, 256)
        "X_ctx": x_ctx,                        # (N, 3, 256) [prev, cur, next]
        "rr_feats": rr_feats,                  # (N, 4)
        "y": np.asarray(labels_bin, dtype=np.int64),
        "y_aami": np.asarray(labels_aami, dtype=np.int64),
        "symbols": np.asarray(symbols),
        "records": np.asarray([rec_id] * n),
        "r_peaks": np.asarray(r_peaks, dtype=np.int64),
        "rr_ms": rr_ms_arr,
    }
    stats = {
        "record": rec_id,
        "mlii_channel": mlii_idx,
        "total_kept": n,
        "normal": int(np.sum(arrays["y"] == 0)),
        "abnormal": int(np.sum(arrays["y"] == 1)),
        "aami_N": int(np.sum(arrays["y_aami"] == 0)),
        "aami_S": int(np.sum(arrays["y_aami"] == 1)),
        "aami_V": int(np.sum(arrays["y_aami"] == 2)),
        "symbols": dict(sorted(symbol_counts.items())),
        "skipped": dict(sorted(skipped.items())),
    }
    return arrays, stats


def build_split(split_name: str, rec_ids: list[str]) -> dict[str, Any]:
    """Process all records in one split and write processed/<split>.npz."""
    rec_arrays: list[dict[str, np.ndarray]] = []
    per_record_stats: list[dict[str, Any]] = []

    for rec_id in rec_ids:
        arr, st = process_record(rec_id)
        rec_arrays.append(arr)
        per_record_stats.append(st)

    merged = {
        key: np.concatenate([a[key] for a in rec_arrays], axis=0)
        for key in rec_arrays[0]
    }
    out_path = OUT_DIR / f"{split_name}.npz"
    np.savez_compressed(out_path, **merged)

    sym_tot = Counter()
    skip_tot = Counter()
    for st in per_record_stats:
        sym_tot.update(st["symbols"])
        skip_tot.update(st["skipped"])

    n_total = int(len(merged["y"]))
    n_norm = int(np.sum(merged["y"] == 0))
    n_abn = int(np.sum(merged["y"] == 1))
    n_s = int(np.sum(merged["y_aami"] == 1))
    n_v = int(np.sum(merged["y_aami"] == 2))
    return {
        "file": str(out_path),
        "num_records": len(rec_ids),
        "records": rec_ids,
        "shape_X": list(merged["X"].shape),
        "shape_X_ctx": list(merged["X_ctx"].shape),
        "shape_rr_feats": list(merged["rr_feats"].shape),
        "dtype_X": str(merged["X"].dtype),
        "total_beats": n_total,
        "normal": n_norm,
        "abnormal": n_abn,
        "aami_N": n_norm,
        "aami_S": n_s,
        "aami_V": n_v,
        "abnormal_pct": round(100.0 * n_abn / n_total, 2),
        "symbols": dict(sorted(sym_tot.items())),
        "skipped": dict(sorted(skip_tot.items())),
        "per_record": per_record_stats,
    }


def write_data_card(card: dict[str, Any]) -> None:
    """Save machine-readable data_card.json and human-readable DATA_CARD.md."""
    (OUT_DIR / "data_card.json").write_text(json.dumps(card, indent=2) + "\n")

    lines = [
        "# MIT-BIH Preprocessed Beat Dataset — Data Card",
        "",
        "> **Disclaimer:** Replay of recorded ECG data for academic prototyping only; not a medical device and not for clinical diagnosis.",
        "",
        "## Preprocessing Specification",
        f"- **Source:** `{DATA_DIR}` (read-only)",
        f"- **Records used:** 44 non-paced records (43 distinct patients; `201` and `202` kept together in `train`; excluded paced `{', '.join(PACED_RECORDS)}`)",
        "- **Lead:** Single-lead `MLII` selected by name (`114` uses channel 1; all others use channel 0)",
        f"- **Sampling rate:** {FS} Hz (native, no resampling)",
        f"- **Filter:** {BANDPASS_ORDER}th-order zero-phase Butterworth bandpass `{BANDPASS_LOW_HZ}-{BANDPASS_HIGH_HZ} Hz` (`sosfiltfilt`)",
        f"- **Beat window:** `{WINDOW_LEN}` samples (`-{PRE_SAMPLES}` to `+{POST_SAMPLES}` around R-peak, ~{WINDOW_LEN / FS:.3f} s), stacked as 3-beat context `[prev, cur, next]` with shape `(3, {WINDOW_LEN})`",
        "- **R-R interval context (4 features):** standardized `[pre_rr_ms, post_rr_ms, local_mean_rr_ms, pre_rr / local_mean_rr]` computed strictly within each record",
        "- **Normalization:** Per-beat z-score `(x - mean) / (std + 1e-6)`",
        "- **Class mapping (AAMI 3-class + binary):** `0 = N` (`N, L, R, e, j`), `1 = S` (`A, a, J, S`), `2 = V` (`V, E, F`); Binary `Abnormal = {S, V}`; `Q` and non-beat markers dropped",
        "",
        "## Split Summary (Patient-Wise)",
        "",
        "| Split | Records | Total Beats | N (0) | S (1) | V+F (2) | Abnormal % | Context Shape |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ("train", "val", "test"):
        sp = card["splits"][name]
        lines.append(
            f"| {name} | {sp['num_records']} | {sp['total_beats']} | {sp['aami_N']} | {sp['aami_S']} | {sp['aami_V']} | {sp['abnormal_pct']:.2f}% | `{tuple(sp['shape_X_ctx'])}` |"
        )

    lines.extend(["", "## Beat Symbol Counts per Split", ""])
    for name in ("train", "val", "test"):
        sp = card["splits"][name]
        lines.append(f"- **{name}:** `{sp['symbols']}` (skipped: `{sp['skipped']}`)")

    (OUT_DIR / "DATA_CARD.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_recs = [r for recs in SPLITS.values() for r in recs]
    assert len(all_recs) == 44 and len(set(all_recs)) == 44
    assert "201" in SPLITS["train"] and "202" in SPLITS["train"]

    splits_meta = {name: build_split(name, recs) for name, recs in SPLITS.items()}
    card = {
        "preprocessing": {
            "fs_hz": FS,
            "pre_samples": PRE_SAMPLES,
            "post_samples": POST_SAMPLES,
            "window_len": WINDOW_LEN,
            "context_beats": 3,
            "rr_feature_names": ["pre_rr_z", "post_rr_z", "local_mean_rr_z", "pre_rr_ratio_z"],
            "bandpass_hz": [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
            "bandpass_order": BANDPASS_ORDER,
            "normalization": "per_beat_zscore",
            "lead": "MLII",
            "excluded_paced_records": PACED_RECORDS,
            "class_map": {
                "0_N": sorted(NORMAL_SYMBOLS),
                "1_S": sorted(SUPRA_SYMBOLS),
                "2_V": sorted(VENT_SYMBOLS),
                "dropped_beat_symbols": sorted(BEAT_Q_SYMBOLS),
            },
        },
        "splits": splits_meta,
    }
    write_data_card(card)
    for name in ("train", "val", "test"):
        sp = splits_meta[name]
        print(
            f"{name:5s}: shape={sp['shape_X_ctx']} rr={sp['shape_rr_feats']} total={sp['total_beats']} "
            f"N={sp['aami_N']} S={sp['aami_S']} V={sp['aami_V']} (Abn={sp['abnormal_pct']}%)"
        )


if __name__ == "__main__":
    main()
