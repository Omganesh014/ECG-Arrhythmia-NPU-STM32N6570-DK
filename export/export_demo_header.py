"""Export 200 held-out unseen Test beats (3-beat context + 4 R-R features) & int8 quant params to C header."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

DEMO_NPZ = Path("export/demo_test_beats.npz")
QUANT_JSON = Path("export/quantization_report.json")
OUT_H = Path("firmware/ecg_app/App/Inc/demo_beats.h")


def main() -> None:
    d = np.load(DEMO_NPZ, allow_pickle=False)
    qrep = json.loads(QUANT_JSON.read_text())
    io_q = qrep["io_quant"]
    thr = float(qrep["quant_config"]["int8_tuned_threshold"])

    x_ctx = d["X_ctx"].astype(np.float32).reshape(-1, 3, 256)  # (200, 3, 256)
    rr_feats = d["rr_feats"].astype(np.float32).reshape(-1, 4) # (200, 4)
    y_bin = d["y"].astype(np.uint8)
    y_aami = d["y_aami"].astype(np.uint8)
    syms = d["symbols"]
    recs = d["records"]
    rr_ms = d["rr_ms"].astype(np.float32)

    n_beats = len(y_bin)
    OUT_H.parent.mkdir(parents=True, exist_ok=True)

    # Compact Q10 fixed-point storage (1/1024f step -> ~100x finer than int8 scale, range [-32, +32))
    # Saves ~300 KB of internal XSPI2 flash slot compared to float32 while matching int8 quantization identically.
    q_scale = 1024.0
    x_q10 = np.clip(np.rint(x_ctx * q_scale), -32767, 32767).astype(np.int16)

    lines: list[str] = [
        "/* Auto-generated from export/demo_test_beats.npz & export/quantization_report.json. */",
        "/* Prototype replay only - NOT a medical device and NOT for diagnosis. */",
        "#ifndef DEMO_BEATS_H",
        "#define DEMO_BEATS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define DEMO_NUM_BEATS    ({n_beats}U)",
        "#define DEMO_BEAT_LEN     (256U)",
        "#define DEMO_CTX_CH       (3U)",
        "#define DEMO_RR_DIM       (4U)",
        "#define DEMO_Q10_INV      (1.0f / 1024.0f)",
        f"#define DEMO_ECG_SCALE    ({float(io_q['ecg_ctx']['scale']):.9f}f)",
        f"#define DEMO_ECG_ZP       ({int(io_q['ecg_ctx']['zero_point'])})",
        f"#define DEMO_RR_SCALE     ({float(io_q['rr_feats']['scale']):.9f}f)",
        f"#define DEMO_RR_ZP        ({int(io_q['rr_feats']['zero_point'])})",
        f"#define DEMO_OUT_SCALE    ({float(io_q['logits']['scale']):.9f}f)",
        f"#define DEMO_OUT_ZP       ({int(io_q['logits']['zero_point'])})",
        f"#define DEMO_ABN_THRESH   ({thr:.3f}f)",
        "",
        "static const uint8_t demo_labels[DEMO_NUM_BEATS] = {",
        "  " + ", ".join(str(int(v)) for v in y_bin),
        "};",
        "",
        "static const uint8_t demo_aami[DEMO_NUM_BEATS] = {",
        "  " + ", ".join(str(int(v)) for v in y_aami),
        "};",
        "",
        "static const char demo_symbols[DEMO_NUM_BEATS] = {",
        "  " + ", ".join(f"'{s}'" for s in syms),
        "};",
        "",
        "static const uint16_t demo_records[DEMO_NUM_BEATS] = {",
        "  " + ", ".join(str(int(r)) for r in recs),
        "};",
        "",
        "static const float demo_rr_ms[DEMO_NUM_BEATS] = {",
        "  " + ", ".join(f"{float(v):.1f}f" for v in rr_ms),
        "};",
        "",
        "static const float demo_rr_feats[DEMO_NUM_BEATS][DEMO_RR_DIM] = {",
    ]
    for i in range(n_beats):
        vals = ", ".join(f"{float(v):.5f}f" for v in rr_feats[i])
        comma = "," if i < n_beats - 1 else ""
        lines.append(f"  {{ {vals} }}{comma}")
    lines.extend([
        "};",
        "",
        "static const int16_t demo_beats_q10[DEMO_NUM_BEATS][DEMO_CTX_CH][DEMO_BEAT_LEN] = {",
    ])
    for i in range(n_beats):
        ch_strs = []
        for ch in range(3):
            vals = ",".join(str(int(v)) for v in x_q10[i, ch])
            ch_strs.append(f"{{ {vals} }}")
        comma = "," if i < n_beats - 1 else ""
        lines.append(f"  {{ {', '.join(ch_strs)} }}{comma}")
    lines.extend(["};", "", "#endif /* DEMO_BEATS_H */", ""])

    OUT_H.write_text("\n".join(lines))
    print(f"Wrote {OUT_H} ({OUT_H.stat().st_size} bytes) for {n_beats} beats.")


if __name__ == "__main__":
    main()
