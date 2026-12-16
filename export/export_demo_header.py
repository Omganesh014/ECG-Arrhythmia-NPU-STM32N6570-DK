"""Export held-out unseen Test beats from export/demo_test_beats.npz to a C header for STM32N6."""

from __future__ import annotations

from pathlib import Path
import numpy as np

DEMO_NPZ = Path("export/demo_test_beats.npz")
OUT_H = Path("firmware/ecg_app/App/Inc/demo_beats.h")


def main() -> None:
    d = np.load(DEMO_NPZ, allow_pickle=False)
    x = d["X"].astype(np.float32).reshape(-1, 256)  # (200, 256)
    y = d["y"].astype(np.uint8)
    syms = d["symbols"]
    recs = d["records"]
    rr_ms = d["rr_ms"].astype(np.float32)

    n_beats = len(y)
    OUT_H.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "/* Auto-generated from export/demo_test_beats.npz (unseen Test patients). */",
        "/* Prototype replay only - NOT a medical device and NOT for diagnosis. */",
        "#ifndef DEMO_BEATS_H",
        "#define DEMO_BEATS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define DEMO_NUM_BEATS   ({n_beats}U)",
        "#define DEMO_BEAT_LEN    (256U)",
        "#define DEMO_IN_SCALE    (0.046061296f)",
        "#define DEMO_IN_ZP       (-19)",
        "#define DEMO_OUT_SCALE   (0.039569140f)",
        "#define DEMO_OUT_ZP      (-13)",
        "#define DEMO_ABN_THRESH  (0.45f)",
        "",
        "static const uint8_t demo_labels[DEMO_NUM_BEATS] = {",
        "  " + ", ".join(str(int(v)) for v in y),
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
        "static const float demo_beats[DEMO_NUM_BEATS][DEMO_BEAT_LEN] = {",
    ]
    for i in range(n_beats):
        vals = ", ".join(f"{float(v):.5f}f" for v in x[i])
        comma = "," if i < n_beats - 1 else ""
        lines.append(f"  {{ {vals} }}{comma}")
    lines.extend(["};", "", "#endif /* DEMO_BEATS_H */", ""])

    OUT_H.write_text("\n".join(lines))
    print(f"Wrote {OUT_H} ({OUT_H.stat().st_size} bytes) for {n_beats} beats.")


if __name__ == "__main__":
    main()
