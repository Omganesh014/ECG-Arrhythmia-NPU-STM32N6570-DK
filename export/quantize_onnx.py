"""Quantize dual-branch 3-class ONNX (PTQ vs QAT), re-tune threshold on int8 Val, and verify on Test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

EXPORT_DIR = Path("export")
PROCESSED_DIR = Path("processed")
TRAINING_DIR = Path("training")

FP32_ONNX = EXPORT_DIR / "ecg_cnn_fp32_sim.onnx"
QAT_FP32_ONNX = EXPORT_DIR / "ecg_cnn_qat_fp32_sim.onnx"
INT8_ONNX = EXPORT_DIR / "ecg_cnn_int8_qdq.onnx"
CALIB_NPZ = EXPORT_DIR / "calib_beats.npz"
THRESHOLDS = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]


class DualBeatCalibrationReader(CalibrationDataReader):
    """Feed (1, 3, 1, 256) ECG context and (1, 4, 1, 1) R-R features for static PTQ/QDQ."""

    def __init__(self, x_ctx: np.ndarray, rr_feats: np.ndarray) -> None:
        self.x_ctx = x_ctx.astype(np.float32)
        self.rr_feats = rr_feats.astype(np.float32)
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.x_ctx):
            return None
        i = self.idx
        self.idx += 1
        return {
            "ecg_ctx": self.x_ctx[i : i + 1],
            "rr_feats": self.rr_feats[i : i + 1],
        }

    def rewind(self) -> None:
        self.idx = 0


def load_split(name: str) -> dict[str, np.ndarray]:
    d = np.load(PROCESSED_DIR / f"{name}.npz", allow_pickle=False)
    return {
        "x_ctx": d["X_ctx"].astype(np.float32)[:, :, np.newaxis, :],
        "rr_feats": d["rr_feats"].astype(np.float32)[:, :, np.newaxis, np.newaxis],
        "y_bin": d["y"].astype(np.int64),
        "y_aami": d["y_aami"].astype(np.int64),
        "symbols": d["symbols"],
    }


def run_onnx_logits(model_path: Path, x_ctx: np.ndarray, rr_feats: np.ndarray) -> np.ndarray:
    """Run ONNX Runtime inference on all samples using static batch=1."""
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    out_name = sess.get_outputs()[0].name
    logits = np.empty((len(x_ctx), 3), dtype=np.float32)
    for i in range(len(x_ctx)):
        logits[i] = sess.run(
            [out_name],
            {"ecg_ctx": x_ctx[i : i + 1], "rr_feats": rr_feats[i : i + 1]},
        )[0][0]
    return logits


def softmax3(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def decode(probs: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_abn = probs[:, 1] + probs[:, 2]
    pred_bin = (p_abn >= thr).astype(np.int64)
    pred_aami = np.where(pred_bin == 1, np.where(probs[:, 1] >= probs[:, 2], 1, 2), 0)
    return pred_aami, pred_bin, p_abn


def eval_logits(
    y_aami: np.ndarray, y_bin: np.ndarray, logits: np.ndarray, thr: float
) -> dict[str, Any]:
    probs = softmax3(logits)
    pred_aami, pred_bin, p_abn = decode(probs, thr)
    cm3 = confusion_matrix(y_aami, pred_aami, labels=[0, 1, 2])
    rep3 = classification_report(
        y_aami, pred_aami, labels=[0, 1, 2], target_names=["N", "S", "V"],
        output_dict=True, zero_division=0,
    )
    cm2 = confusion_matrix(y_bin, pred_bin, labels=[0, 1])
    rep2 = classification_report(
        y_bin, pred_bin, labels=[0, 1], target_names=["Normal", "Abnormal"],
        output_dict=True, zero_division=0,
    )
    return {
        "threshold": float(thr),
        "aami_accuracy": float(accuracy_score(y_aami, pred_aami)),
        "aami_macro_f1": float(f1_score(y_aami, pred_aami, average="macro", zero_division=0)),
        "N_recall": float(rep3["N"]["recall"]),
        "S_precision": float(rep3["S"]["precision"]),
        "S_recall": float(rep3["S"]["recall"]),
        "S_f1": float(rep3["S"]["f1-score"]),
        "V_precision": float(rep3["V"]["precision"]),
        "V_recall": float(rep3["V"]["recall"]),
        "V_f1": float(rep3["V"]["f1-score"]),
        "confusion_matrix_aami": cm3.tolist(),
        "binary_accuracy": float(accuracy_score(y_bin, pred_bin)),
        "binary_macro_f1": float(f1_score(y_bin, pred_bin, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_bin, p_abn)),
        "pr_auc": float(average_precision_score(y_bin, p_abn)),
        "normal_precision": float(rep2["Normal"]["precision"]),
        "normal_recall": float(rep2["Normal"]["recall"]),
        "abnormal_precision": float(rep2["Abnormal"]["precision"]),
        "abnormal_recall": float(rep2["Abnormal"]["recall"]),
        "abnormal_f1": float(rep2["Abnormal"]["f1-score"]),
        "confusion_matrix_binary": cm2.tolist(),
    }


def quantize_candidate(
    model_in: Path,
    model_out: Path,
    calib_x: np.ndarray,
    calib_rr: np.ndarray,
    method: CalibrationMethod,
    per_channel: bool,
) -> None:
    reader = DualBeatCalibrationReader(calib_x, calib_rr)
    quantize_static(
        model_input=str(model_in),
        model_output=str(model_out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=method,
    )
    onnx.checker.check_model(str(model_out))


def extract_io_quant_params(q_model_path: Path) -> dict[str, dict[str, float | int]]:
    """Read exact int8 scale and zero_point for ecg_ctx, rr_feats, and logits from QDQ graph."""
    m = onnx.load(str(q_model_path))
    inits = {init.name: numpy_helper.to_array(init) for init in m.graph.initializer}
    io_info: dict[str, dict[str, float | int]] = {}
    for node in m.graph.node:
        if node.op_type == "QuantizeLinear":
            if node.input[0] in ("ecg_ctx", "rr_feats"):
                io_info[node.input[0]] = {
                    "scale": float(np.asarray(inits[node.input[1]]).item()),
                    "zero_point": int(np.asarray(inits[node.input[2]]).item()),
                }
        elif node.op_type == "DequantizeLinear" and "logits" in node.output:
            io_info["logits"] = {
                "scale": float(np.asarray(inits[node.input[1]]).item()),
                "zero_point": int(np.asarray(inits[node.input[2]]).item()),
            }
    return io_info


def main() -> None:
    assert FP32_ONNX.exists() and CALIB_NPZ.exists()
    summary_fp32 = json.loads((TRAINING_DIR / "metrics_summary.json").read_text())
    fp32_thr = float(summary_fp32["selected"]["threshold"])

    calib = np.load(CALIB_NPZ, allow_pickle=False)
    calib_x = calib["X_ctx"].astype(np.float32)
    calib_rr = calib["rr_feats"].astype(np.float32)

    val_d = load_split("val")
    test_d = load_split("test")

    sources: list[tuple[str, Path]] = [("ptq", FP32_ONNX)]
    if QAT_FP32_ONNX.exists():
        sources.append(("qat", QAT_FP32_ONNX))

    prep_paths: dict[str, Path] = {}
    for tag, src in sources:
        prep = EXPORT_DIR / f"ecg_cnn_{tag}_prep.onnx"
        quant_pre_process(str(src), str(prep), skip_symbolic_shape=False)
        prep_paths[tag] = prep

    val_fp32_logits = run_onnx_logits(FP32_ONNX, val_d["x_ctx"], val_d["rr_feats"])
    val_fp32_m = eval_logits(val_d["y_aami"], val_d["y_bin"], val_fp32_logits, fp32_thr)

    val_results: dict[str, Any] = {}
    cand_paths: dict[str, Path] = {}
    cand_meta: dict[str, dict[str, Any]] = {}

    for tag, _ in sources:
        for method_name, method in [("MinMax", CalibrationMethod.MinMax), ("Entropy", CalibrationMethod.Entropy)]:
            for per_ch in (False, True):
                ch_tag = "per_channel" if per_ch else "per_tensor"
                name = f"{tag}_{method_name}_{ch_tag}"
                out_path = EXPORT_DIR / f"ecg_cnn_int8_qdq_{name.lower()}.onnx"
                quantize_candidate(prep_paths[tag], out_path, calib_x, calib_rr, method, per_ch)

                logits_val = run_onnx_logits(out_path, val_d["x_ctx"], val_d["rr_feats"])
                m_at_fp32 = eval_logits(val_d["y_aami"], val_d["y_bin"], logits_val, fp32_thr)
                # Re-tune decision threshold specifically on quantized Val logits
                sweep = [eval_logits(val_d["y_aami"], val_d["y_bin"], logits_val, t) for t in THRESHOLDS]
                best_m = max(sweep, key=lambda m: (m["aami_macro_f1"], m["binary_macro_f1"]))
                tuned_thr = best_m["threshold"]

                best_m["mean_abs_logit_diff_vs_fp32"] = float(np.mean(np.abs(logits_val - val_fp32_logits)))
                best_m["max_abs_logit_diff_vs_fp32"] = float(np.max(np.abs(logits_val - val_fp32_logits)))
                p_val_i8 = decode(softmax3(logits_val), tuned_thr)[0]
                p_val_f32 = decode(softmax3(val_fp32_logits), fp32_thr)[0]
                best_m["pred_agreement_vs_fp32"] = float(np.mean(p_val_i8 == p_val_f32))
                best_m["at_fp32_thr"] = m_at_fp32

                val_results[name] = best_m
                cand_paths[name] = out_path
                cand_meta[name] = {
                    "source": tag,
                    "method": method_name,
                    "per_channel": per_ch,
                    "tuned_threshold": tuned_thr,
                }
                print(
                    f"[Val {name:24s}] thr={tuned_thr:.2f} aami_f1={best_m['aami_macro_f1']:.4f} "
                    f"S_rec={best_m['S_recall']:.3f} V_rec={best_m['V_recall']:.3f} "
                    f"abn_prec={best_m['abnormal_precision']:.3f} diff={best_m['mean_abs_logit_diff_vs_fp32']:.4f}"
                )

    # Select per_tensor candidate (or best Val AAMI macro-F1; prefer per_tensor for lowest logit drift)
    winner_name = max(
        val_results,
        key=lambda k: (val_results[k]["aami_macro_f1"], val_results[k]["pred_agreement_vs_fp32"]),
    )
    meta = cand_meta[winner_name]
    INT8_ONNX.write_bytes(cand_paths[winner_name].read_bytes())
    tuned_thr = float(meta["tuned_threshold"])
    io_quant = extract_io_quant_params(INT8_ONNX)
    print(f"\nSelected on Val ONLY: {winner_name} (thr={tuned_thr:.2f}) -> {INT8_ONNX}")

    # Evaluate FP32, baseline PTQ-minMax-perTensor (at old fp32_thr), and winner on Test ONCE
    test_fp32_logits = run_onnx_logits(FP32_ONNX, test_d["x_ctx"], test_d["rr_feats"])
    test_fp32_m = eval_logits(test_d["y_aami"], test_d["y_bin"], test_fp32_logits, fp32_thr)

    ptq_ref_path = cand_paths["ptq_MinMax_per_tensor"]
    test_ptq_logits = run_onnx_logits(ptq_ref_path, test_d["x_ctx"], test_d["rr_feats"])
    test_ptq_m = eval_logits(test_d["y_aami"], test_d["y_bin"], test_ptq_logits, fp32_thr)

    test_int8_logits = run_onnx_logits(INT8_ONNX, test_d["x_ctx"], test_d["rr_feats"])
    test_int8_m = eval_logits(test_d["y_aami"], test_d["y_bin"], test_int8_logits, tuned_thr)

    pred_i8_aami, pred_i8_bin, _ = decode(softmax3(test_int8_logits), tuned_thr)
    pred_f32_aami, _, _ = decode(softmax3(test_fp32_logits), fp32_thr)
    agreement = float(np.mean(pred_i8_aami == pred_f32_aami))

    per_sym = {}
    for sym in sorted(set(test_d["symbols"].tolist())):
        mask = test_d["symbols"] == sym
        ya = int(test_d["y_aami"][mask][0])
        yb = int(test_d["y_bin"][mask][0])
        per_sym[sym] = {
            "true_aami": ["N", "S", "V"][ya],
            "count": int(np.sum(mask)),
            "aami_correct": int(np.sum(pred_i8_aami[mask] == ya)),
            "aami_recall_pct": round(100.0 * float(np.mean(pred_i8_aami[mask] == ya)), 2),
            "binary_correct": int(np.sum(pred_i8_bin[mask] == yb)),
            "binary_recall_pct": round(100.0 * float(np.mean(pred_i8_bin[mask] == yb)), 2),
        }

    q_model = onnx.load(str(INT8_ONNX))
    q_ops = sorted({n.op_type for n in q_model.graph.node})

    report = {
        "fp32_onnx": str(FP32_ONNX),
        "fp32_bytes": FP32_ONNX.stat().st_size,
        "int8_onnx": str(INT8_ONNX),
        "int8_bytes": INT8_ONNX.stat().st_size,
        "calib_beats": int(len(calib_x)),
        "quant_config": {
            "format": "QDQ",
            "activation_type": "QInt8",
            "weight_type": "QInt8",
            "source": meta["source"],
            "per_channel": meta["per_channel"],
            "selected_calibration_method": meta["method"],
            "selected_candidate": winner_name,
            "fp32_threshold": fp32_thr,
            "int8_tuned_threshold": tuned_thr,
        },
        "io_quant": io_quant,
        "int8_graph_ops": q_ops,
        "val_fp32": val_fp32_m,
        "val_candidates": val_results,
        "test_fp32": test_fp32_m,
        "test_ptq_ref": test_ptq_m,
        "test_int8": test_int8_m,
        "test_int8_per_symbol": per_sym,
        "test_int8_vs_fp32_diff": {
            "aami_accuracy_delta": round(test_int8_m["aami_accuracy"] - test_fp32_m["aami_accuracy"], 6),
            "aami_macro_f1_delta": round(test_int8_m["aami_macro_f1"] - test_fp32_m["aami_macro_f1"], 6),
            "binary_accuracy_delta": round(test_int8_m["binary_accuracy"] - test_fp32_m["binary_accuracy"], 6),
            "abnormal_precision_delta": round(test_int8_m["abnormal_precision"] - test_fp32_m["abnormal_precision"], 6),
            "abnormal_recall_delta": round(test_int8_m["abnormal_recall"] - test_fp32_m["abnormal_recall"], 6),
            "prediction_agreement_3class": agreement,
            "mean_abs_logit_diff": float(np.mean(np.abs(test_int8_logits - test_fp32_logits))),
            "max_abs_logit_diff": float(np.max(np.abs(test_int8_logits - test_fp32_logits))),
        },
    }
    (EXPORT_DIR / "quantization_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== PHASE B TEST COMPARISON (FP32 vs PTQ vs QAT/Tuned INT8) ===")
    print(json.dumps({
        "io_quant": io_quant,
        "test_fp32": test_fp32_m,
        "test_ptq_ref": test_ptq_m,
        "test_int8_selected": test_int8_m,
        "test_int8_per_symbol": per_sym,
        "diff": report["test_int8_vs_fp32_diff"],
    }, indent=2))


if __name__ == "__main__":
    main()
