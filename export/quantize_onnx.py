"""Quantize simplified float32 ONNX model to static QDQ int8 and compare vs float32."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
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
PREP_ONNX = EXPORT_DIR / "ecg_cnn_fp32_prep.onnx"
INT8_ONNX = EXPORT_DIR / "ecg_cnn_int8_qdq.onnx"
CALIB_NPY = EXPORT_DIR / "calib_beats.npy"
THRESHOLD = 0.45


class BeatCalibrationReader(CalibrationDataReader):
    """Feed preprocessed (1, 1, 1, 256) float32 beats one by one for static PTQ."""

    def __init__(self, calib_x: np.ndarray, input_name: str = "ecg_beat") -> None:
        self.calib_x = calib_x.astype(np.float32)
        self.input_name = input_name
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.calib_x):
            return None
        batch = self.calib_x[self.idx : self.idx + 1]
        self.idx += 1
        return {self.input_name: batch}

    def rewind(self) -> None:
        self.idx = 0


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load preprocessed split and reshape X to (N, 1, 1, 256) float32."""
    d = np.load(PROCESSED_DIR / f"{name}.npz", allow_pickle=False)
    x = d["X"].astype(np.float32)[:, :, np.newaxis, :]
    y = d["y"].astype(np.int64)
    return x, y


def run_onnx_logits(model_path: Path, x: np.ndarray) -> np.ndarray:
    """Run ONNX Runtime inference on all samples using static batch=1."""
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    logits = np.empty((len(x), 2), dtype=np.float32)
    for i in range(len(x)):
        logits[i] = sess.run([output_name], {input_name: x[i : i + 1]})[0][0]
    return logits


def softmax_abn(logits: np.ndarray) -> np.ndarray:
    """Compute P(Abnormal) from 2-class logits."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp[:, 1] / np.sum(exp, axis=1)


def eval_logits(y_true: np.ndarray, logits: np.ndarray, threshold: float = THRESHOLD) -> dict[str, Any]:
    """Evaluate classification metrics from 2-class logits."""
    probs = softmax_abn(logits)
    y_pred = (probs >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    rep = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["Normal", "Abnormal"],
        output_dict=True, zero_division=0,
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "normal_precision": float(rep["Normal"]["precision"]),
        "normal_recall": float(rep["Normal"]["recall"]),
        "normal_f1": float(rep["Normal"]["f1-score"]),
        "abnormal_precision": float(rep["Abnormal"]["precision"]),
        "abnormal_recall": float(rep["Abnormal"]["recall"]),
        "abnormal_f1": float(rep["Abnormal"]["f1-score"]),
        "confusion_matrix": cm.tolist(),
    }


def quantize_candidate(
    model_in: Path,
    model_out: Path,
    calib_x: np.ndarray,
    method: CalibrationMethod,
    per_channel: bool,
) -> None:
    """Run static QDQ int8 quantization."""
    reader = BeatCalibrationReader(calib_x)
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


def main() -> None:
    assert FP32_ONNX.exists(), f"Missing {FP32_ONNX}"
    assert CALIB_NPY.exists(), f"Missing {CALIB_NPY}"

    calib_x = np.load(CALIB_NPY)
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")

    # Pre-process for ONNX Runtime quantization shape inference / optimization.
    quant_pre_process(str(FP32_ONNX), str(PREP_ONNX), skip_symbolic_shape=False)

    val_fp32_logits = run_onnx_logits(FP32_ONNX, x_val)
    val_fp32_m = eval_logits(y_val, val_fp32_logits)

    candidates = [
        ("MinMax_per_tensor", CalibrationMethod.MinMax, False),
        ("Entropy_per_tensor", CalibrationMethod.Entropy, False),
        ("MinMax_per_channel", CalibrationMethod.MinMax, True),
        ("Entropy_per_channel", CalibrationMethod.Entropy, True),
    ]
    val_results: dict[str, Any] = {}
    cand_paths: dict[str, Path] = {}
    cand_meta: dict[str, tuple[str, bool]] = {}

    for name, method, per_ch in candidates:
        out_path = EXPORT_DIR / f"ecg_cnn_int8_qdq_{name.lower()}.onnx"
        quantize_candidate(PREP_ONNX, out_path, calib_x, method, per_ch)
        logits_val = run_onnx_logits(out_path, x_val)
        m = eval_logits(y_val, logits_val)
        m["mean_abs_logit_diff_vs_fp32"] = float(np.mean(np.abs(logits_val - val_fp32_logits)))
        m["max_abs_logit_diff_vs_fp32"] = float(np.max(np.abs(logits_val - val_fp32_logits)))
        m["pred_agreement_vs_fp32"] = float(
            np.mean((softmax_abn(logits_val) >= THRESHOLD) == (softmax_abn(val_fp32_logits) >= THRESHOLD))
        )
        val_results[name] = m
        cand_paths[name] = out_path
        cand_meta[name] = (method.name, per_ch)
        print(
            f"[Val {name:19s}] acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
            f"abn_rec={m['abnormal_recall']:.4f} mean_diff={m['mean_abs_logit_diff_vs_fp32']:.4f} "
            f"agree={m['pred_agreement_vs_fp32']:.4f}"
        )

    # Pick calibration config on Validation prediction agreement + macro-F1
    winner_name = max(
        val_results,
        key=lambda k: (val_results[k]["pred_agreement_vs_fp32"], val_results[k]["macro_f1"]),
    )
    winner_method, winner_per_ch = cand_meta[winner_name]
    INT8_ONNX.write_bytes(cand_paths[winner_name].read_bytes())
    print(f"\nSelected on Val ONLY: {winner_name} -> {INT8_ONNX}")

    # Evaluate float32 ONNX vs int8 QDQ ONNX on Test ONCE
    test_fp32_logits = run_onnx_logits(FP32_ONNX, x_test)
    test_int8_logits = run_onnx_logits(INT8_ONNX, x_test)
    test_fp32_m = eval_logits(y_test, test_fp32_logits)
    test_int8_m = eval_logits(y_test, test_int8_logits)

    agreement = float(
        np.mean((softmax_abn(test_int8_logits) >= THRESHOLD) == (softmax_abn(test_fp32_logits) >= THRESHOLD))
    )
    max_diff = float(np.max(np.abs(test_int8_logits - test_fp32_logits)))
    mean_diff = float(np.mean(np.abs(test_int8_logits - test_fp32_logits)))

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
            "per_channel": winner_per_ch,
            "selected_calibration_method": winner_method,
            "selected_candidate": winner_name,
        },
        "int8_graph_ops": q_ops,
        "val_fp32": val_fp32_m,
        "val_candidates": val_results,
        "test_fp32": test_fp32_m,
        "test_int8": test_int8_m,
        "test_int8_vs_fp32_diff": {
            "accuracy_delta": round(test_int8_m["accuracy"] - test_fp32_m["accuracy"], 6),
            "macro_f1_delta": round(test_int8_m["macro_f1"] - test_fp32_m["macro_f1"], 6),
            "abnormal_recall_delta": round(test_int8_m["abnormal_recall"] - test_fp32_m["abnormal_recall"], 6),
            "prediction_agreement": agreement,
            "mean_abs_logit_diff": mean_diff,
            "max_abs_logit_diff": max_diff,
        },
    }
    (EXPORT_DIR / "quantization_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== PHASE B TEST COMPARISON (FP32 vs INT8 QDQ) ===")
    print(json.dumps({
        "test_fp32": test_fp32_m,
        "test_int8": test_int8_m,
        "diff": report["test_int8_vs_fp32_diff"],
        "fp32_bytes": report["fp32_bytes"],
        "int8_bytes": report["int8_bytes"],
        "int8_graph_ops": q_ops,
    }, indent=2))


if __name__ == "__main__":
    main()
