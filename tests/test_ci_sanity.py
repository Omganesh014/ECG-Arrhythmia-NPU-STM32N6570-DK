"""Lightweight CI sanity suite verifying model.py, ONNX inference on demo_test_beats, and quantization thresholds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from model import ECGTinyCNN, ECGTinyCNNDeploy  # noqa: E402


def test_pytorch_model_forward_and_bn_folding() -> None:
    """Verify ECGTinyCNN dual-input forward shapes and lossless Conv+BN folding."""
    torch.manual_seed(42)
    m = ECGTinyCNN(num_classes=3, in_channels=3, rr_features=4, dropout=0.25).eval()
    x_ecg = torch.randn(4, 3, 1, 256)
    x_rr = torch.randn(4, 4, 1, 1)
    with torch.no_grad():
        out_raw = m(x_ecg, x_rr)
        m_fold = ECGTinyCNNDeploy.from_trained(m, enable_qat=False).eval()
        out_fold = m_fold(x_ecg, x_rr)

    assert out_raw.shape == (4, 3)
    assert out_fold.shape == (4, 3)
    assert torch.max(torch.abs(out_raw - out_fold)).item() < 1e-5


def test_onnx_models_on_demo_test_beats() -> None:
    """Verify fp32 and int8 QDQ ONNX models run on export/demo_test_beats.npz with high fp32/int8 agreement."""
    demo_path = ROOT / "export" / "demo_test_beats.npz"
    fp32_path = ROOT / "export" / "ecg_cnn_fp32_sim.onnx"
    int8_path = ROOT / "export" / "ecg_cnn_int8_qdq.onnx"
    assert demo_path.exists() and fp32_path.exists() and int8_path.exists()

    onnx.checker.check_model(str(fp32_path))
    onnx.checker.check_model(str(int8_path))

    d = np.load(demo_path, allow_pickle=False)
    x_ctx = d["X_ctx"].astype(np.float32).reshape(-1, 3, 1, 256)
    rr = d["rr_feats"].astype(np.float32).reshape(-1, 4, 1, 1)
    y_bin = d["y"].astype(np.int64)
    y_aami = d["y_aami"].astype(np.int64)

    sess_f32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_i8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    f32_logits = np.vstack([sess_f32.run(None, {"ecg_ctx": x_ctx[i : i + 1], "rr_feats": rr[i : i + 1]})[0] for i in range(len(y_aami))])
    i8_logits = np.vstack([sess_i8.run(None, {"ecg_ctx": x_ctx[i : i + 1], "rr_feats": rr[i : i + 1]})[0] for i in range(len(y_aami))])

    assert f32_logits.shape == (len(y_aami), 3)
    assert i8_logits.shape == (len(y_aami), 3)
    assert np.isfinite(f32_logits).all() and np.isfinite(i8_logits).all()

    f32_pred = np.argmax(f32_logits, axis=1)
    i8_pred = np.argmax(i8_logits, axis=1)
    agreement = float(np.mean(f32_pred == i8_pred))
    assert agreement >= 0.90, f"Low fp32/int8 agreement on demo beats: {agreement:.3f}"
    assert float(np.mean((i8_pred != 0) == y_bin)) >= 0.80


def test_quantization_report_thresholds() -> None:
    """Verify quantization_report.json meets unseen-Test performance & quantization-gap targets."""
    qrep_path = ROOT / "export" / "quantization_report.json"
    assert qrep_path.exists()
    rep = json.loads(qrep_path.read_text())

    test_f32 = rep["test_fp32"]
    test_i8 = rep["test_int8"]
    diff = rep["test_int8_vs_fp32_diff"]

    assert test_f32["binary_accuracy"] >= 0.92
    assert test_i8["binary_accuracy"] >= 0.92
    assert test_i8["aami_accuracy"] >= 0.90
    assert test_i8["S_recall"] >= 0.25
    assert test_i8["V_recall"] >= 0.70
    assert diff["prediction_agreement_3class"] >= 0.95
    assert abs(diff["binary_accuracy_delta"]) <= 0.02


if __name__ == "__main__":
    test_pytorch_model_forward_and_bn_folding()
    test_onnx_models_on_demo_test_beats()
    test_quantization_report_thresholds()
    print("All 3 CI sanity checks passed.")
