"""Train 3-class dual-branch ECGTinyCNN (3-beat context + 4 R-R features), tune on Val only, evaluate once on Test, run BN-folded QAT, and export ONNX + sets."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-ecg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import ECGTinyCNN, ECGTinyCNNDeploy

SEED = 42
BATCH_SIZE = 256
EPOCHS = 30
QAT_EPOCHS = 10
LR = 1e-3
QAT_LR = 1.5e-4
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT_CANDIDATES = [
    (1.0, 2.5, 1.5),
    (1.0, 5.0, 2.0),
    (1.0, 8.0, 3.0),
]
THRESHOLDS = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

PROCESSED_DIR = Path("processed")
TRAINING_DIR = Path("training")
EXPORT_DIR = Path("export")
FIGURES_DIR = Path("docs/figures")


def set_seed(seed: int = SEED) -> None:
    """Fix all RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_split(name: str) -> dict[str, np.ndarray]:
    """Load preprocessed split and reshape X_ctx -> (N,3,1,256) and rr_feats -> (N,4,1,1)."""
    d = np.load(PROCESSED_DIR / f"{name}.npz", allow_pickle=False)
    return {
        "x_ctx": d["X_ctx"].astype(np.float32)[:, :, np.newaxis, :],  # (N, 3, 1, 256)
        "x_single": d["X"].astype(np.float32),                         # (N, 1, 256)
        "rr_feats": d["rr_feats"].astype(np.float32)[:, :, np.newaxis, np.newaxis],  # (N, 4, 1, 1)
        "y_bin": d["y"].astype(np.int64),
        "y_aami": d["y_aami"].astype(np.int64),
        "symbols": d["symbols"],
        "records": d["records"],
        "rr_ms": d["rr_ms"].astype(np.float32),
    }


def augment_ecg_batch(
    bx: torch.Tensor, brr: torch.Tensor, t_grid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ECG-safe morphological & R-R augmentations during training only."""
    bsize, c, _, w = bx.shape
    device = bx.device

    # 1. Random R-peak shift jitter (+/- 4 samples) per sample
    shifts = torch.randint(-4, 5, (bsize,), device=device)
    out = bx.clone()
    for s in range(-4, 5):
        if s == 0:
            continue
        mask = shifts == s
        if not torch.any(mask):
            continue
        if s > 0:
            out[mask, :, :, s:] = bx[mask, :, :, :-s]
            out[mask, :, :, :s] = bx[mask, :, :, :1].expand(-1, c, 1, s)
        else:
            k = -s
            out[mask, :, :, :-k] = bx[mask, :, :, k:]
            out[mask, :, :, -k:] = bx[mask, :, :, -1:].expand(-1, c, 1, k)

    # 2. Random +/-10% amplitude scaling
    scale = 0.90 + 0.20 * torch.rand((bsize, c, 1, 1), device=device)
    out = out * scale

    # 3. Slight low-frequency baseline wander + light Gaussian noise
    wander_amp = (torch.rand((bsize, c, 1, 1), device=device) * 2.0 - 1.0) * 0.08
    wander_freq = 0.2 + 0.6 * torch.rand((bsize, c, 1, 1), device=device)
    wander_phase = 2.0 * np.pi * torch.rand((bsize, c, 1, 1), device=device)
    wander = wander_amp * torch.sin(2.0 * np.pi * wander_freq * t_grid + wander_phase)
    noise = torch.randn_like(out) * 0.03
    out = out + wander + noise

    # 4. Small jitter on standardized R-R features
    rr_out = brr + torch.randn_like(brr) * 0.04
    return out, rr_out


@torch.no_grad()
def predict_probs(
    model: nn.Module, x_ctx: np.ndarray, rr_feats: np.ndarray, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (probs_3class (N,3), logits (N,3)) on CPU."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_ctx), torch.from_numpy(rr_feats)),
        batch_size=1024,
        shuffle=False,
    )
    all_logits = []
    for bx, brr in loader:
        logits = model(bx.to(device), brr.to(device)).cpu().numpy()
        all_logits.append(logits)
    logits_cat = np.concatenate(all_logits, axis=0)
    shifted = logits_cat - logits_cat.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    return probs, logits_cat


def decode_predictions(probs: np.ndarray, abn_thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply abnormal probability threshold cleanly across binary and 3-class predictions."""
    p_abn = probs[:, 1] + probs[:, 2]
    pred_bin = (p_abn >= abn_thr).astype(np.int64)
    pred_aami = np.where(pred_bin == 1, np.where(probs[:, 1] >= probs[:, 2], 1, 2), 0)
    return pred_aami, pred_bin, p_abn


def compute_metrics(
    y_aami: np.ndarray,
    y_bin: np.ndarray,
    probs: np.ndarray,
    abn_thr: float,
) -> dict[str, Any]:
    """Compute AAMI 3-class metrics and binary Normal vs Abnormal alert metrics."""
    pred_aami, pred_bin, p_abn = decode_predictions(probs, abn_thr)
    cm3 = confusion_matrix(y_aami, pred_aami, labels=[0, 1, 2])
    rep3 = classification_report(
        y_aami,
        pred_aami,
        labels=[0, 1, 2],
        target_names=["N", "S", "V"],
        output_dict=True,
        zero_division=0,
    )
    cm2 = confusion_matrix(y_bin, pred_bin, labels=[0, 1])
    rep2 = classification_report(
        y_bin,
        pred_bin,
        labels=[0, 1],
        target_names=["Normal", "Abnormal"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "threshold": float(abn_thr),
        "aami_accuracy": float(accuracy_score(y_aami, pred_aami)),
        "aami_macro_f1": float(f1_score(y_aami, pred_aami, average="macro", zero_division=0)),
        "N_precision": float(rep3["N"]["precision"]),
        "N_recall": float(rep3["N"]["recall"]),
        "N_f1": float(rep3["N"]["f1-score"]),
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


def train_one_config(
    class_weights: tuple[float, float, float],
    train_d: dict[str, np.ndarray],
    val_d: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    """Train one 3-class dual-branch ECGTinyCNN run and keep best checkpoint on Val AAMI macro-F1."""
    set_seed(SEED)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_d["x_ctx"]),
            torch.from_numpy(train_d["rr_feats"]),
            torch.from_numpy(train_d["y_aami"]),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    t_grid = (torch.arange(256, dtype=torch.float32, device=device) / 360.0).view(1, 1, 1, 256)
    model = ECGTinyCNN(num_classes=3, in_channels=3, rr_features=4, dropout=0.25).to(device)
    weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history: list[dict[str, float]] = []
    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bx, brr, by in loader:
            bx, brr, by = bx.to(device), brr.to(device), by.to(device)
            bx_aug, brr_aug = augment_ecg_batch(bx, brr, t_grid)
            optimizer.zero_grad()
            logits = model(bx_aug, brr_aug)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)
        scheduler.step()

        train_loss = running_loss / n_seen
        val_probs, _ = predict_probs(model, val_d["x_ctx"], val_d["rr_feats"], device)
        val_m = compute_metrics(val_d["y_aami"], val_d["y_bin"], val_probs, abn_thr=0.5)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_aami_macro_f1": val_m["aami_macro_f1"],
            "val_S_rec": val_m["S_recall"],
            "val_V_rec": val_m["V_recall"],
            "val_abn_rec": val_m["abnormal_recall"],
            "val_abn_prec": val_m["abnormal_precision"],
            "val_bin_acc": val_m["binary_accuracy"],
        })
        if val_m["aami_macro_f1"] > best_score:
            best_score = val_m["aami_macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    val_probs_best, _ = predict_probs(model, val_d["x_ctx"], val_d["rr_feats"], device)
    sweep = [compute_metrics(val_d["y_aami"], val_d["y_bin"], val_probs_best, thr) for thr in THRESHOLDS]
    best_thr_m = max(sweep, key=lambda m: (m["aami_macro_f1"], m["binary_macro_f1"]))
    print(
        f"[weights={class_weights}] best_ep={best_epoch:2d} val_aami_f1@0.5={best_score:.4f} | "
        f"best_thr={best_thr_m['threshold']:.2f} aami_f1={best_thr_m['aami_macro_f1']:.4f} "
        f"S_rec={best_thr_m['S_recall']:.3f} V_rec={best_thr_m['V_recall']:.3f} "
        f"abn_rec={best_thr_m['abnormal_recall']:.3f} abn_prec={best_thr_m['abnormal_precision']:.3f}"
    )
    return {
        "class_weights": list(class_weights),
        "best_epoch": best_epoch,
        "best_state": best_state,
        "history": history,
        "val_metrics_at_0_5": compute_metrics(val_d["y_aami"], val_d["y_bin"], val_probs_best, 0.5),
        "val_best_thr": best_thr_m,
    }


def run_qat_finetuning(
    base_model: ECGTinyCNN,
    class_weights: list[float],
    train_d: dict[str, np.ndarray],
    val_d: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[ECGTinyCNNDeploy, dict[str, Any]]:
    """Fold Conv+BN analytically and fine-tune with STE per-tensor int8 fake-quantization."""
    set_seed(SEED)
    qat_model = ECGTinyCNNDeploy.from_trained(base_model, enable_qat=True).to(device)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_d["x_ctx"]),
            torch.from_numpy(train_d["rr_feats"]),
            torch.from_numpy(train_d["y_aami"]),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    t_grid = (torch.arange(256, dtype=torch.float32, device=device) / 360.0).view(1, 1, 1, 256)
    weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_t)
    optimizer = torch.optim.AdamW(qat_model.parameters(), lr=QAT_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=QAT_EPOCHS)

    best_score = -1.0
    best_ep = -1
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, QAT_EPOCHS + 1):
        qat_model.train()
        for bx, brr, by in loader:
            bx, brr, by = bx.to(device), brr.to(device), by.to(device)
            bx_aug, brr_aug = augment_ecg_batch(bx, brr, t_grid)
            optimizer.zero_grad()
            logits = qat_model(bx_aug, brr_aug)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_probs, _ = predict_probs(qat_model, val_d["x_ctx"], val_d["rr_feats"], device)
        val_m = compute_metrics(val_d["y_aami"], val_d["y_bin"], val_probs, abn_thr=0.5)
        if val_m["aami_macro_f1"] > best_score:
            best_score = val_m["aami_macro_f1"]
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}

    assert best_state is not None
    qat_model.load_state_dict(best_state)

    # Copy adapted weights into a clean deploy module (without FakeQuant modules in ONNX graph)
    clean_deploy = ECGTinyCNNDeploy(num_classes=3, in_channels=3, rr_features=4, enable_qat=False).cpu()
    clean_dict = {k: v for k, v in best_state.items() if k in clean_deploy.state_dict()}
    clean_deploy.load_state_dict(clean_dict)
    val_probs_q, _ = predict_probs(clean_deploy, val_d["x_ctx"], val_d["rr_feats"], torch.device("cpu"))
    sweep_q = [compute_metrics(val_d["y_aami"], val_d["y_bin"], val_probs_q, thr) for thr in THRESHOLDS]
    best_q_m = max(sweep_q, key=lambda m: (m["aami_macro_f1"], m["binary_macro_f1"]))
    print(
        f"[QAT] best_ep={best_ep} val_aami_f1={best_q_m['aami_macro_f1']:.4f} "
        f"thr={best_q_m['threshold']:.2f} S_rec={best_q_m['S_recall']:.3f} V_rec={best_q_m['V_recall']:.3f}"
    )
    return clean_deploy.eval(), {
        "qat_epochs": QAT_EPOCHS,
        "best_qat_epoch": best_ep,
        "val_qat_fp32_best": best_q_m,
    }


def export_onnx_and_verify(
    model: nn.Module,
    raw_name: str,
    sim_name: str,
    test_d: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Export eval model to ONNX (opset 17), simplify with onnxsim, and verify ORT parity."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()
    dummy_ecg = torch.randn(1, 3, 1, 256, dtype=torch.float32)
    dummy_rr = torch.randn(1, 4, 1, 1, dtype=torch.float32)

    raw_onnx = EXPORT_DIR / raw_name
    sim_onnx = EXPORT_DIR / sim_name
    torch.onnx.export(
        model_cpu,
        (dummy_ecg, dummy_rr),
        str(raw_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["ecg_ctx", "rr_feats"],
        output_names=["logits"],
        dynamo=False,
    )
    onnx.checker.check_model(str(raw_onnx))
    model_simp, ok = simplify(str(raw_onnx))
    assert ok, f"onnxsim failed on {raw_name}"
    onnx.checker.check_model(model_simp)
    onnx.save(model_simp, str(sim_onnx))
    ops = sorted({n.op_type for n in model_simp.graph.node})

    sx = test_d["x_ctx"][:1000]
    sr = test_d["rr_feats"][:1000]
    with torch.no_grad():
        pt_logits = model_cpu(torch.from_numpy(sx), torch.from_numpy(sr)).numpy()
    sess = ort.InferenceSession(str(sim_onnx), providers=["CPUExecutionProvider"])
    ort_logits = np.concatenate(
        [
            sess.run(["logits"], {"ecg_ctx": sx[i : i + 1], "rr_feats": sr[i : i + 1]})[0]
            for i in range(len(sx))
        ],
        axis=0,
    )
    return {
        "raw_onnx": str(raw_onnx),
        "raw_onnx_bytes": raw_onnx.stat().st_size,
        "sim_onnx": str(sim_onnx),
        "sim_onnx_bytes": sim_onnx.stat().st_size,
        "opset": 17,
        "input_shapes": {"ecg_ctx": [1, 3, 1, 256], "rr_feats": [1, 4, 1, 1]},
        "output_shape": [1, 3],
        "graph_ops": ops,
        "ort_parity_samples": len(sx),
        "ort_max_abs_logit_diff": float(np.max(np.abs(pt_logits - ort_logits))),
        "ort_argmax_agreement": float(np.mean(np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1))),
    }


def save_plots(
    history: list[dict[str, float]],
    test_d: dict[str, np.ndarray],
    test_probs: np.ndarray,
    test_metrics: dict[str, Any],
) -> None:
    """Save training curves, AAMI 3-class confusion matrix, and sample waveforms."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted CE Loss")
    axes[0].set_title("Training Loss (with ECG Aug + Dropout)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_aami_macro_f1"] for h in history], label="Val AAMI Macro-F1")
    axes[1].plot(epochs, [h["val_S_rec"] for h in history], label="Val S Recall (A/J/a)")
    axes[1].plot(epochs, [h["val_V_rec"] for h in history], label="Val V+F Recall")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics (@ thr=0.50)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    cm = np.array(test_metrics["confusion_matrix_aami"])
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["N (Norm)", "S (Supra)", "V (Vent/Fus)"]
    ax.set_xticks([0, 1, 2], labels=labels)
    ax.set_yticks([0, 1, 2], labels=labels)
    ax.set_xlabel("Predicted AAMI Class")
    ax.set_ylabel("True AAMI Class")
    ax.set_title(f"Test AAMI Confusion Matrix (thr={test_metrics['threshold']:.2f})")
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({100 * cm_norm[i, j]:.1f}%)", ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    picks = [
        ("N (Normal)", np.where(test_d["symbols"] == "N")[0][0]),
        ("S (APC 'A')", np.where(test_d["symbols"] == "A")[0][0]),
        ("V (PVC 'V')", np.where(test_d["symbols"] == "V")[0][0]),
        ("F (Fusion 'F')", np.where(test_d["symbols"] == "F")[0][0]),
    ]
    t_axis = (np.arange(256) - 96) / 360.0
    p_abn = test_probs[:, 1] + test_probs[:, 2]
    for ax, (title, idx) in zip(axes.ravel(), picks):
        ax.plot(t_axis, test_d["x_ctx"][idx, 1, 0, :], lw=1.3, label="cur")
        ax.plot(t_axis, test_d["x_ctx"][idx, 0, 0, :], lw=0.7, alpha=0.45, label="prev")
        ax.axvline(0.0, color="red", ls="--", lw=0.8)
        ax.set_title(
            f"{title} | rec {test_d['records'][idx]} | P(S)={test_probs[idx,1]:.2f} P(V)={test_probs[idx,2]:.2f} (abn={p_abn[idx]:.2f})"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sample_beats_test.png", dpi=150)
    plt.close(fig)


def save_calibration_and_demo_sets(
    train_d: dict[str, np.ndarray],
    test_d: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Save stratified 3-class Train calibration beats and 200 Test demo beats."""
    rng = np.random.default_rng(SEED)
    y_aami_tr = train_d["y_aami"]
    idx_n = rng.choice(np.where(y_aami_tr == 0)[0], size=120, replace=False)
    idx_s = rng.choice(np.where(y_aami_tr == 1)[0], size=90, replace=False)
    idx_v = rng.choice(np.where(y_aami_tr == 2)[0], size=90, replace=False)
    calib_idx = np.concatenate([idx_n, idx_s, idx_v])
    rng.shuffle(calib_idx)

    calib_x_ctx = train_d["x_ctx"][calib_idx]        # (300, 3, 1, 256)
    calib_rr = train_d["rr_feats"][calib_idx]        # (300, 4, 1, 1)
    calib_y_aami = y_aami_tr[calib_idx]
    calib_y_bin = train_d["y_bin"][calib_idx]
    np.savez_compressed(
        EXPORT_DIR / "calib_beats.npz",
        X_ctx=calib_x_ctx,
        rr_feats=calib_rr,
        y_aami=calib_y_aami,
        y=calib_y_bin,
    )
    np.save(EXPORT_DIR / "calib_beats.npy", calib_x_ctx)

    demo_records = ["103", "200", "213", "214", "231"]
    chosen: list[np.ndarray] = []
    for rec in demo_records:
        rec_idx = np.where(test_d["records"] == rec)[0]
        best_start, best_abn = 0, -1
        for start in range(0, len(rec_idx) - 40 + 1, 10):
            abn_cnt = int(np.sum(test_d["y_bin"][rec_idx[start : start + 40]]))
            if abn_cnt > best_abn:
                best_abn = abn_cnt
                best_start = start
        chosen.append(rec_idx[best_start : best_start + 40])

    demo_idx = np.concatenate(chosen)
    np.savez_compressed(
        EXPORT_DIR / "demo_test_beats.npz",
        X=test_d["x_single"][demo_idx],
        X_ctx=test_d["x_ctx"][demo_idx],
        rr_feats=test_d["rr_feats"][demo_idx],
        y=test_d["y_bin"][demo_idx],
        y_aami=test_d["y_aami"][demo_idx],
        symbols=test_d["symbols"][demo_idx],
        records=test_d["records"][demo_idx],
        rr_ms=test_d["rr_ms"][demo_idx],
    )
    return {
        "calib_path": str(EXPORT_DIR / "calib_beats.npz"),
        "calib_counts": {"N": 120, "S": 90, "V": 90},
        "demo_path": str(EXPORT_DIR / "demo_test_beats.npz"),
        "demo_records": demo_records,
        "demo_N": int(np.sum(test_d["y_aami"][demo_idx] == 0)),
        "demo_S": int(np.sum(test_d["y_aami"][demo_idx] == 1)),
        "demo_V": int(np.sum(test_d["y_aami"][demo_idx] == 2)),
    }


def main() -> None:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_d = load_split("train")
    val_d = load_split("val")
    test_d = load_split("test")

    runs = [train_one_config(w, train_d, val_d, device) for w in CLASS_WEIGHT_CANDIDATES]
    winner = max(runs, key=lambda r: (r["val_best_thr"]["aami_macro_f1"], r["val_best_thr"]["binary_macro_f1"]))
    best_thr = winner["val_best_thr"]["threshold"]

    print(
        f"\nSelected on Val ONLY: weights={winner['class_weights']} epoch={winner['best_epoch']} "
        f"thr={best_thr:.2f} val_aami_macro_f1={winner['val_best_thr']['aami_macro_f1']:.4f}"
    )

    best_model = ECGTinyCNN(num_classes=3, in_channels=3, rr_features=4, dropout=0.25).to(device)
    best_model.load_state_dict(winner["best_state"])

    # Fold BN into clean float32 deploy model and verify equivalence
    deploy_fp32 = ECGTinyCNNDeploy.from_trained(best_model, enable_qat=False).cpu().eval()
    probs_fp32_test, _ = predict_probs(deploy_fp32, test_d["x_ctx"], test_d["rr_feats"], torch.device("cpu"))
    test_fp32_m = compute_metrics(test_d["y_aami"], test_d["y_bin"], probs_fp32_test, best_thr)
    pred_aami, pred_bin, _ = decode_predictions(probs_fp32_test, best_thr)

    per_sym = {}
    for sym in sorted(set(test_d["symbols"].tolist())):
        mask = test_d["symbols"] == sym
        ya = int(test_d["y_aami"][mask][0])
        yb = int(test_d["y_bin"][mask][0])
        per_sym[sym] = {
            "true_aami": ["N", "S", "V"][ya],
            "count": int(np.sum(mask)),
            "aami_correct": int(np.sum(pred_aami[mask] == ya)),
            "aami_recall_pct": round(100.0 * float(np.mean(pred_aami[mask] == ya)), 2),
            "binary_correct": int(np.sum(pred_bin[mask] == yb)),
            "binary_recall_pct": round(100.0 * float(np.mean(pred_bin[mask] == yb)), 2),
        }

    # Run QAT fine-tuning on BN-folded model
    qat_deploy, qat_info = run_qat_finetuning(best_model, winner["class_weights"], train_d, val_d, device)
    qat_thr = qat_info["val_qat_fp32_best"]["threshold"]
    probs_qat_test, _ = predict_probs(qat_deploy, test_d["x_ctx"], test_d["rr_feats"], torch.device("cpu"))
    test_qat_fp32_m = compute_metrics(test_d["y_aami"], test_d["y_bin"], probs_qat_test, qat_thr)

    torch.save(
        {
            "state_dict": winner["best_state"],
            "deploy_fp32_state": deploy_fp32.state_dict(),
            "qat_deploy_state": qat_deploy.state_dict(),
            "class_weights": winner["class_weights"],
            "best_epoch": winner["best_epoch"],
            "threshold": best_thr,
            "qat_threshold": qat_thr,
            "seed": SEED,
            "input_shapes": {"ecg_ctx": [1, 3, 1, 256], "rr_feats": [1, 4, 1, 1]},
            "num_classes": 3,
        },
        EXPORT_DIR / "best_model.pt",
    )

    onnx_fp32_info = export_onnx_and_verify(deploy_fp32, "ecg_cnn_fp32.onnx", "ecg_cnn_fp32_sim.onnx", test_d)
    onnx_qat_info = export_onnx_and_verify(qat_deploy, "ecg_cnn_qat_fp32.onnx", "ecg_cnn_qat_fp32_sim.onnx", test_d)
    sets_info = save_calibration_and_demo_sets(train_d, test_d)
    save_plots(winner["history"], test_d, probs_fp32_test, test_fp32_m)

    summary = {
        "seed": SEED,
        "device": str(device),
        "trainable_params_raw": sum(p.numel() for p in best_model.parameters() if p.requires_grad),
        "deployed_params_folded": sum(p.numel() for p in deploy_fp32.parameters()),
        "val_runs_summary": [
            {
                "class_weights": r["class_weights"],
                "best_epoch": r["best_epoch"],
                "val_at_0_5": r["val_metrics_at_0_5"],
                "val_best_thr": r["val_best_thr"],
            }
            for r in runs
        ],
        "selected": {
            "class_weights": winner["class_weights"],
            "best_epoch": winner["best_epoch"],
            "threshold": best_thr,
        },
        "test_fp32": test_fp32_m,
        "test_per_symbol": per_sym,
        "qat_summary": qat_info,
        "test_qat_fp32": test_qat_fp32_m,
        "onnx_fp32": onnx_fp32_info,
        "onnx_qat_fp32": onnx_qat_info,
        "saved_sets": sets_info,
    }
    (TRAINING_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TEST RESULTS (3-Class AAMI + Context + Augmentation) ===")
    print(json.dumps({
        "test_fp32": test_fp32_m,
        "test_qat_fp32": test_qat_fp32_m,
        "per_symbol": per_sym,
    }, indent=2))


if __name__ == "__main__":
    main()
