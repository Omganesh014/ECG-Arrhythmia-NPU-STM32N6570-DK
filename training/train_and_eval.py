"""Train ECGTinyCNN in float32, tune on validation only, evaluate once on test, and export ONNX + calibration/demo sets."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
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
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import ECGTinyCNN

SEED = 42
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
ABNORMAL_WEIGHTS = [1.0, 2.77, 5.0]
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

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


def load_split(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed split and reshape X to (N, 1, 1, 256) float32."""
    d = np.load(PROCESSED_DIR / f"{name}.npz", allow_pickle=False)
    x = d["X"].astype(np.float32)[:, :, np.newaxis, :]  # (N, 1, 1, 256)
    y = d["y"].astype(np.int64)
    return x, y, d["symbols"], d["records"], d["rr_ms"].astype(np.float32)


def compute_metrics(y_true: np.ndarray, probs_abn: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute binary classification metrics at a given Abnormal probability threshold."""
    y_pred = (probs_abn >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    rep = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["Normal", "Abnormal"],
        output_dict=True, zero_division=0,
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs_abn)),
        "pr_auc": float(average_precision_score(y_true, probs_abn)),
        "normal_precision": float(rep["Normal"]["precision"]),
        "normal_recall": float(rep["Normal"]["recall"]),
        "normal_f1": float(rep["Normal"]["f1-score"]),
        "abnormal_precision": float(rep["Abnormal"]["precision"]),
        "abnormal_recall": float(rep["Abnormal"]["recall"]),
        "abnormal_f1": float(rep["Abnormal"]["f1-score"]),
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def predict_probs(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Return Abnormal class probabilities (N,) for input array x."""
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=1024, shuffle=False)
    probs = []
    for (bx,) in loader:
        logits = model(bx.to(device))
        p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def train_one_weight(
    pos_weight: float,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Train one float32 ECGTinyCNN run and keep best checkpoint by Val macro-F1."""
    set_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    model = ECGTinyCNN().to(device)
    weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history: list[dict[str, float]] = []
    best_macro_f1 = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)
        scheduler.step()

        train_loss = running_loss / n_seen
        val_probs = predict_probs(model, x_val, device)
        val_m = compute_metrics(y_val, val_probs, threshold=0.5)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_acc": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_abn_prec": val_m["abnormal_precision"],
            "val_abn_rec": val_m["abnormal_recall"],
            "val_abn_f1": val_m["abnormal_f1"],
            "val_roc_auc": val_m["roc_auc"],
        })

        if val_m["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_m["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    val_probs_best = predict_probs(model, x_val, device)
    thr_sweep = [compute_metrics(y_val, val_probs_best, thr) for thr in THRESHOLDS]
    best_thr_m = max(thr_sweep, key=lambda m: m["macro_f1"])

    print(
        f"[pos_weight={pos_weight:.2f}] best_epoch={best_epoch:2d} "
        f"val_macro_f1@0.5={best_macro_f1:.4f} | "
        f"best_thr={best_thr_m['threshold']:.2f} val_macro_f1={best_thr_m['macro_f1']:.4f} "
        f"abn_rec={best_thr_m['abnormal_recall']:.4f} abn_prec={best_thr_m['abnormal_precision']:.4f}"
    )

    return {
        "pos_weight": pos_weight,
        "best_epoch": best_epoch,
        "best_state": best_state,
        "history": history,
        "val_metrics_at_0_5": compute_metrics(y_val, val_probs_best, 0.5),
        "val_best_threshold_metrics": best_thr_m,
        "val_threshold_sweep": thr_sweep,
    }


def save_plots(
    history: list[dict[str, float]],
    y_test: np.ndarray,
    test_probs: np.ndarray,
    test_metrics: dict[str, Any],
    x_test: np.ndarray,
    test_syms: np.ndarray,
    test_recs: np.ndarray,
) -> None:
    """Save training curves, test confusion matrix, ROC/PR curves, and sample beat plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Training curves
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].set_title("Training Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], label="Val Macro-F1")
    axes[1].plot(epochs, [h["val_abn_rec"] for h in history], label="Val Abnormal Recall")
    axes[1].plot(epochs, [h["val_abn_prec"] for h in history], label="Val Abnormal Precision")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics (@ threshold=0.50)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.array(test_metrics["confusion_matrix"])
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["Normal (0)", "Abnormal (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Test Confusion Matrix (thr={test_metrics['threshold']:.2f})")
    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({100*cm_norm[i, j]:.1f}%)", ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)

    # 3. ROC and PR curves
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"AUC = {test_metrics['roc_auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Abnormal Recall)")
    axes[0].set_title("Test ROC Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, label=f"PR-AUC = {test_metrics['pr_auc']:.4f}")
    axes[1].set_xlabel("Recall (Abnormal)")
    axes[1].set_ylabel("Precision (Abnormal)")
    axes[1].set_title("Test Precision-Recall Curve")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves_test.png", dpi=150)
    plt.close(fig)

    # 4. Sample waveforms from unseen Test patients
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    picks = [
        ("Normal (N)", np.where(test_syms == "N")[0][0]),
        ("Normal BBB (L)", np.where(test_syms == "L")[0][0]),
        ("Abnormal PVC (V)", np.where(test_syms == "V")[0][0]),
        ("Abnormal APC (A)", np.where(test_syms == "A")[0][0]),
    ]
    t_axis = (np.arange(256) - 96) / 360.0
    for ax, (title, idx) in zip(axes.ravel(), picks):
        ax.plot(t_axis, x_test[idx, 0, 0, :], lw=1.2)
        ax.axvline(0.0, color="red", ls="--", lw=0.8, label="R-peak")
        ax.set_title(f"{title} | rec {test_recs[idx]} | P(Abn)={test_probs[idx]:.3f}")
        ax.set_xlabel("Time relative to R-peak (s)")
        ax.set_ylabel("Normalized Amp")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sample_beats_test.png", dpi=150)
    plt.close(fig)


def export_onnx_and_verify(model: nn.Module, x_test: np.ndarray) -> dict[str, Any]:
    """Export model.eval() to ONNX (opset 17), simplify with onnxsim, and verify ORT parity."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 1, 1, 256, dtype=torch.float32)

    raw_onnx = EXPORT_DIR / "ecg_cnn_fp32.onnx"
    sim_onnx = EXPORT_DIR / "ecg_cnn_fp32_sim.onnx"

    torch.onnx.export(
        model_cpu,
        dummy,
        str(raw_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["ecg_beat"],
        output_names=["logits"],
        dynamo=False,
    )
    onnx.checker.check_model(str(raw_onnx))

    model_simp, ok = simplify(str(raw_onnx))
    assert ok, "onnxsim failed validation"
    onnx.checker.check_model(model_simp)
    onnx.save(model_simp, str(sim_onnx))

    ops = sorted({n.op_type for n in model_simp.graph.node})

    # Verify parity between PyTorch and simplified ONNX Runtime on first 1000 Test beats
    sample_x = x_test[:1000]
    with torch.no_grad():
        pt_logits = model_cpu(torch.from_numpy(sample_x)).numpy()

    sess = ort.InferenceSession(str(sim_onnx), providers=["CPUExecutionProvider"])
    ort_logits = np.concatenate(
        [sess.run(["logits"], {"ecg_beat": sample_x[i : i + 1]})[0] for i in range(len(sample_x))],
        axis=0,
    )
    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pred_agree = float(np.mean(np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1)))

    return {
        "raw_onnx": str(raw_onnx),
        "raw_onnx_bytes": raw_onnx.stat().st_size,
        "sim_onnx": str(sim_onnx),
        "sim_onnx_bytes": sim_onnx.stat().st_size,
        "opset": 17,
        "input_shape": [1, 1, 1, 256],
        "output_shape": [1, 2],
        "graph_ops": ops,
        "ort_parity_samples": len(sample_x),
        "ort_max_abs_logit_diff": max_abs_diff,
        "ort_argmax_agreement": pred_agree,
    }


def save_calibration_and_demo_sets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    test_syms: np.ndarray,
    test_recs: np.ndarray,
    test_rr_ms: np.ndarray,
) -> dict[str, Any]:
    """Save 300 stratified Train calibration beats and 200 contiguous Test demo beats."""
    rng = np.random.default_rng(SEED)

    # Calibration set: 300 beats from Train (150 Normal + 150 Abnormal)
    idx_norm = rng.choice(np.where(y_train == 0)[0], size=150, replace=False)
    idx_abn = rng.choice(np.where(y_train == 1)[0], size=150, replace=False)
    calib_idx = np.concatenate([idx_norm, idx_abn])
    rng.shuffle(calib_idx)
    calib_x = x_train[calib_idx]  # (300, 1, 1, 256)
    calib_y = y_train[calib_idx]
    np.savez_compressed(EXPORT_DIR / "calib_beats.npz", X=calib_x, y=calib_y)
    np.save(EXPORT_DIR / "calib_beats.npy", calib_x)

    # Demo test set for STM32 board: 200 beats from unseen Test patients
    # Pick 40 consecutive beats starting at an active segment in 5 diverse Test records
    demo_records = ["103", "200", "213", "214", "231"]
    chosen_indices: list[np.ndarray] = []
    for rec in demo_records:
        rec_idx = np.where(test_recs == rec)[0]
        # Find a 40-beat window that maximizes abnormal beats if the record has any
        best_start = 0
        best_abn = -1
        for start in range(0, len(rec_idx) - 40 + 1, 10):
            abn_cnt = int(np.sum(y_test[rec_idx[start : start + 40]]))
            if abn_cnt > best_abn:
                best_abn = abn_cnt
                best_start = start
        chosen_indices.append(rec_idx[best_start : best_start + 40])

    demo_idx = np.concatenate(chosen_indices)
    demo_x = x_test[demo_idx]
    demo_y = y_test[demo_idx]
    demo_syms = test_syms[demo_idx]
    demo_recs = test_recs[demo_idx]
    demo_rr = test_rr_ms[demo_idx]

    np.savez_compressed(
        EXPORT_DIR / "demo_test_beats.npz",
        X=demo_x,
        y=demo_y,
        symbols=demo_syms,
        records=demo_recs,
        rr_ms=demo_rr,
    )
    return {
        "calib_path": str(EXPORT_DIR / "calib_beats.npz"),
        "calib_npy_path": str(EXPORT_DIR / "calib_beats.npy"),
        "calib_shape": list(calib_x.shape),
        "calib_normal": int(np.sum(calib_y == 0)),
        "calib_abnormal": int(np.sum(calib_y == 1)),
        "demo_path": str(EXPORT_DIR / "demo_test_beats.npz"),
        "demo_shape": list(demo_x.shape),
        "demo_records": demo_records,
        "demo_normal": int(np.sum(demo_y == 0)),
        "demo_abnormal": int(np.sum(demo_y == 1)),
    }


def main() -> None:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    x_train, y_train, _, _, _ = load_split("train")
    x_val, y_val, _, _, _ = load_split("val")
    x_test, y_test, test_syms, test_recs, test_rr_ms = load_split("test")

    runs = [
        train_one_weight(w, x_train, y_train, x_val, y_val, device)
        for w in ABNORMAL_WEIGHTS
    ]

    # Pick winning (pos_weight, threshold) strictly on Validation macro-F1
    winner = max(runs, key=lambda r: r["val_best_threshold_metrics"]["macro_f1"])
    best_thr = winner["val_best_threshold_metrics"]["threshold"]
    print(
        f"\nSelected on Val ONLY: pos_weight={winner['pos_weight']}, "
        f"epoch={winner['best_epoch']}, threshold={best_thr:.2f}, "
        f"val_macro_f1={winner['val_best_threshold_metrics']['macro_f1']:.4f}"
    )

    best_model = ECGTinyCNN().to(device)
    best_model.load_state_dict(winner["best_state"])

    torch.save(
        {
            "state_dict": winner["best_state"],
            "pos_weight": winner["pos_weight"],
            "best_epoch": winner["best_epoch"],
            "threshold": best_thr,
            "seed": SEED,
            "input_shape": [1, 1, 1, 256],
        },
        EXPORT_DIR / "best_model.pt",
    )

    # Touch Test set ONCE here at the very end
    test_probs = predict_probs(best_model, x_test, device)
    test_metrics = compute_metrics(y_test, test_probs, threshold=best_thr)
    test_metrics_at_0_5 = compute_metrics(y_test, test_probs, threshold=0.50)

    # Per-symbol Test breakdown (honest diagnostic)
    y_test_pred = (test_probs >= best_thr).astype(np.int64)
    per_symbol: dict[str, dict[str, Any]] = {}
    for sym in sorted(set(test_syms.tolist())):
        mask = test_syms == sym
        n_sym = int(np.sum(mask))
        true_lbl = int(y_test[mask][0])
        correct = int(np.sum(y_test_pred[mask] == true_lbl))
        per_symbol[sym] = {
            "true_class": "Abnormal" if true_lbl == 1 else "Normal",
            "count": n_sym,
            "correct": correct,
            "recall_pct": round(100.0 * correct / n_sym, 2),
        }

    # Per-record Test breakdown
    per_record: dict[str, dict[str, Any]] = {}
    for rec in sorted(set(test_recs.tolist())):
        mask = test_recs == rec
        yr = y_test[mask]
        pr = y_test_pred[mask]
        abn_mask = yr == 1
        abn_rec = float(np.mean(pr[abn_mask] == 1)) if np.any(abn_mask) else None
        per_record[rec] = {
            "total": int(len(yr)),
            "abnormal_count": int(np.sum(abn_mask)),
            "accuracy": round(float(np.mean(pr == yr)), 4),
            "abnormal_recall": round(abn_rec, 4) if abn_rec is not None else None,
        }

    save_plots(winner["history"], y_test, test_probs, test_metrics, x_test, test_syms, test_recs)
    onnx_info = export_onnx_and_verify(best_model, x_test)
    sets_info = save_calibration_and_demo_sets(
        x_train, y_train, x_test, y_test, test_syms, test_recs, test_rr_ms
    )

    summary = {
        "seed": SEED,
        "device": str(device),
        "trainable_params": sum(p.numel() for p in best_model.parameters()),
        "val_runs_summary": [
            {
                "pos_weight": r["pos_weight"],
                "best_epoch": r["best_epoch"],
                "val_at_0_5": r["val_metrics_at_0_5"],
                "val_best_thr": r["val_best_threshold_metrics"],
            }
            for r in runs
        ],
        "selected": {
            "pos_weight": winner["pos_weight"],
            "best_epoch": winner["best_epoch"],
            "threshold": best_thr,
        },
        "test_metrics_selected_thr": test_metrics,
        "test_metrics_at_0_5": test_metrics_at_0_5,
        "test_per_symbol": per_symbol,
        "test_per_record": per_record,
        "onnx_export": onnx_info,
        "saved_sets": sets_info,
    }
    (TRAINING_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== FINAL TEST RESULTS (unseen patients, touched once) ===")
    print(json.dumps(test_metrics, indent=2))
    print("Per-symbol Test recall:", json.dumps(per_symbol, indent=2))
    print("ONNX export:", json.dumps(onnx_info, indent=2))
    print("Saved sets:", json.dumps(sets_info, indent=2))


if __name__ == "__main__":
    main()
