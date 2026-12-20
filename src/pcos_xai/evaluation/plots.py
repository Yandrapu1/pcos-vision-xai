"""Publication-ready Matplotlib visualizations for training, metrics, and XAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import auc, precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pcos_xai.data.audit import SampleRecord  # noqa: E402
from pcos_xai.xai.gradcam import CamExplainer  # noqa: E402


def plot_training_curves(history_dict: dict[str, Any], out_path: str | Path) -> Path:
    epochs_data = history_dict.get("epochs", [])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not epochs_data:
        return out

    df = pd.DataFrame(epochs_data)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=220)

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o", linewidth=2)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", marker="s", linewidth=2)
    axes[0].set_title("Cross-Entropy / Focal Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(df["epoch"], df["train_acc"], label="Train Acc", marker="o", linewidth=2)
    axes[1].plot(df["epoch"], df["val_acc"], label="Val Acc", marker="s", linewidth=2)
    axes[1].set_title("Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(df["epoch"], df["val_roc_auc"], label="Val ROC-AUC", color="#1b9e77", marker="o", linewidth=2)
    axes[2].plot(df["epoch"], df["val_f1"], label="Val F1", color="#7570b3", marker="^", linewidth=2)
    axes[2].set_title("Validation ROC-AUC & F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.suptitle("MobileNetV2 Two-Phase Transfer Learning Dynamics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(cm: list[list[int]] | np.ndarray, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    pct = np.divide(cm_arr, np.maximum(row_sums, 1)) * 100.0
    annot = np.array([[f"{cm_arr[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])

    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=220)
    sns.heatmap(
        cm_arr,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Healthy (0)", "PCOS (1)"],
        yticklabels=["Healthy (0)", "PCOS (1)"],
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Ground Truth Label", fontsize=11)
    ax.set_title("PCOS Detection Confusion Matrix", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_and_pr_curves(y_true: list[int] | np.ndarray, y_prob: list[float] | np.ndarray, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=220)
    if len(np.unique(yt)) >= 2:
        fpr, tpr, _ = roc_curve(yt, yp)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, lw=2.2, color="#2563eb", label=f"MobileNetV2 (AUC = {roc_auc:.3f})")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2)

        prec, rec, _ = precision_recall_curve(yt, yp)
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, lw=2.2, color="#059669", label=f"MobileNetV2 (PR-AUC = {pr_auc:.3f})")
    else:
        axes[0].text(0.5, 0.5, "Single class in split", ha="center", va="center")
        axes[1].text(0.5, 0.5, "Single class in split", ha="center", va="center")

    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_xai_comparison_grid(
    model,
    records: list[SampleRecord],
    eval_transform,
    out_path: str | Path,
    target_layer: str | None = None,
    num_samples: int = 6,
) -> Path:
    """Render side-by-side Original | Grad-CAM | Grad-CAM++ | LayerCAM | ROI Bounding Boxes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return out

    # Balance healthy & infected samples when available
    pos = [r for r in records if r.label_idx == 1]
    neg = [r for r in records if r.label_idx == 0]
    chosen: list[SampleRecord] = []
    half = max(1, num_samples // 2)
    chosen.extend(pos[:half])
    chosen.extend(neg[: num_samples - len(chosen)])
    if len(chosen) < num_samples:
        remaining = [r for r in records if r not in chosen]
        chosen.extend(remaining[: num_samples - len(chosen)])

    explainer = CamExplainer(model, target_layer=target_layer, method="gradcam")
    rows = len(chosen)
    fig, axes = plt.subplots(rows, 5, figsize=(16.5, 3.1 * rows + 0.9), dpi=200)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Ultrasound Scan", "Grad-CAM", "Grad-CAM++", "LayerCAM", "Salient ROI Boxes"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight="bold", pad=10)

    for i, rec in enumerate(chosen):
        with Image.open(rec.path) as im:
            rgb_orig = np.asarray(im.convert("RGB"))
        tensor = eval_transform(Image.fromarray(rgb_orig))

        res_gc = explainer.explain(tensor, rgb_orig, method="gradcam")
        res_gcpp = explainer.explain(tensor, rgb_orig, method="gradcam++")
        res_lcam = explainer.explain(tensor, rgb_orig, method="layercam")

        p_pcos = res_gc.probabilities.get("infected", 0.0)
        panels = [
            rgb_orig,
            res_gc.overlay_rgb,
            res_gcpp.overlay_rgb,
            res_lcam.overlay_rgb,
            res_gc.roi_overlay_rgb,
        ]
        for j, img_panel in enumerate(panels):
            axes[i, j].imshow(img_panel)
            axes[i, j].axis("off")

        axes[i, 0].text(
            -0.06,
            0.5,
            f"True: {rec.label_name}\nPred: {res_gc.predicted_class}\nP(PCOS) = {p_pcos:.2f}",
            transform=axes[i, 0].transAxes,
            fontsize=9,
            fontweight="bold",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#cbd5e1"),
        )

    fig.suptitle(
        "Explainable AI (XAI) Multi-Method Comparison on Held-Out Test Scans",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.14, right=0.99, top=0.91, bottom=0.02, wspace=0.05, hspace=0.10)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_faithfulness_curve(faithfulness_res, out_path: str | Path) -> Path:
    """Plot single-scan Deletion vs Insertion faithfulness curves."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=220)
    ax.plot(
        faithfulness_res.fractions,
        faithfulness_res.deletion_probs,
        marker="o",
        linewidth=2.2,
        color="#dc2626",
        label=f"Deletion (AUC={faithfulness_res.deletion_auc:.3f}, lower is better)",
    )
    ax.plot(
        faithfulness_res.fractions,
        faithfulness_res.insertion_probs,
        marker="s",
        linewidth=2.2,
        color="#16a34a",
        label=f"Insertion (AUC={faithfulness_res.insertion_auc:.3f}, higher is better)",
    )
    ax.set_xlabel("Fraction of Most Salient Pixels Perturbed / Revealed")
    ax.set_ylabel("Target Class Probability")
    ax.set_title("Grad-CAM Quantitative Faithfulness Curves")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_backbone_benchmark(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot accuracy/AUC vs model size & inference latency across backbones."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return out

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)

    axes[0].scatter(df["total_params_m"], df["roc_auc"], s=140, color="#2563eb", edgecolors="black")
    for _, row in df.iterrows():
        axes[0].annotate(
            row["backbone"],
            (row["total_params_m"], row["roc_auc"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )
    axes[0].set_title("Efficiency Trade-off: Parameters vs. ROC-AUC")
    axes[0].set_xlabel("Parameters (Millions)")
    axes[0].set_ylabel("Test ROC-AUC")
    axes[0].grid(alpha=0.25)

    axes[1].bar(df["backbone"], df["latency_mean_ms"], color=["#10b981" if b == "mobilenet_v2" else "#64748b" for b in df["backbone"]])
    axes[1].set_title("Single-Image Inference Latency (ms)")
    axes[1].set_ylabel("Mean Latency (ms)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Lightweight MobileNetV2 vs. Heavyweight Backbone Benchmark", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
