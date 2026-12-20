"""Medical-grade classification metrics, calibration (ECE), and threshold tuning."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over predicted class probabilities."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.maximum(y_prob, 1.0 - y_prob)
    predictions = (y_prob >= 0.5).astype(int)
    accuracies = (predictions == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / len(y_true)) * abs(bin_acc - bin_conf)
    return float(ece)


def find_optimal_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return probability threshold maximizing Youden's J statistic (Sensitivity + Specificity - 1)."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thr = float(thresholds[best_idx])
    if not np.isfinite(thr):
        return 0.5
    return float(np.clip(thr, 0.05, 0.95))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Sensitivity, Specificity, Precision, F1, ROC-AUC, PR-AUC, MCC, ECE, and CM."""
    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "sensitivity_recall": 0.0,
            "specificity": 0.0,
            "f1_score": 0.0,
            "roc_auc": 0.5,
            "pr_auc": 0.5,
            "mcc": 0.0,
            "brier_score": 0.25,
            "ece": 0.0,
            "threshold": threshold,
            "confusion_matrix": [[0, 0], [0, 0]],
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    has_both_classes = len(np.unique(y_true)) >= 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else float(y_true.mean())

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "sensitivity_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "specificity": round(float(specificity), 5),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)) if has_both_classes else 0.0, 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "threshold": round(float(threshold), 4),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str = "cpu",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run inference over a DataLoader and return metrics + raw predictions."""
    was_training = model.training
    model.eval()
    target_device = torch.device(device)

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(target_device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.numpy())

    if was_training:
        model.train()

    y_prob = np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float32)
    y_true = np.concatenate(all_targets) if all_targets else np.empty(0, dtype=np.int64)

    youden_thr = find_optimal_youden_threshold(y_true, y_prob)
    chosen_thr = 0.5 if threshold is None else threshold
    metrics_default = compute_binary_metrics(y_true, y_prob, threshold=chosen_thr)
    metrics_youden = compute_binary_metrics(y_true, y_prob, threshold=youden_thr)

    return {
        "metrics": metrics_default,
        "youden_optimal_threshold": round(youden_thr, 4),
        "metrics_at_youden": metrics_youden,
        "y_true": y_true.tolist(),
        "y_prob": [round(float(p), 6) for p in y_prob],
    }
