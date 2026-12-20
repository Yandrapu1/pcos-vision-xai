"""Clinical evaluation metrics and publication-ready visualization utilities."""

from pcos_xai.evaluation.metrics import (
    compute_binary_metrics,
    compute_ece,
    evaluate_classifier,
    find_optimal_youden_threshold,
)
from pcos_xai.evaluation.plots import (
    plot_backbone_benchmark,
    plot_confusion_matrix,
    plot_faithfulness_curve,
    plot_roc_and_pr_curves,
    plot_training_curves,
    plot_xai_comparison_grid,
)

__all__ = [
    "compute_binary_metrics",
    "compute_ece",
    "evaluate_classifier",
    "find_optimal_youden_threshold",
    "plot_backbone_benchmark",
    "plot_confusion_matrix",
    "plot_faithfulness_curve",
    "plot_roc_and_pr_curves",
    "plot_training_curves",
    "plot_xai_comparison_grid",
]
