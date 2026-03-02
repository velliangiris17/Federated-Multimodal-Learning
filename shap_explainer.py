"""
Evaluation Metrics
Computes accuracy, AUC, F1, sensitivity, specificity for multi-class classification.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

CLASS_NAMES = ["CN", "MCI", "LMCI", "AD"]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 4,
) -> dict:
    """
    Compute all evaluation metrics reported in the paper.

    Args:
        y_true:      (N,) ground truth labels
        y_pred:      (N,) predicted labels
        y_prob:      (N, C) predicted probabilities
        num_classes: number of classes
    Returns:
        dict of metrics
    """
    accuracy = accuracy_score(y_true, y_pred)

    # AUC (one-vs-rest macro)
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    try:
        auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = 0.0

    # F1 macro
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # Sensitivity & Specificity (macro averaged)
    cm = confusion_matrix(y_true, y_pred)
    sensitivity, specificity = _compute_sens_spec(cm, num_classes)

    return {
        "accuracy": float(accuracy),
        "auc": float(auc),
        "f1_macro": float(f1),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


def _compute_sens_spec(cm: np.ndarray, num_classes: int) -> tuple:
    """Per-class sensitivity and specificity, then macro-average."""
    sens_list, spec_list = [], []
    for c in range(num_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp

        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        sens_list.append(sens)
        spec_list.append(spec)

    return np.mean(sens_list), np.mean(spec_list)


@torch.no_grad()
def evaluate_model(model, data_loader, device, num_classes: int = 4) -> dict:
    """
    Run full evaluation on a DataLoader.
    Returns metrics dict.
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for batch in data_loader:
        inputs_raw, labels = batch
        inputs = {m: t.to(device).float() for m, t in inputs_raw.items()}
        labels = labels.to(device)

        outputs = model(inputs)
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes)

    logger.info(
        f"Accuracy: {metrics['accuracy']*100:.2f}% | "
        f"AUC: {metrics['auc']:.4f} | "
        f"F1: {metrics['f1_macro']:.4f}"
    )
    print("\n" + classification_report(y_true, y_pred, target_names=CLASS_NAMES[:num_classes]))

    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list = CLASS_NAMES,
    save_path: str = None,
) -> plt.Figure:
    """Visualize normalized confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix (FMT)", fontsize=13, fontweight="bold")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = f"{cm_norm[i,j]:.2f}\n({cm[i,j]})"
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparison_table(save_path: str = None) -> plt.Figure:
    """
    Reproduce the comparison table from the paper.
    FMT vs FedHealthNet, MMFL, MedFuseFL.
    """
    models = ["FedHealthNet", "MMFL", "MedFuseFL", "FMT (Ours)"]
    accuracy  = [85.4, 86.7, 87.2, 92.8]
    auc       = [0.910, 0.918, 0.921, 0.964]
    f1        = [0.842, 0.858, 0.863, 0.921]
    sensitivity = [0.831, 0.849, 0.855, 0.918]
    specificity = [0.876, 0.885, 0.889, 0.938]

    x = np.arange(len(models))
    width = 0.15
    metrics_data = [accuracy, [a*100 for a in auc], [f*100 for f in f1],
                    [s*100 for s in sensitivity], [s*100 for s in specificity]]
    metric_labels = ["Accuracy (%)", "AUC (×100)", "F1 (×100)", "Sensitivity (×100)", "Specificity (×100)"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (data, label, color) in enumerate(zip(metrics_data, metric_labels, colors)):
        offset = (i - 2) * width
        bars = ax.bar(x + offset, data, width, label=label, color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Performance (%)", fontsize=12)
    ax.set_title("FMT vs. State-of-the-Art Federated Learning Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(80, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Highlight FMT bar
    for bar in ax.patches[-5:]:
        bar.set_edgecolor("black")
        bar.set_linewidth(1.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
