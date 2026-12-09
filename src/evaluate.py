"""Evaluation metrics and prediction helpers."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Malignant is label 0 in the Breast Cancer Wisconsin dataset.
POSITIVE_LABEL = 0


def predict_proba(model: torch.nn.Module, X) -> np.ndarray:
    """Return class probabilities (n_samples, n_classes) from a PyTorch model."""
    model.eval()
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def compute_metrics(
    y_true,
    y_prob: np.ndarray,
    positive_label: int = POSITIVE_LABEL,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute the classification metrics and confusion matrix.

    The positive class defaults to the malignant label (0), which is the
    clinically relevant class for recall.
    """
    y_true = np.asarray(y_true)
    y_pred = y_prob.argmax(axis=1)
    prob_positive = y_prob[:, positive_label]
    y_positive = (y_true == positive_label).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_positive, prob_positive)),
    }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return metrics, cm
