from typing import Dict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_performance(y_true, y_pred, average: str = "macro") -> Dict[str, float]:
    """Compute core classification metrics."""

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision": precision_score(y_true, y_pred, average=average) * 100,
        "recall": recall_score(y_true, y_pred, average=average) * 100,
        "f1_score": f1_score(y_true, y_pred, average=average) * 100,
    }

    return metrics

