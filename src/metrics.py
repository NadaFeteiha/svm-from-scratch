"""Classification metrics, written with NumPy only.

The positive class is malignant (+1), so:
    TP = malignant tumors predicted malignant
    FN = malignant tumors predicted benign   (the costly error: a missed cancer)
    FP = benign tumors predicted malignant   (a false alarm)
    TN = benign tumors predicted benign
"""
import numpy as np


def confusion_matrix(y_true, y_pred, positive=1):
    """Return the 2x2 matrix [[TN, FP], [FN, TP]] (rows = true class, columns = predicted)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    pos_true = y_true == positive
    pos_pred = y_pred == positive
    tp = int(np.sum(pos_true & pos_pred))
    fn = int(np.sum(pos_true & ~pos_pred))
    fp = int(np.sum(~pos_true & pos_pred))
    tn = int(np.sum(~pos_true & ~pos_pred))
    return np.array([[tn, fp], [fn, tp]])


def _safe_divide(a, b):
    """a / b, or 0.0 when b is 0 (for example, precision when nothing is predicted positive)."""
    return float(a / b) if b > 0 else 0.0


def accuracy(y_true, y_pred):
    """Share of all predictions that are correct: (TP + TN) / n."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision(y_true, y_pred, positive=1):
    """Of the tumors predicted malignant, the share that are malignant: TP / (TP + FP)."""
    (_, fp), (_, tp) = confusion_matrix(y_true, y_pred, positive)
    return _safe_divide(tp, tp + fp)


def recall(y_true, y_pred, positive=1):
    """Of the malignant tumors, the share the model finds: TP / (TP + FN). Also called sensitivity."""
    _, (fn, tp) = confusion_matrix(y_true, y_pred, positive)
    return _safe_divide(tp, tp + fn)


def f1_score(y_true, y_pred, positive=1):
    """Harmonic mean of precision and recall: 2PR / (P + R)."""
    p = precision(y_true, y_pred, positive)
    r = recall(y_true, y_pred, positive)
    return _safe_divide(2 * p * r, p + r)


def classification_report(y_true, y_pred, positive=1):
    """All four metrics in one dict, plus the confusion matrix counts."""
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred, positive).tolist()
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred, positive),
        "recall": recall(y_true, y_pred, positive),
        "f1": f1_score(y_true, y_pred, positive),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
