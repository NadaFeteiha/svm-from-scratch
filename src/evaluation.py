"""Model selection with stratified k-fold cross-validation (NumPy and Pandas only)."""
import numpy as np
import pandas as pd

from .data_utils import StandardScaler, stratified_kfold
from .metrics import classification_report


def cross_validate(make_model, X, y, k=5, seed=42):
    """Score a model with stratified k-fold cross-validation.

    make_model : function with no arguments that returns a new, unfitted model.
    The scaler is fitted inside each fold on that fold's training part only,
    so the validation part never leaks into the preprocessing.

    Returns a DataFrame with one row per fold: validation accuracy, precision,
    recall, F1, and training F1 (to see overfitting).
    """
    rows = []
    for fold, (train_idx, val_idx) in enumerate(stratified_kfold(y, k=k, seed=seed)):
        scaler = StandardScaler().fit(X[train_idx])
        X_train, X_val = scaler.transform(X[train_idx]), scaler.transform(X[val_idx])
        model = make_model().fit(X_train, y[train_idx])

        val = classification_report(y[val_idx], model.predict(X_val))
        train = classification_report(y[train_idx], model.predict(X_train))
        rows.append({
            "fold": fold,
            "accuracy": val["accuracy"],
            "precision": val["precision"],
            "recall": val["recall"],
            "f1": val["f1"],
            "train_f1": train["f1"],
        })
    return pd.DataFrame(rows).set_index("fold")
