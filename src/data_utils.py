"""Data loading and preprocessing for the Breast Cancer Wisconsin (Diagnostic) data set.

Only NumPy and Pandas are used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "wdbc.data"

BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
# The file stores the 10 measurements three times: mean, standard error, worst.
FEATURE_NAMES = [f"{name}_{stat}" for stat in ("mean", "se", "worst") for name in BASE_FEATURES]
COLUMN_NAMES = ["id", "diagnosis"] + FEATURE_NAMES

# Malignant is the positive class (+1); benign is the negative class (-1).
LABEL_MAP = {"M": 1, "B": -1}


def load_dataframe(path=DATA_PATH):
    """Read the raw file (no header) and return a DataFrame with column names."""
    return pd.read_csv(path, header=None, names=COLUMN_NAMES)


def load_data(path=DATA_PATH):
    """Return X (n_samples, 30) as float and y (n_samples,) in {-1, +1}."""
    df = load_dataframe(path)
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df["diagnosis"].map(LABEL_MAP).to_numpy(dtype=int)
    return X, y


def train_test_split_stratified(X, y, test_size=0.2, seed=42):
    """Split so that each class keeps the same proportion in train and test."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        n_test = int(round(test_size * len(idx)))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])
    train_idx = rng.permutation(np.concatenate(train_idx))
    test_idx = rng.permutation(np.concatenate(test_idx))
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class StandardScaler:
    """Standardize features to zero mean and unit variance.

    Fit on the training data only, then transform train and test with the same values.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # avoid division by zero for constant features
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("Call fit before transform.")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def stratified_kfold(y, k=5, seed=42):
    """Yield (train_idx, val_idx) for k folds that keep the class proportions."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].append(chunk)
    folds = [np.concatenate(f) for f in folds]
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train_idx, val_idx
