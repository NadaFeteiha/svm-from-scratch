"""Linear SVM implemented from scratch (NumPy only)."""
import numpy as np


class LinearSVM:
    def __init__(self, C=1.0, lr=0.001, n_iters=1000):
        self.C = C
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        return np.sign(X @ self.w + self.b)
