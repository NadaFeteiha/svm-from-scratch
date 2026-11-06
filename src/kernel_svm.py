"""Kernel (RBF) SVM implemented from scratch (NumPy only)."""
import numpy as np


def rbf_kernel(X1, X2, gamma=0.1):
    sq_dists = np.sum(X1**2, axis=1)[:, None] + np.sum(X2**2, axis=1)[None, :] - 2 * X1 @ X2.T
    return np.exp(-gamma * sq_dists)


class KernelSVM:
    def __init__(self, C=1.0, gamma=0.1):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
