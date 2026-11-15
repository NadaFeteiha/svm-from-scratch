"""Kernel (RBF) SVM implemented from scratch (NumPy only)."""
import numpy as np

from ._smo import solve_smo, validate_smo_parameters, validate_training_data


def rbf_kernel(X1, X2, gamma=0.1):
    X1 = np.asarray(X1, dtype=float)
    X2 = np.asarray(X2, dtype=float)
    sq_dists = np.sum(X1**2, axis=1)[:, None] + np.sum(X2**2, axis=1)[None, :] - 2 * X1 @ X2.T
    return np.exp(-gamma * np.maximum(sq_dists, 0))


class KernelSVM:
    """Binary soft-margin SVM with an RBF kernel and SMO training."""

    def __init__(self, C=1.0, gamma=0.1, tol=0.001, n_iters=1000):
        validate_smo_parameters(C, tol, n_iters)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be finite and positive.")
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.n_iters = n_iters
        self.support_vectors_ = None

    def fit(self, X, y):
        """Fit an RBF classifier for labels encoded as -1 and +1."""
        X, y = validate_training_data(X, y)
        gram = rbf_kernel(X, X, gamma=self.gamma)
        alpha, self.b, _ = solve_smo(
            gram, y, C=self.C, tol=self.tol, n_iters=self.n_iters
        )

        self.alphas_ = alpha
        self.support_ = np.flatnonzero(alpha > 0)
        self.support_vectors_ = X[self.support_]
        self.dual_coef_ = alpha[self.support_] * y[self.support_]
        self.gamma_ = self.gamma
        return self

    def decision_function(self, X):
        """Return the signed decision score for each sample."""
        if self.support_vectors_ is None:
            raise RuntimeError("Call fit before making predictions.")

        X = np.asarray(X, dtype=float)
        similarities = rbf_kernel(np.atleast_2d(X), self.support_vectors_, gamma=self.gamma_)
        scores = similarities @ self.dual_coef_ + self.b
        return scores[0] if X.ndim == 1 else scores

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
