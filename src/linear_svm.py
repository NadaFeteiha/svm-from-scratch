"""Linear SVM implemented from scratch (NumPy only)."""
import numpy as np

from ._smo import solve_smo, validate_smo_parameters, validate_training_data


class LinearSVM:
    """Binary soft-margin SVM trained with sequential minimal optimization."""

    def __init__(self, C=1.0, tol=0.001, n_iters=1000):
        validate_smo_parameters(C, tol, n_iters)
        self.C = C
        self.tol = tol
        self.n_iters = n_iters
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        """Fit a linear classifier for labels encoded as -1 and +1."""
        X, y = validate_training_data(X, y)
        alpha, bias, step_tol = solve_smo(
            X @ X.T, y, C=self.C, tol=self.tol, n_iters=self.n_iters
        )

        self.alphas_ = alpha
        self.support_ = np.flatnonzero(alpha > step_tol)
        self.support_vectors_ = X[self.support_]
        self.w = (alpha * y) @ X
        self.b = bias
        return self

    def decision_function(self, X):
        """Return the signed decision score for each sample."""
        if self.w is None:
            raise RuntimeError("Call fit before making predictions.")
        return np.asarray(X, dtype=float) @ self.w + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
