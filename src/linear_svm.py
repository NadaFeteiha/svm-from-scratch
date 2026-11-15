"""Linear SVM implemented from scratch (NumPy only)."""
import numpy as np


class LinearSVM:
    """Binary soft-margin SVM trained with sequential minimal optimization."""

    def __init__(self, C=1.0, tol=0.001, n_iters=1000):
        if not np.isfinite(C) or C <= 0 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("C and tol must be finite and positive.")
        if not isinstance(n_iters, (int, np.integer)) or n_iters < 1:
            raise ValueError("n_iters must be a positive integer.")
        self.C = C
        self.tol = tol
        self.n_iters = n_iters
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        """Fit a linear classifier for labels encoded as -1 and +1."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0 or y.shape != (len(X),):
            raise ValueError("Expected a feature matrix X and one label per row.")
        if not np.isfinite(X).all() or not np.array_equal(np.unique(y), [-1, 1]):
            raise ValueError("X must be finite and y must contain both -1 and +1.")

        gram = X @ X.T
        diagonal = gram.diagonal()
        alpha = np.zeros(len(X))
        errors = -y.copy()
        bias = 0.0
        step_tol = 1e-10 * min(1.0, self.C)

        for _ in range(self.n_iters):
            updated = False
            for i in range(len(X)):
                residual = y[i] * errors[i]
                can_increase = residual < -self.tol and alpha[i] < self.C - step_tol
                can_decrease = residual > self.tol and alpha[i] > step_tol
                if not (can_increase or can_decrease):
                    continue

                # Maximize the dual objective along each feasible pair direction.
                same_label = y == y[i]
                lower = np.maximum(0, np.where(same_label, alpha + alpha[i] - self.C, alpha - alpha[i]))
                upper = np.minimum(self.C, np.where(same_label, alpha + alpha[i], self.C + alpha - alpha[i]))
                slope = y * (errors[i] - errors)
                curvature = np.maximum(0, diagonal[i] + diagonal - 2 * gram[i])
                # Coincident points have zero curvature, so use the better endpoint.
                delta = np.where(slope > 0, upper - alpha, lower - alpha)
                np.divide(slope, curvature, out=delta, where=curvature > 0)
                delta = np.clip(delta, lower - alpha, upper - alpha)
                gain = delta * (slope - 0.5 * curvature * delta)
                gain[np.abs(delta) <= step_tol] = 0
                gain[i] = 0
                j = np.argmax(gain)
                if gain[j] <= 0:
                    continue

                # Preserve sum(alpha * y) while updating the two multipliers.
                new_j = np.clip(alpha[j] + delta[j], 0.0, self.C)
                step_j = y[j] * (new_j - alpha[j])
                new_i = np.clip(alpha[i] - y[i] * step_j, 0.0, self.C)
                step_i = y[i] * (new_i - alpha[i])
                score_change = step_i * gram[i] + step_j * gram[j]
                bias_i = bias - errors[i] - score_change[i]
                bias_j = bias - errors[j] - score_change[j]
                if step_tol < new_i < self.C - step_tol:
                    new_bias = bias_i
                elif step_tol < new_j < self.C - step_tol:
                    new_bias = bias_j
                else:
                    new_bias = (bias_i + bias_j) / 2

                alpha[i], alpha[j] = new_i, new_j
                errors += score_change + (new_bias - bias)
                bias = new_bias
                updated = True
            if not updated:
                break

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
