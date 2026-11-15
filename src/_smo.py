"""Shared NumPy solver for the binary soft-margin SVM dual."""
import numpy as np


def validate_smo_parameters(C, tol, n_iters):
    if not np.isfinite(C) or C <= 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("C and tol must be finite and positive.")
    if not isinstance(n_iters, (int, np.integer)) or n_iters < 1:
        raise ValueError("n_iters must be a positive integer.")


def validate_training_data(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0 or y.shape != (len(X),):
        raise ValueError("Expected a feature matrix X and one label per row.")
    if not np.isfinite(X).all() or not np.array_equal(np.unique(y), [-1, 1]):
        raise ValueError("X must be finite and y must contain both -1 and +1.")
    return X, y


def solve_smo(gram, y, *, C, tol, n_iters):
    """Return the dual multipliers, intercept, and multiplier tolerance."""
    diagonal = gram.diagonal()
    alpha = np.zeros(len(y))
    errors = -y.copy()
    bias = 0.0
    step_tol = 1e-10 * min(1.0, C)

    for _ in range(n_iters):
        updated = False
        for i in range(len(y)):
            residual = y[i] * errors[i]
            can_increase = residual < -tol and alpha[i] < C - step_tol
            can_decrease = residual > tol and alpha[i] > step_tol
            if not (can_increase or can_decrease):
                continue

            # Maximize the dual objective along each feasible pair direction.
            same_label = y == y[i]
            lower = np.maximum(0, np.where(same_label, alpha + alpha[i] - C, alpha - alpha[i]))
            upper = np.minimum(C, np.where(same_label, alpha + alpha[i], C + alpha - alpha[i]))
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
            new_j = np.clip(alpha[j] + delta[j], 0.0, C)
            step_j = y[j] * (new_j - alpha[j])
            new_i = np.clip(alpha[i] - y[i] * step_j, 0.0, C)
            step_i = y[i] * (new_i - alpha[i])
            score_change = step_i * gram[i] + step_j * gram[j]
            bias_i = bias - errors[i] - score_change[i]
            bias_j = bias - errors[j] - score_change[j]
            if step_tol < new_i < C - step_tol:
                new_bias = bias_i
            elif step_tol < new_j < C - step_tol:
                new_bias = bias_j
            else:
                new_bias = (bias_i + bias_j) / 2

            alpha[i], alpha[j] = new_i, new_j
            errors += score_change + (new_bias - bias)
            bias = new_bias
            updated = True
        if not updated:
            break
    return alpha, bias, step_tol
