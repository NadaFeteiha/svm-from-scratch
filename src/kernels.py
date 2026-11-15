"""Kernel functions for the SVM.

A kernel K(x, z) returns the inner product of x and z in some feature space.
In the dual problem the data only appears through inner products x_i . x_j,
so replacing them by K(x_i, x_j) lets the same SMO solver learn a nonlinear
boundary without ever computing the feature map (the "kernel trick").

Each function takes two matrices X1 (n1, d) and X2 (n2, d) and returns the
Gram matrix of shape (n1, n2), where entry [i, j] = K(X1[i], X2[j]).
"""
import numpy as np


def linear_kernel(X1, X2):
    """K(x, z) = x . z  -> the original (linear) SVM."""
    return X1 @ X2.T


def rbf_kernel(X1, X2, gamma=0.1):
    """K(x, z) = exp(-gamma * ||x - z||^2)  -> the revised (RBF) SVM.

    gamma > 0 controls how far one training point's influence reaches:
    small gamma -> smooth, almost linear boundary; large gamma -> very local,
    wiggly boundary that can overfit.

    The squared distance is expanded as ||x||^2 + ||z||^2 - 2 x.z so that the
    whole matrix is computed with one matrix product instead of a double loop.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    sq_norms_1 = np.sum(X1**2, axis=1)[:, None]   # shape (n1, 1)
    sq_norms_2 = np.sum(X2**2, axis=1)[None, :]   # shape (1, n2)
    sq_dists = sq_norms_1 + sq_norms_2 - 2 * (X1 @ X2.T)
    sq_dists = np.maximum(sq_dists, 0.0)          # remove tiny negatives from rounding
    return np.exp(-gamma * sq_dists)


def get_kernel(name, gamma=0.1):
    """Return a function K(X1, X2) for the given kernel name ("linear" or "rbf")."""
    if name == "linear":
        return linear_kernel
    if name == "rbf":
        return lambda X1, X2: rbf_kernel(X1, X2, gamma=gamma)
    raise ValueError(f"Unknown kernel: {name!r}. Use 'linear' or 'rbf'.")
