"""Soft-margin Support Vector Machine trained with SMO.

One class covers both models of the project:
    original model:  SVM(kernel="linear", C=...)
    revised model:   SVM(kernel="rbf", C=..., gamma=...)
Only the kernel changes; the solver (SMO) is the same.
"""
import warnings

import numpy as np

from .kernels import get_kernel
from .smo import ALPHA_EPS, smo


class SVM:
    """Binary SVM classifier with labels in {-1, +1}.

    Parameters
    ----------
    kernel : "linear" or "rbf".
    C : regularization parameter. Small C -> wide margin, more training errors
        allowed. Large C -> narrow margin, fewer training errors (risk of overfitting).
    gamma : RBF width parameter (ignored for the linear kernel).
    tol, max_passes, seed : passed to the SMO solver.
    """

    def __init__(self, kernel="linear", C=1.0, gamma=0.1, tol=1e-3, max_passes=100_000, seed=0):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        self.seed = seed
        self._kernel_fn = get_kernel(kernel, gamma)

    # ------------------------------------------------------------------ training
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if not np.all(np.isin(y, [-1.0, 1.0])):
            raise ValueError("Labels must be -1 or +1.")

        K = self._kernel_fn(X, X)
        result = smo(K, y, C=self.C, tol=self.tol, max_passes=self.max_passes, seed=self.seed)

        alphas = result["alphas"]
        self.b_ = result["b"]
        self.converged_ = result["converged"]
        self.n_passes_ = result["n_passes"]
        self.objective_ = result["objective"]
        self.alphas_ = alphas
        if not self.converged_:
            warnings.warn(f"SMO did not converge in {self.max_passes} passes; increase max_passes.")

        # Support vectors are the training points with alpha > 0.
        # Only they appear in the decision function, so only they are kept.
        sv = alphas > ALPHA_EPS
        self.support_ = np.flatnonzero(sv)
        self.support_vectors_ = X[sv]
        self.sv_alphas_ = alphas[sv]
        self.sv_y_ = y[sv]
        self.dual_coef_ = self.sv_alphas_ * self.sv_y_  # a_i * y_i

        # For the linear kernel the primal weight vector exists explicitly:
        #   w = sum_i a_i y_i x_i
        self.w_ = self.dual_coef_ @ self.support_vectors_ if self.kernel == "linear" else None
        return self

    # ---------------------------------------------------------------- prediction
    def decision_function(self, X):
        """f(x) = sum_i a_i y_i K(x_i, x) + b. The sign gives the class;
        |f(x)| / ||w|| is the distance to the boundary (linear case)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if self.w_ is not None:
            return X @ self.w_ + self.b_
        return self._kernel_fn(X, self.support_vectors_) @ self.dual_coef_ + self.b_

    def predict(self, X):
        """Class labels in {-1, +1}. Points exactly on the boundary go to +1."""
        return np.where(self.decision_function(X) >= 0, 1, -1)

    # ------------------------------------------------------------ model summary
    @property
    def n_support_(self):
        """Number of support vectors (alpha > 0)."""
        self._check_fitted()
        return len(self.support_)

    @property
    def n_bounded_(self):
        """Support vectors with alpha = C: inside the margin or misclassified."""
        self._check_fitted()
        return int(np.sum(self.sv_alphas_ > self.C - ALPHA_EPS))

    @property
    def n_on_margin_(self):
        """Support vectors with 0 < alpha < C: exactly on the margin."""
        return self.n_support_ - self.n_bounded_

    @property
    def margin_width_(self):
        """Width of the margin, 2 / ||w||. Defined only for the linear kernel."""
        self._check_fitted()
        if self.w_ is None:
            raise AttributeError("margin_width_ is only defined for the linear kernel.")
        return 2.0 / np.linalg.norm(self.w_)

    def _check_fitted(self):
        if not hasattr(self, "b_"):
            raise RuntimeError("Call fit before using the model.")

    def __repr__(self):
        extra = f", gamma={self.gamma}" if self.kernel == "rbf" else ""
        return f"SVM(kernel={self.kernel!r}, C={self.C}{extra})"
