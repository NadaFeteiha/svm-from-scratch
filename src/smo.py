"""Sequential Minimal Optimization (SMO) for the soft-margin SVM dual problem.

Dual problem (solved here):

    maximize    W(a) = sum_i a_i - 1/2 sum_i sum_j a_i a_j y_i y_j K_ij
    subject to  0 <= a_i <= C          (box constraint)
                sum_i a_i y_i = 0      (equality constraint)

Decision function:  f(x) = sum_i a_i y_i K(x_i, x) + b

SMO idea (Platt, 1998): the equality constraint means we cannot change one
a_i alone, but we can change TWO at once and keep sum a_i y_i fixed. For two
variables the problem has a closed-form solution, so each step is cheap.
We repeat until every point satisfies the KKT conditions within `tol`.

KKT conditions, written with the error E_i = f(x_i) - y_i  (so y_i E_i = y_i f(x_i) - 1):
    a_i = 0       ->  y_i f(x_i) >= 1   (outside the margin, correct side)
    0 < a_i < C   ->  y_i f(x_i) == 1   (exactly on the margin)
    a_i = C       ->  y_i f(x_i) <= 1   (inside the margin or misclassified)
"""
import numpy as np

# Alphas closer than this to 0 or C are treated as being at the bound.
ALPHA_EPS = 1e-8


def dual_objective(alphas, y, K):
    """W(a) = sum a - 1/2 (a*y)^T K (a*y). It should increase during training."""
    ay = alphas * y
    return alphas.sum() - 0.5 * ay @ K @ ay


def kkt_violations(alphas, y, errors, C, tol=1e-3):
    """Boolean mask of points that violate the KKT conditions by more than tol."""
    r = y * errors  # = y_i f(x_i) - 1
    return ((r < -tol) & (alphas < C - ALPHA_EPS)) | ((r > tol) & (alphas > ALPHA_EPS))


def smo(K, y, C=1.0, tol=1e-3, max_passes=100_000, seed=0):
    """Solve the SVM dual with SMO.

    Parameters
    ----------
    K : (n, n) kernel (Gram) matrix of the training data.
    y : (n,) labels in {-1, +1}.
    C : regularization parameter (upper bound on each alpha).
    tol : tolerance for the KKT conditions.
    max_passes : maximum number of outer-loop passes. Large C needs many more
        passes (on the breast cancer data: C=1 about 450, C=10 about 2,000,
        C=100 about 10,000), but each pass is cheap. Check `converged`.
    seed : random seed (used only for the order in which points are scanned).

    Returns
    -------
    dict with alphas, b, converged, n_passes, n_updates, objective (one value per pass).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)

    alphas = np.zeros(n)
    b = 0.0
    # With all alphas = 0 and b = 0, f(x_i) = 0, so E_i = -y_i.
    errors = -y.copy()

    def take_step(i1, i2):
        """Jointly optimize alphas[i1] and alphas[i2]. Return True if they changed."""
        nonlocal b
        if i1 == i2:
            return False
        a1, a2 = alphas[i1], alphas[i2]
        y1, y2 = y[i1], y[i2]
        E1, E2 = errors[i1], errors[i2]
        s = y1 * y2

        # 1) Bounds L <= a2_new <= H that keep both alphas in [0, C]
        #    while a1*y1 + a2*y2 stays constant.
        if y1 != y2:
            L, H = max(0.0, a2 - a1), min(C, C + a2 - a1)
        else:
            L, H = max(0.0, a1 + a2 - C), min(C, a1 + a2)
        if H - L < ALPHA_EPS:
            return False

        # 2) eta = K11 + K22 - 2 K12 = ||phi(x1) - phi(x2)||^2 is the curvature of
        #    the objective along the constraint line. For a valid (PSD) kernel
        #    eta >= 0; eta == 0 only when the two points are identical, and then
        #    the pair cannot make progress, so we skip it.
        k11, k22, k12 = K[i1, i1], K[i2, i2], K[i1, i2]
        eta = k11 + k22 - 2.0 * k12
        if eta <= 1e-12:
            return False

        # 3) Unconstrained optimum for a2, then clip to [L, H].
        a2_new = a2 + y2 * (E1 - E2) / eta
        a2_new = min(max(a2_new, L), H)
        if abs(a2_new - a2) < 1e-8 * (a2_new + a2 + 1e-8):
            return False

        # 4) a1 moves in the opposite direction so that sum a_i y_i is unchanged.
        a1_new = a1 + s * (a2 - a2_new)
        a1_new = min(max(a1_new, 0.0), C)  # guard against rounding

        # 5) New threshold b. If an alpha is strictly inside (0, C) its point is on
        #    the margin, so f(x) = y exactly there; that fixes b.
        d1, d2 = a1_new - a1, a2_new - a2
        b1 = b - E1 - y1 * d1 * k11 - y2 * d2 * k12
        b2 = b - E2 - y1 * d1 * k12 - y2 * d2 * k22
        if ALPHA_EPS < a1_new < C - ALPHA_EPS:
            b_new = b1
        elif ALPHA_EPS < a2_new < C - ALPHA_EPS:
            b_new = b2
        else:
            b_new = 0.5 * (b1 + b2)

        # 6) Update the error cache for all points: f changes by
        #    y1*d1*K(i,1) + y2*d2*K(i,2) + (b_new - b).
        errors[:] += y1 * d1 * K[:, i1] + y2 * d2 * K[:, i2] + (b_new - b)
        alphas[i1], alphas[i2] = a1_new, a2_new
        b = b_new
        return True

    def examine_example(i2):
        """If point i2 violates KKT, find a partner i1 and take a step."""
        r2 = y[i2] * errors[i2]
        if not ((r2 < -tol and alphas[i2] < C - ALPHA_EPS) or (r2 > tol and alphas[i2] > ALPHA_EPS)):
            return False  # i2 already satisfies KKT

        non_bound = np.flatnonzero((alphas > ALPHA_EPS) & (alphas < C - ALPHA_EPS))

        # Heuristic 1: partner with the largest |E1 - E2| (biggest expected step).
        if len(non_bound) > 1:
            i1 = non_bound[np.argmax(np.abs(errors[non_bound] - errors[i2]))]
            if take_step(i1, i2):
                return True
        # Heuristic 2: any non-bound point, starting at a random position.
        for i1 in np.roll(non_bound, rng.integers(max(len(non_bound), 1))):
            if take_step(i1, i2):
                return True
        # Heuristic 3: any point at all, starting at a random position.
        for i1 in np.roll(np.arange(n), rng.integers(n)):
            if take_step(i1, i2):
                return True
        return False

    # Outer loop: alternate between a full pass over all points and repeated
    # passes over the non-bound points (where most of the work happens).
    examine_all = True
    n_passes, n_updates = 0, 0
    objective = []
    converged = False
    while n_passes < max_passes:
        if examine_all:
            candidates = np.arange(n)
        else:
            candidates = np.flatnonzero((alphas > ALPHA_EPS) & (alphas < C - ALPHA_EPS))
        changed = sum(examine_example(i) for i in candidates)
        n_updates += changed
        n_passes += 1
        objective.append(dual_objective(alphas, y, K))

        if examine_all and changed == 0:
            converged = True  # a full pass found nothing to fix -> KKT holds everywhere
            break
        if examine_all:
            examine_all = False
        elif changed == 0:
            examine_all = True

    return {
        "alphas": alphas,
        "b": b,
        "converged": converged,
        "n_passes": n_passes,
        "n_updates": n_updates,
        "objective": np.array(objective),
    }
