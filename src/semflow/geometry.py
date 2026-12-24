"""
geometry.py — Information-geometric primitives for the Bures-Wasserstein (BW)
manifold of Gaussian measures.

Key references:
  [1] Bhatia, R. et al. (2019). On the Bures-Wasserstein distance between
      positive definite matrices. Expositiones Mathematicae.
  [2] Ambrosio, L. et al. (2008). Gradient Flows in Metric Spaces and in the
      Space of Probability Measures. Birkhäuser.
  [3] Villani, C. (2009). Optimal Transport: Old and New. Springer.
"""

import numpy as np
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Low-level matrix utilities
# ---------------------------------------------------------------------------

def _sym_sqrt(A: np.ndarray) -> np.ndarray:
    """Symmetric matrix square root, clipping negative eigenvalues for
    numerical stability (they arise only from floating-point errors)."""
    vals, vecs = eigh(A)
    vals = np.maximum(vals, 0.0)
    return (vecs * np.sqrt(vals)) @ vecs.T


def _sym_sqrt_inv(A: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Symmetric matrix square-root inverse."""
    vals, vecs = eigh(A)
    vals_safe = np.maximum(vals, eps)
    return (vecs * (1.0 / np.sqrt(vals_safe))) @ vecs.T


# ---------------------------------------------------------------------------
# Bures-Wasserstein metric
# ---------------------------------------------------------------------------

class BuresWassersteinMetric:
    """
    Implements distances and geodesics on the Gaussian manifold equipped with
    the Bures-Wasserstein metric.

    The squared W_2 distance between two Gaussians N(m1, S1) and N(m2, S2) is:

        W_2^2 = ||m1 - m2||^2 + B_2^2(S1, S2)

    where the Bures distance is:

        B_2^2(S1, S2) = tr(S1) + tr(S2) - 2 * tr( (S1^{1/2} S2 S1^{1/2})^{1/2} )
    """

    @staticmethod
    def bures_sq(S1: np.ndarray, S2: np.ndarray) -> float:
        """Squared Bures distance between PSD matrices S1 and S2."""
        S1h = _sym_sqrt(S1)
        inner = _sym_sqrt(S1h @ S2 @ S1h)
        return float(np.trace(S1) + np.trace(S2) - 2.0 * np.trace(inner))

    @staticmethod
    def gaussian_w2_sq(m1: np.ndarray, S1: np.ndarray,
                       m2: np.ndarray, S2: np.ndarray) -> float:
        """Squared W_2 distance between N(m1,S1) and N(m2,S2)."""
        loc = float(np.linalg.norm(m1 - m2) ** 2)
        cov = BuresWassersteinMetric.bures_sq(S1, S2)
        return loc + cov

    @staticmethod
    def gaussian_w2(m1: np.ndarray, S1: np.ndarray,
                    m2: np.ndarray, S2: np.ndarray) -> float:
        """W_2 distance between N(m1,S1) and N(m2,S2)."""
        return float(np.sqrt(max(BuresWassersteinMetric.gaussian_w2_sq(
            m1, S1, m2, S2), 0.0)))

    @staticmethod
    def mixture_w2_upper_bound(w1, mu1, S1, w2, mu2, S2) -> float:
        """
        Upper bound on W_2 between two K-component Gaussian mixtures via
        component-wise optimal coupling (Wasserstein distance on the simplex
        weighted by per-component W_2^2).

        Assumes the two mixtures share the same number of components and that
        a weight-sorted assignment is used.
        """
        K = len(w1)
        idx1 = np.argsort(w1)[::-1]
        idx2 = np.argsort(w2)[::-1]
        total = 0.0
        for i in range(K):
            k1, k2 = idx1[i], idx2[i]
            wbar = (w1[k1] + w2[k2]) / 2.0
            d2 = max(BuresWassersteinMetric.gaussian_w2_sq(
                mu1[k1], S1[k1], mu2[k2], S2[k2])
                     , 0.0)
            total += wbar * d2
        return float(np.sqrt(max(total, 0.0)))


# ---------------------------------------------------------------------------
# Free-energy functional
# ---------------------------------------------------------------------------

class FreeEnergyFunctional:
    """
    Computes the free-energy functional used to drive the Wasserstein gradient
    flow:

        F(μ) = ∫ V(x) dμ(x)  +  β * H(μ)

    where V is a quadratic resource-fidelity potential and H is the
    differential entropy of μ.

    For a K-component Gaussian mixture with parameters (w_k, m_k, S_k):
      • The potential energy term is approximated as the average squared
        distance from the global semantic barycentre.
      • The entropy term uses the component-level Gaussian entropy weighted
        by component responsibilities {w_k}.
    """

    def __init__(self, beta: float = 0.1):
        """
        Args:
            beta: Entropy regularization weight (temperature parameter).
        """
        self.beta = beta

    def potential_energy(self, weights: np.ndarray,
                         means: np.ndarray) -> float:
        """Weighted sum of squared distances from the weighted mean centre."""
        barycentre = weights @ means          # (d,)
        diffs = means - barycentre[None, :]  # (K, d)
        return float(np.sum(weights * np.sum(diffs ** 2, axis=1)))

    def entropy(self, weights: np.ndarray,
                covs: np.ndarray) -> float:
        """
        Approximate differential entropy of the mixture:
            H ≈ -sum_k w_k * log(w_k)  +  0.5 * sum_k w_k * log|S_k|
        (upper bound based on component entropies).
        """
        d = covs.shape[1]
        cat_ent = float(-np.sum(weights * np.log(weights + 1e-12)))
        gauss_ent = 0.0
        for k in range(len(weights)):
            sign, logdet = np.linalg.slogdet(covs[k])
            if sign > 0:
                gauss_ent += weights[k] * (0.5 * logdet +
                                           0.5 * d * (1 + np.log(2 * np.pi)))
        return cat_ent + gauss_ent

    def evaluate(self, weights: np.ndarray,
                 means: np.ndarray, covs: np.ndarray) -> float:
        """Total free energy F(μ) = V(μ) - β * H(μ)."""
        return (self.potential_energy(weights, means)
                - self.beta * self.entropy(weights, covs))


# ---------------------------------------------------------------------------
# W_2 barycentre (Fréchet mean on the BW manifold)
# ---------------------------------------------------------------------------

class WassersteinBarycentre:
    """
    Fixed-point iteration to compute the Wasserstein barycentre of a set of
    Gaussians N(m_k, S_k) with uniform weights.

    Reference: Alvarez-Esteban et al. (2016). A fixed-point approach to
    barycenters in Wasserstein space. JMAA.
    """

    @staticmethod
    def compute_mean(means: np.ndarray,
                     weights: np.ndarray) -> np.ndarray:
        """Weighted barycentre of means (simply the weighted average)."""
        return weights @ means

    @staticmethod
    def compute_cov(covs: np.ndarray, weights: np.ndarray,
                    n_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
        """
        Fixed-point iteration for the covariance barycentre:
            S* = sum_k w_k * T(S*, S_k)
        where T(A, B) = A^{-1/2} (A^{1/2} B A^{1/2})^{1/2} A^{-1/2} * A.
        """
        d = covs.shape[1]
        S = np.eye(d)
        for _ in range(n_iter):
            S_sqrt = _sym_sqrt(S)
            S_sqrt_inv = _sym_sqrt_inv(S)
            S_new = np.zeros_like(S)
            for k, Sk in enumerate(covs):
                M = _sym_sqrt(S_sqrt @ Sk @ S_sqrt)
                S_new += weights[k] * (S_sqrt_inv @ M @ S_sqrt_inv)
            if np.linalg.norm(S_new - S) < tol:
                break
            S = S_new
        return S


# ---------------------------------------------------------------------------
# Convergence certificate
# ---------------------------------------------------------------------------

class ConvergenceCertificate:
    """
    Tracks the W_2 distance between successive orchestrator states to provide
    a diagnostic convergence trace for the implemented stochastic update.
    """

    def __init__(self):
        self.history: list = []   # W_2 distances per step
        self.energy_history: list = []

    def update(self, w_prev, mu_prev, S_prev, w_curr, mu_curr, S_curr,
               free_energy: float = None):
        d = BuresWassersteinMetric.mixture_w2_upper_bound(
            w_prev, mu_prev, S_prev, w_curr, mu_curr, S_curr)
        self.history.append(d)
        if free_energy is not None:
            self.energy_history.append(free_energy)
        return d

    def has_converged(self, tol: float = 1e-4, window: int = 5) -> bool:
        if len(self.history) < window:
            return False
        return all(v < tol for v in self.history[-window:])

    def convergence_epoch(self, tol: float = 1e-3) -> int:
        """First epoch at which the W_2 step falls below tol."""
        for i, v in enumerate(self.history):
            if v < tol:
                return i
        return len(self.history)

