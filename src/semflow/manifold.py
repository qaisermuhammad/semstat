"""
manifold.py — Semantic Riemannian manifold with Bures-Wasserstein geometry.

The semantic manifold M is a product space  R^d × PD(d),  where each point
(m, S) encodes the mean location and spread of a semantic cluster on the
edge network.  The geometry is governed by the Bures-Wasserstein metric.
"""

import numpy as np
from typing import Optional, Tuple
from .geometry import BuresWassersteinMetric, _sym_sqrt, _sym_sqrt_inv


class SemanticManifold:
    """
    Represents the semantic manifold  M = R^d × PD(d)  equipped with the
    product metric  g = (Euclidean) ⊕ (Bures-Wasserstein).

    Points on the manifold correspond to Gaussian states N(m, S).  Distances,
    geodesics, and parallel transports are computed using the closed-form
    expressions for the Bures-Wasserstein geometry.

    Attributes:
        d  (int):  Ambient semantic dimension.
        bw (BuresWassersteinMetric): Instance for metric computations.
    """

    def __init__(self, d: int = 16):
        """
        Initialises the semantic manifold.

        Args:
            d: Dimension of the semantic coordinate space.
        """
        self.d = d
        self.bw = BuresWassersteinMetric()

    # ------------------------------------------------------------------
    # 1. Riemannian distance (Bures-Wasserstein)
    # ------------------------------------------------------------------

    def dist(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Euclidean distance between two point-embeddings on the manifold.

        For pure coordinate vectors (ignoring covariance structure) this
        gives the standard L2 distance. Use :meth:`gaussian_dist` for the
        full Bures-Wasserstein distance between Gaussian states.

        Args:
            x: A d-dimensional coordinate vector.
            y: A d-dimensional coordinate vector.

        Returns:
            Euclidean (geodesic) distance between x and y.
        """
        return float(np.linalg.norm(x - y))

    def gaussian_dist(self, m1: np.ndarray, S1: np.ndarray,
                      m2: np.ndarray, S2: np.ndarray) -> float:
        """
        Bures-Wasserstein distance between Gaussian states N(m1,S1) and
        N(m2,S2).

        W_2^2(N(m1,S1), N(m2,S2)) =
            ||m1 - m2||^2  +  B_2^2(S1, S2)

        where B_2^2(S1, S2) = tr(S1) + tr(S2) - 2 tr((S1^{1/2} S2 S1^{1/2})^{1/2}).

        Returns:
            W_2 distance (not squared).
        """
        return self.bw.gaussian_w2(m1, S1, m2, S2)

    # ------------------------------------------------------------------
    # 2. Geodesic interpolation (McCann interpolant)
    # ------------------------------------------------------------------

    def geodesic(self, m1: np.ndarray, S1: np.ndarray,
                 m2: np.ndarray, S2: np.ndarray,
                 t: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Constant-speed geodesic at parameter t ∈ [0, 1] between
        N(m1,S1) and N(m2,S2) on the Bures-Wasserstein manifold.

        (McCann, 1997) The displacement interpolant satisfies:
            m(t) = (1-t) m1 + t m2
            S(t) = ((1-t) I + t T)  S1  ((1-t) I + t T)^T
        where  T = S1^{-1/2} (S1^{1/2} S2 S1^{1/2})^{1/2} S1^{-1/2}.

        Returns:
            (m_t, S_t): Mean and covariance at interpolation parameter t.
        """
        m_t = (1.0 - t) * m1 + t * m2

        S1h = _sym_sqrt(S1)
        S1h_inv = _sym_sqrt_inv(S1)
        M = _sym_sqrt(S1h @ S2 @ S1h)
        T = S1h_inv @ M @ S1h_inv

        A = (1.0 - t) * np.eye(self.d) + t * T
        S_t = A @ S1 @ A.T
        S_t = 0.5 * (S_t + S_t.T) + 1e-8 * np.eye(self.d)  # symmetrise
        return m_t, S_t

    # ------------------------------------------------------------------
    # 3. Exponential and logarithmic maps
    # ------------------------------------------------------------------

    def log_map(self, base_mean: np.ndarray, base_cov: np.ndarray,
                pt_mean: np.ndarray, pt_cov: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Logarithmic map  Log_{(m0,S0)}(m,S)  — the tangent vector at the
        base point pointing towards (m, S).

        Returns:
            (v, V): Tangent vector in the product tangent space.
                    v ∈ R^d  for the location component.
                    V ∈ Sym(d)  for the covariance direction.
        """
        v = pt_mean - base_mean

        S0h = _sym_sqrt(base_cov)
        S0h_inv = _sym_sqrt_inv(base_cov)
        M = _sym_sqrt(S0h @ pt_cov @ S0h)
        T = S0h_inv @ M @ S0h_inv
        V = T @ base_cov + base_cov @ T - 2.0 * base_cov   # tangent covariance
        return v, V

    def exp_map(self, base_mean: np.ndarray, base_cov: np.ndarray,
                v: np.ndarray, V: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exponential map  Exp_{(m0,S0)}(v, V)  — moves along the geodesic
        for unit time in the direction (v, V).

        Returns:
            (m_new, S_new): New point on the manifold.
        """
        m_new = base_mean + v
        S_new = base_cov + V + (1.0 / 4.0) * (
            V @ _sym_sqrt_inv(base_cov) @ V)
        S_new = 0.5 * (S_new + S_new.T) + 1e-8 * np.eye(self.d)
        return m_new, S_new

    # ------------------------------------------------------------------
    # 4. Information geometry utilities
    # ------------------------------------------------------------------

    def fisher_rao_dist(self, m1: np.ndarray, S1: np.ndarray,
                        m2: np.ndarray, S2: np.ndarray) -> float:
        """
        Approximate Fisher-Rao (natural gradient) distance between two
        Gaussians using the Calvo-Oller upper bound.  Useful as a
        second-order regulariser in the control law.
        """
        d = self.d
        S1_inv = np.linalg.inv(S1 + 1e-8 * np.eye(d))
        S2_inv = np.linalg.inv(S2 + 1e-8 * np.eye(d))
        dm = m2 - m1
        mahal = float(dm @ S1_inv @ dm)
        # Frobenius-like log-Euclidean approximation for covariance part
        diff = S1_inv @ S2 - np.eye(d)
        cov_term = float(np.linalg.norm(diff, 'fro') ** 2)
        return float(np.sqrt(mahal + cov_term))

    def injectivity_radius(self) -> float:
        """
        The Bures-Wasserstein manifold has infinite injectivity radius
        (it is a non-negatively curved Alexandrov space), so exponential
        maps are globally defined.
        """
        return float('inf')

