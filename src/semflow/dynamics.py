"""
dynamics.py — Ground-truth semantic density field simulator.

This module provides:
  1. SemanticDensityField — Gaussian mixture ground-truth generator with
     support for controlled concept drift (abrupt, gradual, periodic).
  2. NetworkTopology — graph topology models for multi-cell edge networks,
     including ring, grid, random geometric, and small-world topologies.
  3. RewardModel — maps resource allocations to utility (throughput proxy).
"""

import numpy as np
from typing import Tuple, Optional, Literal


# ---------------------------------------------------------------------------
# 1. SemanticDensityField
# ---------------------------------------------------------------------------

class SemanticDensityField:
    """
    Simulates the ground-truth semantic distribution μ* of the edge network.

    Generates synthetic workloads following a K-component Gaussian mixture
    on the semantic manifold, supporting:
      • Static distributions
      • Abrupt concept drift (step change at a given epoch)
      • Gradual concept drift (smooth interpolation)
      • Periodic / cyclostationary drift

    Attributes:
        K (int): Number of semantic classes.
        d (int): Manifold dimension.
    """

    def __init__(self, K: int = 5, d: int = 16,
                 drift_type: Literal['none', 'abrupt', 'gradual',
                                     'periodic'] = 'none',
                 drift_magnitude: float = 2.0,
                 drift_period: int = 50,
                 layout: Literal['canonical', 'random'] = 'canonical',
                 weight_alpha: float = 2.0,
                 weight_floor: float = 0.03,
                 mean_scale: float = 0.8,
                 cov_eig_range: Tuple[float, float] = (0.3, 1.5),
                 family: Literal['gaussian', 'student_t', 'skew',
                                 'submodes'] = 'gaussian',
                 t_df: float = 3.0,
                 skew_sigma: float = 0.75,
                 submode_sep: float = 1.5):
        """
        Args:
            K:               Number of semantic classes.
            d:               Manifold dimension.
            drift_type:      Type of non-stationarity injected.
            drift_magnitude: Scale of the mean shift at drift events.
            drift_period:    Period (epochs) for periodic drift.
            layout:          'canonical' (v1 default: uniform weights,
                             means 5*e_k, covariances 0.5*I) or 'random'
                             (Dirichlet weights, Gaussian-random means,
                             random anisotropic covariances). 'random' draws
                             from the global numpy RNG, so seed it first.
            weight_alpha:    Dirichlet concentration for random weights.
            weight_floor:    Minimum class weight before renormalising.
            mean_scale:      Std of each mean coordinate (random layout).
            cov_eig_range:   Range of covariance eigenvalues (random layout).
            family:          Within-class distribution. 'gaussian' (default,
                             v1 behaviour); 'student_t' (multivariate t
                             with t_df degrees of freedom, scaled so the class
                             covariance is still S_k); 'skew' (per-coordinate
                             log-normal transform with log-scale skew_sigma,
                             standardised to zero mean and unit variance, then
                             coloured by S_k); 'submodes' (each class is an
                             equal mixture of two Gaussians whose centres are
                             submode_sep apart along a fixed random direction).
        """
        self.K = K
        self.d = d
        self.drift_type = drift_type
        self.drift_magnitude = drift_magnitude
        self.drift_period = drift_period

        self.layout = layout
        self.family = family
        self.t_df = t_df
        self.skew_sigma = skew_sigma
        self.submode_sep = submode_sep
        self._submode_dirs = None
        self.weight_alpha = weight_alpha
        self.weight_floor = weight_floor
        self.mean_scale = mean_scale
        self.cov_eig_range = cov_eig_range

        if layout == 'canonical':
            # Canonical initial parameters (v1 default)
            self.weights = np.ones(K) / K
            self.means   = np.eye(K, d) * 5.0
            self.covs    = np.array([np.eye(d) * 0.5 for _ in range(K)])
        elif layout == 'random':
            self.weights = self._random_weights()
            self.means = np.random.randn(K, d) * mean_scale
            self.covs = np.array([self._random_cov() for _ in range(K)])
        else:
            raise ValueError(f"unknown layout {layout!r}")

        # Post-drift target parameters (initialised lazily)
        self._drifted_means: Optional[np.ndarray] = None
        self._drifted_weights: Optional[np.ndarray] = None
        self._epoch: int = 0

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates N semantic coordinate samples drawn from the current
        ground-truth distribution.

        Returns:
            (samples, labels) where:
                samples: (N, d) array of semantic coordinates.
                labels:  (N,)  array of true semantic class indices.
        """
        if N <= 0:
            return np.empty((0, self.d)), np.empty((0,), dtype=int)

        w, m, S = self._current_params()
        counts = np.random.multinomial(N, w)
        parts, lbls = [], []
        for k in range(self.K):
            if counts[k] > 0:
                if self.family == 'gaussian':
                    parts.append(np.random.multivariate_normal(m[k], S[k], counts[k]))
                else:
                    parts.append(self._sample_family(m[k], S[k], counts[k], k))
                lbls.extend([k] * counts[k])
        samples = np.concatenate(parts, axis=0)
        labels  = np.array(lbls)
        perm = np.random.permutation(len(labels))
        samples = samples[perm]
        labels = labels[perm]
        return samples, labels

    def _sample_family(self, m, S, n, k):
        d = self.d
        L = np.linalg.cholesky(S + 1e-12 * np.eye(d))
        z = np.random.randn(n, d)
        if self.family == 'student_t':
            g = np.random.chisquare(self.t_df, size=(n, 1))
            z = z * np.sqrt((self.t_df - 2.0) / g)
            return m + z @ L.T
        if self.family == 'skew':
            s = self.skew_sigma
            z = (np.exp(s * z) - np.exp(s * s / 2)) / np.sqrt(
                (np.exp(s * s) - 1.0) * np.exp(s * s))
            return m + z @ L.T
        if self.family == 'submodes':
            if self._submode_dirs is None or len(self._submode_dirs) < self.K:
                u = np.random.randn(self.K, d)
                self._submode_dirs = u / np.linalg.norm(u, axis=1, keepdims=True)
            sign = np.where(np.random.rand(n, 1) < 0.5, -1.0, 1.0)
            off = sign * 0.5 * self.submode_sep * self._submode_dirs[k]
            return m + off + z @ L.T
        raise ValueError(f"unknown family {self.family!r}")

    def tick(self) -> None:
        """Advance the internal epoch counter (call once per simulation step)."""
        self._epoch += 1

    # ------------------------------------------------------------------
    # Drift management
    # ------------------------------------------------------------------

    def _random_weights(self) -> np.ndarray:
        w = np.random.dirichlet(np.full(self.K, self.weight_alpha))
        w = np.maximum(w, self.weight_floor)
        return w / w.sum()

    def _random_cov(self) -> np.ndarray:
        lo, hi = self.cov_eig_range
        Q, _ = np.linalg.qr(np.random.randn(self.d, self.d))
        eig = np.random.uniform(lo, hi, self.d)
        C = (Q * eig) @ Q.T
        return 0.5 * (C + C.T)

    def apply_abrupt_drift(self, mode: str = 'legacy') -> None:
        """
        Abrupt concept drift.

        mode='legacy' (v1 default): roll the weight vector and add
        drift_magnitude to every mean coordinate. With the canonical uniform
        weights the roll leaves the weights unchanged, so only the means move.

        mode='reweight': draw a fresh Dirichlet weight vector (the class mix
        genuinely changes) and move each mean by drift_magnitude in a random
        direction.
        """
        if mode == 'reweight':
            self.weights = self._random_weights()
            dirs = np.random.randn(self.K, self.d)
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
            self.means = self.means + self.drift_magnitude * dirs
            self._drifted_means = self.means.copy()
            self._drifted_weights = self.weights.copy()
            return
        self.weights = np.roll(self.weights, 1)
        self.means  += self.drift_magnitude
        self._drifted_means   = self.means.copy()
        self._drifted_weights = self.weights.copy()

    def _current_params(self):
        """Returns (w, m, S) accounting for the drift type and current epoch."""
        if self.drift_type == 'periodic':
            # Sinusoidal weight oscillation
            t = self._epoch
            phase = np.array([2 * np.pi * k / self.K for k in range(self.K)])
            raw = 1.0 + 0.5 * np.sin(2 * np.pi * t / self.drift_period + phase)
            w = raw / raw.sum()
            return w, self.means, self.covs
        return self.weights, self.means, self.covs


# ---------------------------------------------------------------------------
# 2. NetworkTopology
# ---------------------------------------------------------------------------

class NetworkTopology:
    """
    Models the physical network topology as a graph G = (V, E) over K semantic
    cluster-head nodes.  The topology affects the orchestrator's information
    propagation speed and is used to compute the topology penalty.

    Supported topologies:
      • 'full'    — fully connected (best case)
      • 'ring'    — 1D ring (worst-case delay ∝ K/2)
      • 'grid'    — 2D grid (intermediate)
      • 'random'  — Erdős-Rényi G(K, p)
      • 'smallworld' — Watts-Strogatz small-world
    """

    def __init__(self, K: int, topology: str = 'full',
                 p: float = 0.3, rand_seed: int = 0):
        self.K = K
        self.topology = topology
        self.adj = self._build(K, topology, p, rand_seed)

    def _build(self, K: int, topology: str, p: float,
               seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if topology == 'full':
            A = np.ones((K, K)) - np.eye(K)
        elif topology == 'ring':
            A = np.zeros((K, K))
            for i in range(K):
                A[i, (i + 1) % K] = 1
                A[i, (i - 1) % K] = 1
        elif topology == 'grid':
            sq = int(np.ceil(np.sqrt(K)))
            A = np.zeros((K, K))
            for i in range(K):
                row, col = divmod(i, sq)
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < sq and 0 <= nc < sq:
                        j = nr * sq + nc
                    else:
                        continue
                    if 0 <= j < K:
                        A[i, j] = 1
        elif topology == 'random':
            mask = rng.random((K, K)) < p
            A = (mask | mask.T).astype(float)
            np.fill_diagonal(A, 0)
        elif topology == 'smallworld':
            # Modified Watts-Strogatz: start from ring, rewire with prob p
            A = np.zeros((K, K))
            # Build k-nearest ring (k=2)
            for i in range(K):
                for delta in [1, 2]:
                    A[i, (i + delta) % K] = 1
                    A[i, (i - delta) % K] = 1
            # Rewire
            for i in range(K):
                for j in list(np.where(A[i] > 0)[0]):
                    if rng.random() < p:
                        A[i, j] = 0
                        candidates = [c for c in range(K)
                                      if c != i and A[i, c] == 0]
                        if candidates:
                            new_j = rng.choice(candidates)
                            A[i, new_j] = 1
        else:
            raise ValueError(f"Unknown topology: {topology!r}")
        A = np.maximum(A, A.T)
        np.fill_diagonal(A, 0)
        return A.astype(float)

    def spectral_gap(self) -> float:
        """
        Returns the spectral gap (λ_2 of the normalised Laplacian), which
        characterises the mixing speed of gossip on this topology.
        Larger gap → faster convergence.
        """
        D = np.diag(self.adj.sum(axis=1) + 1e-10)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-10))
        L_norm = np.eye(self.K) - D_inv_sqrt @ self.adj @ D_inv_sqrt
        eigvals = np.sort(np.linalg.eigvalsh(L_norm))
        return float(eigvals[1]) if len(eigvals) > 1 else 0.0

    def topology_penalty_coefficient(self) -> float:
        """
        Returns a penalty coefficient proportional to 1 / spectral_gap,
        reflecting the extra control-plane cost incurred by poor connectivity.
        """
        sg = self.spectral_gap()
        return 1.0 / (sg + 1e-6)


# ---------------------------------------------------------------------------
# 3. RewardModel
# ---------------------------------------------------------------------------

class RewardModel:
    """
    Utility (reward) model mapping an allocation vector π to a throughput
    proxy R(π; w*), where w* is the true semantic weight distribution.

    R(π; w*) = 1 - (1/2) ||π - w*||_1

    This is the normalised complement of the L1 policy regret, scaled to
    [0, 1].  A perfect allocation achieves R = 1.

    Also provides the 'reward gap' — the difference between the maximum
    achievable reward (oracle) and the SemFlow reward — as a function of N,
    demonstrating vanishing sample complexity.
    """

    @staticmethod
    def reward(allocation: np.ndarray, true_weights: np.ndarray) -> float:
        """Normalised throughput reward in [0, 1]."""
        regret = np.sum(np.abs(allocation - true_weights))
        return float(1.0 - 0.5 * regret)

    @staticmethod
    def reward_gap(oracle_reward: float, agent_reward: float) -> float:
        """Absolute reward gap between oracle and agent."""
        return float(oracle_reward - agent_reward)

    @staticmethod
    def budget_ratio(signaling_bits: float,
                     budget_bits: float = 10_000_000) -> float:
        """Ratio of actual signaling to budget (< 1 means compliant)."""
        return float(signaling_bits / (budget_bits + 1e-10))
