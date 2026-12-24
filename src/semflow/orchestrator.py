"""
orchestrator.py - SemFlow mixture estimator (online EM).

The orchestrator keeps a K-component Gaussian mixture estimate of the
distribution of request embeddings and updates it once per epoch by online
expectation-maximisation: an E-step (responsibilities) followed by a
stochastic-approximation M-step that blends the epoch's sufficient statistics
into the running estimate with step size lr (Cappe & Moulines, 2009).

Terminology note: earlier versions of this code called this update a
"Wasserstein gradient flow"; it is online EM. The free-energy and W2 traces this
class records are diagnostics kept for the v1 experiments; the algorithm does
not use them. The current method is
`semflow.revised.RevisedSemFlow`.
"""

import numpy as np
from scipy.stats import multivariate_normal
from typing import Tuple, Optional, Dict, Any

from .geometry import (BuresWassersteinMetric, FreeEnergyFunctional,
                       ConvergenceCertificate)


class SemFlowOrchestrator:
    """
    Online-EM mixture estimator used as an edge-orchestration control state.

    The orchestrator estimates the distribution of request embeddings as a
    K-component Gaussian mixture in R^d and updates it by online EM. Its
    parameters (weights, means, covariances) form the control state.

    Attributes:
        K   (int):   Number of mixture components (semantic classes).
        d   (int):   Semantic manifold dimension.
        lr  (float): online-EM step size.
        beta(float): Entropy regularisation weight.
    """

    def __init__(self, K: int = 5, d: int = 16, lr: float = 0.2,
                 beta: float = 0.05, topology_penalty: float = 0.0,
                 robust_trimming: float = 0.0,
                 init: str = 'legacy',
                 trim_mode: str = 'norm',
                 fast_cov: bool = False,
                 cov_type: str = 'full'):
        """
        Initialises the SemFlow orchestrator.

        Args:
            K:                 Number of Gaussian components.
            d:                 Semantic manifold dimension.
            lr:                online-EM step size in (0, 1].
            beta:              entropy weight >= 0 pulling weights toward uniform
                               (v1 default 0.05; current experiments use 0).
            topology_penalty:  Graph connectivity penalty weight λ ≥ 0.
                               Non-zero values simulate imperfect network
                               topology.
            robust_trimming:   Fraction ∈ [0, 0.5) of samples to trim
                               by sample norm before computing sufficient
                               statistics (Byzantine stress test).
            init:              'legacy' (v1 default: means at
                               4*e_k, uniform weights, identity covariances;
                               this sits next to the canonical simulator
                               truth) or 'kmeans' (k-means++ on the first
                               observed batch; uses no ground truth).
            trim_mode:         'norm' (v1 default: drop both tails of
                               the sample-norm distribution) or 'likelihood'
                               (drop the robust_trimming fraction with the
                               lowest log-density under the current mixture;
                               trimmed-EM style, one-sided).
            fast_cov:          Use a matrix-product covariance accumulation
                               instead of the (N, d, d) einsum. Same
                               mathematics, lower memory; floating-point
                               rounding differs slightly from the v1
                               runs, so it is off in legacy mode.
        """
        self.K = K
        self.d = d
        self.lr = lr
        self.beta = beta
        self.topology_penalty = topology_penalty
        self.robust_trimming = robust_trimming
        if init not in ('legacy', 'kmeans'):
            raise ValueError(f"unknown init {init!r}")
        if trim_mode not in ('norm', 'likelihood'):
            raise ValueError(f"unknown trim_mode {trim_mode!r}")
        self.init = init
        self.trim_mode = trim_mode
        self.fast_cov = fast_cov
        if cov_type not in ('full', 'diag'):
            raise ValueError(f"unknown cov_type {cov_type!r}")
        self.cov_type = cov_type
        self._initialised = (init == 'legacy')

        # Internal state: Gaussian Mixture parameters
        self.weights = np.ones(K) / K
        self.means = np.eye(K, d) * 4.0
        self.covs = np.array([np.eye(d) for _ in range(K)])

        # Diagnostics
        self._free_energy = FreeEnergyFunctional(beta=beta)
        self._cert = ConvergenceCertificate()
        self._bw = BuresWassersteinMetric()
        self._step_count = 0
        self._free_energy_history: list = []
        self._w2_history: list = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self, samples: np.ndarray,
             byzantine_ratio: float = 0.0,
             topology_adj: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Executes one online-EM step.

        The update comprises three sub-steps:
          (a) Robust pre-processing: an L2-norm trimmed filter to attenuate
              large-norm Byzantine outliers in the implemented stress model.
          (b) E-step: soft assignment of samples to mixture components.
          (c) M-step: stochastic-approximation update of (w, m, S).

        Args:
            samples:        (N, d) array of semantic coordinates.
            byzantine_ratio: Fraction of adversarial nodes (injected noise).
            topology_adj:   Optional (K, K) adjacency matrix for topology-
                            aware regularisation.

        Returns:
            Diagnostic dict with keys: 'free_energy', 'w2_step', 'converged'.
        """
        # Save previous state for convergence tracking
        w_prev = self.weights.copy()
        mu_prev = self.means.copy()
        S_prev  = self.covs.copy()

        N = len(samples)

        # (a) Byzantine robustness: inject adversarial corruption
        if byzantine_ratio > 0.0:
            num_bad = int(N * byzantine_ratio)
            idx = np.random.choice(N, num_bad, replace=False)
            samples = samples.copy()
            samples[idx] += np.random.randn(num_bad, self.d) * 20.0

        if not self._initialised:
            self._kmeans_init(samples)

        # Trimmed pre-processing for the Byzantine stress model.
        if self.robust_trimming > 0.0:
            if self.trim_mode == 'likelihood':
                samples = self._likelihood_trim(samples)
            else:
                samples = self._trimmed_filter(samples)

        # (b) E-step: compute soft responsibilities  r_{n,k}
        resps = self._e_step(samples)

        # (c) M-step: online-EM update
        self._m_step(samples, resps, topology_adj)
        self._step_count += 1

        # Convergence diagnostics
        fe = self._free_energy.evaluate(self.weights, self.means, self.covs)
        self._free_energy_history.append(fe)

        w2 = self._cert.update(w_prev, mu_prev, S_prev,
                               self.weights, self.means, self.covs, fe)
        self._w2_history.append(w2)

        return {
            'free_energy': fe,
            'w2_step': w2,
            'converged': self._cert.has_converged()
        }

    def get_allocation(self) -> np.ndarray:
        """
        Derives the resource allocation policy π_k from the SDF estimate.

        Returns:
            Normalised weight vector (K,) — resource proportion per class.
        """
        return self.weights / (self.weights.sum() + 1e-10)

    def signaling_rate(self, N: int) -> int:
        """
        Control-plane signaling cost in bits per epoch.

        Sufficient statistics transmitted:
          • K mixture weights           (K floats)
          • K means                     (K·d floats)
          • K upper-triangular covs     (K·d(d+1)/2 floats)

        Encoded at 16 bits/float.  Total: O(Kd^2) bits, independent of N.

        Args:
            N: Number of nodes (unused — here to confirm N-independence).

        Returns:
            Integer bit count.
        """
        cov_params = (self.d if getattr(self, 'cov_type', 'full') == 'diag'
                      else self.d * (self.d + 1) / 2)
        n_params = (self.K
                    + self.K * self.d
                    + self.K * cov_params)
        return int(n_params * 16)

    def policy_regret(self, true_weights: np.ndarray) -> float:
        """
        L1 policy regret against the ground-truth allocation.

        Args:
            true_weights: Ground-truth mixture weights from the SDF.

        Returns:
            ||π - π*||_1
        """
        return float(np.sum(np.abs(self.get_allocation() - true_weights)))

    def budget_compliance(self, budget_bits: float) -> bool:
        """
        Checks whether the signaling rate is within a given bit budget.

        Args:
            budget_bits: Maximum permitted bits per epoch.

        Returns:
            True if signaling_rate(·) ≤ budget_bits.
        """
        return self.signaling_rate(0) <= budget_bits

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _e_step(self, samples: np.ndarray) -> np.ndarray:
        """Soft assignment (E-step): returns (N, K) responsibility matrix."""
        N = samples.shape[0]
        log_resps = np.zeros((N, self.K))
        for k in range(self.K):
            try:
                log_resps[:, k] = (
                    np.log(self.weights[k] + 1e-12)
                    + multivariate_normal.logpdf(
                        samples, self.means[k], self.covs[k],
                        allow_singular=True)
                )
            except Exception:
                diff = samples - self.means[k]
                log_resps[:, k] = np.log(self.weights[k] + 1e-12) - 0.5 * np.sum(
                    diff * diff, axis=1)

        row_max = np.max(log_resps, axis=1, keepdims=True)
        finite = np.isfinite(row_max).ravel()
        resps = np.ones((N, self.K), dtype=float) / self.K
        if np.any(finite):
            shifted = log_resps[finite] - row_max[finite]
            exp_shifted = np.exp(np.clip(shifted, -700.0, 0.0))
            resps[finite] = exp_shifted / (
                exp_shifted.sum(axis=1, keepdims=True) + 1e-12)
        return resps

    def _m_step(self, samples: np.ndarray, resps: np.ndarray,
                topology_adj: Optional[np.ndarray]) -> None:
        """
        Online-EM M-step (stochastic approximation of the sufficient statistics).

        Weight update (blend of the previous weights and the batch
        responsibilities, plus an optional entropy term):

            w_k ← (1-η) w_k  +  η * r̄_k  +  β η (w_k log w_k)^*

        where r̄_k = N^{-1} Σ_n r_{n,k}.

        Mean and covariance updates are the standard maximum-likelihood
        online-EM steps, with an optional entropy term weighted by beta.
        """
        lr = self.lr

        # Weight update (replicator + entropy regularisation)
        batch_w = resps.mean(axis=0)
        # Entropy gradient on the simplex: -(1 + log w_k)  (unnormalised)
        entropy_grad = -(1.0 + np.log(self.weights + 1e-12))
        raw = (1.0 - lr) * self.weights + lr * batch_w + self.beta * lr * entropy_grad
        raw = np.maximum(raw, 1e-8)
        self.weights = raw / raw.sum()

        for k in range(self.K):
            rk = resps[:, k]
            rk_sum = rk.sum()
            if rk_sum < 1e-3:
                continue

            # Mean update (online EM)
            nm = (rk[:, None] * samples).sum(axis=0) / rk_sum
            self.means[k] = (1.0 - lr) * self.means[k] + lr * nm

            # Covariance update (online EM)
            diff = samples - nm
            if self.fast_cov:
                nc = (diff * rk[:, None]).T @ diff / rk_sum
            else:
                nc = (rk[:, None, None] * np.einsum('ni,nj->nij',
                                                     diff, diff)).sum(axis=0) / rk_sum
            # Entropy regularisation: pulls S_k towards I (maximum entropy)
            entropy_cov_grad = np.eye(self.d) - self.covs[k]
            nc += self.beta * entropy_cov_grad
            self.covs[k] = ((1.0 - lr) * self.covs[k]
                             + lr * nc
                             + 1e-5 * np.eye(self.d))  # jitter for PD
            if self.cov_type == 'diag':
                self.covs[k] = np.diag(np.diag(self.covs[k]))

            # Topology penalty: penalise each component for its distance
            # from the network-topology-weighted barycentre.
            if self.topology_penalty > 0.0 and topology_adj is not None:
                adj_row = topology_adj[k]   # (K,)
                adj_norm = adj_row / (adj_row.sum() + 1e-10)
                bary_mean = adj_norm @ self.means
                penalty_grad = self.means[k] - bary_mean
                self.means[k] -= self.topology_penalty * lr * penalty_grad

    def _kmeans_init(self, samples: np.ndarray) -> None:
        """
        Data-driven initialisation from the first observed batch: k-means++
        centres, cluster proportions and regularised cluster covariances.
        When trimming is enabled the init batch is first robustly screened
        by distance to the coordinate-wise median, so gross outliers do not
        seed components.
        """
        from sklearn.cluster import KMeans
        X = np.asarray(samples, dtype=float)
        if self.robust_trimming > 0.0 and len(X) > self.K * 4:
            med = np.median(X, axis=0)
            dist = np.linalg.norm(X - med, axis=1)
            keep = dist <= np.quantile(dist, 1.0 - self.robust_trimming)
            X = X[keep]
        km = KMeans(n_clusters=self.K, n_init=3, max_iter=100,
                    random_state=int(np.random.randint(0, 2**31 - 1)))
        lab = km.fit_predict(X)
        self.means = km.cluster_centers_.astype(float).copy()
        counts = np.bincount(lab, minlength=self.K).astype(float)
        self.weights = np.maximum(counts, 1.0) / np.maximum(counts, 1.0).sum()
        covs = []
        for k in range(self.K):
            Xk = X[lab == k]
            if len(Xk) > self.d:
                C = np.cov(Xk, rowvar=False)
            else:
                C = np.eye(self.d) * float(np.var(X))
            covs.append(0.5 * (C + C.T) + 1e-3 * np.eye(self.d))
        self.covs = np.array(covs)
        if self.cov_type == 'diag':
            self.covs = np.array([np.diag(np.diag(C)) for C in self.covs])
        self._initialised = True

    def _likelihood_trim(self, samples: np.ndarray) -> np.ndarray:
        """Drop the robust_trimming fraction of lowest mixture log-density."""
        alpha = self.robust_trimming
        n = samples.shape[0]
        n_drop = int(np.floor(alpha * n))
        if n_drop <= 0 or n - n_drop < self.K:
            return samples
        ll = np.full(n, -np.inf)
        comp = np.zeros((n, self.K))
        for k in range(self.K):
            comp[:, k] = (np.log(self.weights[k] + 1e-12)
                          + multivariate_normal.logpdf(
                              samples, self.means[k], self.covs[k],
                              allow_singular=True))
        mx = comp.max(axis=1)
        ll = mx + np.log(np.exp(comp - mx[:, None]).sum(axis=1))
        keep = np.argsort(ll)[n_drop:]
        return samples[np.sort(keep)]

    def _trimmed_filter(self, samples: np.ndarray) -> np.ndarray:
        """
        L2-norm trimmed pre-filter for Byzantine robustness experiments.

        The filter removes the lowest and highest `robust_trimming` fraction
        by sample norm. It is a lightweight stress-test defense for large-norm
        outliers, not a formal Byzantine breakdown-point guarantee.
        """
        alpha = self.robust_trimming
        n = samples.shape[0]
        lo = int(np.floor(alpha * n))
        hi = n - lo
        if lo >= hi:
            return samples
        mask = np.ones(n, dtype=bool)
        # Flag outliers in L2-norm sense (a common robust filter)
        norms = np.linalg.norm(samples, axis=1)
        order = np.argsort(norms)
        mask[order[:lo]] = False
        mask[order[hi:]] = False
        return samples[mask]
