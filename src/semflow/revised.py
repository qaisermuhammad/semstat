"""
revised.py - Current SemFlow configuration.

Differences from the v1 SemFlowOrchestrator configuration:
  * diagonal component covariances (cov_type='diag'): payload K(1+2d) scalars
    instead of K(1+d+d(d+1)/2);
  * pool sizing by routed shares: the allocation is an exponential moving
    average of the fraction of requests each component receives under
    maximum-posterior routing, instead of the soft mixture weights (the soft
    weights and the routed shares diverge when components overlap, which
    under-provisions pools; see the label-free benchmark);
  * k-means++ initialisation on the first observed batch and beta=0 by default.
The estimator itself is unchanged online EM (Cappe & Moulines style stochastic
approximation of the EM sufficient statistics).
"""

from __future__ import annotations

import numpy as np

from .orchestrator import SemFlowOrchestrator


class RevisedSemFlow(SemFlowOrchestrator):

    def __init__(self, K: int = 5, d: int = 16, lr: float = 0.2, beta: float = 0.0,
                 cov_type: str = 'diag', **kw):
        kw.setdefault('init', 'kmeans')
        kw.setdefault('fast_cov', True)
        super().__init__(K=K, d=d, lr=lr, beta=beta, cov_type=cov_type, **kw)
        self.share = None

    def step(self, samples, byzantine_ratio: float = 0.0, topology_adj=None):
        out = super().step(samples, byzantine_ratio=byzantine_ratio,
                           topology_adj=topology_adj)
        a = np.argmax(self._e_step(samples), axis=1)
        s = np.bincount(a, minlength=self.K).astype(float) / max(len(a), 1)
        self.share = s if self.share is None else (1 - self.lr) * self.share + self.lr * s
        return out

    def get_allocation(self) -> np.ndarray:
        if self.share is None:
            return super().get_allocation()
        return self.share / max(self.share.sum(), 1e-12)
