"""
label_free.py - Label-free orchestration benchmark (pre-registered 2026-12-11,
see PREREGISTRATION_label_free.md).

The control plane sees embeddings only. Each method provisions one capacity
pool per state component and routes requests with its own rule. The evaluator
uses the simulator's true service labels for one thing only: a pool runs one
service, taken to be the majority true service among the requests routed to it
in that epoch; requests of any other service sent there are incompatible and
count as dropped.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.cluster import KMeans

from .placement import EdgeOrchestrationProfile, normalize_simplex, jain_fairness


def evaluate_label_free(pool_alloc, pool_means, route, samples, labels, N,
                        bits_up, bits_down=0.0, previous_alloc=None,
                        profile: Optional[EdgeOrchestrationProfile] = None
                        ) -> Dict[str, float]:
    prof = profile or EdgeOrchestrationProfile()
    P = len(pool_alloc)
    alloc = normalize_simplex(pool_alloc, P)
    M = len(route)
    scale = float(N) * prof.demand_per_node / max(M, 1)
    cap = float(N) * prof.demand_per_node * prof.capacity_headroom
    prov = alloc * cap

    comp_demand = np.zeros(P)
    incompat = 0.0
    sem_err = np.zeros(P)
    for p in range(P):
        idx = np.where(route == p)[0]
        if len(idx) == 0:
            continue
        lab = labels[idx]
        maj = np.bincount(lab).argmax()
        ok = idx[lab == maj]
        comp_demand[p] = len(ok) * scale
        incompat += (len(idx) - len(ok)) * scale
        sem_err[p] = float(np.linalg.norm(pool_means[p] - samples[ok].mean(axis=0)))

    served = np.minimum(comp_demand, prov)
    overflow = comp_demand - served
    util = np.where(prov > 1e-12, served / np.maximum(prov, 1e-12), 0.0)
    # queueing on the load actually offered to the pool (capped at capacity)
    offered = np.where(prov > 1e-12, comp_demand / np.maximum(prov, 1e-12), 0.0)
    stable = np.minimum(offered, 0.985)
    queue = prof.queue_scale_ms * stable / np.maximum(1.0 - stable, 1e-3)
    pool_lat = prof.base_radio_ms + prof.backhaul_ms + queue + prof.semantic_ms_per_unit * sem_err

    total = float(N) * prof.demand_per_node
    lat = (np.sum(served * pool_lat) + (overflow.sum() + incompat) * prof.max_latency_ms) / total
    sla = (np.sum(served * (pool_lat > prof.sla_ms)) + overflow.sum() + incompat) / total
    servers = np.ceil(prov / prof.server_capacity)
    servers[prov <= 1e-9] = 0.0
    if previous_alloc is None or len(previous_alloc) != P:
        mig = 0.0
    else:
        mig = float(0.5 * np.abs(alloc - normalize_simplex(previous_alloc, P)).sum()
                    * N * prof.migration_mb_per_node)
    return {
        'BackhaulUpBits': float(bits_up),
        'BackhaulDownBits': float(bits_down),
        'MeanLatencyMs': float(lat),
        'SlaViolationRate': float(min(sla, 1.0)),
        'DropRate': float((overflow.sum() + incompat) / total),
        'IncompatibleRate': float(incompat / total),
        'OverflowRate': float(overflow.sum() / total),
        'ActiveServers': float(servers.sum()),
        'EnergyJ': float(servers.sum() * prof.static_energy_j
                         + served.sum() * prof.dynamic_energy_j_per_unit),
        'MigrationMB': mig,
        'PlacementError': float(np.sum(comp_demand * sem_err) / max(comp_demand.sum(), 1e-12)),
        'PoolsInUse': float(np.sum(comp_demand > 0)),
    }


def _kmeans_init(X, K):
    km = KMeans(n_clusters=K, n_init=3, max_iter=100,
                random_state=int(np.random.randint(0, 2**31 - 1)))
    lab = km.fit_predict(X)
    c = np.bincount(lab, minlength=K).astype(float)
    return km.cluster_centers_.copy(), np.maximum(c, 1.0) / np.maximum(c, 1.0).sum()


class SemFlowLF:
    """M1-M3: SemFlow (full or diagonal covariance) as a label-free controller."""

    def __init__(self, orch, name):
        self.orch, self.name = orch, name

    def observe(self, X, labels=None):
        self.orch.step(X)

    def state(self):
        return self.orch.get_allocation(), self.orch.means.copy()

    def route(self, X, labels=None):
        return np.argmax(self.orch._e_step(X), axis=1)

    def bits(self, A):
        b = self.orch.signaling_rate(0)
        return A * b, A * b          # up: local sufficient stats; down: model broadcast


class OnlineKMeansLF:
    """M4: counts + centroids, same init and step size, nearest-centroid routing."""

    def __init__(self, K, d, lr, name):
        self.K, self.d, self.lr, self.name = K, d, lr, name
        self.c = self.w = None

    def observe(self, X, labels=None):
        if self.c is None:
            self.c, self.w = _kmeans_init(X, self.K)
            return
        a = self.route(X)
        cnt = np.bincount(a, minlength=self.K).astype(float)
        self.w = (1 - self.lr) * self.w + self.lr * cnt / cnt.sum()
        for k in range(self.K):
            if cnt[k] > 0:
                self.c[k] = (1 - self.lr) * self.c[k] + self.lr * X[a == k].mean(axis=0)

    def state(self):
        return self.w.copy(), self.c.copy()

    def route(self, X, labels=None):
        return np.argmin(((X[:, None, :] - self.c[None]) ** 2).sum(-1), axis=1)

    def bits(self, A):
        b = self.K * (1 + self.d) * 16
        return A * b, A * self.K * self.d * 16     # down: centroid broadcast


class FrozenClustersLF(OnlineKMeansLF):
    """M5 (adapt_weights=True): centroids fixed after the first batch, pool sizes
    follow per-cluster counts. M6 (adapt_weights=False): nothing adapts."""

    def __init__(self, K, d, lr, name, adapt_weights=True):
        super().__init__(K, d, lr, name)
        self.adapt = adapt_weights

    def observe(self, X, labels=None):
        if self.c is None:
            self.c, self.w = _kmeans_init(X, self.K)
            return
        if self.adapt:
            cnt = np.bincount(self.route(X), minlength=self.K).astype(float)
            self.w = (1 - self.lr) * self.w + self.lr * cnt / cnt.sum()

    def bits(self, A):
        return (A * self.K * 16, 0.0) if self.adapt else (0.0, 0.0)


class LabelledLF:
    """M7: labelled upper bound - per-service counts and means from true labels."""

    def __init__(self, K_services, d, lr, name='Labelled upper bound'):
        self.K, self.d, self.lr, self.name = K_services, d, lr, name
        self.w = None
        self.m = np.zeros((K_services, d))
        self.seen = np.zeros(K_services, bool)

    def observe(self, X, labels=None):
        cnt = np.bincount(labels, minlength=self.K).astype(float)[:self.K]
        w = cnt / cnt.sum()
        self.w = w if self.w is None else (1 - self.lr) * self.w + self.lr * w
        for k in range(self.K):
            if cnt[k] > 0:
                mk = X[labels == k].mean(axis=0)
                self.m[k] = mk if not self.seen[k] else (1 - self.lr) * self.m[k] + self.lr * mk
                self.seen[k] = True

    def state(self):
        return self.w.copy(), self.m.copy()

    def route(self, X, labels=None):
        return np.asarray(labels, int)

    def bits(self, A):
        return A * self.K * (1 + self.d) * 16, 0.0


class SemFlowHardShareLF(SemFlowLF):
    """Revised SemFlow sizing: pool share = EMA of the share of requests the
    component actually receives under max-posterior routing (fixes the
    soft-weight / hard-routing mismatch found in the label-free benchmark)."""

    def __init__(self, orch, name, lr=None):
        super().__init__(orch, name)
        self.lr = orch.lr if lr is None else lr
        self.share = None

    def observe(self, X, labels=None):
        self.orch.step(X)
        a = np.argmax(self.orch._e_step(X), axis=1)
        s = np.bincount(a, minlength=self.orch.K) / len(a)
        self.share = s if self.share is None else (1 - self.lr) * self.share + self.lr * s

    def state(self):
        return self.share.copy(), self.orch.means.copy()

    def bits(self, A):
        b = self.orch.signaling_rate(0) + self.orch.K * 16   # + K routed counts
        return A * b, A * self.orch.signaling_rate(0)
