"""
edge_rev.py - Causal edge-orchestration evaluation.

Changes relative to placement.evaluate_edge_orchestration (v1 evaluator):

1. Causal: a method provisions capacity for epoch t using only observations
   from epochs < t, and is scored on the demand of epoch t.
2. No ground truth at decision time: every method provisions one capacity
   pool per entry of its own state (a service class for label-based methods,
   a mixture component for SDF methods) and routes each node with its own
   information (its label, or the maximum-posterior component). The true
   class centres are no longer used to match SemFlow's components to classes.
3. Fair baselines: a node-wise baseline with the same exponential smoothing
   as SemFlow, and an aggregator-summary baseline in which A edge aggregators
   forward exact per-class counts and class means (A*K*(d+1) values).

The queueing/latency/SLA/energy constants are unchanged from
EdgeOrchestrationProfile so that results stay comparable.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.stats import multivariate_normal

from .placement import EdgeOrchestrationProfile, normalize_simplex, jain_fairness


def label_bits(K: int) -> int:
    return int(np.ceil(np.log2(max(K, 2))))


def sdf_scalars(K: int, d: int) -> int:
    return K + K * d + K * d * (d + 1) // 2


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

def evaluate_pooled(pool_alloc: np.ndarray, pool_means: np.ndarray,
                    route: np.ndarray, samples: np.ndarray, N: int,
                    signaling_bits: float,
                    previous_alloc: Optional[np.ndarray] = None,
                    profile: Optional[EdgeOrchestrationProfile] = None
                    ) -> Dict[str, float]:
    """
    Score a provisioning decision on this epoch's population.

    pool_alloc: (P,) capacity shares chosen before this epoch.
    pool_means: (P, d) the method's semantic centre for each pool (used for
                the semantic-placement delay term).
    route:      (M,) pool index for each observed node of this epoch.
    samples:    (M, d) this epoch's node embeddings (M <= N; demand is
                scaled to N).
    """
    prof = profile or EdgeOrchestrationProfile()
    P = len(pool_alloc)
    alloc = normalize_simplex(pool_alloc, P)
    M = len(route)
    share = np.bincount(route, minlength=P).astype(float)[:P] / max(M, 1)

    demand = share * float(N) * prof.demand_per_node
    total_capacity = float(N) * prof.demand_per_node * prof.capacity_headroom
    provisioned = alloc * total_capacity

    served = np.minimum(demand, provisioned)
    dropped = np.maximum(demand - provisioned, 0.0)
    has_demand = demand > 1e-12
    drop_ratio = np.where(has_demand, dropped / np.maximum(demand, 1e-12), 0.0)
    served_ratio = np.where(has_demand, served / np.maximum(demand, 1e-12), 1.0)

    util = np.where(provisioned > 1e-12, demand / np.maximum(provisioned, 1e-12), 0.0)
    stable = np.minimum(util, 0.985)
    queue = prof.queue_scale_ms * stable / np.maximum(1.0 - stable, 1e-3)

    sem_err = np.zeros(P)
    for p in range(P):
        mask = route == p
        if np.any(mask):
            sem_err[p] = float(np.linalg.norm(pool_means[p] - samples[mask].mean(axis=0)))
    pool_latency = (prof.base_radio_ms + prof.backhaul_ms + queue
                    + prof.semantic_ms_per_unit * sem_err)
    eff_latency = pool_latency * (1.0 - drop_ratio) + prof.max_latency_ms * drop_ratio

    w = share if share.sum() > 0 else np.ones(P) / P
    mean_latency = float(np.sum(w * eff_latency))
    order = np.argsort(eff_latency)
    cdf = np.cumsum(w[order])
    p95 = float(eff_latency[order][min(np.searchsorted(cdf, 0.95), P - 1)])
    p99 = float(eff_latency[order][min(np.searchsorted(cdf, 0.99), P - 1)])

    viol = np.maximum(drop_ratio, (pool_latency > prof.sla_ms).astype(float) * served_ratio)
    sla = float(np.sum(w * np.minimum(viol, 1.0)))
    drop_rate = float(dropped.sum() / max(demand.sum(), 1e-12))

    servers = np.ceil(provisioned / prof.server_capacity)
    servers[provisioned <= 1e-9] = 0.0
    active = float(servers.sum())
    energy = float(active * prof.static_energy_j + served.sum() * prof.dynamic_energy_j_per_unit)
    if previous_alloc is None or len(previous_alloc) != P:
        migration = 0.0
    else:
        prev = normalize_simplex(previous_alloc, P)
        migration = float(0.5 * np.abs(alloc - prev).sum() * N * prof.migration_mb_per_node)

    return {
        'SignalingBits': float(signaling_bits),
        'MeanLatencyMs': mean_latency,
        'P95LatencyMs': p95,
        'P99LatencyMs': p99,
        'SlaViolationRate': sla,
        'DropRate': drop_rate,
        'ActiveServers': active,
        'MeanUtilization': float(demand.sum() / max(active * prof.server_capacity, 1e-12)),
        'EnergyJ': energy,
        'MigrationMB': migration,
        'JainFairness': jain_fairness(served_ratio[has_demand]) if np.any(has_demand) else 1.0,
        'PlacementError': float(np.sum(w * sem_err)),
    }


# ---------------------------------------------------------------------------
# Methods (common surface: observe(samples, labels), provision(), route())
# ---------------------------------------------------------------------------

class SDFMethod:
    """
    SemFlow used as a per-service controller.

    Services (the K pools) are known to the operator, but SemFlow's mixture
    components are unlabelled. If `prototypes` (K, d) is given, components are
    mapped to services by Hungarian matching against these pre-deployment
    service prototypes (the class centres at t=0), never against the current
    truth; unmatched extra components fold onto their nearest prototype.
    After drift the prototypes are stale, which is the realistic failure mode.
    With prototypes=None the method provisions one pool per component
    (pooled view; note that pooling across components rewards merging
    into one large pool, so the main evaluation uses per-service pools).
    """

    def __init__(self, orch, name='SemFlow', prototypes=None):
        self.orch, self.name = orch, name
        self.prototypes = None if prototypes is None else np.array(prototypes, float)

    def observe(self, samples, labels=None, **kw):
        self.orch.step(samples)

    def provision(self):
        w = self.orch.get_allocation()
        m = self.orch.means.copy()
        if self.prototypes is None:
            return w, m
        from .alignment import match_components
        owner = match_components(m, self.prototypes)
        Ks = self.prototypes.shape[0]
        alloc = np.zeros(Ks)
        np.add.at(alloc, owner, w)
        centres = self.prototypes.copy()
        for j in range(Ks):
            sel = owner == j
            if np.any(sel) and w[sel].sum() > 0:
                centres[j] = (w[sel][:, None] * m[sel]).sum(0) / w[sel].sum()
        return alloc, centres

    def route(self, samples, labels=None):
        if self.prototypes is not None:
            return np.asarray(labels, dtype=int)
        return np.argmax(self.orch._e_step(samples), axis=1)

    def bits(self, N):
        return self.orch.signaling_rate(N)


class OracleSDFMethod:
    """True mixture parameters, same message size. per_service=True routes by
    service label (pools = services); otherwise max-posterior routing."""

    def __init__(self, K, d, bits_per_scalar=16, name='OracleSDF', per_service=True):
        self.K, self.d, self.b, self.name = K, d, bits_per_scalar, name
        self.per_service = per_service
        self.w = self.m = self.S = None

    def observe(self, samples, labels=None, true_params=None, **kw):
        self.w, self.m, self.S = (np.array(x, dtype=float).copy() for x in true_params)

    def provision(self):
        return self.w.copy(), self.m.copy()

    def route(self, samples, labels=None):
        if self.per_service:
            return np.asarray(labels, dtype=int)
        lp = np.stack([np.log(self.w[k] + 1e-12) + multivariate_normal.logpdf(
            samples, self.m[k], self.S[k], allow_singular=True) for k in range(self.K)], axis=1)
        return np.argmax(lp, axis=1)

    def bits(self, N):
        return sdf_scalars(self.K, self.d) * self.b


class LabelledClassMethod:
    """
    Label-based class-mix estimator.

    smoothing=None -> per-epoch empirical estimate (v1 NodeWiseOracle).
    smoothing=eta  -> exponential smoothing with step eta (same as SemFlow).
    payload: 'nodewise' (N*(d*b + label bits)) or ('aggregator', A)
             (A aggregators each forward K counts and K class means).
    quant_bits: quantise forwarded embeddings/means (None = full precision).
    """

    def __init__(self, K, d, name, smoothing=None, payload='nodewise',
                 bits_per_scalar=16, quant_bits=None):
        self.K, self.d, self.name = K, d, name
        self.eta = smoothing
        self.payload = payload
        self.b = bits_per_scalar
        self.qb = quant_bits
        self.w = np.ones(K) / K
        self.m = np.zeros((K, d))
        self._init = False

    def _quant(self, X, clip=12.0):
        if self.qb is None:
            return X
        L = 2 ** self.qb - 1
        Z = (np.clip(X, -clip, clip) + clip) / (2 * clip)
        return np.round(Z * L) / L * 2 * clip - clip

    def observe(self, samples, labels=None, **kw):
        X = self._quant(samples)
        cnt = np.bincount(labels, minlength=self.K).astype(float)[:self.K]
        w = cnt / max(cnt.sum(), 1.0)
        m = self.m.copy()
        for k in range(self.K):
            if cnt[k] > 0:
                m[k] = X[labels == k].mean(axis=0)
        if self.eta is None or not self._init:
            self.w, self.m = w, m
        else:
            self.w = (1 - self.eta) * self.w + self.eta * w
            present = cnt > 0
            self.m[present] = (1 - self.eta) * self.m[present] + self.eta * m[present]
        self._init = True

    def provision(self):
        return self.w.copy(), self.m.copy()

    def route(self, samples, labels=None):
        return np.asarray(labels, dtype=int)

    def bits(self, N):
        if self.payload == 'nodewise':
            b = self.qb or self.b
            return N * (self.d * b + label_bits(self.K))
        _, A = self.payload
        return A * self.K * (self.d + 1) * self.b


class AggregatorCountsMethod(LabelledClassMethod):
    """A aggregators forward per-service request counts only (K values each).
    Service centres stay at the pre-deployment prototypes."""

    def __init__(self, K, d, prototypes, A, smoothing=None, bits_per_scalar=16,
                 name=None):
        super().__init__(K, d, name or f'AggregatorCounts A={A}', smoothing=smoothing,
                         payload=('aggregator', A), bits_per_scalar=bits_per_scalar)
        self.A = A
        self.m = np.array(prototypes, float).copy()

    def observe(self, samples, labels=None, **kw):
        cnt = np.bincount(labels, minlength=self.K).astype(float)[:self.K]
        w = cnt / max(cnt.sum(), 1.0)
        if self.eta is None or not self._init:
            self.w = w
        else:
            self.w = (1 - self.eta) * self.w + self.eta * w
        self._init = True

    def bits(self, N):
        return self.A * self.K * self.b


class StaticMethod:
    """Provision once from the initial class mix; never update."""

    def __init__(self, K, d, w0, m0, name='StaticMEC'):
        self.K, self.d, self.name = K, d, name
        self.w, self.m = np.array(w0, float).copy(), np.array(m0, float).copy()

    def observe(self, *a, **kw):
        pass

    def provision(self):
        return self.w.copy(), self.m.copy()

    def route(self, samples, labels=None):
        return np.asarray(labels, dtype=int)

    def bits(self, N):
        return 0
