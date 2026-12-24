"""
two_tier.py - Two-tier control-plane model.

Topology: N edge nodes -> A edge aggregators (access ingress) -> one
orchestrator (backhaul). SemFlow is run as distributed online EM: the
orchestrator broadcasts the current mixture to the aggregators, each
aggregator computes responsibilities for its own nodes and returns local
sufficient statistics (sum r_k, sum r_k x, sum r_k x x^T for each k), and the
orchestrator sums them and applies the same update as the centralised
SemFlowOrchestrator. `distributed_step` reproduces `orch.step` exactly
(up to floating-point rounding) when trimming and topology coupling are off,
so every estimation result of the centralised simulator also holds for the
two-tier deployment; only the traffic accounting changes.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .edge_rev import label_bits, sdf_scalars


def local_sufficient_stats(orch, X: np.ndarray) -> Dict[str, np.ndarray]:
    r = orch._e_step(X)                               # (n, K)
    return {
        'n': np.array(float(len(X))),
        's0': r.sum(axis=0),                          # (K,)
        's1': r.T @ X,                                # (K, d)
        's2': np.einsum('nk,ni,nj->kij', r, X, X),    # (K, d, d)
    }


def distributed_step(orch, chunks: List[np.ndarray]) -> None:
    """One SemFlow epoch computed from per-aggregator sufficient statistics."""
    stats = [local_sufficient_stats(orch, X) for X in chunks]
    n = sum(float(s['n']) for s in stats)
    s0 = sum(s['s0'] for s in stats)
    s1 = sum(s['s1'] for s in stats)
    s2 = sum(s['s2'] for s in stats)

    lr, beta = orch.lr, orch.beta
    batch_w = s0 / n
    entropy_grad = -(1.0 + np.log(orch.weights + 1e-12))
    raw = (1.0 - lr) * orch.weights + lr * batch_w + beta * lr * entropy_grad
    raw = np.maximum(raw, 1e-8)
    orch.weights = raw / raw.sum()
    for k in range(orch.K):
        if s0[k] < 1e-3:
            continue
        nm = s1[k] / s0[k]
        orch.means[k] = (1.0 - lr) * orch.means[k] + lr * nm
        nc = s2[k] / s0[k] - np.outer(nm, nm)
        nc = 0.5 * (nc + nc.T) + beta * (np.eye(orch.d) - orch.covs[k])
        orch.covs[k] = (1.0 - lr) * orch.covs[k] + lr * nc + 1e-5 * np.eye(orch.d)
    orch._step_count += 1


def traffic_table(N: int, A: int, K: int = 5, d: int = 16, b: int = 16) -> List[Dict]:
    """
    Per-epoch control traffic, in bits, on each tier.

    AccessIngress   : nodes -> aggregators (summed over all nodes)
    BackhaulUp      : aggregators -> orchestrator (summed over aggregators)
    BackhaulDown    : orchestrator -> aggregators (model broadcast, unicast)
    ControllerIngress = BackhaulUp (what the orchestrator must absorb)
    """
    lb = label_bits(K)
    node_report_lab = d * b + lb        # embedding + class label
    node_report = d * b                  # embedding only (SemFlow needs no label)
    sdf = sdf_scalars(K, d) * b
    rows = [
        dict(Method='NodeWise (forward raw reports)', Labels='yes',
             AccessIngress=N * node_report_lab, BackhaulUp=N * node_report_lab,
             BackhaulDown=0),
        dict(Method='AggregatorClassSummary (counts+class means)', Labels='yes',
             AccessIngress=N * node_report_lab, BackhaulUp=A * K * (d + 1) * b,
             BackhaulDown=0),
        dict(Method='AggregatorClassCounts (counts only)', Labels='yes',
             AccessIngress=N * lb, BackhaulUp=A * K * b,
             BackhaulDown=0),
        dict(Method='SemFlow, submitted accounting (one SDF)', Labels='no',
             AccessIngress=N * node_report, BackhaulUp=N * node_report,
             BackhaulDown=0, Note='paper counted only the 12,240-bit SDF'),
        dict(Method='SemFlow two-tier (distributed EM)', Labels='no',
             AccessIngress=N * node_report, BackhaulUp=A * sdf,
             BackhaulDown=A * sdf),
        dict(Method='SemFlow revised two-tier (diag, routed shares)', Labels='no',
             AccessIngress=N * node_report,
             BackhaulUp=A * (K * (1 + 2 * d) + K) * b,     # + K routed counts
             BackhaulDown=A * K * (1 + 2 * d) * b),
        dict(Method='Online k-means two-tier', Labels='no',
             AccessIngress=N * node_report, BackhaulUp=A * K * (1 + d) * b,
             BackhaulDown=A * K * d * b),
    ]
    for r in rows:
        r.update(N=N, A=A, K=K, d=d, b=b,
                 ControllerIngress=r['BackhaulUp'],
                 BackhaulTotal=r['BackhaulUp'] + r['BackhaulDown'])
    return rows
