"""
Edge-server orchestration metrics for SemFlow.

This module turns a semantic state estimate into simulated edge-server
outcomes: latency, SLA violation, drop rate, server footprint, utilization,
energy, migration, and control-plane bits.  It is intentionally lightweight
and dependency-free so the publication artifact can run end-to-end without a
special simulator, while still evaluating a finite-capacity orchestration
surface rather than only class-weight regret.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class EdgeOrchestrationProfile:
    """Operating constants for the synthetic 6G edge-server fabric."""

    demand_per_node: float = 1.0
    capacity_headroom: float = 1.15
    server_capacity: float = 250.0
    sla_ms: float = 50.0
    base_radio_ms: float = 4.0
    backhaul_ms: float = 6.0
    queue_scale_ms: float = 4.0
    semantic_ms_per_unit: float = 0.35
    max_latency_ms: float = 250.0
    static_energy_j: float = 7.5
    dynamic_energy_j_per_unit: float = 0.018
    migration_mb_per_node: float = 0.35


def normalize_simplex(values: np.ndarray, size: int) -> np.ndarray:
    """Return a non-negative simplex vector of the requested size."""

    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size < size:
        pad = np.ones(size - arr.size, dtype=float) / max(size, 1)
        arr = np.concatenate([arr, pad])
    elif arr.size > size:
        arr = arr[:size]

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    total = arr.sum()
    if total <= 0:
        return np.ones(size, dtype=float) / max(size, 1)
    return arr / total


def estimate_semantic_state_from_labels(
    samples: np.ndarray,
    labels: np.ndarray,
    K: int,
    d: int,
    fallback_means: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate class weights and class means from labelled semantic samples.

    The simulator has labels because it controls the synthetic workload.  Real
    deployments would replace this with an upstream semantic classifier or a
    service-intent encoder.
    """

    if samples.size == 0 or labels.size == 0:
        return np.ones(K) / K, np.asarray(fallback_means, dtype=float).copy()

    labels = np.asarray(labels, dtype=int)
    weights = np.bincount(labels, minlength=K).astype(float)[:K]
    weights = normalize_simplex(weights, K)

    means = np.asarray(fallback_means, dtype=float).copy()
    if means.shape != (K, d):
        means = np.zeros((K, d), dtype=float)
    for k in range(K):
        mask = labels == k
        if np.any(mask):
            means[k] = np.mean(samples[mask], axis=0)
    return weights, means


def quantize_semantic_state(
    weights: np.ndarray,
    means: np.ndarray,
    bits: int,
    value_clip: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply scalar quantization noise to weights and means."""

    levels = max(2 ** int(bits) - 1, 1)

    weights = normalize_simplex(weights, len(weights))
    q_weights = np.round(weights * levels) / levels
    q_weights = normalize_simplex(q_weights, len(weights))

    means = np.asarray(means, dtype=float)
    clipped = np.clip(means, -value_clip, value_clip)
    scaled = (clipped + value_clip) / (2.0 * value_clip)
    q_scaled = np.round(scaled * levels) / levels
    q_means = q_scaled * (2.0 * value_clip) - value_clip
    return q_weights, q_means


def weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted percentile for small class-level vectors."""

    values = np.asarray(values, dtype=float)
    weights = normalize_simplex(weights, len(values))
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = np.cumsum(weights)
    return float(values[np.searchsorted(cdf, q / 100.0, side="left")])


def jain_fairness(values: np.ndarray) -> float:
    """Jain fairness index for served-demand ratios."""

    arr = np.asarray(values, dtype=float)
    denom = len(arr) * np.sum(arr ** 2)
    if denom <= 1e-12:
        return 1.0
    return float((np.sum(arr) ** 2) / denom)


def align_state_to_true_classes(
    allocation: np.ndarray,
    estimated_means: np.ndarray,
    true_means: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align an unlabeled mixture estimate to true semantic classes.

    SemFlow mixture components are exchangeable. Without this nearest-centroid
    alignment, a harmless permutation of components would be counted as a large
    placement error and false SLA penalty.
    """

    K = true_means.shape[0]
    allocation = normalize_simplex(allocation, K)
    estimated_means = np.asarray(estimated_means, dtype=float)
    if estimated_means.shape != true_means.shape:
        estimated_means = np.zeros_like(true_means)

    dist = np.linalg.norm(
        estimated_means[:, None, :] - true_means[None, :, :], axis=2)
    aligned_alloc = np.zeros(K, dtype=float)
    aligned_means = np.zeros_like(true_means)
    used_est = set()
    used_true = set()

    for _ in range(K):
        best = None
        best_dist = np.inf
        for i in range(K):
            if i in used_est:
                continue
            for j in range(K):
                if j in used_true:
                    continue
                if dist[i, j] < best_dist:
                    best_dist = dist[i, j]
                    best = (i, j)
        if best is None:
            break
        i, j = best
        used_est.add(i)
        used_true.add(j)
        aligned_alloc[j] = allocation[i]
        aligned_means[j] = estimated_means[i]

    for j in range(K):
        if j not in used_true:
            aligned_means[j] = true_means[j]
    return normalize_simplex(aligned_alloc, K), aligned_means


def evaluate_edge_orchestration(
    allocation: np.ndarray,
    estimated_means: np.ndarray,
    true_weights: np.ndarray,
    true_means: np.ndarray,
    N: int,
    signaling_bits: float,
    previous_allocation: Optional[np.ndarray] = None,
    profile: Optional[EdgeOrchestrationProfile] = None,
) -> Dict[str, float]:
    """
    Convert a policy's semantic state estimate into edge-server metrics.

    The policy chooses class-wise capacity shares.  The fabric then provisions
    finite edge-server capacity, incurs queueing delay under load, pays semantic
    placement delay when estimated class centers are wrong, and counts SLA
    failures and drops when capacity is insufficient.
    """

    prof = profile or EdgeOrchestrationProfile()
    K = len(true_weights)
    allocation = normalize_simplex(allocation, K)
    true_weights = normalize_simplex(true_weights, K)

    estimated_means = np.asarray(estimated_means, dtype=float)
    true_means = np.asarray(true_means, dtype=float)
    if estimated_means.shape != true_means.shape:
        estimated_means = np.zeros_like(true_means)
    allocation, estimated_means = align_state_to_true_classes(
        allocation, estimated_means, true_means)

    demand = true_weights * float(N) * prof.demand_per_node
    total_capacity = float(N) * prof.demand_per_node * prof.capacity_headroom
    provisioned = allocation * total_capacity

    served = np.minimum(demand, provisioned)
    dropped = np.maximum(demand - provisioned, 0.0)
    drop_ratio_by_class = dropped / np.maximum(demand, 1e-12)
    served_ratio_by_class = served / np.maximum(demand, 1e-12)

    utilization = demand / np.maximum(provisioned, 1e-12)
    stable_util = np.minimum(utilization, 0.985)
    queue_delay = prof.queue_scale_ms * stable_util / np.maximum(1.0 - stable_util, 1e-3)

    semantic_error = np.linalg.norm(estimated_means - true_means, axis=1)
    class_latency = (
        prof.base_radio_ms
        + prof.backhaul_ms
        + queue_delay
        + prof.semantic_ms_per_unit * semantic_error
    )

    effective_latency = (
        class_latency * (1.0 - drop_ratio_by_class)
        + prof.max_latency_ms * drop_ratio_by_class
    )
    mean_latency = float(np.sum(true_weights * effective_latency))
    p95_latency = weighted_percentile(effective_latency, true_weights, 95.0)
    p99_latency = weighted_percentile(effective_latency, true_weights, 99.0)

    class_violation = np.maximum(
        drop_ratio_by_class,
        (class_latency > prof.sla_ms).astype(float) * served_ratio_by_class,
    )
    sla_violation = float(np.sum(true_weights * np.minimum(class_violation, 1.0)))
    drop_rate = float(np.sum(dropped) / max(np.sum(demand), 1e-12))

    active_servers_by_class = np.ceil(
        provisioned / max(prof.server_capacity, 1e-12)
    )
    active_servers_by_class[provisioned <= 1e-9] = 0.0
    active_servers = float(np.sum(active_servers_by_class))
    installed_capacity = active_servers * prof.server_capacity
    mean_utilization = float(np.sum(demand) / max(installed_capacity, 1e-12))

    energy_j = float(
        active_servers * prof.static_energy_j
        + np.sum(served) * prof.dynamic_energy_j_per_unit
    )

    if previous_allocation is None:
        migration_mb = 0.0
    else:
        previous = normalize_simplex(previous_allocation, K)
        migrated_nodes = 0.5 * np.sum(np.abs(allocation - previous)) * float(N)
        migration_mb = float(migrated_nodes * prof.migration_mb_per_node)

    return {
        "SignalingBits": float(signaling_bits),
        "MeanLatencyMs": mean_latency,
        "P95LatencyMs": p95_latency,
        "P99LatencyMs": p99_latency,
        "SlaViolationRate": sla_violation,
        "DropRate": drop_rate,
        "ActiveServers": active_servers,
        "MeanUtilization": mean_utilization,
        "EnergyJ": energy_j,
        "MigrationMB": migration_mb,
        "JainFairness": jain_fairness(served_ratio_by_class),
        "PlacementError": float(np.sum(true_weights * semantic_error)),
    }
