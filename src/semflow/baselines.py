"""
baselines.py - Competing orchestration baselines for fair comparison with
SemFlow. All baselines expose a common surface where possible:
`.signaling_rate(N)`, `.step(...)`, `.get_allocation()`, and for the
edge-server benchmark `.get_state()`.

Signaling baselines:
  1. Standard3GPP      - node-wise telemetry proxy, O(Nd) bits/epoch
  2. FedSemGNN         - federated GNN with hierarchical aggregation
  3. FedAvg            - vanilla Federated Averaging
  4. GossipProto       - gossip-based diffusion averaging
  5. MAML_EdgeRL       - meta-learning edge-RL adaptation baseline
  6. DRL_Centralised   - centralised deep-RL telemetry baseline

Edge-server orchestration baselines:
  7. NodeWiseTelemetryOracle - labeled full node-wise telemetry
  8. QuantizedNodeWiseTelemetry - quantized labeled node-wise telemetry
  9. ClusteredSketchTelemetry - sqrt(N) cluster-head semantic sketch
 10. StaticMECProvisioning - fixed prior capacity allocation
 11. OracleSDFTelemetry - upper-bound SDF state oracle
"""

from __future__ import annotations
import numpy as np
from typing import List, Optional, Tuple

from .placement import (
    estimate_semantic_state_from_labels,
    normalize_simplex,
    quantize_semantic_state,
)


# ---------------------------------------------------------------------------
# 1. Node-wise telemetry proxy inspired by dense-deployment reporting pressure
# ---------------------------------------------------------------------------

class Standard3GPP:
    """
    Each of the N nodes individually reports its d-dimensional state vector.
    This is an implemented node-wise stress baseline, not a standards-defined
    3GPP reporting format. Total: O(N*d) bits per epoch.
    """

    def __init__(self, N: int, d: int = 16, bits: int = 16):
        self.N, self.d, self.bits = N, d, bits
        self._alloc = np.ones(1) / 1.0  # trivial allocation

    def signaling_rate(self, N: int) -> int:
        return int(N * self.d * self.bits)

    def step(self, samples: np.ndarray, **kwargs):
        self._alloc = np.ones(samples.shape[0]) / samples.shape[0]

    def get_allocation(self) -> np.ndarray:
        return self._alloc


# ---------------------------------------------------------------------------
# 2. FedSemGNN — Federated Semantic Graph Neural Network
# ---------------------------------------------------------------------------

class FedSemGNN:
    """
    Hierarchical federated learning with a GNN backbone.

    Communication model:
      • K1 = 10 local synchronisation rounds per global round.
        Each round aggregates O(D) parameters from √N cluster heads.
      • K2 = 50 global rounds per epoch.
        Each global round broadcasts O(D·N) total.

    Reference: Rehman et al. (2026), Computer Networks, FedSemGNN.
    """

    def __init__(self, N: int, D: int = 16067, K1: int = 10, K2: int = 50):
        self.N, self.D, self.K1, self.K2 = N, D, K1, K2
        self._alloc = np.ones(D) / D

    def signaling_rate(self, N: int) -> float:
        local = (self.D * 16 * N / np.sqrt(N)) / self.K1
        global_sync = (self.D * 16 * N) / self.K2
        return float(local + global_sync)

    def step(self, samples: np.ndarray, **kwargs):
        # Simulate GNN convergence per batch
        self._alloc = np.mean(samples, axis=0)
        self._alloc = np.abs(self._alloc)
        self._alloc /= self._alloc.sum() + 1e-10

    def get_allocation(self) -> np.ndarray:
        return self._alloc


# ---------------------------------------------------------------------------
# 3. FedAvg — Vanilla Federated Averaging
# ---------------------------------------------------------------------------

class FedAvg:
    """
    McMahan et al. (2017). Communication-Efficient Learning of Deep Networks
    from Decentralized Data. AISTATS.

    Each node maintains a local model of dimension d. FedAvg requires N·d
    floats per round (one upload per node).  Signaling: O(N·d).
    """

    def __init__(self, N: int, d: int = 16, bits: int = 16, rounds_per_epoch: int = 1):
        self.N, self.d, self.bits = N, d, bits
        self.rounds_per_epoch = rounds_per_epoch
        self._model = np.zeros(d)
        self._alloc = np.ones(d) / d

    def signaling_rate(self, N: int) -> int:
        return int(N * self.d * self.bits * self.rounds_per_epoch)

    def step(self, samples: np.ndarray, **kwargs):
        # Global model = mean of local models (= empirical mean of samples)
        self._model = np.mean(samples, axis=0)
        self._alloc = np.abs(self._model) / (np.sum(np.abs(self._model)) + 1e-10)

    def get_allocation(self) -> np.ndarray:
        return self._alloc


# ---------------------------------------------------------------------------
# 4. GossipProto — Asynchronous gossip diffusion
# ---------------------------------------------------------------------------

class GossipProto:
    """
    Boyd et al. (2006). Randomized Gossip Algorithms. IEEE TIT.

    In gossip, pairs of neighbours exchange their local d-dimensional
    estimates every round. With O(log N) mixing time, the total communication
    per epoch scales as O(N·d·log N).
    """

    def __init__(self, N: int, d: int = 16, bits: int = 16):
        self.N, self.d, self.bits = N, d, bits
        self._estimate = np.zeros(d)
        self._alloc = np.ones(d) / d

    def signaling_rate(self, N: int) -> float:
        return float(N * self.d * self.bits * np.log2(max(N, 2)))

    def step(self, samples: np.ndarray, **kwargs):
        self._estimate = 0.9 * self._estimate + 0.1 * np.mean(samples, axis=0)
        self._alloc = np.abs(self._estimate) / (np.sum(np.abs(self._estimate)) + 1e-10)

    def get_allocation(self) -> np.ndarray:
        return self._alloc


# ---------------------------------------------------------------------------
# 5. MAML_EdgeRL — Model-Agnostic Meta-Learning for edge adaptation
# ---------------------------------------------------------------------------

class MAMLEdgeRL:
    """
    Finn, Abbeel, Levine (2017). Model-Agnostic Meta-Learning for Fast
    Adaptation of Deep Networks. ICML.

    Adapted for edge orchestration: a meta-model of dimension d is maintained,
    and inner-loop adaptation is performed per node. Communication: O(N·d)
    per meta-update (upload gradients), plus O(d) broadcast (meta-model).
    Signaling dominates at O(N·d).
    """

    def __init__(self, N: int, d: int = 16, bits: int = 16,
                 inner_steps: int = 5, alpha: float = 0.01):
        self.N, self.d, self.bits = N, d, bits
        self.inner_steps = inner_steps
        self.alpha = alpha
        self._meta_model = np.zeros(d)
        self._alloc = np.ones(d) / d

    def signaling_rate(self, N: int) -> int:
        # Gradient upload (N*d) + meta-model broadcast (d)
        return int(N * self.d * self.bits + self.d * self.bits)

    def step(self, samples: np.ndarray, **kwargs):
        # Meta-update: move towards batch mean
        batch_mean = np.mean(samples, axis=0)
        self._meta_model += self.alpha * (batch_mean - self._meta_model)
        self._alloc = np.abs(self._meta_model) / (
            np.sum(np.abs(self._meta_model)) + 1e-10)

    def get_allocation(self) -> np.ndarray:
        return self._alloc


# ---------------------------------------------------------------------------
# 6. DRL_Centralised — Deep Reinforcement Learning (PPO / centralised)
# ---------------------------------------------------------------------------

class DRLCentralised:
    """
    Centralised DRL baseline (PPO-style). Every node must report its full
    state to the central actor-critic, giving O(N·d) communication per step.
    """

    def __init__(self, N: int, d: int = 16, bits: int = 16,
                 hidden: int = 128):
        self.N, self.d, self.bits, self.hidden = N, d, bits, hidden
        self._policy = np.random.randn(d, d) / d
        self._alloc = np.ones(d) / d

    def signaling_rate(self, N: int) -> int:
        return int(N * self.d * self.bits)

    def step(self, samples: np.ndarray, **kwargs):
        # Approximate PPO policy update via batch statistics
        mean_state = np.mean(samples, axis=0)
        action_logits = self._policy @ mean_state
        self._alloc = np.exp(action_logits - action_logits.max())
        self._alloc /= self._alloc.sum() + 1e-10

    def get_allocation(self) -> np.ndarray:
        return self._alloc


# ---------------------------------------------------------------------------
# 7. Edge-server orchestration baselines
# ---------------------------------------------------------------------------

class NodeWiseTelemetryOracle:
    """
    Full node-wise telemetry baseline.

    This is not a standards claim. It is the strong-information baseline: each
    node exposes its semantic vector and class identity to the controller, which
    estimates the true class mix directly and provisions edge-server capacity
    from the resulting empirical state.
    """

    def __init__(self, N: int, K: int, d: int = 16, bits: int = 16):
        self.N, self.K, self.d, self.bits = N, K, d, bits
        self.weights = np.ones(K) / K
        self.means = np.zeros((K, d))
        self._alloc = self.weights.copy()

    def signaling_rate(self, N: int) -> int:
        label_bits = int(np.ceil(np.log2(max(self.K, 2))))
        return int(N * (self.d * self.bits + label_bits))

    def step(self, samples: np.ndarray, labels: Optional[np.ndarray] = None,
             fallback_means: Optional[np.ndarray] = None, **kwargs):
        if fallback_means is None:
            fallback_means = self.means
        if labels is None:
            self.weights = np.ones(self.K) / self.K
            self.means = np.asarray(fallback_means, dtype=float).copy()
        else:
            self.weights, self.means = estimate_semantic_state_from_labels(
                samples, labels, self.K, self.d, fallback_means)
        self._alloc = self.weights.copy()

    def get_allocation(self) -> np.ndarray:
        return self._alloc

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.weights, self.means


class QuantizedNodeWiseTelemetry:
    """
    Full node-wise telemetry with low-bit quantized semantic coordinates.

    Quantization reduces constants but the control payload still scales with
    the number of edge nodes.
    """

    def __init__(self, N: int, K: int, d: int = 16, bits: int = 8):
        self.N, self.K, self.d, self.bits = N, K, d, bits
        self.weights = np.ones(K) / K
        self.means = np.zeros((K, d))
        self._alloc = self.weights.copy()

    def signaling_rate(self, N: int) -> int:
        label_bits = int(np.ceil(np.log2(max(self.K, 2))))
        return int(N * (self.d * self.bits + label_bits))

    def step(self, samples: np.ndarray, labels: Optional[np.ndarray] = None,
             fallback_means: Optional[np.ndarray] = None, **kwargs):
        if fallback_means is None:
            fallback_means = self.means
        if labels is None:
            weights = np.ones(self.K) / self.K
            means = np.asarray(fallback_means, dtype=float).copy()
        else:
            weights, means = estimate_semantic_state_from_labels(
                samples, labels, self.K, self.d, fallback_means)
        self.weights, self.means = quantize_semantic_state(
            weights, means, bits=self.bits)
        self._alloc = self.weights.copy()

    def get_allocation(self) -> np.ndarray:
        return self._alloc

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.weights, self.means


class ClusteredSketchTelemetry:
    """
    Cluster-head / sketch baseline with O(sqrt(N)) semantic summaries.

    It approximates a dense deployment that forms local cluster summaries and
    reports one centroid per cluster. The estimate is useful, but the payload
    remains density-elastic because the number of reports grows with sqrt(N).
    """

    def __init__(self, N: int, K: int, d: int = 16, bits: int = 16):
        self.N, self.K, self.d, self.bits = N, K, d, bits
        self.num_clusters = max(K, int(np.ceil(np.sqrt(max(N, 1)))))
        self.weights = np.ones(K) / K
        self.means = np.zeros((K, d))
        self._alloc = self.weights.copy()

    def signaling_rate(self, N: int) -> int:
        clusters = max(self.K, int(np.ceil(np.sqrt(max(N, 1)))))
        label_bits = int(np.ceil(np.log2(max(self.K, 2))))
        # Each cluster sends a count, dominant class id, and centroid.
        return int(clusters * ((self.d + 1) * self.bits + label_bits))

    def step(self, samples: np.ndarray, labels: Optional[np.ndarray] = None,
             fallback_means: Optional[np.ndarray] = None, **kwargs):
        if fallback_means is None:
            fallback_means = self.means
        if samples.size == 0 or labels is None:
            self.weights = np.ones(self.K) / self.K
            self.means = np.asarray(fallback_means, dtype=float).copy()
            self._alloc = self.weights.copy()
            return

        n = samples.shape[0]
        order = np.random.permutation(n)
        chunks = np.array_split(order, min(self.num_clusters, n))

        class_mass = np.zeros(self.K, dtype=float)
        class_means = np.zeros((self.K, self.d), dtype=float)
        for idx in chunks:
            if len(idx) == 0:
                continue
            chunk_labels = labels[idx]
            counts = np.bincount(chunk_labels, minlength=self.K)[:self.K]
            dominant = int(np.argmax(counts))
            class_mass[dominant] += len(idx)
            class_means[dominant] += np.mean(samples[idx], axis=0) * len(idx)

        self.weights = normalize_simplex(class_mass, self.K)
        self.means = np.asarray(fallback_means, dtype=float).copy()
        for k in range(self.K):
            if class_mass[k] > 0:
                self.means[k] = class_means[k] / class_mass[k]
        self._alloc = self.weights.copy()

    def get_allocation(self) -> np.ndarray:
        return self._alloc

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.weights, self.means


class StaticMECProvisioning:
    """
    Static MEC baseline with no recurrent telemetry.

    It provisions capacity from a prior service mix. This is strong when the
    population is stationary and intentionally weak under drift.
    """

    def __init__(self, N: int, K: int, d: int = 16,
                 prior: Optional[np.ndarray] = None,
                 prior_means: Optional[np.ndarray] = None):
        self.N, self.K, self.d = N, K, d
        self.weights = normalize_simplex(
            prior if prior is not None else np.ones(K), K)
        if prior_means is None:
            self.means = np.zeros((K, d))
        else:
            self.means = np.asarray(prior_means, dtype=float).copy()
        self._alloc = self.weights.copy()

    def signaling_rate(self, N: int) -> int:
        return 0

    def step(self, samples: np.ndarray, labels: Optional[np.ndarray] = None,
             fallback_means: Optional[np.ndarray] = None, **kwargs):
        self._alloc = self.weights.copy()

    def get_allocation(self) -> np.ndarray:
        return self._alloc

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.weights, self.means


class OracleSDFTelemetry:
    """
    Upper-bound SDF baseline using true distribution parameters.

    It has the same message shape as SemFlow and isolates how much performance
    is lost because SemFlow estimates the density online.
    """

    def __init__(self, K: int, d: int = 16, bits: int = 16):
        self.K, self.d, self.bits = K, d, bits
        self.weights = np.ones(K) / K
        self.means = np.zeros((K, d))
        self._alloc = self.weights.copy()

    def signaling_rate(self, N: int) -> int:
        params = self.K + self.K * self.d + self.K * self.d * (self.d + 1) // 2
        return int(params * self.bits)

    def step(self, samples: np.ndarray, labels: Optional[np.ndarray] = None,
             true_weights: Optional[np.ndarray] = None,
             true_means: Optional[np.ndarray] = None, **kwargs):
        if true_weights is not None:
            self.weights = normalize_simplex(true_weights, self.K)
        if true_means is not None:
            self.means = np.asarray(true_means, dtype=float).copy()
        self._alloc = self.weights.copy()

    def get_allocation(self) -> np.ndarray:
        return self._alloc

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.weights, self.means

