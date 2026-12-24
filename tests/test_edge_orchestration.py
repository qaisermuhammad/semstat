import os
import sys

import numpy as np

sys.path.append(os.path.abspath('src'))

from semflow import (  # noqa: E402
    ClusteredSketchTelemetry,
    EdgeOrchestrationProfile,
    NodeWiseTelemetryOracle,
    OracleSDFTelemetry,
    SemFlowOrchestrator,
    evaluate_edge_orchestration,
)


def test_edge_orchestration_metrics_are_finite():
    true_weights = np.array([0.7, 0.3])
    true_means = np.array([[0.0, 0.0], [3.0, 0.0]])
    allocation = np.array([0.6, 0.4])

    metrics = evaluate_edge_orchestration(
        allocation=allocation,
        estimated_means=true_means,
        true_weights=true_weights,
        true_means=true_means,
        N=1000,
        signaling_bits=12240,
        profile=EdgeOrchestrationProfile(),
    )

    assert metrics["MeanLatencyMs"] > 0
    assert 0 <= metrics["SlaViolationRate"] <= 1
    assert 0 <= metrics["DropRate"] <= 1
    assert metrics["ActiveServers"] > 0
    assert 0 <= metrics["JainFairness"] <= 1


def test_edge_baseline_signaling_scaling_classes():
    N = 10_000
    K = 5
    d = 16

    semflow = SemFlowOrchestrator(K=K, d=d)
    oracle_sdf = OracleSDFTelemetry(K=K, d=d)
    nodewise = NodeWiseTelemetryOracle(N=N, K=K, d=d)
    sketch = ClusteredSketchTelemetry(N=N, K=K, d=d)

    assert semflow.signaling_rate(N) == oracle_sdf.signaling_rate(N)
    assert sketch.signaling_rate(N) > semflow.signaling_rate(N)
    assert nodewise.signaling_rate(N) > sketch.signaling_rate(N)


def test_nodewise_oracle_recovers_labelled_mix():
    samples = np.array([
        [0.0, 0.0],
        [0.1, 0.0],
        [3.0, 0.0],
        [3.2, 0.1],
    ])
    labels = np.array([0, 0, 1, 1])
    baseline = NodeWiseTelemetryOracle(N=4, K=2, d=2)

    baseline.step(samples, labels=labels, fallback_means=np.zeros((2, 2)))
    weights, means = baseline.get_state()

    assert np.allclose(weights, [0.5, 0.5])
    assert means.shape == (2, 2)
    assert means[1, 0] > means[0, 0]


def test_edge_metrics_are_invariant_to_component_permutation():
    true_weights = np.array([0.7, 0.3])
    true_means = np.array([[0.0, 0.0], [5.0, 0.0]])
    permuted_weights = np.array([0.3, 0.7])
    permuted_means = np.array([[5.0, 0.0], [0.0, 0.0]])

    direct = evaluate_edge_orchestration(
        allocation=true_weights,
        estimated_means=true_means,
        true_weights=true_weights,
        true_means=true_means,
        N=1000,
        signaling_bits=1,
    )
    permuted = evaluate_edge_orchestration(
        allocation=permuted_weights,
        estimated_means=permuted_means,
        true_weights=true_weights,
        true_means=true_means,
        N=1000,
        signaling_bits=1,
    )

    assert np.isclose(permuted["PlacementError"], direct["PlacementError"])
    assert np.isclose(permuted["MeanLatencyMs"], direct["MeanLatencyMs"])
