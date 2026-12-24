"""Tests for alignment, the two-tier model and the causal edge evaluator."""
import copy
import os
import sys

import numpy as np

sys.path.append(os.path.abspath('src'))

from semflow import SemanticDensityField, SemFlowOrchestrator  # noqa: E402
from semflow.alignment import aligned_regret, aligned_weights  # noqa: E402
from semflow.two_tier import distributed_step, traffic_table  # noqa: E402
from semflow.edge_rev import evaluate_pooled, sdf_scalars  # noqa: E402


def test_aligned_regret_is_permutation_invariant():
    m = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    w = np.array([0.2, 0.3, 0.5])
    perm = [2, 0, 1]
    assert aligned_regret(w[perm], m[perm], w, m) < 1e-12


def test_extra_components_fold_onto_nearest_class():
    true_m = np.array([[0.0, 0.0], [10.0, 0.0]])
    est_m = np.array([[0.1, 0.0], [10.0, 0.1], [9.8, 0.0]])
    est_w = np.array([0.5, 0.3, 0.2])
    assert np.allclose(aligned_weights(est_w, est_m, true_m), [0.5, 0.5])


def test_distributed_em_equals_centralised():
    np.random.seed(7)
    sdf = SemanticDensityField(K=4, d=6, layout='random')
    a = SemFlowOrchestrator(K=4, d=6, lr=0.3, beta=0.05, init='kmeans', fast_cov=True)
    s, _ = sdf.sample(800)
    a.step(s)
    b = copy.deepcopy(a)
    for _ in range(5):
        s, _ = sdf.sample(800)
        a.step(s)
        distributed_step(b, np.array_split(s, 5))
    assert np.allclose(a.weights, b.weights, atol=1e-10)
    assert np.allclose(a.means, b.means, atol=1e-10)
    assert np.allclose(a.covs, b.covs, atol=1e-10)


def test_two_tier_semflow_backhaul_scales_with_aggregators_not_nodes():
    rows = {r['Method']: r for r in traffic_table(N=10**6, A=10)}
    sf = rows['SemFlow two-tier (distributed EM)']
    assert sf['BackhaulUp'] == 10 * sdf_scalars(5, 16) * 16
    assert sf['AccessIngress'] == 10**6 * 16 * 16


def test_legacy_defaults_unchanged():
    o = SemFlowOrchestrator()
    assert o.init == 'legacy' and o.trim_mode == 'norm' and not o.fast_cov
    assert np.allclose(o.means, np.eye(5, 16) * 4.0)
    sdf = SemanticDensityField()
    assert np.allclose(sdf.weights, 0.2) and np.allclose(sdf.means, np.eye(5, 16) * 5.0)


def test_pooled_evaluator_perfect_allocation():
    samples = np.zeros((100, 2))
    route = np.array([0] * 30 + [1] * 70)
    met = evaluate_pooled(np.array([0.3, 0.7]), np.zeros((2, 2)), route, samples,
                          N=1000, signaling_bits=0)
    assert met['DropRate'] == 0.0
    assert abs(met['MeanLatencyMs'] - (10.0 + 4.0 * (1 / 1.15) / (1 - 1 / 1.15))) < 1e-9
