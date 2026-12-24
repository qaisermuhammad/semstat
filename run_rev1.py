"""
run_rev1.py - Main experiment suite (traffic, labelled setting, drift, reward gap,
K, robustness). Writes to results_rev1/.

Protocol (differences from the v1 defaults kept in the library):
  * Simulator truth: random non-uniform class weights, random means and
    anisotropic covariances (layout='random'), instead of uniform weights and
    means at 5*e_k.
  * Controller init: k-means++ on the first observed batch (init='kmeans'),
    instead of means at 4*e_k next to the true means.
  * Drift: the class mix genuinely changes (mode='reweight'); the v1
    drift rolled a uniform weight vector, i.e. left the weights unchanged.
  * Regret: computed after Hungarian matching of components to classes.
  * Entropy weight: beta=0 by default; beta=0.05 reported as an ablation.
  * Byzantine: trimming level fixed in advance (not 0.9*rho); likelihood-
    based trimming; an in-distribution class-inflation attack.
  * Edge benchmark: causal, routing-based evaluator with no ground-truth
    alignment; node-wise baseline with the same smoothing as SemFlow;
    aggregator class-summary baseline.
  * Two-tier traffic: access ingress and backhaul reported separately.
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from semflow import SemanticDensityField, SemFlowOrchestrator, RewardModel  # noqa: E402
from semflow.alignment import aligned_regret, aligned_weights  # noqa: E402
from semflow.edge_rev import (SDFMethod, OracleSDFMethod, LabelledClassMethod,  # noqa: E402
                              StaticMethod, AggregatorCountsMethod, evaluate_pooled)
from semflow.placement import EdgeOrchestrationProfile  # noqa: E402
from semflow.two_tier import traffic_table  # noqa: E402
from semflow.revised import RevisedSemFlow  # noqa: E402

VARIANT = 'submitted'   # set by --variant; 'revised' = diag covariance + routed-share sizing

K_DEF, D_DEF = 5, 16


def make_sdf(K=K_DEF, d=D_DEF, **kw):
    return SemanticDensityField(K=K, d=d, layout='random', **kw)


def make_orch(K=K_DEF, d=D_DEF, lr=0.2, beta=0.0, **kw):
    if VARIANT == 'revised':
        return RevisedSemFlow(K=K, d=d, lr=lr, beta=beta, **kw)
    return SemFlowOrchestrator(K=K, d=d, lr=lr, beta=beta, init='kmeans',
                               fast_cov=True, **kw)


def truth(sdf):
    w, m, S = sdf._current_params()
    return w.copy(), m.copy(), S.copy()


def label_estimate(samples, labels, K):
    """Per-epoch class mix from labels (what full node-wise telemetry sees)."""
    return np.bincount(labels, minlength=K).astype(float)[:K] / len(labels)


# ---------------------------------------------------------------------------
# R1. Two-tier traffic
# ---------------------------------------------------------------------------

def exp_traffic(out, trials=None, sfx=''):
    rows = []
    for N in [100, 316, 1000, 3162, 10_000, 31_622, 100_000, 316_228, 1_000_000]:
        for regime, A in [('fixed A=10', 10),
                          ('A = ceil(N/1000)', max(1, int(np.ceil(N / 1000))))]:
            for r in traffic_table(N, A):
                r['Regime'] = regime
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'rev_traffic_two_tier.csv'), index=False)
    return df


# ---------------------------------------------------------------------------
# R2. Drift adaptation
# ---------------------------------------------------------------------------

def exp_drift(out, trials=range(10), epochs=100, M=1000, sfx=''):
    rows = []
    for trial in trials:
        for beta in [0.0, 0.05]:
            np.random.seed(1000 + trial)
            sdf = make_sdf()
            orch = make_orch(beta=beta)
            ema = None
            for t in range(epochs):
                if t == epochs // 2:
                    sdf.apply_abrupt_drift(mode='reweight')
                s, lab = sdf.sample(M)
                orch.step(s)
                w, m, _ = truth(sdf)
                le = label_estimate(s, lab, K_DEF)
                ema = le if ema is None else 0.8 * ema + 0.2 * le
                rows.append(dict(Trial=trial, Epoch=t, Beta=beta,
                                 SemFlowRegret=aligned_regret(orch.get_allocation(), orch.means, w, m),
                                 LabelEMARegret=float(np.abs(ema - w).sum()),
                                 UniformRegret=float(np.abs(1 / K_DEF - w).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'rev_drift_raw{sfx}.csv'), index=False)
    return df


# ---------------------------------------------------------------------------
# R3. Reward gap vs N (no per-N epoch or sample-cap confound)
# ---------------------------------------------------------------------------

def exp_reward_gap(out, trials=range(5), epochs=50,
                   nodes=(100, 316, 1000, 3162, 10_000, 31_622, 100_000), sfx=''):
    rows = []
    for trial in trials:
        for N in nodes:
            np.random.seed(2000 + trial)            # same truth for every N
            sdf = make_sdf()
            orch = make_orch()
            for _ in range(epochs):
                s, lab = sdf.sample(N)
                orch.step(s)
            w, m, _ = truth(sdf)
            reg = aligned_regret(orch.get_allocation(), orch.means, w, m)
            lreg = float(np.abs(label_estimate(s, lab, K_DEF) - w).sum())
            rows.append(dict(N=N, Trial=trial, SemFlowGap=0.5 * reg,
                             LabelPerEpochGap=0.5 * lreg,
                             UniformGap=0.5 * float(np.abs(1 / K_DEF - w).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'rev_reward_gap_raw{sfx}.csv'), index=False)
    return df


# ---------------------------------------------------------------------------
# R4. Byzantine
# ---------------------------------------------------------------------------

def corrupt(s, lab, rho, attack, sdf):
    n = len(s)
    nb = int(round(rho * n))
    if nb == 0:
        return s
    s = s.copy()
    idx = np.random.choice(n, nb, replace=False)
    if attack == 'outlier':                         # v1 attack
        s[idx] += np.random.randn(nb, s.shape[1]) * 20.0
    elif attack == 'inflate':                       # in-distribution
        w, m, S = truth(sdf)
        tgt = int(np.argmin(w))                     # inflate the rarest class
        s[idx] = np.random.multivariate_normal(m[tgt], S[tgt], nb)
    return s


def exp_byzantine(out, trials=range(10), epochs=50, M=1000, sfx=''):
    defences = [
        ('none', dict(robust_trimming=0.0)),
        ('norm trim, alpha=0.9*rho (submitted)', 'oracle'),
        ('norm trim, alpha=0.1', dict(robust_trimming=0.1, trim_mode='norm')),
        ('likelihood trim, alpha=0.1', dict(robust_trimming=0.1, trim_mode='likelihood')),
        ('likelihood trim, alpha=0.2', dict(robust_trimming=0.2, trim_mode='likelihood')),
    ]
    rows = []
    for trial in trials:
        for attack in ['outlier', 'inflate']:
            for rho in [0.0, 0.1, 0.2, 0.3, 0.4]:
                for dname, kw in defences:
                    np.random.seed(3000 + trial)
                    sdf = make_sdf()
                    if kw == 'oracle':
                        kw = dict(robust_trimming=min(0.9 * rho, 0.4), trim_mode='norm')
                    orch = make_orch(**kw)
                    for _ in range(epochs):
                        s, lab = sdf.sample(M)
                        orch.step(corrupt(s, lab, rho, attack, sdf))
                    w, m, _ = truth(sdf)
                    rows.append(dict(Trial=trial, Attack=attack, Rho=rho, Defence=dname,
                                     Regret=aligned_regret(orch.get_allocation(), orch.means, w, m)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'rev_byzantine_raw{sfx}.csv'), index=False)
    return df


# ---------------------------------------------------------------------------
# R5. K ablation (matched) and K mismatch
# ---------------------------------------------------------------------------

def exp_k(out, trials=range(10), epochs=100, M=1000, sfx=''):
    rows = []
    for trial in trials:
        for K_true in [2, 3, 5, 7, 10]:                   # matched model
            np.random.seed(4000 + trial)
            sdf = make_sdf(K=K_true)
            orch = make_orch(K=K_true)
            for _ in range(epochs):
                s, _ = sdf.sample(M)
                orch.step(s)
            w, m, _ = truth(sdf)
            rows.append(dict(Trial=trial, Kind='matched', K_true=K_true, K_model=K_true,
                             Regret=aligned_regret(orch.get_allocation(), orch.means, w, m),
                             SignalingBits=orch.signaling_rate(M)))
        for K_model in [2, 3, 4, 5, 7, 10]:               # mismatch, K_true = 5
            np.random.seed(4500 + trial)
            sdf = make_sdf(K=5)
            orch = make_orch(K=K_model)
            for _ in range(epochs):
                s, _ = sdf.sample(M)
                orch.step(s)
            w, m, _ = truth(sdf)
            rows.append(dict(Trial=trial, Kind='mismatch', K_true=5, K_model=K_model,
                             Regret=aligned_regret(orch.get_allocation(), orch.means, w, m),
                             SignalingBits=orch.signaling_rate(M)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'rev_k_raw{sfx}.csv'), index=False)
    return df


# ---------------------------------------------------------------------------
# R7. Edge-server orchestration (causal, routing-based)
# ---------------------------------------------------------------------------

def exp_edge(out, trials=range(5), epochs=40, nodes=(100, 1000, 10_000), lr=0.5, A=10,
             sfx='', view='service'):
    """view='service': K service pools, demand routed by service label, SemFlow
    components mapped to services via pre-deployment prototypes (main result).
    view='pooled': one pool per SemFlow component, max-posterior routing
    (kept as a diagnostic; it rewards collapsing to few large pools)."""
    prof = EdgeOrchestrationProfile()
    rows = []
    for trial in trials:
        for N in nodes:
            np.random.seed(5000 + trial)
            M = min(N, 10_000)
            sdf = make_sdf()
            w0, m0, _ = truth(sdf)
            proto = m0 if view == 'service' else None
            methods = [
                SDFMethod(make_orch(lr=lr), 'SemFlow', prototypes=proto),
                SDFMethod(make_orch(K=2 * K_DEF, lr=lr), 'SemFlow K=10', prototypes=proto),
                OracleSDFMethod(K_DEF, D_DEF, per_service=(view == 'service')),
                LabelledClassMethod(K_DEF, D_DEF, 'NodeWise (per-epoch)'),
                LabelledClassMethod(K_DEF, D_DEF, 'NodeWise8 (per-epoch)', quant_bits=8),
                LabelledClassMethod(K_DEF, D_DEF, 'NodeWise (smoothed)', smoothing=lr),
                LabelledClassMethod(K_DEF, D_DEF, f'AggregatorSummary A={A} (smoothed)',
                                    smoothing=lr, payload=('aggregator', A)),
                AggregatorCountsMethod(K_DEF, D_DEF, m0, A, smoothing=lr,
                                       name=f'AggregatorCounts A={A} (smoothed)'),
                StaticMethod(K_DEF, D_DEF, w0, m0),
            ]
            # warm-up batch so every method has a state before epoch 0
            s, lab = sdf.sample(M)
            for meth in methods:
                meth.observe(s, labels=lab, true_params=truth(sdf))
            prev = {meth.name: None for meth in methods}
            for t in range(epochs):
                if t == epochs // 2:
                    sdf.apply_abrupt_drift(mode='reweight')
                s, lab = sdf.sample(M)
                for meth in methods:
                    alloc, pm = meth.provision()
                    route = meth.route(s, lab)
                    met = evaluate_pooled(alloc, pm, route, s, N, meth.bits(N),
                                          previous_alloc=prev[meth.name], profile=prof)
                    prev[meth.name] = alloc
                    rows.append(dict(N=N, Trial=trial, Epoch=t, Method=meth.name,
                                     PostDrift=int(t >= epochs // 2), **met))
                tp = truth(sdf)
                for meth in methods:
                    meth.observe(s, labels=lab, true_params=tp)
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(out, f'rev_edge_{view}_raw{sfx}.csv'), index=False)
    return raw


EXPS = dict(edge_pooled=lambda out, **kw: exp_edge(out, view='pooled', **kw),
            traffic=exp_traffic, drift=exp_drift, reward_gap=exp_reward_gap,
            byzantine=exp_byzantine, k=exp_k, edge=exp_edge)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=list(EXPS))
    ap.add_argument('--out', default='results_rev1')
    ap.add_argument('--variant', choices=['submitted', 'revised'], default='submitted')
    ap.add_argument('--trials', type=int, nargs='*', default=None,
                    help='explicit trial ids (default: each experiment\'s full set)')
    a = ap.parse_args()
    VARIANT = a.variant
    if a.variant == 'revised' and a.out == 'results_rev1':
        a.out = os.path.join('results_rev1', 'revised_method')
    os.makedirs(a.out, exist_ok=True)
    for name in a.only:
        t0 = time.time()
        if a.trials is None:
            EXPS[name](a.out)
        else:
            sfx = '_t' + '-'.join(map(str, a.trials))
            EXPS[name](a.out, trials=a.trials, sfx=sfx)
        print(f'{name}: {time.time() - t0:.1f}s', flush=True)
