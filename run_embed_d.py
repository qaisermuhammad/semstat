"""Embedding dimension d and embedding quality, on the label-free benchmark
(scenario S1 emerging service, gaussian family, N=10,000, A=10, 10 seeds).

Not pre-registered; design fixed before running:
  d sweep: d in {4, 8, 16, 32} (note: with fixed mean_scale, centre separation grows
           with sqrt(d), so d also changes problem difficulty).
  noise:   isotropic encoder noise sigma in {0, 0.5, 1.0, 2.0} added to every
           embedding (true labels unchanged), d=16.
  misalign: each of the A=10 aggregators applies its own random rotation of
           angle theta in {0, 5, 15, 30} degrees to its nodes' embeddings (encoders
           not calibrated to a shared coordinate system), d=16.
Methods: revised SemFlow (hard-share sizing) full and diagonal, K=10; online
k-means K=10; labelled upper bound. Metric: final-window SLA (epochs 30-39).
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.linalg import expm
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemanticDensityField, SemFlowOrchestrator
from semflow.label_free import (evaluate_label_free, SemFlowHardShareLF, OnlineKMeansLF, LabelledLF)
from semflow.placement import EdgeOrchestrationProfile

K0, LR, A, EPOCHS, N = 5, 0.5, 10, 40, 10_000


def world(d):
    sdf = SemanticDensityField(K=K0 + 1, d=d, layout='random')
    w = np.maximum(np.random.dirichlet(np.full(K0, 2.0)), 0.03); w /= w.sum()
    sdf.weights = np.append(w, 0.0)
    return sdf


def rotations(d, theta_deg):
    Rs = []
    for _ in range(A):
        G = np.random.randn(d, d); Sk = G - G.T
        Sk /= np.linalg.norm(Sk, 2)                  # unit spectral norm
        Rs.append(expm(np.deg2rad(theta_deg) * Sk))   # max principal angle = theta
    return Rs


def run(args):
    kind, level, seed = args
    np.random.seed(seed)
    d = int(level) if kind == 'd' else 16
    sigma = level if kind == 'noise' else 0.0
    theta = level if kind == 'misalign' else 0.0
    sdf = world(d)
    Rs = rotations(d, theta) if theta > 0 else None
    agg = np.random.randint(0, A, size=N)                 # node -> aggregator
    def observe_batch():
        X, lab = sdf.sample(N)
        if sigma > 0:
            X = X + sigma * np.random.randn(*X.shape)
        if Rs is not None:
            for i in range(A):
                X[agg == i] = X[agg == i] @ Rs[i].T
        return X, lab
    o = lambda cov: SemFlowOrchestrator(K=10, d=d, lr=LR, beta=0.0, init='kmeans', fast_cov=True, cov_type=cov)
    meths = [SemFlowHardShareLF(o('full'), 'SemFlow full (revised)'),
             SemFlowHardShareLF(o('diag'), 'SemFlow diag (revised)'),
             OnlineKMeansLF(10, d, LR, 'Online k-means'),
             LabelledLF(K0 + 1, d, LR)]
    prof = EdgeOrchestrationProfile()
    X, lab = observe_batch()
    for m in meths: m.observe(X, lab)
    rows = []
    for t in range(EPOCHS):
        if t == EPOCHS // 2:
            w = sdf.weights.copy(); w[:K0] *= 0.8 / w[:K0].sum(); w[K0] = 0.2; sdf.weights = w
        X, lab = observe_batch()
        for m in meths:
            w_, c = m.state()
            met = evaluate_label_free(w_, c, m.route(X, lab), X, lab, N, *m.bits(A), profile=prof)
            rows.append(dict(Kind=kind, Level=level, Seed=seed, Epoch=t, Method=m.name, **met))
        for m in meths: m.observe(X, lab)
    return rows


if __name__ == '__main__':
    kind = sys.argv[1]
    levels = {'d': [4, 8, 16, 32], 'noise': [0.0, 0.5, 1.0, 2.0], 'misalign': [0, 5, 15, 30]}[kind]
    t0 = time.time()
    jobs = [(kind, L, 12000 + s) for L in levels for s in range(10)]
    with Pool(4) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    out = os.path.join(ROOT, 'results_rev1', 'embedding_d'); os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'emb_{kind}.csv'), index=False)
    print(kind, f'{time.time()-t0:.1f}s')
