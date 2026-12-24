"""Large per-aggregator
encoder misalignment, and re-alignment from shared anchor requests.

Not pre-registered; design fixed before running (2026-12-17):
  Benchmark as run_embed_d.py (scenario S1, gaussian, N=10,000, A=10, d=16,
  40 epochs, final window 30-39, 10 seeds; same seeds 12000+s).
  Misalignment: aggregator i's encoder output is R_i x, with R_i a random rotation
  of maximum principal angle theta in {0, 30, 60, 90} degrees, or a Haar-random
  orthogonal matrix ('haar').
  Alignment: m=32 anchor requests (drawn once from the initial demand) are encoded
  by every aggregator (with small encoder noise, sd 0.05) and by a reference
  encoder; each aggregator solves orthogonal Procrustes Q_i = argmin ||A_i Q - A_ref||
  once and applies Q_i to all its embeddings. No per-epoch traffic.
Methods: SemFlow (diag, routed shares) K=10; online k-means K=10; labelled bound.
usage: python run_embed_align.py <level>   (level in 0 30 60 90 haar)
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.linalg import expm
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemFlowOrchestrator
from semflow.label_free import evaluate_label_free, SemFlowHardShareLF, OnlineKMeansLF, LabelledLF
from semflow.placement import EdgeOrchestrationProfile
import run_embed_d as base

K0, LR, A, EPOCHS, N, D, M_ANCHOR = 5, 0.5, 10, 40, 10_000, 16, 32


def rotation(level):
    if level == 'haar':
        Q, R = np.linalg.qr(np.random.randn(D, D))
        return Q * np.sign(np.diag(R))
    G = np.random.randn(D, D); Sk = G - G.T; Sk /= np.linalg.norm(Sk, 2)
    return expm(np.deg2rad(float(level)) * Sk)


def run(args):
    level, align, seed = args
    np.random.seed(seed)
    sdf = base.world(D)
    Rs = [rotation(level) for _ in range(A)] if level != '0' else [np.eye(D)] * A
    agg = np.random.randint(0, A, size=N)
    Qs = [np.eye(D)] * A
    if align:
        anchors, _ = sdf.sample(M_ANCHOR)
        Qs = []
        for i in range(A):
            Ai = anchors @ Rs[i].T + 0.05 * np.random.randn(M_ANCHOR, D)
            U, _, Vt = np.linalg.svd(Ai.T @ anchors)
            Qs.append(U @ Vt)
    T = [Rs[i].T @ Qs[i] for i in range(A)]
    def batch():
        X, lab = sdf.sample(N)
        for i in range(A):
            X[agg == i] = X[agg == i] @ T[i]
        return X, lab
    o = SemFlowOrchestrator(K=10, d=D, lr=LR, beta=0.0, init='kmeans', fast_cov=True, cov_type='diag')
    meths = [SemFlowHardShareLF(o, 'SemFlow (revised)'), OnlineKMeansLF(10, D, LR, 'Online k-means'),
             LabelledLF(K0 + 1, D, LR)]
    prof = EdgeOrchestrationProfile()
    X, lab = batch()
    for m in meths: m.observe(X, lab)
    rows = []
    for t in range(EPOCHS):
        if t == EPOCHS // 2:
            w = sdf.weights.copy(); w[:K0] *= 0.8 / w[:K0].sum(); w[K0] = 0.2; sdf.weights = w
        X, lab = batch()
        for m in meths:
            w_, c = m.state()
            met = evaluate_label_free(w_, c, m.route(X, lab), X, lab, N, *m.bits(A), profile=prof)
            if t >= 30:
                rows.append(dict(Level=level, Aligned=align, Seed=seed, Epoch=t, Method=m.name,
                                 SLA=met['SlaViolationRate']))
        for m in meths: m.observe(X, lab)
    return rows


if __name__ == '__main__':
    level = sys.argv[1]
    out = os.path.join(ROOT, 'results_rev1', 'embedding_align'); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    jobs = [(level, al, 12000 + s) for al in ([False, True] if level != '0' else [False]) for s in range(10)]
    with Pool(4) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    pd.DataFrame(rows).to_csv(os.path.join(out, f'align_{level}.csv'), index=False)
    print(level, f'{time.time()-t0:.1f}s')
