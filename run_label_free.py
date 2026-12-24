"""Pre-registered label-free benchmark (PREREGISTRATION_label_free.md)."""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemanticDensityField, SemFlowOrchestrator
from semflow.label_free import (evaluate_label_free, SemFlowLF, OnlineKMeansLF,
                                FrozenClustersLF, LabelledLF, SemFlowHardShareLF)

SET = 'preregistered'   # 'extension' adds the revised method (not pre-registered)
from semflow.placement import EdgeOrchestrationProfile

K0, D, LR, A, EPOCHS = 5, 16, 0.5, 10, 40
SEED_BASE = {'S1': 7000, 'S2': 8000, 'S3': 9000}


def make_world(scen, family):
    if scen == 'S3':
        return SemanticDensityField(K=K0, d=D, layout='random', family=family)
    sdf = SemanticDensityField(K=K0 + 1, d=D, layout='random', family=family)
    w = np.random.dirichlet(np.full(K0, 2.0))
    w = np.maximum(w, 0.03); w /= w.sum()
    sdf.weights = np.append(w, 0.0)
    if scen == 'S2':
        j = int(np.argmax(w))
        sdf.means[K0] = sdf.means[j].copy()
        sdf.covs[K0] = sdf.covs[j].copy()
        sdf._split_parent = j
    return sdf


def apply_change(sdf, scen):
    if scen == 'S1':
        w = sdf.weights.copy(); w[:K0] *= 0.8 / w[:K0].sum(); w[K0] = 0.2
        sdf.weights = w
    elif scen == 'S2':
        j = sdf._split_parent
        u = np.random.randn(D); u /= np.linalg.norm(u)
        base = sdf.means[j].copy()
        sdf.means[j] = base + 1.5 * u
        sdf.means[K0] = base - 1.5 * u
        w = sdf.weights.copy(); w[K0] = w[j] / 2; w[j] = w[j] / 2
        sdf.weights = w
    else:
        sdf.apply_abrupt_drift(mode='reweight')


def make_methods(K_services):
    o = lambda K, cov: SemFlowOrchestrator(K=K, d=D, lr=LR, beta=0.0, init='kmeans',
                                            fast_cov=True, cov_type=cov)
    if SET == 'extension':
        # Added 2026-12-17 after the pre-registered run (see amendments). Separate
        # realisation: same seeds, but method RNG use differs, so compare only
        # within this run.
        return [
            SemFlowLF(o(10, 'full'), 'M2 SemFlow full K=10'),
            SemFlowLF(o(10, 'diag'), 'M3 SemFlow diag K=10'),
            OnlineKMeansLF(10, D, LR, 'M4 Online k-means K=10'),
            FrozenClustersLF(10, D, LR, 'M5 Frozen clusters K=10'),
            SemFlowHardShareLF(o(10, 'diag'), 'M8 SemFlow revised (diag, routed shares) K=10'),
            SemFlowHardShareLF(o(10, 'full'), 'M9 SemFlow full, routed shares K=10'),
            SemFlowHardShareLF(o(5, 'diag'), 'M10 SemFlow revised (diag, routed shares) K=5'),
            LabelledLF(K_services, D, LR),
        ]
    return [
        SemFlowLF(o(5, 'full'), 'M1 SemFlow full K=5'),
        SemFlowLF(o(10, 'full'), 'M2 SemFlow full K=10'),
        SemFlowLF(o(10, 'diag'), 'M3 SemFlow diag K=10'),
        OnlineKMeansLF(10, D, LR, 'M4 Online k-means K=10'),
        FrozenClustersLF(10, D, LR, 'M5 Frozen clusters K=10'),
        FrozenClustersLF(10, D, LR, 'M6 Static', adapt_weights=False),
        LabelledLF(K_services, D, LR),
    ]


def run_one(args):
    scen, family, N, seed = args
    np.random.seed(seed)
    prof = EdgeOrchestrationProfile()
    M = min(N, 10_000)
    sdf = make_world(scen, family)
    methods = make_methods(sdf.K)
    X, lab = sdf.sample(M)                       # warm-up / init batch
    for m in methods:
        m.observe(X, lab)
    prev = {m.name: None for m in methods}
    rows = []
    for t in range(EPOCHS):
        if t == EPOCHS // 2:
            apply_change(sdf, scen)
        X, lab = sdf.sample(M)
        for m in methods:
            w, c = m.state()
            up, down = m.bits(A)
            met = evaluate_label_free(w, c, m.route(X, lab), X, lab, N, up, down,
                                      previous_alloc=prev[m.name], profile=prof)
            prev[m.name] = w
            rows.append(dict(Scenario=scen, Family=family, N=N, Seed=seed, Epoch=t,
                             Method=m.name, **met))
        for m in methods:
            m.observe(X, lab)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scen', nargs='+', default=['S1', 'S2', 'S3'])
    ap.add_argument('--family', nargs='+', default=['gaussian', 'student_t', 'skew', 'submodes'])
    ap.add_argument('--N', type=int, nargs='+', default=[1000, 10000])
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--out', default=None)
    ap.add_argument('--set', choices=['preregistered', 'extension'], default='preregistered')
    a = ap.parse_args()
    SET = a.set
    if a.out is None:
        a.out = ('results_rev1/label_free' if a.set == 'preregistered'
                 else 'results_rev1/label_free_extension')
    os.makedirs(a.out, exist_ok=True)
    for scen in a.scen:
        for fam in a.family:
            for N in a.N:
                t0 = time.time()
                jobs = [(scen, fam, N, SEED_BASE[scen] + s) for s in range(a.seeds)]
                with Pool(a.procs) as p:
                    rows = [r for rr in p.map(run_one, jobs) for r in rr]
                pd.DataFrame(rows).to_csv(os.path.join(a.out, f'lf_{scen}_{fam}_N{N}.csv'), index=False)
                print(f'{scen} {fam} N={N}: {time.time()-t0:.1f}s', flush=True)
