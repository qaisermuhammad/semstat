"""Approximation error by within-service distribution.

Not pre-registered; design fixed before running. Static service mix (5 services,
uneven weights), N = 1,000 requests per epoch, 50 epochs, 10 seeds, step 0.2.
Metric: L1 distance between estimated and true service shares after matching
components to services (extra components fold onto their nearest service).
Methods: revised SemFlow (diag, routed shares) K=10 and K=5; online k-means K=10.
"""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemanticDensityField
from semflow.revised import RevisedSemFlow
from semflow.alignment import aligned_weights
from semflow.label_free import OnlineKMeansLF

FAMS = ['gaussian', 'student_t', 'skew', 'submodes']


def run(args):
    fam, seed = args
    np.random.seed(seed)
    sdf = SemanticDensityField(K=5, d=16, layout='random', family=fam)
    meths = {'SemFlow (revised), K=10': RevisedSemFlow(K=10, d=16, lr=0.2),
             'SemFlow (revised), K=5': RevisedSemFlow(K=5, d=16, lr=0.2),
             'Online k-means, K=10': OnlineKMeansLF(10, 16, 0.2, 'km')}
    for _ in range(50):
        X, _ = sdf.sample(1000)
        for m in meths.values():
            (m.step if hasattr(m, 'step') else m.observe)(X)
    w, mu, _ = sdf._current_params()
    rows = []
    for name, m in meths.items():
        if hasattr(m, 'step'):
            est_w, est_m = m.get_allocation(), m.means
        else:
            est_w, est_m = m.state()
        rows.append(dict(Family=fam, Seed=seed, Method=name,
                         Regret=float(np.abs(aligned_weights(est_w, est_m, mu) - w).sum())))
    return rows


if __name__ == '__main__':
    jobs = [(f, 13000 + s) for f in FAMS for s in range(10)]
    with Pool(4) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, 'results_rev1'), exist_ok=True)
    d.to_csv(os.path.join(ROOT, 'results_rev1', 'rev_approx_error_raw.csv'), index=False)
    print(d.groupby(['Method', 'Family']).Regret.agg(['mean', 'median']).unstack('Family').round(3).to_string())
