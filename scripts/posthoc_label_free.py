"""POST-HOC (not pre-registered) diagnosis of M2's poor result.

Hypothesis: SemFlow sizes pools by soft mixture weights but requests are routed
hard (max posterior); with overlapping components these shares diverge.
Checks: (a) mean |soft weight - hard routed share| per method;
(b) variant M2h = M2 but pool sizes = EMA of hard-assignment shares.
"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, ROOT)
import run_label_free as R
from semflow import SemFlowOrchestrator
from semflow.label_free import SemFlowLF, OnlineKMeansLF, evaluate_label_free
from semflow.placement import EdgeOrchestrationProfile


class SemFlowHardShares(SemFlowLF):
    def __init__(self, orch, name):
        super().__init__(orch, name); self.share = None

    def observe(self, X, labels=None):
        self.orch.step(X)
        a = np.argmax(self.orch._e_step(X), axis=1)
        s = np.bincount(a, minlength=self.orch.K) / len(a)
        self.share = s if self.share is None else (1 - R.LR) * self.share + R.LR * s

    def state(self):
        return self.share.copy(), self.orch.means.copy()


def run(args):
    scen, fam, N, seed = args
    np.random.seed(seed)
    prof = EdgeOrchestrationProfile(); M = min(N, 10_000)
    sdf = R.make_world(scen, fam)
    full = lambda: SemFlowOrchestrator(K=10, d=R.D, lr=R.LR, beta=0.0, init='kmeans', fast_cov=True)
    meths = [SemFlowLF(full(), 'M2 SemFlow full K=10'),
             SemFlowHardShares(full(), 'M2h SemFlow full K=10, hard-share sizing (post hoc)'),
             OnlineKMeansLF(10, R.D, R.LR, 'M4 Online k-means K=10')]
    X, lab = sdf.sample(M)
    for m in meths: m.observe(X, lab)
    rows = []
    for t in range(R.EPOCHS):
        if t == R.EPOCHS // 2: R.apply_change(sdf, scen)
        X, lab = sdf.sample(M)
        for m in meths:
            w, c = m.state(); r = m.route(X, lab)
            hard = np.bincount(r, minlength=len(w)) / len(r)
            met = evaluate_label_free(w, c, r, X, lab, N, *m.bits(R.A), profile=prof)
            rows.append(dict(Scenario=scen, Family=fam, N=N, Seed=seed, Epoch=t, Method=m.name,
                             SoftHardGap=0.5 * np.abs(w - hard).sum(), **met))
        for m in meths: m.observe(X, lab)
    return rows


if __name__ == '__main__':
    jobs = [(s, 'gaussian', 10000, R.SEED_BASE[s] + i) for s in ['S1', 'S2', 'S3'] for i in range(10)]
    with Pool(4) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, 'results_rev1', 'label_free_posthoc'), exist_ok=True)
    d.to_csv(os.path.join(ROOT, 'results_rev1', 'label_free_posthoc', 'posthoc_raw.csv'), index=False)
    f = d[d.Epoch >= 30].groupby(['Scenario', 'Method', 'Seed'])[['SlaViolationRate', 'SoftHardGap', 'IncompatibleRate']].mean()
    print(f.groupby(['Scenario', 'Method']).agg(['mean', 'std']).round(3).to_string())
