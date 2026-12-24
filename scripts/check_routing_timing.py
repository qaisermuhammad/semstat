"""Routing-count timing check.

SemFlow (M8, label_free.SemFlowHardShareLF) sizes pools by the
smoothed routed share of the epoch-t requests, computed with the model AFTER
the epoch-t update. In a one-message protocol the aggregator would instead
count the routing it actually performed with the broadcast (pre-update) model.
This script runs both on identical data (same world, same seeds as the
label-free benchmark) and reports the paired difference in final-window SLA
violation rate.  Not pre-registered; a robustness check of an implementation
detail.

usage: python scripts/check_routing_timing.py --scen S1 --N 1000 [--K 10]
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, ROOT)
import run_label_free as rl
from semflow import SemFlowOrchestrator
from semflow.label_free import evaluate_label_free, SemFlowHardShareLF
from semflow.placement import EdgeOrchestrationProfile


class PreUpdateShareLF(SemFlowHardShareLF):
    """Routed counts from the broadcast (pre-update) model: one message per epoch."""
    def observe(self, X, labels=None):
        if self.share is not None or self.orch._initialised:
            a = np.argmax(self.orch._e_step(X), axis=1)
            s = np.bincount(a, minlength=self.orch.K) / len(a)
            self.orch.step(X)
        else:                                   # first batch: initialise, then count
            self.orch.step(X)
            a = np.argmax(self.orch._e_step(X), axis=1)
            s = np.bincount(a, minlength=self.orch.K) / len(a)
        self.share = s if self.share is None else (1 - self.lr) * self.share + self.lr * s


def run_one(args):
    scen, fam, N, seed, K = args
    np.random.seed(seed)
    prof = EdgeOrchestrationProfile()
    M = min(N, 10_000)
    sdf = rl.make_world(scen, fam)
    o = lambda: SemFlowOrchestrator(K=K, d=rl.D, lr=rl.LR, beta=0.0, init='kmeans',
                                     fast_cov=True, cov_type='diag')
    o1 = o(); st = np.random.get_state(); o2 = o()
    methods = [SemFlowHardShareLF(o1, 'post-update (as evaluated)'),
               PreUpdateShareLF(o2, 'pre-update (one message)')]
    X, lab = sdf.sample(M)
    rs = np.random.get_state()
    np.random.set_state(st); methods[0].observe(X, lab)   # identical k-means++ draws
    np.random.set_state(st); methods[1].observe(X, lab)
    np.random.set_state(rs)
    prev = {m.name: None for m in methods}; rows = []
    for t in range(rl.EPOCHS):
        if t == rl.EPOCHS // 2:
            rl.apply_change(sdf, scen)
        X, lab = sdf.sample(M)
        for m in methods:
            w, c = m.state(); up, down = m.bits(rl.A)
            met = evaluate_label_free(w, c, m.route(X, lab), X, lab, N, up, down,
                                      previous_alloc=prev[m.name], profile=prof)
            prev[m.name] = w
            if t >= 30:
                rows.append(dict(Scenario=scen, Family=fam, N=N, Seed=seed, K=K,
                                 Epoch=t, Method=m.name, SLA=met['SlaViolationRate']))
        for m in methods:
            m.observe(X, lab)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scen', nargs='+', default=['S1', 'S2', 'S3'])
    ap.add_argument('--family', nargs='+', default=['gaussian', 'student_t', 'skew', 'submodes'])
    ap.add_argument('--N', type=int, nargs='+', default=[1000])
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--seeds', type=int, default=10)
    a = ap.parse_args()
    out = os.path.join(ROOT, 'results_rev1', 'routing_timing')
    os.makedirs(out, exist_ok=True)
    for scen in a.scen:
        for fam in a.family:
            for N in a.N:
                f = os.path.join(out, f'rt_{scen}_{fam}_N{N}_K{a.K}.csv')
                if os.path.exists(f):
                    continue
                jobs = [(scen, fam, N, rl.SEED_BASE[scen] + s, a.K) for s in range(a.seeds)]
                with Pool(4) as p:
                    rows = [r for rr in p.map(run_one, jobs) for r in rr]
                pd.DataFrame(rows).to_csv(f, index=False)
                print('wrote', f, flush=True)
