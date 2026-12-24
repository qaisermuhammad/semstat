"""Cost of the routed-count pass: after the
broadcast of theta_{t+1}, each aggregator routes its epoch-t requests with the new
model (one E-step, argmax, bincount). Measured as in scripts/timing_compute.py."""
import os, sys, time, platform
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemanticDensityField, SemFlowOrchestrator

rows = []
for K, d in [(5, 16), (10, 32)]:
    for M in [1_000, 10_000, 100_000]:
        np.random.seed(0)
        X, _ = SemanticDensityField(K=5, d=d, layout='random').sample(M)
        m = SemFlowOrchestrator(K=K, d=d, lr=0.5, beta=0, init='kmeans', fast_cov=True, cov_type='diag')
        m.step(X); m.step(X)
        reps = 3 if M == 100_000 else 10
        t0 = time.perf_counter()
        for _ in range(reps):
            np.bincount(np.argmax(m._e_step(X), axis=1), minlength=K)
        dt = (time.perf_counter() - t0) / reps
        rows.append(dict(Method='SemFlow routed-count pass', d=d, K=K, SamplesPerEpoch=M, SecondsPerUpdate=dt))
df = pd.DataFrame(rows)
df['Machine'] = f'{platform.processor() or platform.machine()}, Python {platform.python_version()}, single process'
df.to_csv(os.path.join(ROOT, 'results_rev1', 'rev_compute_timing_routed.csv'), index=False)
print(df.pivot_table(index=['K', 'd'], columns='SamplesPerEpoch', values='SecondsPerUpdate').mul(1000).round(1).to_string())
