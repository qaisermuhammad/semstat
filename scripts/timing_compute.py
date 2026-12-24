"""Controller compute cost: wall-clock per update on this machine."""
import os, sys, time, platform
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemanticDensityField, SemFlowOrchestrator
from semflow.label_free import OnlineKMeansLF

rows = []
for d in [8, 16, 32]:
    for K in [5, 10]:
        for M in [1_000, 10_000, 100_000]:
            np.random.seed(0)
            sdf = SemanticDensityField(K=5, d=d, layout='random')
            X, _ = sdf.sample(M)
            for name, make in [
                ('SemFlow full', lambda: SemFlowOrchestrator(K=K, d=d, lr=0.5, beta=0, init='kmeans', fast_cov=True)),
                ('SemFlow diag', lambda: SemFlowOrchestrator(K=K, d=d, lr=0.5, beta=0, init='kmeans', fast_cov=True, cov_type='diag')),
                ('Online k-means', lambda: OnlineKMeansLF(K, d, 0.5, 'km')),
            ]:
                m = make()
                (m.step if hasattr(m, 'step') else m.observe)(X)   # init (k-means++) excluded
                reps = 3 if M == 100_000 else 10
                t0 = time.perf_counter()
                for _ in range(reps):
                    (m.step if hasattr(m, 'step') else m.observe)(X)
                dt = (time.perf_counter() - t0) / reps
                rows.append(dict(Method=name, d=d, K=K, SamplesPerEpoch=M, SecondsPerUpdate=dt,
                                 MicrosecondsPerSample=1e6 * dt / M))
df = pd.DataFrame(rows)
df['Machine'] = f'{platform.processor() or platform.machine()}, Python {platform.python_version()}, single process'
out = os.path.join(ROOT, 'results_rev1', 'rev_compute_timing.csv')
df.to_csv(out, index=False)
print(df.pivot_table(index=['Method', 'd', 'K'], columns='SamplesPerEpoch', values='SecondsPerUpdate').round(4).to_string())
