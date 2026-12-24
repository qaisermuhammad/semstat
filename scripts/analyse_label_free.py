"""Analysis of the pre-registered label-free benchmark (decision rules D1-D3)."""
import glob, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, 'results_rev1', 'label_free')
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(IN, 'lf_*.csv')))])
fin = d[d.Epoch >= 30]
per_seed = fin.groupby(['Scenario', 'Family', 'N', 'Method', 'Seed']).agg(
    SLA=('SlaViolationRate', 'mean'), Latency=('MeanLatencyMs', 'mean'),
    Drop=('DropRate', 'mean'), Incompat=('IncompatibleRate', 'mean'),
    Up=('BackhaulUpBits', 'mean'), Down=('BackhaulDownBits', 'mean')).reset_index()
per_seed.to_csv(os.path.join(IN, 'summary_per_seed.csv'), index=False)

# recovery epochs
post = d[d.Epoch >= 20].sort_values('Epoch')
rec = []
for key, g in post.groupby(['Scenario', 'Family', 'N', 'Method', 'Seed']):
    ok = g[(g.SlaViolationRate <= 0.05) & (g.MeanLatencyMs <= 50)]
    rec.append((*key, int(ok.Epoch.iloc[0] - 20) if len(ok) else 20))
rec = pd.DataFrame(rec, columns=['Scenario', 'Family', 'N', 'Method', 'Seed', 'RecoveryEpochs'])
per_seed = per_seed.merge(rec)

summ = per_seed.groupby(['Scenario', 'Family', 'N', 'Method']).agg(
    SLA=('SLA', 'mean'), SLA_sd=('SLA', 'std'), Latency=('Latency', 'mean'),
    Drop=('Drop', 'mean'), Incompat=('Incompat', 'mean'),
    Recovery=('RecoveryEpochs', 'mean'), BackhaulUp=('Up', 'mean'),
    BackhaulDown=('Down', 'mean')).reset_index()
summ.to_csv(os.path.join(IN, 'summary.csv'), index=False)

rng = np.random.default_rng(12345)


def paired_ci(a, b, B=10_000):
    diff = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(diff), size=(B, len(diff)))
    boots = diff[idx].mean(axis=1)
    return diff.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def compare(scen, fam, N, m_a, m_b):
    x = per_seed[(per_seed.Scenario == scen) & (per_seed.Family == fam) & (per_seed.N == N)]
    a = x[x.Method == m_a].sort_values('Seed').SLA.values
    b = x[x.Method == m_b].sort_values('Seed').SLA.values
    return paired_ci(a, b)


rows = []
for scen in ['S1', 'S2', 'S3']:
    for fam in ['gaussian', 'student_t', 'skew', 'submodes']:
        for N in [1000, 10000]:
            for a, b in [('M2 SemFlow full K=10', 'M3 SemFlow diag K=10'),
                         ('M2 SemFlow full K=10', 'M4 Online k-means K=10'),
                         ('M2 SemFlow full K=10', 'M5 Frozen clusters K=10'),
                         ('M4 Online k-means K=10', 'M5 Frozen clusters K=10'),
                         ('M1 SemFlow full K=5', 'M2 SemFlow full K=10')]:
                mean, lo, hi = compare(scen, fam, N, a, b)
                rows.append(dict(Scenario=scen, Family=fam, N=N, A=a, B=b,
                                 MeanDiffSLA_AminusB=mean, CI_lo=lo, CI_hi=hi,
                                 A_better_sig=hi < 0, B_better_sig=lo > 0))
cmp = pd.DataFrame(rows)
cmp.to_csv(os.path.join(IN, 'paired_comparisons.csv'), index=False)

# D1 / D2
def verdict_D1(N):
    wins = 0
    for scen in ['S1', 'S2', 'S3']:
        c = cmp[(cmp.Scenario == scen) & (cmp.Family == 'gaussian') & (cmp.N == N) &
                (cmp.A == 'M2 SemFlow full K=10')]
        beats3 = bool(c[c.B == 'M3 SemFlow diag K=10'].A_better_sig.iloc[0])
        beats4 = bool(c[c.B == 'M4 Online k-means K=10'].A_better_sig.iloc[0])
        wins += beats3 and beats4
    return wins


def verdict_D2(N):
    out = []
    for scen in ['S1', 'S2']:
        c = cmp[(cmp.Scenario == scen) & (cmp.Family == 'gaussian') & (cmp.N == N) &
                (cmp.B == 'M5 Frozen clusters K=10')]
        out.append(bool(c.A_better_sig.any()))
    return all(out)


with open(os.path.join(IN, 'decisions.txt'), 'w') as f:
    for N in [1000, 10000]:
        f.write(f'N={N}: D1 scenarios where full-cov SemFlow beats diag AND k-means: '
                f'{verdict_D1(N)} of 3 (needs >=2)\n')
        f.write(f'N={N}: D2 online adaptation beats frozen clusters in S1 and S2: {verdict_D2(N)}\n')
    f.write(f"D1 supported (both N): {verdict_D1(1000) >= 2 and verdict_D1(10000) >= 2}\n")
    f.write(f"D2 supported (both N): {verdict_D2(1000) and verdict_D2(10000)}\n")
print(open(os.path.join(IN, 'decisions.txt')).read())
