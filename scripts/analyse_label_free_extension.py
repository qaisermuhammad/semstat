"""Exploratory analysis of the post-registration extension run (revised SemFlow)."""
import glob, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, 'results_rev1', 'label_free_extension')
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(IN, 'lf_*.csv')))])
fin = d[d.Epoch >= 30]
ps = fin.groupby(['Scenario', 'Family', 'N', 'Method', 'Seed']).agg(
    SLA=('SlaViolationRate', 'mean'), Latency=('MeanLatencyMs', 'mean'),
    Drop=('DropRate', 'mean'), Up=('BackhaulUpBits', 'mean'), Down=('BackhaulDownBits', 'mean')).reset_index()
summ = ps.groupby(['Scenario', 'Family', 'N', 'Method']).agg(
    SLA=('SLA', 'mean'), SLA_sd=('SLA', 'std'), Latency=('Latency', 'mean'),
    Drop=('Drop', 'mean'), BackhaulUp=('Up', 'mean'), BackhaulDown=('Down', 'mean')).reset_index()
summ.to_csv(os.path.join(IN, 'summary.csv'), index=False)
rng = np.random.default_rng(54321)
M = {k: v for k, v in [
    ('M2', 'M2 SemFlow full K=10'), ('M3', 'M3 SemFlow diag K=10'), ('M4', 'M4 Online k-means K=10'),
    ('M5', 'M5 Frozen clusters K=10'), ('M8', 'M8 SemFlow revised (diag, routed shares) K=10'),
    ('M9', 'M9 SemFlow full, routed shares K=10'), ('M10', 'M10 SemFlow revised (diag, routed shares) K=5')]}
rows = []
for (scen, fam, N), g in ps.groupby(['Scenario', 'Family', 'N']):
    for a, b in [('M8', 'M4'), ('M8', 'M2'), ('M8', 'M3'), ('M8', 'M5'), ('M9', 'M8'), ('M10', 'M8')]:
        x = g[g.Method == M[a]].sort_values('Seed').SLA.values
        y = g[g.Method == M[b]].sort_values('Seed').SLA.values
        diff = x - y
        boots = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(dict(Scenario=scen, Family=fam, N=N, A=a, B=b, MeanDiff=diff.mean(), CI_lo=lo, CI_hi=hi,
                         Verdict='A better' if hi < 0 else ('B better' if lo > 0 else 'no clear difference')))
c = pd.DataFrame(rows)
c.to_csv(os.path.join(IN, 'paired_comparisons.csv'), index=False)
tally = c.groupby(['A', 'B', 'N', 'Verdict']).size().unstack('Verdict', fill_value=0)
tally.to_csv(os.path.join(IN, 'verdict_tally.csv'))
print(tally.to_string())
