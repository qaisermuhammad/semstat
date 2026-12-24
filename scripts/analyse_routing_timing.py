"""Paired comparison for scripts/check_routing_timing.py (final window 30-39)."""
import glob, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, 'results_rev1/routing_timing/*.csv')))
s = d.groupby(['Scenario', 'Family', 'N', 'K', 'Seed', 'Method']).SLA.mean().unstack('Method')
s['diff'] = s['pre-update (one message)'] - s['post-update (as evaluated)']
rng = np.random.default_rng(0)
rows = []
for key, g in s.groupby(level=['Scenario', 'Family', 'N', 'K']):
    x = g['diff'].values
    bs = rng.choice(x, (10000, len(x))).mean(1)
    rows.append(dict(zip(['Scenario', 'Family', 'N', 'K'], key), post=g['post-update (as evaluated)'].mean(),
                     pre=g['pre-update (one message)'].mean(), diff=x.mean(),
                     lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
r = pd.DataFrame(rows)
r['clear'] = np.where(r.lo > 0, 'pre worse', np.where(r.hi < 0, 'pre better', '-'))
r.to_csv(os.path.join(ROOT, 'results_rev1/routing_timing_summary.csv'), index=False)
pd.set_option('display.width', 200)
print(r.round(4).to_string(index=False))
print('\nmax |diff| =', round(r['diff'].abs().max(), 4), '; cells clearly different:', (r.clear != '-').sum(), 'of', len(r))
print(r.groupby('K')['diff'].agg(['mean', lambda v: v.abs().max()]).round(4))
