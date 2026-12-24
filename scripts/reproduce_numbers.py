"""Print every reported number, computed directly from the raw files in results_rev1/."""
import glob, os
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results_rev1')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print('== traffic (bits/epoch)')
t = pd.read_csv(f'{R}/rev_traffic_two_tier.csv')
print(t[t.N.isin([1000, 100000, 1000000])].pivot_table(index=['Regime', 'Method'], columns='N', values='BackhaulUp').to_string())
print(t[(t.N == 1000000) & (t.Regime == 'fixed A=10')][['Method', 'AccessIngress', 'BackhaulUp', 'BackhaulDown']].to_string())
print('== labelled setting (final window means over 5 seeds)')
a = pd.read_csv(f'{R}/rev_edge_service_raw.csv'); b = pd.read_csv(f'{R}/revised_method/rev_edge_service_raw.csv')
a = a[a.Method != 'SemFlow K=10'].replace({'Method': {'SemFlow': 'SemFlow (v1 configuration)'}})
b = b[b.Method == 'SemFlow'].replace({'Method': {'SemFlow': 'SemFlow (revised)'}})
e = pd.concat([a, b]); f = e[e.Epoch >= 30]
print(f.groupby(['N', 'Method'])[['SignalingBits', 'MeanLatencyMs', 'SlaViolationRate', 'DropRate']].mean().round(4).to_string())
print('== label-free pre-registered: decisions'); print(open(f'{R}/label_free/decisions.txt').read())
c = pd.read_csv(f'{R}/label_free/paired_comparisons.csv'); c = c[c.Family == 'gaussian']
print(c[['Scenario', 'N', 'A', 'B', 'MeanDiffSLA_AminusB', 'CI_lo', 'CI_hi']].round(3).to_string())
s = pd.read_csv(f'{R}/label_free/summary.csv')
print('N=1000 SLA'); print(s[s.N == 1000].pivot_table(index='Method', columns=['Scenario', 'Family'], values='SLA').round(3).to_string())
print('backhaul up (A=10)'); print(s.groupby('Method').BackhaulUp.mean())
print('== extension tallies'); print(pd.read_csv(f'{R}/label_free_extension/verdict_tally.csv').to_string())
x = pd.read_csv(f'{R}/label_free_extension/paired_comparisons.csv')
print(x[(x.A == 'M8') & (x.B == 'M4')][['Scenario', 'Family', 'N', 'MeanDiff', 'CI_lo', 'CI_hi', 'Verdict']].round(3).to_string())
xs = pd.read_csv(f'{R}/label_free_extension/summary.csv')
print('ext N=1000'); print(xs[xs.N == 1000].pivot_table(index='Method', columns=['Scenario', 'Family'], values='SLA').round(3).to_string())
ph = pd.read_csv(f'{R}/label_free_posthoc/posthoc_raw.csv'); phf = ph[ph.Epoch >= 30]
print('== posthoc soft-hard gap'); print(phf.groupby(['Scenario', 'Method'])[['SoftHardGap', 'SlaViolationRate']].mean().round(3).to_string())
print('== estimation (current vs v1 configuration)')
for name, base in [('current', f'{R}/revised_method'), ('v1', R)]:
    d = pd.read_csv(f'{base}/rev_drift_raw.csv')
    for beta in [0.0, 0.05]:
        dd = d[d.Beta == beta]
        print(name, 'beta', beta, 'drift t49 mean/median', dd[dd.Epoch == 49].SemFlowRegret.agg(['mean', 'median']).round(3).tolist(),
              't99', dd[dd.Epoch == 99].SemFlowRegret.agg(['mean', 'median']).round(3).tolist(),
              'stuck(>0.1) t99', int((dd[dd.Epoch == 99].SemFlowRegret > 0.1).sum()), '/', dd.Trial.nunique())
    print('   labelEMA t99', d[(d.Epoch == 99) & (d.Beta == 0)].LabelEMARegret.mean().round(4), 'uniform t99', d[(d.Epoch == 99)].UniformRegret.mean().round(3),
          'uniform t49', d[(d.Epoch == 49)].UniformRegret.mean().round(3))
    r = pd.read_csv(f'{base}/rev_reward_gap_raw.csv')
    print('   reward gap', r.groupby('N')[['SemFlowGap', 'LabelPerEpochGap', 'UniformGap']].agg(['mean', 'median']).round(4).to_string())
    k = pd.read_csv(f'{base}/rev_k_raw.csv')
    print('   K', k.groupby(['Kind', 'K_true', 'K_model']).Regret.agg(['mean', 'median']).round(3).to_string())
    bz = pd.read_csv(f'{base}/rev_byzantine_raw.csv')
    print('   byz median', bz.groupby(['Attack', 'Defence', 'Rho']).Regret.median().unstack('Rho').round(3).to_string())
print('== topology (revised)')
tp = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/topology_physical_v2/topo_*.csv')])
print(tp.groupby('Graph')[['Components', 'SpectralGap', 'DirectedEdges']].mean().round(3), (tp.groupby('Graph').Components.apply(lambda v: (v > 1).mean())))
print(tp.pivot_table(index=['Method', 'Graph'], columns='Rounds', values='MeanRegret').round(3).to_string())
print(tp.pivot_table(index=['Method', 'Graph'], columns='Rounds', values='GossipBitsPerEpoch').to_string())
print(tp[tp.Rounds == 100].pivot_table(index='Method', columns='Graph', values='Disagreement').round(3))
print('== embedding / d')
em = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/embedding_d/emb_*.csv')])
print(em[em.Epoch >= 30].groupby(['Kind', 'Level', 'Method', 'Seed']).SlaViolationRate.mean().groupby(['Kind', 'Method', 'Level']).mean().unstack('Level').round(3).to_string())
print('== compute'); ct = pd.read_csv(f'{R}/rev_compute_timing.csv')
print(ct.pivot_table(index=['Method', 'd', 'K'], columns='SamplesPerEpoch', values='SecondsPerUpdate').round(4).to_string())
print('== approximation error by family')
ae = pd.read_csv(f'{R}/rev_approx_error_raw.csv')
print(ae.groupby(['Method', 'Family']).Regret.agg(['mean', 'median']).unstack('Family').round(3).to_string())
print('== migration (MB/epoch), labelled setting, final window')
print(f.groupby(['N', 'Method']).MigrationMB.mean().round(1).to_string())
print('== routed-count timing: one-message (pre-update) minus as-evaluated (post-update)')
rt = pd.read_csv(f'{R}/routing_timing_summary.csv')
for K, g in rt.groupby('K'):
    print(f'K={K}: mean diff {g["diff"].mean():.3f}, max {g["diff"].max():.3f}, clearly higher {(g.lo > 0).sum()} of {len(g)}, clearly lower {(g.hi < 0).sum()}')
print('== routed-count pass timing')
print(pd.read_csv(f'{R}/rev_compute_timing_routed.csv').pivot_table(index=['K', 'd'], columns='SamplesPerEpoch', values='SecondsPerUpdate').mul(1000).round(1).to_string())
