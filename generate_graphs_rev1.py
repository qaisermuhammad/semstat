"""
generate_graphs_rev1.py - Result figures.

Reads only results_rev1/ and writes vector PDFs to figures_rev1/. Every figure
is drawn at a 6.5 in text width with text no smaller than 7 pt.
Run:  python generate_graphs_rev1.py [--check]   (--check also writes PNG
previews to figures_rev1/_check/ for visual inspection)
"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results_rev1')
OUT = os.path.join(ROOT, 'figures_rev1')
CHK = os.path.join(OUT, '_check')
CHECK = '--check' in sys.argv
os.makedirs(OUT, exist_ok=True)
if CHECK:
    os.makedirs(CHK, exist_ok=True)

W = 6.9   # full text width of the two-column layout (figure*)
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
    'axes.titleweight': 'regular', 'legend.frameon': False, 'xtick.direction': 'out',
    'ytick.direction': 'out', 'axes.linewidth': 0.8, 'lines.linewidth': 1.4,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
GREY = '#6B6B6B'

# One colour and marker per method, used in every figure (rule: same entity, same colour).
STY = {
    'SemFlow':                dict(c='#0B5FA5', m='o', ls='-',  lw=2.0),
    'SemFlow, full cov., routed shares': dict(c='#5E8FC2', m='D', ls='--', lw=1.3),
    'SemFlow, full cov., weights':             dict(c='#6F8FB8', m='v', ls=':',  lw=1.3),
    'Online k-means':                   dict(c='#C76B00', m='s', ls='-',  lw=1.4),
    'Frozen clusters':                  dict(c='#8C8C8C', m='^', ls='-.', lw=1.2),
    'Labelled bound':                   dict(c='#222222', m='*', ls='-',  lw=1.2),
    'Node-wise, per epoch':             dict(c='#7B4FA0', m='P', ls='-',  lw=1.2),
    'Node-wise, smoothed':              dict(c='#9466B8', m='X', ls='-',  lw=1.2),
    'Aggregator counts':                dict(c='#2E7D4F', m='h', ls='-',  lw=1.4),
    'Oracle SDF':                       dict(c='#222222', m='*', ls='-',  lw=1.2),
    'Static provisioning':              dict(c='#858585', m='x', ls='-',  lw=1.2),
}


sys.path.insert(0, os.path.join(ROOT, 'scripts'))
ISSUES = {}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    if CHECK:
        from figure_overlap_check import check
        ISSUES[name] = check(fig, name)
        fig.savefig(os.path.join(CHK, name + '.png'), dpi=200)
    plt.close(fig)


def spread_labels(ax, items, min_gap_pt=9.0, dx_factor=1.35, logy=True, fontsize=7):
    """Direct labels at the right end of each series, pushed apart vertically so that
    no two overlap; a thin leader joins a moved label to its series' last point.
    items: list of (x_end, y_end, text, colour)."""
    fig = ax.figure
    fig.canvas.draw()
    to_disp = ax.transData.transform
    from_disp = ax.transData.inverted().transform
    pts = [(to_disp((x, y))[1], x, y, t, c) for x, y, t, c in items]
    pts.sort()
    gap = min_gap_pt * fig.dpi / 72.0
    ys = []
    for k, p in enumerate(pts):
        y = p[0]
        if ys and y - ys[-1] < gap:
            y = ys[-1] + gap
        ys.append(y)
    # re-centre the block if pushing moved it upward overall
    shift = (sum(p[0] for p in pts) - sum(ys)) / max(len(ys), 1)
    ys = [y + min(shift, 0) for y in ys]
    for (y0, x, y, t, c), yd in zip(pts, ys):
        xd = to_disp((x * dx_factor if logy else x, y))[0]
        xl, yl = from_disp((xd, yd))
        ax.text(xl, yl, t, color=c, fontsize=fontsize, va='center', ha='left')
        if abs(yd - y0) > 2:
            xa, ya = from_disp((to_disp((x, y))[0] + 3, y0))
            ax.plot([xa, xl / 1.04], [ya, yl], color=c, lw=0.5, alpha=0.7)


def letter(ax, s, dx=-0.16, dy=1.07):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def log_ticks(ax, axis='x'):
    from matplotlib.ticker import FuncFormatter
    def f(v, _):
        for suf, k in (('G', 1e9), ('M', 1e6), ('k', 1e3)):
            if v >= k:
                return f'{v / k:g}{suf}'
        return f'{v:g}'
    (ax.xaxis if axis == 'x' else ax.yaxis).set_major_formatter(FuncFormatter(f))


# ---------------------------------------------------------------- Fig. traffic
def fig_traffic():
    t = pd.read_csv(os.path.join(RES, 'rev_traffic_two_tier.csv'))
    names = {
        'NodeWise (forward raw reports)': 'Node-wise, per epoch',
        'SemFlow two-tier (distributed EM)': 'SemFlow, full cov., weights',
        'SemFlow revised two-tier (diag, routed shares)': 'SemFlow',
        'Online k-means two-tier': 'Online k-means',
        'AggregatorClassCounts (counts only)': 'Aggregator counts',
    }
    short = {'Node-wise, per epoch': 'node-wise reports', 'SemFlow, full cov., weights': 'SemFlow, full cov.',
             'SemFlow': 'SemFlow', 'Online k-means': 'online k-means',
             'Aggregator counts': 'aggregator counts'}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
    for ax, regime, title, lt in zip(axes, ['fixed A=10', 'A = ceil(N/1000)'],
                                     ['Fixed 10 aggregators', 'One aggregator per 1,000 nodes'], 'ab'):
        x = t[t.Regime == regime]
        ax.plot([80, 1e6], [1e7, 1e7], color=GREY, lw=0.8, ls=':')
        ax.text(120, 1.35e7, '10 Mbit budget', fontsize=7, color=GREY, va='bottom', ha='left')
        items = []
        for raw, nm in names.items():
            r = x[x.Method == raw].sort_values('N')
            s = STY[nm]
            ax.plot(r.N, r.BackhaulUp, color=s['c'], ls=s['ls'], lw=s['lw'], marker=s['m'], ms=3.5)
            items.append((r.N.iloc[-1], r.BackhaulUp.iloc[-1], short[nm], s['c']))
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(80, 1e6 * 40); ax.set_ylim(30, 1e10)
        spread_labels(ax, items, min_gap_pt=11.5)
        log_ticks(ax, 'x'); log_ticks(ax, 'y')
        ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
        ax.set_xlabel('Edge nodes, N'); ax.set_title(title); letter(ax, lt)
    axes[0].set_ylabel('Aggregator \u2192 orchestrator\nbits per epoch')
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig_traffic_two_tier')


# ---------------------------------------------------------------- Fig. labelled setting
def fig_labelled():
    a = pd.read_csv(os.path.join(RES, 'rev_edge_service_raw.csv'))
    b = pd.read_csv(os.path.join(RES, 'revised_method', 'rev_edge_service_raw.csv'))
    a = a[a.Method != 'SemFlow K=10']; b = b[b.Method == 'SemFlow']
    a = a.replace({'Method': {'SemFlow': 'SemFlow, full cov., weights'}})
    b = b.replace({'Method': {'SemFlow': 'SemFlow'}})
    d = pd.concat([a, b])
    d = d.replace({'Method': {'NodeWise (per-epoch)': 'Node-wise, per epoch', 'NodeWise (smoothed)': 'Node-wise, smoothed',
                              'AggregatorCounts A=10 (smoothed)': 'Aggregator counts', 'OracleSDF': 'Oracle SDF',
                              'StaticMEC': 'Static provisioning'}})
    order = ['Oracle SDF', 'Node-wise, per epoch', 'Node-wise, smoothed', 'Aggregator counts',
             'SemFlow', 'SemFlow, full cov., weights', 'Static provisioning']
    d = d[d.Method.isin(order)]
    ps = d[d.Epoch >= 30].groupby(['N', 'Method', 'Trial']).SlaViolationRate.mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), sharey=True, sharex=True)
    rng = np.random.default_rng(0)
    yy = np.arange(len(order))[::-1].astype(float)
    groups = [(0, 0), (1, 3), (4, 5), (6, 6)]        # oracle | telemetry and counts | SemFlow | static
    xmax = float(np.ceil(ps.SlaViolationRate.max() * 10) / 10)
    for ax, N, lt in zip(axes, [100, 1000, 10000], 'abc'):
        for gi, (g0, g1) in enumerate(groups):          # faint banding by method group
            if gi % 2 == 1:
                ax.axhspan(yy[g1] - 0.5, yy[g0] + 0.5, color='#F2F4F7', zorder=0, lw=0)
        ax.grid(axis='x', color='#E3E3E3', lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for i, m in enumerate(order):
            v = ps[(ps.N == N) & (ps.Method == m)].SlaViolationRate.values
            c = STY[m]['c']
            ax.scatter(v, rng.uniform(-0.17, 0.17, len(v)) + yy[i], s=16, color=c, alpha=0.6,
                       edgecolors='white', linewidths=0.4, zorder=2)
            med = np.median(v)
            ax.plot([med, med], [yy[i] - 0.32, yy[i] + 0.32], color=c, lw=2.6, solid_capstyle='butt', zorder=3)
        ax.set_title(f'N = {N:,} nodes', pad=4)
        letter(ax, lt, dx=-0.05, dy=1.035)
        ax.texts[-1].set_ha('right')
        ax.set_xlim(-0.025, xmax); ax.set_ylim(yy.min() - 0.6, yy.max() + 0.6)
        ax.set_xticks(np.arange(0, xmax + 1e-9, 0.2))
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(yy); axes[0].set_yticklabels(order, color='#222222')
    axes[1].set_xlabel('SLA-violation rate in the final window (lower is better)')
    fig.tight_layout(w_pad=1.6)
    save(fig, 'fig_labelled_setting')


# ---------------------------------------------------------------- Fig. label-free heatmap
def fig_label_free():
    pre = pd.read_csv(os.path.join(RES, 'label_free', 'summary.csv'))
    ext = pd.read_csv(os.path.join(RES, 'label_free_extension', 'summary.csv'))
    cols = [(s, f) for s in ['S1', 'S2', 'S3'] for f in ['gaussian', 'student_t', 'skew', 'submodes']]
    fam = {'gaussian': 'Gauss', 'student_t': 't(3)', 'skew': 'skew', 'submodes': 'bimod.'}
    scen = {'S1': 'S1 new service', 'S2': 'S2 service split', 'S3': 'S3 mix change'}
    rows_pre = [('M1 SemFlow full K=5', 'SemFlow, full cov., weights, K=5'),
                ('M2 SemFlow full K=10', 'SemFlow, full cov., weights, K=10'),
                ('M3 SemFlow diag K=10', 'SemFlow, diag., weights, K=10'),
                ('M4 Online k-means K=10', 'Online k-means'),
                ('M5 Frozen clusters K=10', 'Frozen clusters'),
                ('M6 Static', 'Static provisioning'),
                ('Labelled upper bound', 'Labelled bound')]
    rows_ext = [('M8 SemFlow revised (diag, routed shares) K=10', 'SemFlow, K=10'),
                ('M10 SemFlow revised (diag, routed shares) K=5', 'SemFlow, K=5'),
                ('M9 SemFlow full, routed shares K=10', 'SemFlow, full cov., routed, K=10'),
                ('M4 Online k-means K=10', 'Online k-means'),
                ('M2 SemFlow full K=10', 'SemFlow, full cov., weights, K=10'),
                ('Labelled upper bound', 'Labelled bound')]
    cmap = LinearSegmentedColormap.from_list('sla', ['#F7FBFF', '#9ECAE1', '#3182BD', '#08306B'])
    def grid(df, rows):
        M = np.full((len(rows), len(cols)), np.nan)
        for i, (raw, _) in enumerate(rows):
            for j, (s, f) in enumerate(cols):
                v = df[(df.Method == raw) & (df.Scenario == s) & (df.Family == f) & (df.N == 10000)].SLA
                if len(v):
                    M[i, j] = v.iloc[0]
        return M
    G1, G2 = grid(pre, rows_pre), grid(ext, rows_ext)
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.6), gridspec_kw=dict(height_ratios=[len(rows_pre), len(rows_ext)], hspace=0.55))
    vmax = 0.6
    for ax, G, rows, title, lt in zip(axes, [G1, G2], [rows_pre, rows_ext],
                                      ['Pre-registered run (decision rules D1\u2013D2)',
                                       'Extension run after pre-registration (exploratory)'], 'ab'):
        im = ax.imshow(np.minimum(G, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
        lf = np.array([r[1] != 'Labelled bound' for r in rows])      # label-free rows
        best = np.round(G[lf], 2).min(axis=0)                          # best label-free value per column
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                v = G[i, j]
                top = lf[i] and round(v, 2) == best[j]
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                        fontweight='bold' if top else 'normal',
                        color='white' if v > 0.3 else '#111111')
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows])
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([fam[f] for _, f in cols])
        for k in (3.5, 7.5):
            ax.axvline(k, color='white', lw=2.5)
        for k, s in enumerate(['S1', 'S2', 'S3']):
            ax.text(1.5 + 4 * k, -0.85, scen[s], ha='center', va='bottom', fontsize=8)
        ax.set_title(title, pad=19, fontsize=8); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        letter(ax, lt, dx=-0.43, dy=1.02)
    fig.subplots_adjust(left=0.265, right=0.875, top=0.91, bottom=0.05, hspace=0.62)
    cax = fig.add_axes([0.89, 0.12, 0.014, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('SLA-violation rate (lower is better)', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    save(fig, 'fig_label_free_heatmap')


# ---------------------------------------------------------------- Fig. robustness
def fig_robust():
    b = pd.read_csv(os.path.join(RES, 'revised_method', 'rev_byzantine_raw.csv'))
    defs = [('none', 'no trimming', '#555555', '-', 'o'),
            ('norm trim, alpha=0.9*rho (submitted)', 'norm trim, \u03b1 = 0.9\u03c1\n(needs the true \u03c1)', '#8A8A8A', ':', 'v'),
            ('likelihood trim, alpha=0.1', 'likelihood trim, \u03b1 = 0.1', '#0B5FA5', '-', 's'),
            ('likelihood trim, alpha=0.2', 'likelihood trim, \u03b1 = 0.2', '#7FB0DD', '--', 'D')]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    for ax, att, title, lt in zip(axes, ['outlier', 'inflate'],
                                  ['Large-norm outliers', 'In-distribution class inflation'], 'ab'):
        for k, (raw, lab, c, ls, mk) in enumerate(defs):
            g = b[(b.Attack == att) & (b.Defence == raw)].groupby('Rho').Regret
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            xs = med.index.values + (k - 1.5) * 0.009
            ax.errorbar(xs, med.values, yerr=[med.values - q1.values, q3.values - med.values],
                         color=c, ls=ls, marker=mk, ms=3.5, lw=1.2, elinewidth=0.8, capsize=1.8, label=lab)
        ax.set_xlabel('Fraction of corrupted reports, \u03c1'); ax.set_title(title); letter(ax, lt)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.margins(x=0.04)
    axes[0].set_ylabel('Regret, L1 (median, IQR)')
    axes[0].set_ylim(0, 1.75)
    axes[1].legend(loc='upper left', fontsize=7, handlelength=2.4, bbox_to_anchor=(0.0, 1.02))
    axes[1].set_ylim(0, 1.75)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig_robustness')


# ---------------------------------------------------------------- Fig. topology
def fig_topology():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, 'topology_physical_v2', 'topo_*.csv'))])
    gname = {'full': 'full mesh', 'smallworld': 'small-world', 'er0.3': 'random, p = 0.3', 'grid': '4\u00d74 grid',
             'ring': 'ring', 'er0.15': 'random, p = 0.15'}
    gcol = {'full': '#08306B', 'smallworld': '#2171B5', 'er0.3': '#6BAED6', 'grid': '#C76B00', 'ring': '#E6A85C',
            'er0.15': '#7B4FA0'}
    R = [0, 1, 3, 10, 30, 100]
    xp = np.arange(len(R))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7))
    ax = axes[0]
    rv = d[d.Method == 'SemFlow revised (diag, routed shares)']
    gmark = {'full': 'o', 'smallworld': 's', 'er0.3': 'D', 'grid': '^', 'ring': 'v', 'er0.15': 'P'}
    for k, g in enumerate(['full', 'smallworld', 'er0.3', 'grid', 'ring', 'er0.15']):
        m = rv[rv.Graph == g].groupby('Rounds').MeanRegret.mean().reindex(R)
        ax.plot(xp + (k - 2.5) * 0.04, m.values, color=gcol[g], marker=gmark[g], ms=3.2, lw=1.2, label=gname[g])
    ax.legend(loc='upper right', fontsize=7, ncol=1, handlelength=1.8, labelspacing=0.45)
    ax.set_xticks(xp); ax.set_xticklabels([str(r) for r in R])
    ax.set_xlabel('Gossip rounds per epoch'); ax.set_ylabel('Allocation regret, L1')
    ax.set_title('SemFlow, by graph'); ax.set_ylim(0, 0.36); letter(ax, 'a')
    ax = axes[1]
    x100 = d[d.Rounds == 100]
    meths = [('Online k-means', 'Online k-means'), ('SemFlow revised (diag, routed shares)', 'SemFlow'),
             ('SemFlow full, hard-share', 'SemFlow, full cov., routed shares')]
    graphs = ['full', 'smallworld', 'er0.3', 'grid', 'ring', 'er0.15']
    for j, (raw, nm) in enumerate(meths):
        s = STY[nm]
        for i, g in enumerate(graphs):
            v = x100[(x100.Method == raw) & (x100.Graph == g)]
            conn = v[v.Components == 1].MeanRegret; disc = v[v.Components > 1].MeanRegret
            xx = i + (j - 1) * 0.22
            ax.scatter(np.full(len(conn), xx), conn, s=9, color=s['c'], marker=s['m'], lw=0, alpha=0.8)
            ax.scatter(np.full(len(disc), xx), disc, s=11, facecolors='none', edgecolors=s['c'], marker=s['m'], lw=0.8)
        ax.plot([], [], color=s['c'], marker=s['m'], ls='', ms=4, label=nm)
    ax.scatter([], [], facecolors='none', edgecolors=GREY, marker='o', s=11, label='graph disconnected')
    short_g = {'full': 'full\nmesh', 'smallworld': 'small-\nworld', 'er0.3': 'random\np = 0.3', 'grid': '4\u00d74\ngrid',
               'ring': 'ring', 'er0.15': 'random\np = 0.15'}
    ax.set_xticks(range(len(graphs))); ax.set_xticklabels([short_g[g] for g in graphs])
    ax.set_ylabel('Allocation regret, L1'); ax.set_title('After 100 rounds, per seed')
    ax.legend(loc='upper right', ncol=1, fontsize=7, handletextpad=0.2, borderaxespad=0.0); ax.set_ylim(0, 0.44)
    ax.set_yticks([0, 0.1, 0.2, 0.3]); letter(ax, 'b')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig_topology_physical')


# ---------------------------------------------------------------- Fig. d and embedding noise
def fig_embed():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, 'embedding_d', 'emb_*.csv'))])
    names = {'SemFlow diag (revised)': 'SemFlow', 'SemFlow full (revised)': 'SemFlow, full cov., routed shares',
             'Online k-means': 'Online k-means', 'Labelled upper bound': 'Labelled bound'}
    ps = d[d.Epoch >= 30].groupby(['Kind', 'Level', 'Method', 'Seed']).SlaViolationRate.mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    for ax, kind, xl, title, lt in zip(axes, ['d', 'noise', 'misalign'],
                                       ['Embedding dimension, d', 'Encoder noise, \u03c3', 'Max. rotation (\u00b0)'],
                                       ['Dimension', 'Noisy embeddings', 'Misaligned encoders'], 'abc'):
        for k, (raw, nm) in enumerate(names.items()):
            g = ps[(ps.Kind == kind) & (ps.Method == raw)].groupby('Level').SlaViolationRate
            mu, se = g.mean(), g.std() / np.sqrt(g.count())
            s = STY[nm]
            off = (k - 1.5)
            xs = (mu.index.values * (1.05 ** off) if kind == 'd'
                  else mu.index.values + off * (0.035 if kind == 'noise' else 0.7))
            ax.errorbar(xs, mu.values, yerr=1.96 * se.values, color=s['c'], ls=s['ls'], marker=s['m'],
                        ms=3.5, lw=s['lw'], capsize=2, label=nm)
        if kind == 'd':
            ax.set_xscale('log', base=2); ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels(['4', '8', '16', '32'])
        elif kind == 'noise':
            ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_xlim(-0.2, 2.2)
        else:
            ax.set_xticks([0, 10, 20, 30]); ax.set_xlim(-3, 33)
        ax.set_xlabel(xl); ax.set_title(title); ax.margins(x=0.06); letter(ax, lt)
    axes[0].set_ylabel('SLA-violation rate\n(mean \u00b1 95% CI)')
    axes[0].set_ylim(0, 0.55)
    axes[2].legend(loc='upper left', fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig_dimension_embedding')


if __name__ == '__main__':
    for f in [fig_traffic, fig_labelled, fig_label_free, fig_robust, fig_topology, fig_embed]:
        f()
        print('ok', f.__name__)
