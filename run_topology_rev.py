"""Physical-graph topology experiment (aggregators on a physical communication graph)."""
import os, sys, time, copy
from multiprocessing import Pool
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from semflow import SemanticDensityField, SemFlowOrchestrator
from semflow.alignment import aligned_weights
from semflow.consensus import make_graph, metropolis_weights, gossip, n_components, spectral_gap
from semflow.label_free import _kmeans_init

A, K_TRUE, K_MODEL, D, LR, EPOCHS, M_PER = 16, 5, 10, 16, 0.5, 30, 1000
GRAPHS = ['full', 'smallworld', 'grid', 'ring', 'er0.3', 'er0.15']
ROUNDS = [0, 1, 3, 10, 30, 100]
HETERO = 5.0     # local mix ~ Dirichlet(HETERO * K * w_global)


def local_mixes(w, rng):
    L = rng.dirichlet(HETERO * len(w) * w, size=A)
    return L


def sample_local(sdf, mix):
    sdf.weights = mix
    return sdf.sample(M_PER)


def run(args):
    graph, seed = args
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    sdf = SemanticDensityField(K=K_TRUE, d=D, layout='random')
    w_glob = sdf.weights.copy()
    mixes = local_mixes(w_glob, rng)
    target = mixes.mean(0)                  # true global mix (equal nodes per aggregator)
    Adj = make_graph(graph, A, rng)
    W = metropolis_weights(Adj)
    comps, gap = n_components(Adj), spectral_gap(W)
    edges = int(Adj.sum())                  # directed transmissions per gossip round
    # shared initialisation broadcast once: k-means++ on a pooled first batch
    X0 = np.vstack([sample_local(sdf, mixes[i])[0] for i in range(A)])
    c0, w0 = _kmeans_init(X0, K_MODEL)
    rows = []
    for R in ROUNDS:
        st = np.random.get_state()
        # --- decentralised online k-means: stats = counts (K) + sums (K*d)
        C = np.repeat(c0[None], A, 0).copy(); S = np.repeat(w0[None], A, 0).copy()
        # --- decentralised SemFlow (full cov, hard-share sizing)
        orchs = []
        for i in range(A):
            o = SemFlowOrchestrator(K=K_MODEL, d=D, lr=LR, beta=0.0, init='legacy', fast_cov=True)
            o.means = c0.copy(); o.weights = w0.copy()
            o.covs = np.array([np.eye(D) for _ in range(K_MODEL)]); orchs.append(o)
        share = np.repeat(w0[None], A, 0).copy()
        rv_w = np.repeat(w0[None], A, 0).copy(); rv_m = np.repeat(c0[None], A, 0).copy()
        rv_v = np.ones((A, K_MODEL, D)); rv_share = np.repeat(w0[None], A, 0).copy()
        for t in range(EPOCHS):
            Xs = [sample_local(sdf, mixes[i])[0] for i in range(A)]
            # k-means stats
            km_stats = np.zeros((A, K_MODEL, D + 1))
            for i in range(A):
                a = np.argmin(((Xs[i][:, None] - C[i][None]) ** 2).sum(-1), 1)
                km_stats[i, :, 0] = np.bincount(a, minlength=K_MODEL)
                for k in range(K_MODEL):
                    if km_stats[i, k, 0] > 0:
                        km_stats[i, k, 1:] = Xs[i][a == k].sum(0)
            km_avg = gossip(km_stats, W, R)
            for i in range(A):
                cnt = km_avg[i, :, 0]
                S[i] = (1 - LR) * S[i] + LR * cnt / max(cnt.sum(), 1e-12)
                ok = cnt > 1e-9
                C[i][ok] = (1 - LR) * C[i][ok] + LR * km_avg[i, ok, 1:] / cnt[ok, None]
            # SemFlow stats: s0 (K), s1 (K*d), s2 (K*d*d), hard counts (K)
            sf = np.zeros((A, K_MODEL, 1 + D + D * D + 1))
            for i in range(A):
                r = orchs[i]._e_step(Xs[i])
                sf[i, :, 0] = r.sum(0)
                sf[i, :, 1:1 + D] = r.T @ Xs[i]
                sf[i, :, 1 + D:1 + D + D * D] = np.einsum('nk,ni,nj->kij', r, Xs[i], Xs[i]).reshape(K_MODEL, -1)
                sf[i, :, -1] = np.bincount(r.argmax(1), minlength=K_MODEL)
            sf_avg = gossip(sf, W, R)
            # revised SemFlow: diagonal Gaussians; stats s0 (K), s1 (K*d), s2diag (K*d), routed counts (K)
            from scipy.stats import norm as _n
            rv = np.zeros((A, K_MODEL, 1 + 2 * D + 1))
            for i in range(A):
                X = Xs[i]
                lp = (np.log(rv_w[i] + 1e-12)[None, :]
                      - 0.5 * (((X[:, None, :] - rv_m[i][None]) ** 2) / rv_v[i][None]).sum(-1)
                      - 0.5 * np.log(rv_v[i]).sum(-1)[None, :])
                lp -= lp.max(1, keepdims=True); r = np.exp(lp); r /= r.sum(1, keepdims=True)
                rv[i, :, 0] = r.sum(0); rv[i, :, 1:1 + D] = r.T @ X
                rv[i, :, 1 + D:1 + 2 * D] = r.T @ (X ** 2)
                rv[i, :, -1] = np.bincount(r.argmax(1), minlength=K_MODEL)
            rv_avg = gossip(rv, W, R)
            for i in range(A):
                s0 = rv_avg[i, :, 0]
                rv_w[i] = (1 - LR) * rv_w[i] + LR * s0 / s0.sum()
                for k in range(K_MODEL):
                    if s0[k] < 1e-6:
                        continue
                    nm = rv_avg[i, k, 1:1 + D] / s0[k]
                    nv = np.maximum(rv_avg[i, k, 1 + D:1 + 2 * D] / s0[k] - nm ** 2, 1e-6)
                    rv_m[i, k] = (1 - LR) * rv_m[i, k] + LR * nm
                    rv_v[i, k] = (1 - LR) * rv_v[i, k] + LR * nv + 1e-5
                hc = rv_avg[i, :, -1]
                rv_share[i] = (1 - LR) * rv_share[i] + LR * hc / max(hc.sum(), 1e-12)
            for i in range(A):
                o = orchs[i]; s0 = sf_avg[i, :, 0]; n = s0.sum()
                o.weights = (1 - LR) * o.weights + LR * s0 / n
                o.weights = np.maximum(o.weights, 1e-8); o.weights /= o.weights.sum()
                for k in range(K_MODEL):
                    if s0[k] < 1e-6:
                        continue
                    nm = sf_avg[i, k, 1:1 + D] / s0[k]
                    s2 = sf_avg[i, k, 1 + D:1 + D + D * D].reshape(D, D) / s0[k]
                    nc = s2 - np.outer(nm, nm); nc = 0.5 * (nc + nc.T)
                    o.means[k] = (1 - LR) * o.means[k] + LR * nm
                    o.covs[k] = (1 - LR) * o.covs[k] + LR * nc + 1e-5 * np.eye(D)
                hc = sf_avg[i, :, -1]
                share[i] = (1 - LR) * share[i] + LR * hc / max(hc.sum(), 1e-12)
        np.random.set_state(st)
        true_means = sdf.means
        for name, ests in [('Online k-means', [(S[i], C[i]) for i in range(A)]),
                           ('SemFlow full, hard-share', [(share[i], orchs[i].means) for i in range(A)]),
                           ('SemFlow revised (diag, routed shares)', [(rv_share[i], rv_m[i]) for i in range(A)])]:
            al = np.array([aligned_weights(w, m, true_means) for w, m in ests])
            reg = np.abs(al - target).sum(1)
            dis = max(np.abs(al[i] - al[j]).sum() for i in range(A) for j in range(A))
            payload = {'Online k-means': K_MODEL * (D + 1),
                       'SemFlow full, hard-share': K_MODEL * (1 + D + D * (D + 1) // 2 + 1),
                       'SemFlow revised (diag, routed shares)': K_MODEL * (1 + 2 * D + 1)}[name] * 16
            rows.append(dict(Graph=graph, Seed=seed, Rounds=R, Method=name,
                             Components=comps, SpectralGap=gap, DirectedEdges=edges,
                             MeanRegret=reg.mean(), WorstRegret=reg.max(), Disagreement=dis,
                             GossipBitsPerEpoch=R * edges * payload))
    return rows


if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    graphs = sys.argv[2].split(',') if len(sys.argv) > 2 else GRAPHS
    t0 = time.time()
    jobs = [(g, 11000 + s) for g in graphs for s in range(seeds)]
    with Pool(4) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    out = os.path.join(ROOT, 'results_rev1', 'topology_physical_v2')
    os.makedirs(out, exist_ok=True)
    tag = '_'.join(graphs)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'topo_{tag}.csv'), index=False)
    print(f'{graphs}: {time.time()-t0:.1f}s')
