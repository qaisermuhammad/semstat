"""
consensus.py - Decentralised SemFlow / online k-means over a physical aggregator
graph.

A aggregators sit on a physical graph,
each sees only its own nodes (with its own local service mix), computes local
sufficient statistics with its own copy of the model, and runs R rounds of
Metropolis-weight gossip averaging with its neighbours before updating. With
R -> infinity on a connected graph every aggregator recovers the centralised
update; on a disconnected graph each connected component converges to its own
local average and can never agree with the others.
"""

from __future__ import annotations

import numpy as np


def make_graph(kind: str, A: int, rng: np.random.Generator) -> np.ndarray:
    Adj = np.zeros((A, A))
    if kind == 'full':
        Adj = np.ones((A, A)) - np.eye(A)
    elif kind == 'ring':
        for i in range(A):
            Adj[i, (i + 1) % A] = Adj[(i + 1) % A, i] = 1
    elif kind == 'grid':
        s = int(round(np.sqrt(A)))
        assert s * s == A
        for i in range(A):
            r, c = divmod(i, s)
            if c + 1 < s:
                Adj[i, i + 1] = Adj[i + 1, i] = 1
            if r + 1 < s:
                Adj[i, i + s] = Adj[i + s, i] = 1
    elif kind.startswith('er'):                     # e.g. 'er0.15'
        p = float(kind[2:])
        U = rng.random((A, A)) < p
        Adj = np.triu(U, 1).astype(float)
        Adj = Adj + Adj.T
    elif kind == 'smallworld':                      # Watts-Strogatz, k=4, beta=0.2
        for i in range(A):
            for dlt in (1, 2):
                Adj[i, (i + dlt) % A] = Adj[(i + dlt) % A, i] = 1
        for i in range(A):
            for dlt in (1, 2):
                j = (i + dlt) % A
                if Adj[i, j] and rng.random() < 0.2:
                    cand = [c for c in range(A) if c != i and not Adj[i, c]]
                    if cand:
                        Adj[i, j] = Adj[j, i] = 0
                        c = cand[rng.integers(len(cand))]
                        Adj[i, c] = Adj[c, i] = 1
    else:
        raise ValueError(kind)
    np.fill_diagonal(Adj, 0)
    return Adj


def metropolis_weights(Adj: np.ndarray) -> np.ndarray:
    A = len(Adj)
    deg = Adj.sum(1)
    W = np.zeros((A, A))
    for i in range(A):
        for j in range(A):
            if Adj[i, j]:
                W[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        W[i, i] = 1.0 - W[i].sum()
    return W


def n_components(Adj: np.ndarray) -> int:
    A = len(Adj)
    seen, comps = np.zeros(A, bool), 0
    for s in range(A):
        if seen[s]:
            continue
        comps += 1
        stack = [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            for v in np.where(Adj[u] > 0)[0]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
    return comps


def spectral_gap(W: np.ndarray) -> float:
    ev = np.sort(np.abs(np.linalg.eigvals(W)))[::-1]
    return float(1.0 - ev[1]) if len(ev) > 1 else 1.0


def gossip(stats: np.ndarray, W: np.ndarray, rounds: int) -> np.ndarray:
    """stats: (A, ...) array; returns W^rounds applied along axis 0."""
    flat = stats.reshape(len(stats), -1)
    for _ in range(rounds):
        flat = W @ flat
    return flat.reshape(stats.shape)
