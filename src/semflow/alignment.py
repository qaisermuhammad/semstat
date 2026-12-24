"""
alignment.py - Evaluation-time matching of mixture components to true classes.

SemFlow's mixture components are exchangeable: component 3 has no reason to
correspond to service class 3. Any metric that compares an estimated weight
vector with the true class mix must therefore first match components to
classes. This module does that with the Hungarian algorithm on mean
distances (optimal, unlike a greedy nearest pair search) and, when the model
has more components than there are true classes, folds each unmatched
component onto its nearest class.

This uses the simulator's true class means and is an *evaluation* device
only. It is never used by a controller to make a decision.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_components(est_means: np.ndarray, true_means: np.ndarray) -> np.ndarray:
    """
    Return `owner`, an int array of length K_est with owner[i] = true class
    that estimated component i is credited to.
    """
    est_means = np.asarray(est_means, dtype=float)
    true_means = np.asarray(true_means, dtype=float)
    cost = np.linalg.norm(est_means[:, None, :] - true_means[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    owner = np.argmin(cost, axis=1)          # fallback: nearest class
    owner[rows] = cols                        # optimal one-to-one part
    return owner.astype(int)


def aligned_weights(est_weights: np.ndarray, est_means: np.ndarray,
                    true_means: np.ndarray) -> np.ndarray:
    """Estimated weights re-indexed (and, if needed, merged) onto true classes."""
    owner = match_components(est_means, true_means)
    K_true = np.asarray(true_means).shape[0]
    out = np.zeros(K_true, dtype=float)
    np.add.at(out, owner, np.asarray(est_weights, dtype=float))
    s = out.sum()
    return out / s if s > 0 else np.ones(K_true) / K_true


def aligned_regret(est_weights: np.ndarray, est_means: np.ndarray,
                   true_weights: np.ndarray, true_means: np.ndarray) -> float:
    """L1 allocation regret after component-to-class matching."""
    w = aligned_weights(est_weights, est_means, true_means)
    return float(np.sum(np.abs(w - np.asarray(true_weights, dtype=float))))
