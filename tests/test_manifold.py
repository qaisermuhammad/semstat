import sys
import os
import numpy as np
import pytest

# Add src to path
sys.path.append(os.path.abspath('src'))
from semflow.manifold import SemanticManifold

def test_manifold_dimension():
    m = SemanticManifold(d=10)
    assert m.d == 10

def test_manifold_distance():
    m = SemanticManifold(d=2)
    x = np.array([0, 0])
    y = np.array([3, 4])
    assert m.dist(x, y) == 5.0

def test_manifold_zero_distance():
    m = SemanticManifold(d=16)
    x = np.random.randn(16)
    assert m.dist(x, x) == 0.0
