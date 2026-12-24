import sys
import os
import numpy as np
import pytest

sys.path.append(os.path.abspath('src'))
from semflow.orchestrator import SemFlowOrchestrator

def test_orchestrator_initialization():
    orch = SemFlowOrchestrator(K=3, d=10)
    assert orch.K == 3
    assert orch.d == 10
    assert len(orch.weights) == 3

def test_orchestrator_signaling_rate():
    orch = SemFlowOrchestrator(K=5, d=16)
    rate = orch.signaling_rate(100)
    # K + K*d + K*d*(d+1)/2 = 5 + 5*16 + 5*16*17/2 = 5 + 80 + 680 = 765
    # 765 * 16 bits = 12240
    assert rate == 12240

def test_orchestrator_step_weights():
    orch = SemFlowOrchestrator(K=2, d=4)
    # Samples clearly belonging to one class
    samples = np.array([[4, 4, 4, 4]]) 
    orch.means = np.array([[4, 4, 4, 4], [0, 0, 0, 0]])
    orch.weights = np.array([0.5, 0.5])
    
    orch.step(samples)
    # Weight for first class should increase
    assert orch.weights[0] > 0.5
