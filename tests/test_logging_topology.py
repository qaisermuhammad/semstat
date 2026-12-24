import os
import sys

import numpy as np

sys.path.append(os.path.abspath('src'))

from semflow.dynamics import NetworkTopology, SemanticDensityField
from semflow.utils.logging import setup_logger


def test_setup_logger_recreates_single_fresh_log_file(tmp_path):
    log_dir = tmp_path / 'logs'
    log_dir.mkdir()
    (log_dir / 'old_run.log').write_text('stale log', encoding='utf-8')

    logger = setup_logger(name='semflow_test_logger', log_file=str(log_dir / 'semflow.log'))
    logger.info('first run')

    recreated = setup_logger(name='semflow_test_logger', log_file=str(log_dir / 'semflow.log'))
    recreated.info('second run only')

    log_files = sorted(p.name for p in log_dir.glob('*.log'))
    assert log_files == ['semflow.log']
    assert len(recreated.handlers) == 2

    text = (log_dir / 'semflow.log').read_text(encoding='utf-8')
    assert 'second run only' in text
    assert 'first run' not in text


def test_grid_topology_has_no_row_wraparound_edges():
    topo = NetworkTopology(K=5, topology='grid', rand_seed=0)
    assert topo.adj[2, 3] == 0
    assert np.allclose(topo.adj, topo.adj.T)


def test_smallworld_topology_is_symmetric():
    topo = NetworkTopology(K=8, topology='smallworld', rand_seed=3)
    assert np.allclose(topo.adj, topo.adj.T)
    assert np.all(np.diag(topo.adj) == 0)


def test_semantic_density_field_sample_handles_zero_request():
    sdf = SemanticDensityField(K=3, d=4)
    samples, labels = sdf.sample(0)
    assert samples.shape == (0, 4)
    assert labels.shape == (0,)


