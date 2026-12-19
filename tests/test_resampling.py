"""R12: remuestreo reproducible."""
import math

import numpy as np

from causal_pipeline.discovery.resampling import default_block_length, subsample_indices


def test_subsample_sizes_and_seed():
    a = subsample_indices(1001, 5, 0.5, seed=1)
    b = subsample_indices(1001, 5, 0.5, seed=1)
    c = subsample_indices(1001, 5, 0.5, seed=2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert any(not np.array_equal(x, y) for x, y in zip(a, c))
    assert all(len(x) == math.ceil(0.5 * 1001) and len(set(x)) == len(x) for x in a)


def test_block_length():
    assert default_block_length(1000, 2) == 10
    assert default_block_length(27, 5) == 6
