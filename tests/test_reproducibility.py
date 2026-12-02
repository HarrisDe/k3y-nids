import random

import numpy as np

from k3y_nids.reproducibility import set_seed


def test_same_seed_same_numbers() -> None:
    set_seed(123)
    first = (random.random(), np.random.rand(3).tolist())  # noqa: S311 - not crypto
    set_seed(123)
    second = (random.random(), np.random.rand(3).tolist())  # noqa: S311 - not crypto
    assert first == second
