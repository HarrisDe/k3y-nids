"""Seed every random number generator we use, so runs can be repeated."""

from __future__ import annotations

import importlib.util
import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # legacy global RNG, still used by some libraries (e.g. sklearn)
    if importlib.util.find_spec("tensorflow") is not None:
        import tensorflow as tf

        # Seeds Python, NumPy and TF in one call. Full GPU determinism additionally needs
        # tf.config.experimental.enable_op_determinism(), which costs speed — opt-in later.
        tf.keras.utils.set_random_seed(seed)
