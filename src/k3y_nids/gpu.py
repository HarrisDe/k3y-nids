"""GPU setup for TensorFlow.

Must run *before* TensorFlow allocates anything on the GPU: memory growth and
logical-device limits cannot be changed once the runtime is initialised.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

from k3y_nids.config import GPUConfig

log = logging.getLogger(__name__)

# Hide TensorFlow's C++ INFO/WARNING spam unless the user asked for it.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _import_tf() -> Any | None:
    try:
        import tensorflow as tf
    except ImportError:
        return None
    return tf


def configure_gpu(cfg: GPUConfig) -> list[str]:
    """Apply memory and precision settings. Returns the names of the visible GPUs."""
    tf = _import_tf()
    if tf is None:
        log.warning("TensorFlow is not installed; skipping GPU configuration.")
        return []

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        log.warning("No GPU visible to TensorFlow; running on CPU.")
        return []

    for gpu in gpus:
        try:
            if cfg.memory_limit_mb is not None:
                tf.config.set_logical_device_configuration(
                    gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=cfg.memory_limit_mb)]
                )
            elif cfg.memory_growth:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            log.warning("TensorFlow already initialised the GPU; memory settings not applied.")

    if cfg.mixed_precision:
        # Compute in float16, keep variables in float32. The model's last layer must
        # output float32 (we do that in Step 5) to keep softmax/loss numerically stable.
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    names = [gpu.name for gpu in gpus]
    log.info("GPUs: %s | mixed precision: %s", names, cfg.mixed_precision)
    return names


@dataclass(frozen=True)
class MatmulBenchmark:
    dtype: str
    tflops: float


def benchmark_matmul(size: int = 4096, repeats: int = 20) -> list[MatmulBenchmark]:
    """Measure float32 vs float16 matmul throughput on the default device."""
    tf = _import_tf()
    if tf is None:
        raise RuntimeError("TensorFlow is not installed (uv sync --extra cuda).")

    base = tf.random.normal((size, size))
    results = []
    for dtype in (tf.float32, tf.float16):
        x = tf.cast(base, dtype)
        float(tf.reduce_sum(x @ x))  # warm-up: kernel selection, allocation
        start = time.perf_counter()
        for _ in range(repeats):
            # float() forces each result back to the host, so we time real work
            # instead of just queuing kernels asynchronously.
            float(tf.reduce_sum(x @ x))
        elapsed = time.perf_counter() - start
        results.append(MatmulBenchmark(dtype.name, repeats * 2 * size**3 / elapsed / 1e12))
    return results
