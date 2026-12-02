import importlib.util
import sys

import pytest

from k3y_nids.config import GPUConfig
from k3y_nids.gpu import configure_gpu


def _has_gpu() -> bool:
    if importlib.util.find_spec("tensorflow") is None:
        return False
    import tensorflow as tf

    return bool(tf.config.list_physical_devices("GPU"))


def test_configure_gpu_without_tensorflow(monkeypatch: pytest.MonkeyPatch) -> None:
    # Setting a module to None in sys.modules makes `import tensorflow` raise ImportError.
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    assert configure_gpu(GPUConfig()) == []


@pytest.mark.gpu
@pytest.mark.skipif(not _has_gpu(), reason="needs TensorFlow and a CUDA GPU")
def test_configure_gpu_on_real_gpu() -> None:
    import tensorflow as tf

    names = configure_gpu(GPUConfig(mixed_precision=True))
    assert names
    assert tf.keras.mixed_precision.global_policy().name == "mixed_float16"
    tf.keras.mixed_precision.set_global_policy("float32")  # don't leak into other tests
