import numpy as np
import pytest

from src.data import PetCache


@pytest.fixture
def fake_cache():
    rng = np.random.default_rng(0)
    n = 100
    images = rng.integers(0, 256, size=(n, 256, 256, 3), dtype=np.uint8)
    labels = np.tile(np.arange(5, dtype=np.int64), n // 5)
    is_test = np.zeros(n, dtype=bool)
    is_test[:20] = True
    return PetCache(
        images=images,
        labels=labels,
        classes=[f"class{i}" for i in range(5)],
        is_test=is_test,
    )
