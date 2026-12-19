"""Tests for the disk cache backing the bootstrap metric functions.

The cache is redirected to a temporary directory per test so the real
``code2/.cache`` is never touched.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cache import disk_cache  # noqa: E402


@pytest.fixture(autouse=True)
def _cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CALIB_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("CALIB_CACHE_VERBOSE", raising=False)
    return tmp_path / "cache"


def test_second_call_is_served_from_disk():
    calls = []

    @disk_cache
    def add(a, b=1):
        calls.append((a, b))
        return a + b

    assert add(1, b=2) == 3
    assert add(1, b=2) == 3
    assert calls == [(1, 2)]


def test_explicit_defaults_share_the_entry():
    calls = []

    @disk_cache
    def scaled(a, factor=2):
        calls.append(1)
        return a * factor

    scaled(3)
    scaled(3, factor=2)
    assert len(calls) == 1


def test_array_content_is_part_of_the_key():
    calls = []

    @disk_cache
    def total(y):
        calls.append(1)
        return int(np.sum(y))

    total(np.array([1, 2, 3]))
    total(np.array([1, 2, 3]))
    total(np.array([1, 2, 4]))
    assert len(calls) == 2


def test_dataframe_with_list_column_is_hashable():
    calls = []

    @disk_cache
    def n_rows(df):
        calls.append(1)
        return len(df)

    df = pd.DataFrame({"logprobs": [[0.1, 0.2], [0.3]], "y": [1, 0]})
    assert n_rows(df) == 2
    assert n_rows(df.copy()) == 2
    assert len(calls) == 1


def test_disable_env_bypasses_cache(monkeypatch):
    calls = []

    @disk_cache
    def identity(a):
        calls.append(1)
        return a

    identity(1)
    monkeypatch.setenv("CALIB_DISABLE_CACHE", "1")
    identity(1)
    assert len(calls) == 2


def test_clear_and_info():
    @disk_cache
    def double(a):
        return a * 2

    double(21)
    assert disk_cache.info()["entries"] == 1
    disk_cache.clear()
    assert disk_cache.info()["entries"] == 0
