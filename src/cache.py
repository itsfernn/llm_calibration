"""Disk-backed memoization for expensive deterministic computations.

Bootstrap resampling dominates the runtime of the evaluation code: every metric
table is built from thousands of resamples of the same handful of
(labels, confidences) vectors, yet notebooks and scripts recompute them from
scratch on every launch.

``disk_cache`` memoizes a function on disk, keyed by

* a fingerprint of the ``src/`` package plus the decorated function's own source
  (any change to a metric definition invalidates every entry), and
* a content hash of the arguments — numpy arrays and pandas objects are hashed
  by value, so changing or reordering the data produces a different key.

Cache entries live in ``code2/.cache/bootstraps/<function>/<hash>.pkl``
(git-ignored). Set ``CALIB_DISABLE_CACHE=1`` to bypass the cache, or
``CALIB_CACHE_DIR`` to relocate it. ``CALIB_CACHE_VERBOSE=1`` reports hits and
misses.

Usage::

    from src.cache import disk_cache

    @disk_cache
    def expensive(y_true, y_conf, n_bootstrap=1000):
        ...

    disk_cache.clear()   # purge every entry
    disk_cache.info()    # {"entries": ..., "bytes": ..., "path": ...}
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]  # code2/
_SRC_DIR = Path(__file__).resolve().parent  # code2/src/

_MISS = object()


def _cache_root() -> Path:
    override = os.environ.get("CALIB_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return _ROOT / ".cache"


def _disabled() -> bool:
    return os.environ.get("CALIB_DISABLE_CACHE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _verbose() -> bool:
    return os.environ.get("CALIB_CACHE_VERBOSE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


@functools.lru_cache(maxsize=1)
def _src_fingerprint() -> str:
    """SHA-256 over every ``src/*.py`` file (busts on any library change).

    ``cache.py`` itself is excluded: edits to the cache plumbing do not change
    what the cached computations produce, and the key format is versioned by
    the hash inputs anyway.
    """
    digest = hashlib.sha256()
    for path in sorted(_SRC_DIR.rglob("*.py")):
        if path.name == Path(__file__).name:
            continue
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _update_hash(digest, value) -> None:
    """Feed ``value`` into ``digest``; numpy/pandas objects by content."""
    if isinstance(value, np.ndarray):
        digest.update(b"|ndarray")
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, np.generic):
        _update_hash(digest, np.asarray(value))
    elif isinstance(value, pd.DataFrame):
        digest.update(b"|dataframe")
        for column in value.columns:
            digest.update(str(column).encode())
            _hash_series(digest, value[column])
    elif isinstance(value, pd.Series):
        digest.update(b"|series")
        digest.update(str(value.name).encode())
        _hash_series(digest, value)
    elif isinstance(value, dict):
        digest.update(b"|dict")
        for key in sorted(value, key=repr):
            _update_hash(digest, key)
            _update_hash(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(b"|list")
        digest.update(type(value).__name__.encode())
        for item in value:
            _update_hash(digest, item)
    elif isinstance(value, (str, bytes, int, float, bool)) or value is None:
        digest.update(b"|scalar")
        digest.update(repr(value).encode())
    else:
        digest.update(b"|repr")
        try:
            digest.update(pickle.dumps(value, protocol=5))
        except Exception:  # pragma: no cover - unhashable exotic objects
            digest.update(repr(value).encode())


def _hash_series(digest, series: pd.Series) -> None:
    """Hash a Series; fall back to per-element hashing for object columns.

    ``pd.util.hash_pandas_object`` raises ``TypeError`` on columns holding
    lists/arrays (e.g. per-token log-probabilities), which the recursive
    fallback handles.
    """
    try:
        digest.update(
            pd.util.hash_pandas_object(series, index=True).values.tobytes()
        )
    except TypeError:
        for item in series.to_list():
            _update_hash(digest, item)


def _make_key(func_source: str, arguments: dict) -> str:
    digest = hashlib.sha256()
    digest.update(_src_fingerprint().encode())
    digest.update(func_source.encode())
    _update_hash(digest, arguments)
    return digest.hexdigest()[:32]


def _entry_path(qualname: str, key: str) -> Path:
    safe = qualname.replace("<", "_").replace(">", "_")
    return _cache_root() / "bootstraps" / safe / f"{key}.pkl"


def _load(path: Path):
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except FileNotFoundError:
        return _MISS
    except Exception:
        # corrupt or unreadable entry -> recompute
        return _MISS


def _store(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        pickle.dump(value, handle, protocol=5)
    os.replace(tmp, path)  # atomic: concurrent workers never see a partial file


def disk_cache(func):
    """Memoize ``func`` on disk. See the module docstring for details."""
    try:
        func_source = inspect.getsource(func)
    except (OSError, TypeError):  # e.g. defined in a REPL / exec'd cell
        func_source = f"{func.__module__}.{func.__qualname__}"

    # bind against the signature so defaults expanded by one caller (e.g.
    # ``seed=42``) and omitted by another hash to the same key
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if _disabled():
            return func(*args, **kwargs)

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = _make_key(func_source, bound.arguments)
        path = _entry_path(f"{func.__module__}.{func.__qualname__}", key)
        cached = _load(path)
        if cached is not _MISS:
            if _verbose():
                print(f"[cache] hit  {func.__qualname__} -> {path.name}")
            return cached

        if _verbose():
            print(f"[cache] miss {func.__qualname__} -> {path.name}")
        result = func(*args, **kwargs)
        _store(path, result)
        return result

    return wrapper


def _clear() -> None:
    """Delete every cached entry."""
    shutil.rmtree(_cache_root() / "bootstraps", ignore_errors=True)


def _info() -> dict:
    """Summary of the cache contents (number of entries, total size, path)."""
    root = _cache_root() / "bootstraps"
    files = list(root.rglob("*.pkl")) if root.exists() else []
    return {
        "entries": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "path": root,
    }


disk_cache.clear = _clear
disk_cache.info = _info
