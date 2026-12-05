"""Lossless training replay storage, separate from frozen full-horizon caches.

Generation still runs the complete source horizon. Only the persisted replay is
trimmed, after float32 conversion exactly matching the legacy disk reference.
The decoded LRU is process-local (not shared between spawned workers).
"""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np

CACHE_FORMAT_VERSION = 1
CACHE_NAMESPACE = 'compact'
DEFAULT_MEMORY_BUDGET_BYTES = 128 * 1024 * 1024
_lock = threading.RLock()
_entries = OrderedDict()
_budget = DEFAULT_MEMORY_BUDGET_BYTES
_bytes = 0
_upper = np.triu_indices(4)


def canonical_metadata(metadata):
    return json.dumps(metadata, sort_keys=True, separators=(',', ':'))


def compact_metadata(legacy):
    return {**legacy, 'training_cache_version': CACHE_FORMAT_VERSION,
            'replay_T': min(int(legacy['scenario_T']), int(legacy['max_episode_steps']) + 1)}


def entry_paths(roots, stem, metadata):
    fingerprint = hashlib.sha256(canonical_metadata(metadata).encode()).hexdigest()[:16]
    return [Path(root) / CACHE_NAMESPACE / fingerprint / (stem + '.npz') for root in roots]


def configure_memory_cache(budget_bytes=DEFAULT_MEMORY_BUDGET_BYTES):
    """Set the process-wide decoded-array budget; immediately evict excess data."""
    global _budget, _bytes
    if isinstance(budget_bytes, bool) or int(budget_bytes) != budget_bytes or budget_bytes < 0:
        raise ValueError('cache memory budget must be a nonnegative integer')
    with _lock:
        _budget = int(budget_bytes)
        while _entries and _bytes > _budget:
            _, (_, size) = _entries.popitem(last=False)
            _bytes -= size


def clear_memory_cache():
    global _bytes
    with _lock:
        _entries.clear()
        _bytes = 0


def memory_cache_info():
    with _lock:
        return {'bytes': _bytes, 'budget_bytes': _budget, 'entries': len(_entries)}


def _validate(metadata, arrays):
    if metadata.get('training_cache_version') != CACHE_FORMAT_VERSION:
        raise ValueError('unsupported training cache version')
    n, t = int(metadata['dyn_obs_num']), int(metadata['replay_T'])
    shapes = ((n, t, 4), (n, t), (n, t, 4, 4))
    for a, shape in zip(arrays, shapes):
        if a.dtype != np.float32 or a.shape != shape:
            raise ValueError('cache dtype/shape mismatch')
        if not np.isfinite(a).all():
            raise ValueError('nonfinite cached values')


def write_entry(path, metadata, hat, trust, covariance, *, compressed=True):
    """Atomically persist a float32 replay; never touch the legacy namespace."""
    path = Path(path)
    t = int(metadata['replay_T'])
    arrays = tuple(np.ascontiguousarray(np.asarray(a, dtype=np.float32)[:, :t])
                   for a in (hat, trust, covariance))
    _validate(metadata, arrays)
    h, trust, p = arrays
    # Bitwise symmetry also preserves signed zero; close symmetry is insufficient.
    symmetric = np.array_equal(p.view(np.uint32), p.swapaxes(-1, -2).copy().view(np.uint32))
    encoded = p[..., _upper[0], _upper[1]] if symmetric else p
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            saver = np.savez_compressed if compressed else np.savez
            saver(stream, dyn_hat_world=h, dyn_tk=trust, covariance=encoded,
                  covariance_encoding='upper10' if symmetric else 'full',
                  metadata_json=canonical_metadata(metadata))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _identity(path):
    stat = path.stat()
    return (os.path.normcase(os.path.abspath(path)), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def load_entry(path, metadata):
    """Validate on disk or return immutable decoded arrays for unchanged files."""
    global _bytes
    path = Path(path)
    with _lock:
        identity = _identity(path)
        key = identity + (canonical_metadata(metadata),)
        if key in _entries:
            _entries.move_to_end(key)
            return _entries[key][0]
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data['metadata_json'])) != metadata:
                raise ValueError('metadata mismatch')
            hat, trust = data['dyn_hat_world'], data['dyn_tk']
            encoding, encoded = str(data['covariance_encoding']), data['covariance']
            if encoding == 'upper10':
                shape = (int(metadata['dyn_obs_num']), int(metadata['replay_T']))
                if encoded.dtype != np.float32 or encoded.shape != shape + (10,):
                    raise ValueError('cache covariance dtype/shape mismatch')
                p = np.empty(shape + (4, 4), dtype=np.float32)
                p[..., _upper[0], _upper[1]] = encoded
                p[..., _upper[1], _upper[0]] = encoded
            elif encoding == 'full':
                p = encoded
            else:
                raise ValueError('unknown covariance encoding')
        arrays = (hat, trust, p)
        _validate(metadata, arrays)
        if _identity(path) != identity:
            raise ValueError('cache file changed while loading')
        for a in arrays:
            a.flags.writeable = False
        size = sum(a.nbytes for a in arrays)
        # Remove old revisions of the same path rather than retaining stale data.
        for old in list(_entries):
            if old[0] == key[0]:
                _, old_size = _entries.pop(old)
                _bytes -= old_size
        if size <= _budget:
            while _entries and _bytes + size > _budget:
                _, (_, old_size) = _entries.popitem(last=False)
                _bytes -= old_size
            _entries[key] = (arrays, size)
            _bytes += size
        return arrays
