"""Reuse payload validation only after verifying every audited file's bytes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path


def cache_inventory(cache_dir: Path) -> dict:
    from simple_boat.nonuniform.training.cache import CACHE_NAMESPACE
    cache_dir = Path(cache_dir)
    audit = json.loads((cache_dir / 'strict_audit.json').read_text(encoding='utf-8'))
    if audit.get('status') != 'pass' or audit.get('mode') != 'read_strict':
        raise ValueError('payload reuse requires a passed strict audit')
    root = cache_dir / 'ctra_ekf' / CACHE_NAMESPACE
    files = []
    for path in root.rglob('*'):
        if path.is_file():
            if '.tmp' in path.name:
                raise ValueError(f'temporary cache file: {path}')
            if path.suffix == '.npz':
                files.append(path)
    files.sort()
    keys = {p.relative_to(cache_dir).as_posix() for p in files}
    if keys != set(audit['cache_sha256']) or keys != set(audit['cache_metadata_sha256']):
        raise ValueError('cache inventory changed since payload audit')
    print(f'[AUDIT] {cache_dir}: SHA256 verification of {len(files)} files; reuse validated payloads', flush=True)

    def digest(path):
        before = path.stat()
        with path.open('rb') as stream:
            value = hashlib.file_digest(stream, 'sha256').hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'cache changed during verification: {path}')
        return path.relative_to(cache_dir).as_posix(), value, after.st_size

    hashes, size = {}, 0
    # Bounded batches avoid queuing 190k futures and keep memory use low.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(files), 2048):
            for key, value, length in pool.map(digest, files[start:start + 2048]):
                if value != audit['cache_sha256'][key]:
                    raise ValueError(f'cache bytes changed since payload audit: {key}')
                hashes[key] = value
                size += length
            if start % 10240 == 0:
                print(f'[AUDIT] verified {len(hashes)}/{len(files)}', flush=True)
    return dict(cache_namespace=CACHE_NAMESPACE, cache_file_count=len(files),
                cache_bytes=size, cache_sha256=hashes,
                cache_metadata_sha256=audit['cache_metadata_sha256'], temporary_files=[])
