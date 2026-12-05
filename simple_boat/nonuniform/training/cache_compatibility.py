"""Compatibility with the five strict receipts issued before the controller rename.

The two historical environment/trainer versions were recovered from Git and
compared with the reviewed versions. Oracle replay was checked against archived
entries after adding the separate TFE-DNS path.
Only the pinned receipts may reuse their original decode and metadata checks:
each entire NPZ (including metadata) must still match its audited SHA-256.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from .cache import CACHE_NAMESPACE


REVIEWED_SOURCE_SET = "8d751197d2e59313a6abf9248c29cdfcd18578418b1bb756072b2c0995d9714e"
REVIEWED_RECEIPTS = {
    "113123c865faf2bbb2085dc315f65a7a0e6a34cfac6a1da2972d9690d9d61151",
    "558e8b08b0111f7399d64f26d201ae47732020346fc1c5f43ce77ae1098a2824",
    "9610401d34e24b7d6fc35eeadf46f840b8ee461ef4e67bcbbda0ab0d34bb144e",
    "43f26df0543f8884294c4bdadfaae34925b15c058639d4e91a176f5e44420f35",
    "b0b27f2e32728ddff7d26af4faf18c6bb1bdcd6ff92788ec9ba505a8c717bd2d",
}


def reviewed_receipt(receipt, current_code, config):
    if config.get("trust", {}).get("mode", "oracle_tmse") != "oracle_tmse":
        return False
    civo = config.get("civo", {})
    if civo.get("enabled", False) or civo.get("shield_enabled", False):
        return False
    identity = hashlib.sha256(
        json.dumps(current_code, sort_keys=True).encode()
    ).hexdigest()
    return (
        identity == REVIEWED_SOURCE_SET
        and hashlib.sha256(receipt).hexdigest() in REVIEWED_RECEIPTS
    )


def verify_reviewed_files(directory, audit):
    root = directory / "ctra_ekf" / CACHE_NAMESPACE
    expected = audit["cache_sha256"]
    if (
        audit["cache_namespace"] != CACHE_NAMESPACE
        or len(expected) != audit["resets"]
        or len(expected) != audit["cache_file_count"]
    ):
        raise ValueError(f"cache audit inventory coverage mismatch: {directory}")

    def inspect(files):
        count = size = 0
        for path in files:
            key = path.relative_to(directory).as_posix()
            with path.open("rb") as handle:
                length = os.fstat(handle.fileno()).st_size
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if expected.get(key) != actual:
                raise ValueError(f"cache audit inventory changed: {path}")
            count += 1
            size += length
        return count, size

    def batches():
        batch = []

        def fail(error):
            raise error

        for folder, _, names in os.walk(root, onerror=fail):
            for name in names:
                if ".tmp" in name:
                    raise ValueError(f"unfinished cache file: {folder}/{name}")
                if name.endswith(".npz"):
                    batch.append(Path(folder) / name)
                    if len(batch) == 256:
                        yield batch
                        batch = []
        if batch:
            yield batch

    count = size = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for files, total_bytes in pool.map(inspect, batches()):
            count += files
            size += total_bytes
    if count != len(expected) or size != audit["cache_bytes"]:
        raise ValueError(f"cache audit inventory changed: {directory}")
