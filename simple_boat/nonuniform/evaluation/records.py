"""Read and atomically write experiment records."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read_record(path):
    return json.loads(Path(path).read_bytes())


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _finite_fields(value):
    if isinstance(value, dict):
        return {key: _finite_fields(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_fields(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_record(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            _finite_fields(value), indent=2, default=json_value, allow_nan=False
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
