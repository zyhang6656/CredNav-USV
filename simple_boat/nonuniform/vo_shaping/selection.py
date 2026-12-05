"""Default policy for the nonuniform VO-shaping comparison."""
import csv
import math
from pathlib import Path

from simple_boat.nonuniform.evaluation.records import sha256

STEPS = tuple(range(3_000_000, 5_000_001, 500_000))
RULE = "late_validation_best_3m_5m"

def select_checkpoint(directory):
    directory = Path(directory)
    log = directory / "logs/eval/eval_metrics.csv"
    scores = {}
    with log.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            step = int(row["timestep"])
            if step in STEPS:
                score = float(row["strict_success_rate"])
                if step in scores or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"Invalid validation record at {step} in {log}")
                scores[step] = score
    if set(scores) != set(STEPS):
        raise ValueError(f"Incomplete validation window in {log}")
    step = max(STEPS, key=scores.__getitem__)
    folder = directory / "checkpoints"
    ck = folder / f"checkpoint_{step}.zip"
    vn = folder / f"vecnormalize_{step}.pkl"
    return dict(checkpoint_selection=RULE, selected_step=step, validation_score=scores[step],
                checkpoint=str(ck.resolve()), checkpoint_sha256=sha256(ck),
                vec_normalize=str(vn.resolve()), vec_normalize_sha256=sha256(vn),
                validation_log=str(log.resolve()), validation_log_sha256=sha256(log))
