"""Offline truth/estimate encounter audit; never imported by reward or trainer.

Arrays must share sample time and target IDs. own is (T,6) x,y,psi,u,v,r;
targets are (T,N,4) world x,y,vx,vy. This evaluates the implemented behavioral
proxy, not complete legal compliance. A future trajectory is never passed into
the encounter engine: each update receives only that instant's observations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .encounter_classifier import ColregsEngine, Ownship


def audit_trajectories(own, truth, estimates):
    own, truth, estimates = (
        np.asarray(a, dtype=float) for a in (own, truth, estimates)
    )
    if (
        own.ndim != 2
        or own.shape[1] != 6
        or truth.ndim != 3
        or truth.shape[2] != 4
        or estimates.shape != truth.shape
        or len(truth) != len(own)
        or len(own) == 0
        or not all(np.all(np.isfinite(a)) for a in (own, truth, estimates))
    ):
        raise ValueError("require finite time-aligned own(T,6), truth/estimates(T,N,4)")
    engines = [ColregsEngine(), ColregsEngine()]
    agreements = comparisons = missing = spurious = 0
    confusion = {}
    outputs = []
    for k, state in enumerate(own):
        x, y, psi, u, v, _ = state
        c, s = np.cos(psi), np.sin(psi)
        ship = Ownship(x, y, psi, c * u - s * v, s * u + c * v)
        outputs = [
            engine.update(ship, {i: tuple(row) for i, row in enumerate(data[k])})
            for engine, data in zip(engines, (truth, estimates))
        ]
        roles = [
            {
                i: sample["role"]
                for i, sample in out["samples"].items()
                if sample["gate"] > 0
            }
            for out in outputs
        ]
        for target in roles[0].keys() | roles[1].keys():
            actual, estimated = (
                roles[0].get(target, "none"),
                roles[1].get(target, "none"),
            )
            comparisons += 1
            agreements += actual == estimated
            missing += actual != "none" and estimated == "none"
            spurious += actual == "none" and estimated != "none"
            key = actual + " -> " + estimated
            confusion[key] = confusion.get(key, 0) + 1
    return dict(
        samples=len(own),
        target_count=truth.shape[1],
        truth=outputs[0]["metrics"],
        estimated=outputs[1]["metrics"],
        role_comparisons=comparisons,
        role_agreement_rate=agreements / comparisons if comparisons else None,
        truth_active_estimate_missing=missing,
        estimate_active_truth_missing=spurious,
        role_confusion=confusion,
        meaning="implemented encounter proxy; not legal certification",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="NPZ with own, truth, estimates arrays"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        result = audit_trajectories(data["own"], data["truth"], data["estimates"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
