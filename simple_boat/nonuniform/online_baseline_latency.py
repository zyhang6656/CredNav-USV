"""Paired online-exact timing on 20 frozen nonuniform maps per density, training seed 0."""
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.build_latency_breakdown import COMPONENTS
from scripts.eval_helpers import load_vn
from scripts.figure2_cbf_vo_protocol import configure_timing_process
from scripts.model_loading import load_unified_policy
from .baseline_queue import CONFIGS, REFERENCE, RUNS, artifacts, training_config, BUDGET
from .evaluate import run_one_episode
from .run_external import evaluate_job
from simple_boat.nonuniform.evaluation.frozen_inputs import ROOT
from simple_boat.nonuniform.evaluation.records import sha256
from .vo_shaping.evaluate import write_csv
from .vo_shaping.multiseed import run_dir
from .vo_shaping.selection import select_checkpoint
from .vo_shaping.pipeline import ExclusiveLock

OUT = ROOT / "results/nonuniform_late_validation_best/online_latency"
METHODS = ("ppo", "hetero_ppo", "cwvl", "drl_vo", "lag_u", "colregs_mpcc")


def main():
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    ctypes.windll.kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    ctypes.windll.kernel32.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    controls = configure_timing_process()
    torch.set_num_threads(1)
    reference = json.loads((REFERENCE / "manifest.json").read_text())
    summary = []
    with ExclusiveLock(OUT / "timing.lock"):
        print(controls, flush=True)
        for method in METHODS:
            policy = None
            arm = {}
            if method in METHODS[:3]:
                best = select_checkpoint(run_dir(method, 0))
                policy = load_unified_policy(best["checkpoint"], device="cpu")
                vn = load_vn(best["vec_normalize"], missing_ok=False)
            elif method in BUDGET:
                arm.update(artifacts(method, RUNS / f"{method}_seed0", BUDGET[method]))
                arm["config"] = training_config(method, 0)
            else:
                arm["config"] = yaml.safe_load((CONFIGS / "colregs_mpc_baseline.yaml").read_text())
            samples = []
            for n in range(3, 11):
                items = reference["maps"][str(n)][:20]
                assert [i["seed"] for i in items] == list(range(20))
                kwargs = dict(reference["arms"][str(n)]["ppo_vo_shape"]["env_kwargs"],
                              filter_execution_mode="online_exact", kf_cache_mode="read_strict",
                              grid_map=np.zeros((32, 32), dtype=np.uint8))
                for item in items:
                    dest = OUT / method / f"obs{n}" / (item["name"] + ".npy")
                    if not dest.exists():
                        path = Path(item["path"])
                        assert sha256(path) == item["sha256"]
                        if policy is not None:
                            row = run_one_episode(model=policy, vn=vn, map_path=path, env_kwargs=kwargs,
                                                  seed=item["seed"], deterministic=True, max_steps=kwargs["max_episode_steps"])
                            steps = row["_latency_rows"]
                        else:
                            arm["env_kwargs"] = kwargs
                            row = evaluate_job((method, n, arm, path, item["seed"]))
                            steps = row["_step_rows"]
                        if not row["kf_cache_hit"] or not steps or not all(s["cache_exact_match"] for s in steps):
                            raise ValueError(f"Online cache validation failed: {method}/{path}")
                        values = np.array([[s[k] for k in (*COMPONENTS, "control_total_ms")] for s in steps])
                        if (not np.isfinite(values).all() or values.min() < 0 or values[:,0].sum() <= 0
                                or not np.allclose(values[:,:-1].sum(1), values[:,-1], atol=1e-9, rtol=0)):
                            raise ValueError(f"Invalid component times: {method}/{path}")
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest.with_suffix(".tmp.npy")
                        np.save(tmp, values)
                        tmp.replace(dest)
                    samples.append(np.load(dest)[:,-1])
                print(f"{method} obs{n} complete", flush=True)
            times = np.concatenate(samples)
            summary.append(dict(method=method, episodes=len(samples), steps=len(times), mean_ms=times.mean(),
                                p95_ms=np.percentile(times,95), p99_ms=np.percentile(times,99)))
            write_csv(OUT / "latency.csv", summary)


if __name__ == "__main__":
    main()


