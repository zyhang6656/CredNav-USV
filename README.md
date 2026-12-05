# CredNav-USV

Simulation code, maps and trained policies for *Credibility-Aware Learning and Control for Safe USV Navigation under Perception Uncertainty*.

![CWVL, CWVL with CBF-VO and CWVL with CoReCBF-QP on the same ten-target encounter](docs/assets/ten-target.gif)

Ten moving target ships share the same encounter geometry and perception mismatch across the three panels. CWVL and CWVL with CBF-VO collide at 9.0 and 9.8 seconds. CWVL with CoReCBF-QP reaches the goal at 27.0 seconds.

## Installation and case replay

Run the following commands from this directory using Python 3.13. The training configurations use CUDA-enabled PyTorch. Evaluation runs on CPU.

```shell
python -m pip install -r requirements.txt
python -m scripts.benchmark cache --counts 10 --maps 8
python -m scripts.benchmark test --counts 10 --maps 8 --arm base
python -m scripts.benchmark test --counts 10 --maps 8 --arm cbf_vo
python -m scripts.benchmark test --counts 10 --maps 8 --arm corecbf
python -m scripts.case_figures
```

The first four experiment commands generate and replay the case with CWVL seed 3. The plotting command uses the archived case trajectories, control constraints and margins in `case/` to regenerate figures 7–10 and the animation.

## Maps and training

| Directory | Contents |
|---|---|
| `data/train/` | 4,000 maps with 3–6 target ships |
| `data/validation/` | 800 independent maps for checkpoint selection |
| `data/test/` | 800 maps shared by the six methods |
| `data/generalization/` | 800 maps with 7–10 targets, including `obs10/map_008.npz` |
| `templates/` | Source templates organized by the same four splits |
| `configs/training/` | CWVL, Hetero-PPO and MSE-PPO configurations |
| `configs/experiments/` | DRL-VO, Lag-U and COLREGs-MPCC parameters |
| `models/<method>/seedN/` | Published checkpoint and associated artifacts |

Cache generation writes under `cache/<split>/`. To rebuild just the ten-target example, run `python -m scripts.training maps --map-prefix data/generalization/obs10/map_008.npz`.

The release contains 4,000 training maps, 800 validation maps, 800 test maps with 3–6 targets and 800 generalization maps with 7–10 targets. Map checksums are in `data/maps.csv`. To rebuild maps from templates, run `python -m scripts.training maps`. The generator writes to `regenerated/`. The option `--map-prefix` restricts generation to matching paths in `data/map_generation.csv`.

```shell
python -m scripts.training cache --workers 4
python -m scripts.training train --method cwvl --seed 0
python -m scripts.training select --method cwvl --seed 0
```

The cache command precomputes the binned mismatch candidates and strictly reads them back for training and validation. Repeat training and selection for seeds 0 through 4 and methods `drl_vo`, `lag_u`, `ppo` (MSE-PPO), `hetero_ppo` and `cwvl`. The PPO methods select the highest strict validation success rate at 3.0, 3.5, 4.0, 4.5 or 5.0 million steps, breaking ties in favor of the earliest checkpoint. DRL-VO uses its final 5-million-step checkpoint and Lag-U its final 1-million-step checkpoint. Selection exports to `trained_models/`. Pass `--models trained_models` to evaluate those models.

## Full evaluation

The following PowerShell commands evaluate all five seeds of each learning method and the deterministic COLREGs-MPCC controller on the same 800 test maps. The cache stores each map's filter replay and mismatch settings. The episode seed is the map index within its target count.

```powershell
python -m scripts.benchmark cache --counts 3 4 5 6 7 8 9 10
foreach ($method in 'drl_vo','lag_u','ppo','hetero_ppo','cwvl') {
    foreach ($seed in 0..4) {
        python -m scripts.benchmark test --method $method --seed $seed --output outputs/main
    }
}
python -m scripts.benchmark test --method colregs_mpcc --output outputs/main
foreach ($arm in 'base','cbf_vo','corecbf') {
    python -m scripts.benchmark test --method cwvl --seed 3 --arm $arm --counts 7 8 9 10 --output outputs/generalization
}
```

Each run writes a CSV containing per-map outcomes, minimum separation, path length and COLREGs event counts. Use separate output directories for different map subsets. Success requires goal arrival and at least 2 m true separation throughout the episode. The 25 released models, normalization files and PPO validation logs are indexed by method and seed in [the model manifest](models/manifest.json). See [manuscript results](docs/results/RESULTS.md) for the published comparison.

