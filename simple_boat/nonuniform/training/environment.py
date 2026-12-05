"""Training-only adapter around the frozen nonuniform EKF environment."""
import inspect
import math
import numpy as np
from simple_boat.nonuniform.environment import USVEnvMinimal
from .colregs import ColregsConfig, EncounterReward
from . import cache

BURST_WINDOW_POLICY = 'complete_window_steps_1_to_horizon_v1'


def burst_candidate_scan_end(max_episode_steps, trajectory_frames, duration):
    """Exclusive start bound; observations are indexed 0..H, steps 1..H."""
    last_step = min(int(max_episode_steps), int(trajectory_frames) - 1)
    return max(1, last_step - max(1, int(duration)) + 2)


class USVEnvTraining(USVEnvMinimal):
    def __init__(self, *args, colregs_reward_weight=3.0, colregs_config=None,
                 colregs_truth_audit=False, compact_cache=True,
                 compact_cache_compressed=True,
                 compact_cache_memory_budget_bytes=cache.DEFAULT_MEMORY_BUDGET_BYTES,
                 **kwargs):
        self.compact_cache = bool(compact_cache)
        self.compact_cache_compressed = bool(compact_cache_compressed)
        cache.configure_memory_cache(compact_cache_memory_budget_bytes)
        if not math.isfinite(colregs_reward_weight) or colregs_reward_weight < 0:
            raise ValueError('colregs_reward_weight must be finite and nonnegative')
        # Bind positional base options too; never silently permit perfect-truth observations.
        bound = inspect.signature(USVEnvMinimal.__init__).bind(self,*args,**kwargs)
        if bound.arguments.get('use_filter',True) is not True:
            raise ValueError('USVEnvTraining requires use_filter=True')
        bound.arguments['rc_colregs_enabled'] = True
        bound.arguments['rc_colregs_reward_weight'] = 0.
        self.colregs_reward_weight = float(colregs_reward_weight)
        config = ColregsConfig(**colregs_config) if isinstance(colregs_config,dict) else colregs_config
        self.encounter_reward = EncounterReward(config)
        self.truth_encounter_audit = EncounterReward(config) if colregs_truth_audit else None
        USVEnvMinimal.__init__(*bound.args,**bound.kwargs)

    def _uses_compact_cache(self):
        return self.compact_cache and self.filter_execution_mode == 'precomputed'

    def _kf_cache_metadata(self):
        metadata = super()._kf_cache_metadata()
        metadata['burst_window_policy'] = BURST_WINDOW_POLICY
        return cache.compact_metadata(metadata) if self._uses_compact_cache() else metadata

    def _configure_path_progress_burst_from_replay(self):
        """Retain the original candidate distribution inside the full-window bound."""
        ni = self.noise_injector
        if self.dyn_traj is None or not str(ni.start_mode).startswith('path_progress'):
            return super()._configure_path_progress_burst_from_replay()
        original_horizon = ni._effective_horizon
        scan_end = burst_candidate_scan_end(
            min(self.max_episode_steps, original_horizon), len(self.dyn_traj),
            ni.burst_duration_steps)
        forced = getattr(self, 'forced_burst_start_step', None)
        if forced is not None and not 1 <= int(forced) < scan_end:
            raise ValueError('forced burst window exceeds the episode horizon')
        # Restrict only candidate search, not filtering or episode duration.
        ni._effective_horizon = scan_end
        try:
            super()._configure_path_progress_burst_from_replay()
        finally:
            ni._effective_horizon = original_horizon

    def _resolve_kf_cache_paths(self):
        if not self._uses_compact_cache():
            return super()._resolve_kf_cache_paths()
        metadata = self._kf_cache_metadata()
        stem = (self._current_scenario_path.stem if self._current_scenario_path is not None
                else f"manual_{metadata['scenario_digest'][:12]}")
        return cache.entry_paths(self.kf_cache_dirs, stem, metadata), metadata

    def _load_filter_cache(self):
        if not self._uses_compact_cache():
            return super()._load_filter_cache()
        if not self._kf_cache_read_enabled():
            return False
        paths, metadata = self._resolve_kf_cache_paths()
        self._kf_cache_path = paths[0] if paths else None
        last_miss = f"missing cache entry {', '.join(map(str, paths))}"
        for path in paths:
            try:
                arrays = cache.load_entry(path, metadata)
            except Exception as exc:
                last_miss = f'failed to load {path}: {exc}'
                continue
            self.dyn_hat_world, self.dyn_tk, self.dyn_P_world = [list(a) for a in arrays]
            self._kf_cache_path = path
            self._kf_cache_hit = True
            return True
        if self._kf_cache_strict_read_enabled():
            raise RuntimeError(f'Strict KF replay cache miss: {last_miss}')
        return False

    def _write_filter_cache(self):
        if not self._uses_compact_cache():
            return super()._write_filter_cache()
        if not self._kf_cache_write_enabled() or not self.dyn_hat_world:
            return
        # The inherited generator has already filtered the entire source horizon.
        # Trim only storage, preserving horizon-dependent noise and trust semantics.
        path, metadata = self._resolve_kf_cache_path()
        self._kf_cache_path = path
        try:
            cache.write_entry(path, metadata, self.dyn_hat_world, self.dyn_tk,
                              self.dyn_P_world, compressed=self.compact_cache_compressed)
        except PermissionError:
            # Match the legacy concurrent-writer behavior on Windows.
            pass

    def reset(self, *args, **kwargs):
        self.encounter_reward.reset()
        if self.truth_encounter_audit is not None:
            self.truth_encounter_audit.reset()
        return super().reset(*args,**kwargs)

    def _estimated_world_targets(self):
        h = float(self.ship_state[2])
        rot = np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]])
        return {key:np.concatenate((self.ship_state[:2]+rot@np.array([e['dx'],e['dy']]),rot@np.array([e['vx'],e['vy']])))
                for key,e in self.obstacle_estimates.items()}

    def step(self, action):
        obs, base_reward, terminated, truncated, info = super().step(action)
        # Same-time post-transition estimates; no trajectory, hidden commands, or truth access.
        result = self.encounter_reward.update(self.ship_state[:5],self._estimated_world_targets(),self.dt)
        for key,value in list(info.items()):
            if key.startswith('colregs_') or key in ('r_colregs','rc_colregs_enabled'):
                info['legacy_'+key] = value
        info.update({'training_colregs_'+k:v for k,v in result.items() if k != 'encounters'})
        info['training_colregs_encounters'] = result['encounters']
        penalty = self.colregs_reward_weight * result['penalty']
        info['training_base_reward'] = float(base_reward)
        info['r_training_colregs'] = -float(penalty)
        if self.truth_encounter_audit is not None:
            # Independent online audit; current dyn_pos only, not future dyn_traj.
            targets = {i:np.asarray(row[:4],dtype=float) for i,row in enumerate(self.dyn_pos)}
            audit = self.truth_encounter_audit.update(self.ship_state[:5],targets,self.dt)
            info.update({'truth_colregs_'+k:v for k,v in audit.items() if k != 'encounters'})
        return obs,float(base_reward-penalty),terminated,truncated,info
