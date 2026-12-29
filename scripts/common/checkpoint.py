"""Save policies and observation normalization at matching steps."""
import pathlib
from stable_baselines3.common.callbacks import BaseCallback


class SaveCheckpointCallback(BaseCallback):
    def __init__(self, save_dir: str, save_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.save_dir = pathlib.Path(save_dir)
        self.save_freq = save_freq
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            step = self.num_timesteps
            path = self.save_dir / f"checkpoint_{step:07d}"
            vn = self.model.get_vec_normalize_env()
            self.model.save(str(path))
            if vn:
                vn.save(str(self.save_dir / f"vecnormalize_{step:07d}.pkl"))
        return True
