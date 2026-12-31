"""Watch a pretrained PPO policy drift around the "Drift" track.

Run from the repo root (no training dependencies needed):
    uv run --extra inference python examples/pretrained_drift.py

The policy is wandb run 6nyece2v, exported with train/export_onnx.py.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np

from gymkhana import drift_config
from gymkhana.inference import OnnxPolicyRunner

MODEL_PATH = Path(__file__).parent / "pretrained" / "drift_policy.onnx"
START = {"s": 0.0}  # standing start on the centerline
MAX_STEPS = 3000  # 30 s of sim time, about four laps


def make_config() -> dict:
    """Env config matching the one the policy was trained with."""
    return drift_config(
        map="Drift",
        track_direction="normal",
        sparse_width_obs=True,  # required: the policy expects 14 observation values
        num_beams=2,  # the policy doesn't use LiDAR
    )


def main():
    policy = OnnxPolicyRunner(str(MODEL_PATH))
    env = gym.make("gymkhana:gymkhana-v0", config=make_config(), render_mode="human")
    obs, info = env.reset(options={"frenet_states": START})

    for _ in range(MAX_STEPS):
        obs, reward, terminated, truncated, info = env.step(np.array([policy.predict(obs)]))
        env.render()
        if terminated or truncated:
            break

    env.close()


if __name__ == "__main__":
    main()
