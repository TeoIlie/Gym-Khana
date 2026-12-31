"""Check that the shipped pretrained policy still fits the env config used by its example."""

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("onnxruntime", reason="needs the inference extra or the train group")

from examples.pretrained_drift import MODEL_PATH, make_config
from gymkhana.inference import OnnxPolicyRunner


def test_pretrained_policy_matches_env_spaces():
    # No reset or step: they load the numba-compiled functions, which takes seconds
    policy = OnnxPolicyRunner(str(MODEL_PATH))
    env = gym.make("gymkhana:gymkhana-v0", config=make_config())
    try:
        assert env.observation_space.shape == (policy.obs_dim,)
        action = np.array([policy.predict(env.observation_space.sample())])
        assert action.shape == env.action_space.shape
    finally:
        env.close()
