"""
Tests for the StanleyController variants in examples/controllers/steer_controller.py.

Pure unit tests: they build env configs and feed hand-made observations, but never create an env.
"""

import numpy as np
import pytest

# examples.controllers also imports the SB3-based LearnedController
pytest.importorskip("stable_baselines3", reason="needs the train group")

from examples.controllers import create_controller
from examples.controllers.steer_controller import (
    RACELINE_VX_N_POINTS,
    SPEED_SCALE,
    STANLEY_PRESETS,
    TARGET_SPEED,
    StanleyController,
)

# Stand-in for the drift_real part of the observation. compute_speed only reads the raceline
# velocity window at the tail, so any length works.
DRIFT_REAL_PART = np.zeros(27)


@pytest.mark.parametrize(
    "controller_type, obs_type, frenet_reference",
    [
        ("stanley", "drift_real", "centerline"),
        ("stanley_race", "drift_real_vref", "raceline"),
    ],
)
def test_presets_select_observation(controller_type, obs_type, frenet_reference):
    config = StanleyController(**STANLEY_PRESETS[controller_type]).get_env_config()

    assert config["observation_config"] == {"type": obs_type, "frenet_reference": frenet_reference}


def test_stanley_preset_is_previous_controller():
    """The "stanley" preset must stay the original controller, which the recovery baselines depend on."""
    controller = StanleyController(**STANLEY_PRESETS["stanley"])

    assert (controller.k, controller.k_soft, controller.k_heading) == (0.1, 0.1, 1.0)
    assert controller.compute_speed(DRIFT_REAL_PART) == TARGET_SPEED == 1.5


def test_race_preset_follows_raceline_speed():
    """With a flat velocity window the nearest sample binds, so the command is speed_scale * v."""
    controller = StanleyController(**STANLEY_PRESETS["stanley_race"])
    obs = np.concatenate([DRIFT_REAL_PART, np.full(RACELINE_VX_N_POINTS, 4.0)])

    assert controller.compute_speed(obs) == pytest.approx(SPEED_SCALE * 4.0)


def test_factory_builds_presets():
    controller = create_controller("stanley_race", map="Drift")

    assert isinstance(controller, StanleyController)
    assert controller.frenet_reference == "raceline"
