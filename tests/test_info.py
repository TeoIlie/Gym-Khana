"""Tests for the per-agent state in the ``info`` dict and the ``track_length`` / ``raceline_length`` properties.

These are the public way for external scripts to read the car's state, so the tests pin the key layout
and check the values against the env internals they are copied from.
"""

from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest

from gymkhana import drift_config

FRENET_KEYS = {"s", "ey", "ephi"}
STD_STATE_KEYS = {"x", "y", "delta", "v_x", "v_y", "yaw", "yaw_rate", "slip", "omega_front", "omega_rear"}
RESET_OPTIONS = {"frenet_states": {"s": 5.0, "v": 2.0}}


@pytest.fixture
def env(spielberg_drift_env):
    spielberg_drift_env.reset(seed=0, options=RESET_OPTIONS)
    return spielberg_drift_env


@pytest.fixture(scope="module")
def raceline_env():
    env = gym.make(
        "gymkhana:gymkhana-v0",
        config=drift_config(map="Drift", observation_config={"type": "drift_real", "frenet_reference": "raceline"}),
    )
    yield env
    env.close()


def _frenet_array(frenet):
    return [frenet[k] for k in ("s", "ey", "ephi")]


def _assert_matches_env(env, agent_info):
    """Check an agent's info entry against the env internals it is copied from."""
    assert set(agent_info["frenet"]) == FRENET_KEYS
    np.testing.assert_allclose(_frenet_array(agent_info["frenet"]), env.unwrapped._frenet_cache[0])
    assert set(agent_info["vehicle_state"]) == STD_STATE_KEYS
    assert agent_info["vehicle_state"] == dict(env.unwrapped.sim.agents[0].standard_state)
    assert agent_info["lap_count"] == env.unwrapped.lap_counts[0]
    assert "frenet_raceline" not in agent_info


def test_reset_and_step_info_hold_agent_state(env):
    _, info = env.reset(seed=0, options=RESET_OPTIONS)
    assert info["agent_0"]["frenet"]["s"] == pytest.approx(5.0, abs=0.1)
    _assert_matches_env(env, info["agent_0"])

    _, _, _, _, info = env.step(np.array([[0.1, 2.0]]))
    _assert_matches_env(env, info["agent_0"])


def test_info_values_are_copies(env):
    """Stored info must not change when the env steps again."""
    _, info = env.reset(seed=0, options=RESET_OPTIONS)
    agent_info = info["agent_0"]
    s0, v0 = agent_info["frenet"]["s"], agent_info["vehicle_state"]["v_x"]

    for _ in range(10):
        env.step(np.array([[0.1, 2.0]]))

    assert (agent_info["frenet"]["s"], agent_info["vehicle_state"]["v_x"]) == (s0, v0)
    assert type(agent_info["vehicle_state"]) is dict


def test_frenet_raceline_with_raceline_reference(raceline_env):
    _, info = raceline_env.reset(seed=0, options=RESET_OPTIONS)
    frenet_raceline = info["agent_0"]["frenet_raceline"]
    assert set(frenet_raceline) == FRENET_KEYS
    np.testing.assert_allclose(_frenet_array(frenet_raceline), raceline_env.unwrapped._frenet_cache_raceline[0])


def test_track_and_raceline_length(env):
    track = env.unwrapped.track
    assert env.unwrapped.track_length == pytest.approx(track.centerline.spline.s[-1])
    assert env.unwrapped.raceline_length == pytest.approx(track.raceline.spline.s[-1])
    assert env.unwrapped.raceline_length != pytest.approx(env.unwrapped.track_length)


def test_raceline_length_raises_without_raceline(env):
    # A map without <map>_raceline.csv: Track falls back to the centerline object
    track = env.unwrapped.track
    with patch.object(track, "raceline_regular", track.centerline_regular):
        with pytest.raises(ValueError, match="no raceline"):
            env.unwrapped.raceline_length
