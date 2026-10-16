"""Tests for the Frenet full-state reset helpers (gymkhana/envs/reset/frenet_reset.py)."""

import gymnasium as gym
import numpy as np
import pytest

from gymkhana import drift_config, frenet_state, reset_at_state

MAP = "Spielberg"
NO_ACTION = np.zeros((1, 2))


def _make(config):
    return gym.make("gymkhana:gymkhana-v0", config=config)


@pytest.fixture
def make_env():
    """Factory for one-off envs, all closed after the test."""
    envs = []

    def factory(config):
        envs.append(_make(config))
        return envs[-1]

    yield factory
    for env in envs:
        env.close()


@pytest.fixture(scope="module")
def race_env():
    env = _make(drift_config(map=MAP))
    yield env
    env.close()


@pytest.fixture(scope="module")
def recover_env():
    env = _make(drift_config(map=MAP, training_mode="recover"))
    yield env
    env.close()


def test_frenet_state_wraps_arc_length(race_env):
    track = race_env.unwrapped.track
    length = track.centerline.spline.s[-1]

    np.testing.assert_allclose(frenet_state(track, s=length + 10.0), frenet_state(track, s=10.0), atol=1e-6)
    np.testing.assert_allclose(frenet_state(track, s=-5.0), frenet_state(track, s=length - 5.0), atol=1e-6)


# --- Race mode ---


@pytest.mark.parametrize("s, ey, ephi", [(0.0, 0.0, 0.0), (30.0, 0.4, -0.2), (60.0, -0.3, 0.3)])
def test_race_reset_sets_state(race_env, s, ey, ephi):
    reset_at_state(race_env, s=s, ey=ey, ephi=ephi, v=4.0, r=1.5, beta=0.2, delta=0.05)

    uw = race_env.unwrapped
    state = uw.sim.agents[0].state
    np.testing.assert_allclose(state[[2, 3, 5, 6]], [0.05, 4.0, 1.5, 0.2], atol=1e-6)  # delta, v, r, beta
    np.testing.assert_allclose(uw.track.cartesian_to_frenet(state[0], state[1], state[4]), [s, ey, ephi], atol=1e-2)

    race_env.step(NO_ACTION)  # reset went through the wrappers, so OrderEnforcing allows step()


def test_race_reset_reverse_direction(make_env):
    env = make_env(drift_config(map=MAP, track_direction="reverse"))
    reset_at_state(env, s=10.0, v=3.0)

    line = env.unwrapped.track.centerline_reversed
    expected = [*line.spline.calc_position(10.0), line.spline.calc_yaw(10.0)]
    np.testing.assert_allclose(env.unwrapped.sim.agents[0].state[[0, 1, 4]], expected, atol=1e-6)


def test_race_mode_requires_s(race_env):
    with pytest.raises(ValueError, match="needs s in race mode"):
        reset_at_state(race_env, v=4.0)


# --- Recover mode ---


@pytest.mark.parametrize("s", [None, 70.0])
def test_recover_reset_starts_a_running_episode(recover_env, s):
    reset_at_state(recover_env, s=s, v=4.0, r=2.0, beta=0.5)

    uw = recover_env.unwrapped
    expected_s = uw.recovery_s_init if s is None else s
    expected = frenet_state(uw.track, expected_s, v=4.0, r=2.0, beta=0.5)
    np.testing.assert_allclose(uw.sim.agents[0].state[:7], expected, atol=1e-6)

    _, _, _, truncated, _ = recover_env.step(NO_ACTION)
    assert not truncated


def test_recover_mode_rejects_s_past_s_max(recover_env):
    # s=-5 wraps to the end of the lap, which is also past recovery_s_max
    for s in [recover_env.unwrapped.recovery_s_max + 1.0, -5.0]:
        with pytest.raises(ValueError, match="recovery_s_max"):
            reset_at_state(recover_env, s=s)


# --- Unsupported envs ---


@pytest.mark.parametrize(
    "config, match",
    [
        (drift_config(map=MAP, track_direction="random"), "but track_direction='random'"),
        (
            drift_config(map=MAP, training_mode="recover", recovery_track_direction="random"),
            "but recovery_track_direction='random'",
        ),
        ({"map": MAP, "num_agents": 1, "model": "ks"}, "ST, STP, and STD"),
        # drift observations are single-agent only, so use the env defaults
        ({"map": MAP, "num_agents": 2}, "single-agent"),
    ],
    ids=["random_direction", "random_recovery_direction", "ks_model", "multi_agent"],
)
def test_rejects_unsupported_env(make_env, config, match):
    env = make_env(config)
    with pytest.raises(ValueError, match=match):
        reset_at_state(env, s=10.0)
