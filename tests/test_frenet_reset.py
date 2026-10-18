"""Tests for Frenet full-state resets: the "frenet_states" reset option and frenet_to_states.

The dict form and option validation are covered in test_reset_dict.py; recover-mode starts in test_recovery_mode.py.
"""

import gymnasium as gym
import numpy as np
import pytest

from gymkhana import drift_config, frenet_to_states
from gymkhana.envs import GKEnv

MAP = "Spielberg"
NO_ACTION = np.zeros((1, 2))


def _row(s, ey=0.0, ephi=0.0, v=0.0, r=0.0, beta=0.0, delta=0.0):
    """One 7-wide frenet_states row: [s, ey, delta, v, ephi, yaw_rate, slip_angle]."""
    return [s, ey, delta, v, ephi, r, beta]


def _frenet_reset(env, *rows, seed=None):
    return env.reset(seed=seed, options={"frenet_states": np.array(rows, dtype=float)})


@pytest.fixture
def make_env():
    """Factory for one-off envs, all closed after the test."""
    envs = []

    def factory(config):
        envs.append(gym.make("gymkhana:gymkhana-v0", config=config))
        return envs[-1]

    yield factory
    for env in envs:
        env.close()


# --- frenet_to_states ---


def test_frenet_to_states_wraps_arc_length(spielberg_drift_env):
    track = spielberg_drift_env.unwrapped.track
    length = track.centerline.spline.s[-1]

    def convert(s):
        return frenet_to_states(track, np.array([_row(s)]))

    np.testing.assert_allclose(convert(length + 10.0), convert(10.0), atol=1e-6)
    np.testing.assert_allclose(convert(-5.0), convert(length - 5.0), atol=1e-6)


@pytest.mark.parametrize("width", [5, 7, 9])
def test_frenet_to_states_converts_pose_columns_only(spielberg_drift_env, width):
    track = spielberg_drift_env.unwrapped.track
    frenet_states = np.array([[30.0, 0.2, 0.05, 4.0, 0.1, 1.0, 0.3, 11.0, 12.0][:width]])
    original = frenet_states.copy()

    states = frenet_to_states(track, frenet_states)

    np.testing.assert_allclose(states[0, [0, 1, 4]], track.frenet_to_cartesian(30.0, ey=0.2, ephi=0.1), atol=1e-9)
    other = [i for i in range(width) if i not in (0, 1, 4)]
    np.testing.assert_array_equal(states[:, other], original[:, other])
    np.testing.assert_array_equal(frenet_states, original)  # input not mutated


# --- Through env.reset ---


@pytest.mark.parametrize("s, ey, ephi", [(0.0, 0.0, 0.0), (30.0, 0.4, -0.2), (60.0, -0.3, 0.3)])
def test_race_reset_sets_state(spielberg_drift_env, s, ey, ephi):
    env = spielberg_drift_env
    _frenet_reset(env, _row(s, ey=ey, ephi=ephi, v=4.0, r=1.5, beta=0.2, delta=0.05))

    uw = env.unwrapped
    state = uw.sim.agents[0].state
    np.testing.assert_allclose(state[[2, 3, 5, 6]], [0.05, 4.0, 1.5, 0.2], atol=1e-6)  # delta, v, r, beta
    np.testing.assert_allclose(uw.track.cartesian_to_frenet(state[0], state[1], state[4]), [s, ey, ephi], atol=1e-2)

    env.step(NO_ACTION)  # reset went through the wrappers, so OrderEnforcing allows step()


def test_reset_uses_active_line_in_both_directions(make_env):
    # recover mode's reversed centerline is covered in test_recovery_mode.py
    env = make_env(drift_config(map=MAP, track_direction="random"))
    uw = env.unwrapped
    s, ey, ephi = 10.0, 0.4, -0.2
    seen = set()
    for seed in range(20):
        _frenet_reset(env, _row(s, ey=ey, ephi=ephi, v=3.0), seed=seed)
        line = uw.track.centerline_reversed if uw.direction_reversed else uw.track.centerline_regular
        x, y, yaw = uw.sim.agents[0].state[[0, 1, 4]]

        # ey is to the left of the active line's heading, and ephi offsets that heading
        psi = line.spline.calc_yaw(s)
        left = np.array([-np.sin(psi), np.cos(psi)])
        np.testing.assert_allclose(np.array([x, y]) - line.spline.calc_position(s), ey * left, atol=1e-6)
        np.testing.assert_allclose(yaw, psi + ephi, atol=1e-6)

        seen.add(uw.direction_reversed)
        if len(seen) == 2:
            break
    assert seen == {False, True}


@pytest.mark.parametrize(
    "model, params, num_agents",
    [("st", GKEnv.f1tenth_vehicle_params(), 2), ("stp", GKEnv.f1tenth_stp_vehicle_params(), 1)],
)
def test_reset_st_models(make_env, model, params, num_agents):
    # drift observations need STD and a single agent, so use the env defaults
    env = make_env({"map": MAP, "num_agents": num_agents, "model": model, "params": params})
    rows = [_row(30.0 + 10 * i, ey=0.2, ephi=0.1, v=4.0, r=1.0, beta=0.1, delta=0.05) for i in range(num_agents)]
    _frenet_reset(env, *rows)

    expected = frenet_to_states(env.unwrapped.track, np.array(rows))
    for agent, row in zip(env.unwrapped.sim.agents, expected):
        np.testing.assert_allclose(agent.state[:7], row, atol=1e-6)


def test_reset_ks_five_wide(make_env):
    env = make_env({"map": MAP, "num_agents": 1, "model": "ks"})
    env.reset(options={"frenet_states": np.array([[30.0, 0.2, 0.05, 4.0, 0.1]])})  # [s, ey, delta, v, ephi]

    x, y, yaw = env.unwrapped.track.frenet_to_cartesian(30.0, ey=0.2, ephi=0.1)
    np.testing.assert_allclose(env.unwrapped.sim.agents[0].state[:5], [x, y, 0.05, 4.0, yaw], atol=1e-6)
