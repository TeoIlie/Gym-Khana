"""Tests for the poses, states, and frenet_states reset options, in array and dict form.

Recover-mode starts are covered in test_recovery_mode.py.
"""

import gymnasium as gym
import numpy as np
import pytest

from gymkhana import drift_config
from gymkhana.envs import GKEnv
from gymkhana.envs.reset import reset_option_to_array

MAP = "Spielberg"
KS, ST, STD = (5,), (7,), (7, 9)


@pytest.fixture
def env(spielberg_drift_env):
    return spielberg_drift_env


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


def _state_after(env, **options):
    env.reset(options=options)
    return env.unwrapped.sim.agents[0].state.copy()


def _cartesian(track, frenet_row):
    """The states row for a frenet_states row: pose columns 0, 1, 4 converted, the rest unchanged."""
    row = list(frenet_row)
    row[0], row[1], row[4] = track.frenet_to_cartesian(row[0], row[1], row[4])
    return row


# --- reset_option_to_array (no env) ---


@pytest.mark.parametrize(
    "option, values, widths, expected",
    [
        ("poses", {"x": 1.0, "y": 2.0, "yaw": 0.5}, (3,), [1.0, 2.0, 0.5]),
        ("states", {"x": 1.0, "y": 2.0, "yaw": 0.5, "v": 4.0}, STD, [1.0, 2.0, 0.0, 4.0, 0.5, 0.0, 0.0]),
        ("frenet_states", {"s": 9.0, "ephi": 0.1, "slip_angle": 0.3}, STD, [9.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.3]),
        ("frenet_states", {"s": 9.0, "v": 4.0}, KS, [9.0, 0.0, 0.0, 4.0, 0.0]),
        ("frenet_states", {"s": 9.0, "omega_f": 1.0, "omega_r": 2.0}, STD, [9.0, 0, 0, 0, 0, 0, 0, 1.0, 2.0]),
    ],
    ids=["poses", "states", "frenet_states", "ks_width", "std_wheel_speeds"],
)
def test_dict_places_columns_and_defaults_to_zero(option, values, widths, expected):
    np.testing.assert_array_equal(reset_option_to_array(option, values, widths, num_agents=1), [expected])


@pytest.mark.parametrize(
    "option, values, widths, match",
    [
        ("states", {"x": 1.0, "y": 2.0}, STD, r"needs \['yaw'\]"),
        ("frenet_states", {"v": 4.0}, STD, r"needs \['s'\]"),
        ("frenet_states", {"s": 1.0, "x": 1.0}, STD, r"Unknown 'frenet_states' keys \['x'\]"),
        ("poses", {"x": 1.0, "y": 2.0, "yaw": 0.0, "v": 4.0}, (3,), r"Unknown 'poses' keys \['v'\]"),
        ("frenet_states", {"s": 1.0, "yaw_rate": 1.0}, KS, r"\['yaw_rate'\] are not supported"),
        (
            "frenet_states",
            {"s": 1.0, "omega_f": 1.0, "omega_r": 1.0},
            ST,
            r"\['omega_f', 'omega_r'\] are not supported",
        ),
    ],
    ids=["missing_pose", "missing_s", "mixed_frames", "dynamics_in_poses", "ks_has_no_yaw_rate", "st_no_wheel_speeds"],
)
def test_rejects_invalid_dicts(option, values, widths, match):
    with pytest.raises(ValueError, match=match):
        reset_option_to_array(option, values, widths, num_agents=1)


def test_multi_agent_dict_takes_scalars_and_sequences():
    array = reset_option_to_array("frenet_states", {"s": [10.0, 20.0], "v": 3.0}, STD, num_agents=2)
    np.testing.assert_array_equal(array[:, [0, 3]], [[10.0, 3.0], [20.0, 3.0]])


@pytest.mark.parametrize("value", [np.zeros((1, 4)), np.zeros(3), np.zeros((2, 3))])
def test_rejects_wrong_array_shapes(value):
    with pytest.raises(ValueError, match=r"must be a dict keyed by column name, or an array of shape \(1, 3\)"):
        reset_option_to_array("poses", value, (3,), num_agents=1)


def test_array_is_copied():
    value = np.ones((1, 3))
    reset_option_to_array("poses", value, (3,), num_agents=1)[:] = 0.0
    np.testing.assert_array_equal(value, np.ones((1, 3)))


# --- Through env.reset ---


def test_dict_and_array_forms_match(env):
    frenet = _state_after(env, frenet_states={"s": 30.0, "ey": 0.2, "v": 4.0, "yaw_rate": 1.0})
    np.testing.assert_array_equal(
        frenet, _state_after(env, frenet_states=np.array([[30.0, 0.2, 0.0, 4.0, 0.0, 1.0, 0.0]]))
    )

    x, y, yaw = frenet[[0, 1, 4]]
    states = _state_after(env, states={"x": x, "y": y, "yaw": yaw, "v": 4.0, "yaw_rate": 1.0})
    np.testing.assert_array_equal(states, frenet)

    poses = _state_after(env, poses={"x": x, "y": y, "yaw": yaw})
    np.testing.assert_array_equal(poses, _state_after(env, poses=np.array([[x, y, yaw]])))


@pytest.mark.parametrize("s, ey, ephi", [(0.0, 0.0, 0.0), (30.0, 0.4, -0.2), (60.0, -0.3, 0.3)])
def test_frenet_start_sets_state(env, s, ey, ephi):
    state = _state_after(
        env, frenet_states={"s": s, "ey": ey, "ephi": ephi, "delta": 0.05, "v": 4.0, "yaw_rate": 1.5, "slip_angle": 0.2}
    )

    uw = env.unwrapped
    np.testing.assert_allclose(state[[2, 3, 5, 6]], [0.05, 4.0, 1.5, 0.2], atol=1e-6)  # delta, v, r, beta
    np.testing.assert_allclose(uw.track.cartesian_to_frenet(state[0], state[1], state[4]), [s, ey, ephi], atol=1e-2)

    env.step(np.zeros((1, 2)))  # reset went through the wrappers, so OrderEnforcing allows step()


def test_frenet_start_uses_active_line_in_both_directions(make_env):
    # recover mode's reversed centerline is covered in test_recovery_mode.py
    env = make_env(drift_config(map=MAP, track_direction="random"))
    uw = env.unwrapped
    s, ey, ephi = 10.0, 0.4, -0.2
    seen = set()
    for seed in range(20):
        env.reset(seed=seed, options={"frenet_states": {"s": s, "ey": ey, "ephi": ephi, "v": 3.0}})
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
def test_frenet_start_st_models(make_env, model, params, num_agents):
    # drift observations need STD and a single agent, so use the env defaults
    env = make_env({"map": MAP, "num_agents": num_agents, "model": model, "params": params})
    # [s, ey, delta, v, ephi, yaw_rate, slip_angle]
    rows = [[30.0 + 10 * i, 0.2, 0.05, 4.0, 0.1, 1.0, 0.1] for i in range(num_agents)]
    env.reset(options={"frenet_states": np.array(rows)})

    for agent, row in zip(env.unwrapped.sim.agents, rows):
        np.testing.assert_allclose(agent.state[:7], _cartesian(env.unwrapped.track, row), atol=1e-6)


def test_frenet_start_ks_five_wide(make_env):
    env = make_env({"map": MAP, "num_agents": 1, "model": "ks"})
    row = [30.0, 0.2, 0.05, 4.0, 0.1]  # [s, ey, delta, v, ephi]
    env.reset(options={"frenet_states": np.array([row])})

    np.testing.assert_allclose(env.unwrapped.sim.agents[0].state[:5], _cartesian(env.unwrapped.track, row), atol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"frenet_states": {"s": 0.0}, "poses": {"x": 0.0, "y": 0.0, "yaw": 0.0}},
        {"frenet_states": np.zeros((1, 7)), "states": np.zeros((1, 7))},
    ],
    ids=["dicts", "arrays"],
)
def test_reset_options_mutually_exclusive(env, options):
    with pytest.raises(ValueError, match="at most one of"):
        env.reset(options=options)


def test_errors_surface_through_reset(env):
    with pytest.raises(ValueError, match="Unknown 'frenet_states' keys"):
        env.reset(options={"frenet_states": {"s": 0.0, "yaw": 0.0}})
    with pytest.raises(ValueError, match=r"'frenet_states' must be a dict keyed by column name, or an array of shape"):
        env.reset(options={"frenet_states": np.zeros((1, 6))})


@pytest.mark.parametrize("key", ["poses", "states", "frenet_states"])
def test_none_option_rejected(env, key):
    with pytest.raises(ValueError, match=f"'{key}' is None; leave it out of the reset options"):
        env.reset(options={key: None})
