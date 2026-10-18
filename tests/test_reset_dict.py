"""Tests for the dict form of the poses, states, and frenet_states reset options."""

import numpy as np
import pytest

from gymkhana.envs.reset import reset_dict_to_array

KS, ST, STD = (5,), (7,), (7, 9)

# --- reset_dict_to_array (no env) ---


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
def test_places_columns_and_defaults_to_zero(option, values, widths, expected):
    np.testing.assert_array_equal(reset_dict_to_array(option, values, widths, num_agents=1), [expected])


@pytest.mark.parametrize(
    "option, values, widths, match",
    [
        ("states", {"x": 1.0, "y": 2.0}, STD, r"needs \['yaw'\]"),
        ("poses", {"x": 1.0, "y": 2.0}, (3,), r"needs \['yaw'\]"),
        ("frenet_states", {"v": 4.0}, STD, r"needs \['s'\]"),
        ("frenet_states", {"s": 1.0, "x": 1.0}, STD, r"Unknown 'frenet_states' keys \['x'\]"),
        ("states", {"x": 1.0, "y": 2.0, "yaw": 0.0, "speed": 4.0}, STD, r"Unknown 'states' keys \['speed'\]"),
        ("poses", {"x": 1.0, "y": 2.0, "yaw": 0.0, "v": 4.0}, (3,), r"Unknown 'poses' keys \['v'\]"),
        ("frenet_states", {"s": 1.0, "yaw_rate": 1.0}, KS, r"\['yaw_rate'\] are not supported"),
        (
            "frenet_states",
            {"s": 1.0, "omega_f": 1.0, "omega_r": 1.0},
            ST,
            r"\['omega_f', 'omega_r'\] are not supported",
        ),
        ("frenet_states", {"s": 1.0, "omega_f": 1.0}, STD, "omega_f and omega_r together"),
    ],
    ids=[
        "missing_pose",
        "poses_missing",
        "missing_s",
        "mixed_frames",
        "typo",
        "dynamics_in_poses",
        "ks_has_no_yaw_rate",
        "st_has_no_wheel_speeds",
        "half_wheel_speeds",
    ],
)
def test_rejects_invalid_dicts(option, values, widths, match):
    with pytest.raises(ValueError, match=match):
        reset_dict_to_array(option, values, widths, num_agents=1)


def test_multi_agent_scalars_and_sequences():
    array = reset_dict_to_array("frenet_states", {"s": [10.0, 20.0], "v": 3.0}, STD, num_agents=2)
    np.testing.assert_array_equal(array[:, [0, 3]], [[10.0, 3.0], [20.0, 3.0]])

    with pytest.raises(ValueError, match="key 's' must be a scalar or have num_agents=2 values"):
        reset_dict_to_array("frenet_states", {"s": [1.0, 2.0, 3.0]}, STD, num_agents=2)


# --- Through env.reset ---


@pytest.fixture
def env(spielberg_drift_env):
    return spielberg_drift_env


def _state_after(env, **options):
    env.reset(options=options)
    return env.unwrapped.sim.agents[0].state.copy()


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


@pytest.mark.parametrize(
    "key, value",
    [
        ("poses", np.zeros((1, 4))),
        ("poses", np.zeros(3)),
        ("poses", [[0.0, 0.0, 0.0]]),
        ("frenet_states", np.zeros((1, 6))),
        ("frenet_states", np.zeros((2, 7))),
        ("frenet_states", np.zeros(7)),
    ],
)
def test_arrays_validated(env, key, value):
    with pytest.raises(ValueError, match=f"'{key}' must be a dict keyed by column name, or a numpy array"):
        env.reset(options={key: value})


def test_dict_errors_surface_through_reset(env):
    with pytest.raises(ValueError, match="Unknown 'frenet_states' keys"):
        env.reset(options={"frenet_states": {"s": 0.0, "yaw": 0.0}})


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
