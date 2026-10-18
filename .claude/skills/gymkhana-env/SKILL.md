---
name: gymkhana-env
description: Choose the right Gym-Khana env config and set the vehicle's initial state. Use when writing tests, prototypes, examples, or analysis scripts that create a Gym-Khana env with gym.make, or that need the car to start in a specific pose or dynamic state, and when deciding whether a unit test needs a full env at all.
---

# Create a Gym-Khana env

Never hand-write a full config dict. Start from one of the three sources below and override only the keys
the task needs, so the env matches what the project actually runs.

## 1. Pick the config source

| Context | Use |
|---|---|
| New unit tests, prototypes, and examples of drift/STD behaviour | `drift_config(map=..., **overrides)` from `gymkhana` |
| Tests of env internals, other models, or multi-agent behaviour (ST, KS, MB, 2+ agents, no observation) | A partial dict on top of `GKEnv.default_config()` |
| Rendering or reproducing the current experiment's env | `get_drift_test_config()` / `get_recovery_test_config()` |
| Training code | `get_drift_train_config()` / `get_recovery_train_config()` |
| Evaluating or analysing a trained model | A `train/config/env_config.py` test config (or the controller's `get_env_config()`) with the trained model's settings pinned |

- **`drift_config`** (`gymkhana/presets.py`) is the standard drift setup used for training. Read it for its
  current values. Prefer it for tests, since it does not change between experiments.
- **`GKEnv.default_config()`** is what any key left out of a partial dict falls back to: the original
  f1tenth defaults, not the drift setup. Read it for the current values, and name every key the test
  depends on.
- **`train/config/env_config.py` functions** are `drift_config` plus `train/config/gym_config.yaml`
  (map, track pool, `track_direction`, debug renders; domain randomization in the train configs only). That
  YAML is edited for every experiment, so do not use these in unit tests that assert exact values.

## 2. Override, don't rewrite

- Pass overrides as keyword args (`drift_config(map="IMS", track_direction="normal")`) or set single keys on
  the returned dict.
- Use `GKEnv.f1tenth_std_vehicle_params()` and the other `GKEnv.*_params()` methods instead of hand-written
  params. Pin `params` when a test or analysis depends on exact physics.
- For a trained model, pin the observation type and control input it was trained with. Models trained
  before 2026-05-14 use `drift` with `["accl", "steering_angle"]`; later ones use `drift_real` with `speed`.
  See `EVAL_PARAMS`, `EVAL_OBS_TYPE`, and `EVAL_CONTROL_INPUT` in `examples/analysis/beta_r_avg_plot.py`.
- Never edit `train/config/*.yaml` or `gymkhana/presets.py` to make a test or prototype work.
- Pass `render_mode="human"` to `gym.make`, not inside `config`.

## 3. Start the car in a specific state

Use the `frenet_states` reset option for a start on the track (Frenet pose), `states` for a Cartesian pose with
a dynamic state, and `poses` for a Cartesian pose at rest. Each takes a dict keyed by column name or an array
in column order:

| Option | Columns (array order and dict keys) | Required in the dict |
|---|---|---|
| `poses` | `x, y, yaw` | all |
| `states` | `x, y, delta, v, yaw, yaw_rate, slip_angle, omega_f, omega_r` | `x, y, yaw` |
| `frenet_states` | `s, ey, delta, v, ephi, yaw_rate, slip_angle, omega_f, omega_r` | `s` |

```python
env.reset(options={"frenet_states": {"s": 0.0, "v": 4.0}})                                    # race start
s0 = env.unwrapped.recovery_s_init
env.reset(options={"frenet_states": {"s": s0, "v": 4.0, "ephi": 0.1, "yaw_rate": 2.0, "slip_angle": 0.5}})
```

- Use the dict form for starts written by hand. Use arrays for computed or recorded states (sysid replay,
  states captured from `env.unwrapped.sim.agents[i].state`); write the column layout as a comment next to a
  hand-written array, since `delta` and `v` come before `yaw` / `ephi`.
- `s` is arc length on the active centerline, `ey` the lateral offset (positive to the left), `ephi` the
  heading offset from the track, all in SI units and radians. `s` wraps around the lap.
- Dict values left out are 0. Leaving out `omega_f` and `omega_r` lets STD derive them from `v`. Unknown keys,
  missing required keys, and keys the model does not have (`yaw_rate` on KS) raise a `ValueError`.
- Arrays take one row per agent, at a width the model accepts (`DynamicModel.user_state_lens()`: KS 5,
  ST/STP 7, STD 7 or 9). Dict values are scalars (shared by all agents) or one value per agent.
- In recover mode a start past `recovery_s_max` is rejected (any option); `s` does not default to
  `recovery_s_init`.
- Call `env.reset` on the wrapped env, so `env.step` works afterwards. Plain `options` values also work through
  SB3's `VecEnv.set_options`.
- The Frenet pose is on the centerline active after the reset, so with `track_direction: "random"` it
  follows the direction drawn for that episode.
- `frenet_to_states(track, frenet_states)` (from `gymkhana`) converts a `frenet_states` array without
  resetting, for expected values in tests or for inspecting a state.

## 4. In unit tests, build a full env only when the test needs one

`gym.make` takes about 0.4 s per env (track, simulator, observation, and reset setup), while `env.reset` on an
existing env takes about 1 ms. The first reset in a process also pays about 1 s of one-off numba compilation,
which later envs do not repeat. Use the cheapest option that still exercises the code under test:

1. **No env.** Call the component directly:
   - Frenet and track geometry: `Track.from_track_name(...)` (about 0.16 s) with `frenet_to_states`,
     `frenet_to_cartesian`, `cartesian_to_frenet` (`tests/test_track.py`, and the `frenet_to_states` tests in
     `tests/test_frenet_reset.py`).
   - Dynamics: the model functions such as `vehicle_dynamics_st` (`tests/test_dynamics.py`).
   - Actions, LiDAR, collisions: `CarAction(...)`, `ScanSimulator2D(...)`, `get_vertices` / `collision`
     (`tests/test_action.py`, `tests/test_scan_sim.py`, `tests/test_collision_checks.py`).
   - Pure helpers such as `print_obs_min_max_stats` (`tests/test_obs_min_max.py`).
2. **A stub.** When code only reads a few attributes, pass a `SimpleNamespace` or `Mock` with just those
   (the env-like namespace in `tests/test_obs_min_max.py`, `MockTrack` and the mock env in
   `tests/test_lookahead_widths.py`).
3. **A shared env.** For behaviour that needs a real env (reset, step, reward, done, observations), build
   each distinct config once, at the widest scope its users share:
   - Across files: the session fixtures in `tests/conftest.py` (`spielberg_drift_env` for `drift_config`,
     `spielberg_base_env`, `spielberg_std_env`, `spielberg_std_env_unnormalized`). Check these before adding a
     file-level fixture with the same config.
   - Across one file: a module-scoped pytest fixture, or in a `unittest` file with several classes,
     `setUpModule` / `tearDownModule` storing the env in a module global (`tests/test_recovery_mode.py`).
   - Within one class: a class-scoped fixture (`tests/test_get_reward.py`) or `setUpClass`. Never build an env
     in `setUp`, which runs once per test.
   - Start each test with `env.reset(seed=...)`, in `setUp` or at the top of the test. It costs about 1 ms,
     makes the test deterministic, and clears per-episode state left by earlier tests.
   - Set internal state directly on `env.unwrapped` instead of stepping to reach it
     (`tests/test_get_reward.py` sets `last_s` and `_frenet_cache`, then calls `_get_reward()`), and mock
     methods with `patch.object` so they restore themselves.
   - `reset` does not undo config-level changes: `update_params`, `configure`, `set_recovery_ranges`,
     `update_map`, and attributes set by hand all persist. A test that needs one of these gets its own env.
4. **A fresh env**, only when the test needs a config no shared env has. Build it inside that test and close
   it afterwards (`self.addCleanup(env.close)` in `unittest`, the `make_env` factory fixture in
   `tests/test_frenet_reset.py`), and reuse it across parametrized cases with the same config. Tests that
   expect `__init__` to reject a config are cheap (about 0.02 s) when the check runs early, before the
   track and simulator load, so place new config validation there.

To check a test file:
- Run `python3 -m pytest <file> --durations=0` before and after a change. A setup or call of about 0.4 s is
  an env build. The first test in a process also carries about 1 s of one-off compilation, so do not try to
  remove that.
- If tests share an env, run one class on its own and the classes in reverse order
  (`pytest <file>::ClassB <file>::ClassA`) to confirm no test depends on state left by another.
