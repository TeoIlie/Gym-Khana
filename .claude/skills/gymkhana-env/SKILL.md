---
name: gymkhana-env
description: Choose the right Gym-Khana env config and set the vehicle's initial state. Use when writing tests, prototypes, examples, or analysis scripts that create a Gym-Khana env with gym.make, or that need the car to start in a specific pose or dynamic state.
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

Use `reset_at_state` from `gymkhana`; do not build a `states` array by hand.

```python
from gymkhana import reset_at_state

obs, info = reset_at_state(env, s=0.0, v=4.0)                       # race start
obs, info = reset_at_state(env, ephi=0.1, v=4.0, r=2.0, beta=0.5)   # recover mode, s = recovery_s_init
```

- Arguments are a Frenet pose on the active centerline (`s` arc length, `ey` lateral offset, `ephi` heading
  offset from the track) plus speed `v`, yaw rate `r`, sideslip `beta`, and steering `delta`, in SI units
  and radians. All but `s` default to 0, and `s` wraps around the lap.
- Race mode requires `s`. Recover mode defaults `s` to `recovery_s_init` and rejects an `s` past
  `recovery_s_max`, so recovery starts are usually just `reset_at_state(env, v=..., r=..., beta=...)`.
- It resets through the wrapped env, so `env.step` works afterwards. Pass `seed=` to seed the reset.
- It supports single-agent envs and the ST, STP, and STD models, and needs a fixed direction: if
  `gym_config.yaml` sets `track_direction: "random"`, override it with `"normal"` or `"reverse"`.
- For anything else (KS 5-wide rows, STD 9-wide rows with wheel speeds, multi-agent), call
  `env.reset(options={"states": ...})` directly, using the row layouts in `DynamicModel.user_state_lens()`.
- `frenet_state(track, ...)` returns the 7-wide row without resetting, for building multi-agent arrays or
  inspecting a state.
