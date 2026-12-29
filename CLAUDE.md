# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## About Gym-Khana

Gym-Khana is a high-fidelity simulation platform for 1/10th scale autonomous racing cars, built as a Gymnasium RL environment. The name is a play on words: "Gym" for RL Gymnasium and "Khana" from Gymkhana (drift/precision driving motorsport). It is a fork of the original f1tenth_gym project by UPenn, extended with drift dynamics, recovery training, MPC controllers, and RL training infrastructure.

### Autonomous Racing Context
The simulator models realistic vehicle dynamics, sensor data (LiDAR), and racing scenarios to enable development and testing of:
- **Path Planning**: Algorithms like Pure Pursuit (implemented in examples)
- **Control Systems**: Speed and steering control for high-speed racing
- **Perception**: LiDAR-based environment understanding
- **SLAM**: Simultaneous Localization and Mapping
- **Reinforcement Learning**: Training autonomous racing agents with PPO and other algorithms

### Research Applications
- **Multi-agent Racing**: Support for multiple competing vehicles
- **Safety Systems**: Collision detection and avoidance
- **Vehicle Dynamics**: Multiple models including kinematic, single-track, multi-body, and drift models
- **Sensor Simulation**: Accurate LiDAR ray-casting for perception research
- **Drifting**: STD (Single Track Drift) model with PAC2002 tire model for aggressive driving

## Development Commands

### Installation
Dependencies are managed with uv (`pyproject.toml` + `uv.lock`):
```bash
uv sync --group train                 # what most work needs: simulator, tests, training
uv sync --all-groups --no-group gpu   # everything with CPU-only torch (what CI runs)

# Or with pip (core dependencies only)
pip install -e .
```
Plain `uv sync` installs only the `dev` group. Other groups: `train`, `mpc` (casadi),
`examples` (omegaconf, pydantic), `docs`, and `cpu` for CPU-only torch (default torch is the CUDA build on
Linux). `--all-groups` alone fails because `cpu` and `gpu` conflict. `uv sync` removes every package not in
the requested groups, including a manually installed `acados_template`; use `uv run` or
`uv sync --inexact` to keep it. Add dependencies with `uv add` / `uv add --group <name>`, never by hand
editing the lock.

### Virtual Environment
uv creates an in-project virtual environment at `.venv/` and pins Python 3.12 via `.python-version`
(downloading it if needed). Always activate it before running commands, or prefix them with `uv run`:
```bash
source .venv/bin/activate
```

Note that some versions and older checkouts of this repo use `rl_env/` as the virtual environment
name instead of `.venv/`. If `.venv/` is absent, check for `rl_env/` and activate that
(`source rl_env/bin/activate`).

### Testing
Run all tests:
```bash
python3 -m pytest
```

Run specific test file:
```bash
python3 -m pytest tests/test_f110_env.py
```

Run specific test function:
```bash
python3 -m pytest tests/test_f110_env.py::test_function_name -v
```

The CI runs pytest for Python versions 3.10-3.12.

### Running Examples
```bash
cd examples
python3 waypoint_follow.py  # Pure Pursuit path following
python3 p_steer_controller.py  # Simple P controller for centerline following
python3 drift_debug.py  # Debug drift behavior with visualization
```

### Training Models
Main training script with multiple modes:
```bash
# Train a new model
python train/ppo_race.py --m t

# Evaluate a local model (uses latest wandb run if --path not specified)
python train/ppo_race.py --m e
python train/ppo_race.py --m e --path /path/to/model.zip

# Download model from wandb and evaluate
python train/ppo_race.py --m d --run_id <wandb_run_id>

# Continue training from existing model
python train/ppo_race.py --m c --path /path/to/model.zip --additional_timesteps 10000000
```

### Formatting/Linting
Uses `ruff` for formatting, linting, import sorting, and unused import removal.

Manual run:
```bash
ruff check --fix .  # lint + auto-fix (unused imports, import sorting)
ruff format .       # format (Black-compatible)
```

Pre-commit hooks run both automatically on `git commit` (configured in `.pre-commit-config.yaml`).

VSCode runs both on save via `.vscode/settings.json` (requires `charliermarsh.ruff` extension).

Configuration (`pyproject.toml` under `[tool.ruff]`):
- Line length: 120 characters
- Target: Python 3.10+
- Lint rules: E (pycodestyle), F (pyflakes/unused imports), W (warnings), I (isort)
──
### Documenting Changes
After implementing a user-facing feature, config option, behaviour change, or user-visible fix, run the
`document-change` skill before reporting the work as done. It updates `CHANGELOG.md` `[Unreleased]`, the
matching `docs/*.rst` page, `README.md` for headline features, and adds a `docs/adr/` record when the change
involved a real design choice. Skip it for pure refactors, tests, and internal-only changes, unless the change
chose between real design alternatives or tried an approach and dropped it; then run it for the decision record
alone.

## Architecture Overview

Before changing a subsystem, check `docs/adr/README.md` for relevant decision records. If a record conflicts
with the code, trust the code and flag the mismatch. Don't commit implementation plans; record lasting decisions
as an ADR instead.

### Core Autonomous Vehicle Components

**GKEnv** (`gymkhana/envs/gymkhana_env.py`): Main gymnasium environment implementing F1/10th vehicle simulation with realistic dynamics. This is the entry point for creating environments via `gym.make('gymkhana:gymkhana-v0', config={...})`.

**Dynamic Models** (`gymkhana/envs/dynamic_models/`): Four vehicle dynamics models:
- **KS (Kinematic Single Track)**: `kinematic.py` - Simplest model, pure kinematics without tire forces
- **ST (Single Track)**: `single_track.py` - Single-track dynamics model without explicit tire model
- **MB (Multi-Body)**: `multi_body/` - Most detailed model with full tire modeling, may be overkill for RL
- **STD (Single Track Drift)**: `single_track_drift/` - Single-track dynamics + Pacejka PAC2002 tire model for drift simulation (recommended for RL drift training)

**Observation System** (`gymkhana/envs/observation.py`): Factory pattern for different observation types including "rl" and "drift" observations. Supports lookahead curvature sampling and normalization.

**Action System** (`gymkhana/envs/action.py`): Handles different control input types like `["speed", "steering_angle"]` or `["accl", "steering_angle"]`.

**Laser Models** (`gymkhana/envs/laser_models.py`): LiDAR simulation with ray-casting for autonomous perception. Includes TTC (Time-To-Collision) calculations.

**Collision Models** (`gymkhana/envs/collision_models.py`): Safety-critical collision detection systems with support for predictive TTC-based collision checking or Frenet-based collision checking.

**Base Classes** (`gymkhana/envs/base_classes.py`): Core simulation infrastructure:
- `RaceCar`: Handles physics and laser scan of single vehicle
- `Simulator`: Multi-agent simulation orchestrator
- Step method at line 503 defines core simulation loop

**Track System** (`gymkhana/envs/track/`): Racing circuit definitions with centerline and raceline support. Includes cubic spline interpolation for smooth trajectories.

**Reset System** (`gymkhana/envs/reset/`): Different reset strategies for RL training including random static resets and map-based resets.

**Rendering** (`gymkhana/envs/rendering/`): Visualization support using pygame and PyQt with debug visualization options.

### RL Training Infrastructure

**Configuration** (`train/config/`):
- `env_config.py`: Centralized Gym environment and RL parameter configuration
- `rl_config.yaml`: RL hyperparameters (n_envs, learning rate, batch size, etc.)
- `gym_config.yaml`: Gym environment parameters (map, model, timestep, etc.)
- Key functions:
  - `get_drift_test_config()`: Configuration for testing drift-trained models
  - `get_drift_train_config()`: Configuration for training drift models

**Training Scripts** (`train/`):
- `ppo_race.py`: training script for racing
- `ppo_recover.py`: training script for recovery
- `ppo_example.py`: Simpler example PPO training script
- `train_common.py`: Shared training workflow (TrainingProfile dataclass, train/eval/download/continue logic)
- `train_utils.py`: Shared utilities for output directory management, environment creation, and callbacks

### Package Structure
- **gymkhana/**: Main package following gymnasium RL environment interface
- **examples/**: Reference implementations of autonomous racing algorithms
- **train/**: RL training scripts and configuration
- **tests/**: Comprehensive test suite including model validation
- **maps/**: Racing track definitions (real-world inspired circuits)
- **docs/adr/**: Architecture decision records: what was chosen, what was rejected and why

### Key Dependencies for Autonomous Systems
- **gymnasium**: RL environment interface for agent training
- **stable-baselines3**: PPO and other RL algorithms
- **wandb**: Experiment tracking and model logging
- **numba**: JIT compilation for real-time performance in control loops
- **pygame/PyQt6**: Real-time visualization for algorithm development and debugging
- **numpy/scipy**: Mathematical foundations for control and estimation algorithms

## Important Configuration Options

### Choosing a config
Never hand-write a full env config. Start from one of these and override only the keys you need:

- **`drift_config(map=..., **overrides)`** (`gymkhana/presets.py`): the standard drift setup used for
  training. Read the function for its current values.
- **`train/config/env_config.py`**: `get_drift_test_config()`, `get_drift_train_config()`,
  `get_recovery_test_config()`, `get_recovery_train_config()`. These are `drift_config` plus the experiment
  settings in `gym_config.yaml` (map, track pool, track direction, debug renders; domain randomization for
  train). They change whenever that YAML is edited for an experiment.
- **`GKEnv.default_config()`**: the env's built-in defaults, which any key left out of a partial dict falls
  back to. These are the original f1tenth defaults, not the drift setup.

The `gymkhana-env` skill says which one to use for tests, prototypes, analysis, and training.

```python
from gymkhana import drift_config

env = gym.make("gymkhana:gymkhana-v0", config=drift_config(map="Drift", track_direction="reverse"))
```

### Starting the car in a specific state
Use the `frenet_states` reset option (handled in `GKEnv.reset`) instead of converting a pose to Cartesian by hand.
It is the `states` array with the pose columns 0, 1, 4 as `[s, ey, ephi]` on the active centerline. For hand-written
starts, pass it (or `poses` / `states`) as a dict keyed by column name; values left out are 0:

```python
obs, info = env.reset(options={"frenet_states": {"s": 96.0, "v": 4.0, "ephi": 0.1, "yaw_rate": 2.0, "slip_angle": 0.5}})
```

The `gymkhana-env` skill covers the column names, required keys, and limits.

### Reading the car's state
In scripts and examples, read per-step state from `info` (`reset` and `step` both return it), not from
`env.unwrapped` internals like `_frenet_cache` or `sim.agents`:

```python
s = info["agent_0"]["frenet"]["s"]                 # also "ey", "ephi"; "frenet_raceline" with a raceline reference
slip = info["agent_0"]["vehicle_state"]["slip"]    # standard_state keys; omega_front/omega_rear on STD
track_length = env.unwrapped.track_length      # centerline s wrap; raceline_length for frenet_raceline
```
Tests and `gymkhana/envs/` may still read internals directly.

### Frequently overridden keys
- `model`: `ks`, `st`, `stp`, `mb`, or `std` (drift, PAC2002 tires).
- `control_input`: order-independent; the action array is always `[steer, longitudinal]`.
- `observation_config`: `{"type": ...}` with `drift_real`, `drift`, `rl`, `frenet_dynamic_state`, and others
  (see `observation_factory`). Models trained before 2026-05-14 use `drift` with `accl` control.
- `predictive_collision`: `True` for TTC collision checking, `False` for Frenet-based boundary checks.
- `wall_deflection`: `False` treats track edges as boundaries, `True` as walls.
- Debug rendering: `render_track_lines`, `render_lookahead_curvatures`, `debug_frenet_projection`. Pass
  `render_mode="human"` to `gym.make`, not inside `config`.
- `record_obs_min_max`: records observation min/max for tuning normalization bounds.

The `drift_real_vref` observation type appends `raceline_vxs` — the raceline's precomputed
velocity profile (`vx_mps` in `<map>_raceline.csv`) sampled ahead of the car in m/s, starting at
the car's own arc length. It is indexed along the raceline, so it requires
`frenet_reference: 'raceline'` and a map that ships a raceline.

```python
config = {
    'observation_config': {'type': 'drift_real_vref', 'frenet_reference': 'raceline'},
    'raceline_vx_n_points': 15,  # Number of velocity samples (default: 15)
    'raceline_vx_ds': 0.4,  # Spacing between samples in meters (default: 0.4m)
}
```

Debug with breakpoints by looping through environment steps (see `examples/drift_debug.py`).

### Saving Frames and Videos

Press `P` in a render window to save the current frame under `figures/frames/` (gitignored), or call
`env.unwrapped.save_frame(path=None, scale=None)` from a script. The pyqt6 renderer re-renders the window
at `screenshot_scale` times its on-screen size (`rendering.yaml`, default 4 → a 3200x3760 png from the
default 800px window), so text and vector shapes stay sharp. The pygame renderer can only save at window
resolution; raise `window_size` there instead.

```python
config = {
    'render_config': {'screenshot_scale': 8, 'show_ctr_debug': False, 'show_info': False},
}
```

Press `R` to start recording a video to `figures/videos/` (gitignored), and press `R` again to stop. The
window title shows `● REC` while recording. You can also pass `--record` to `train/ppo_race.py` /
`train/ppo_recover.py` in modes `e`, `d`, `x` to record the whole evaluation episode, or call
`env.unwrapped.start_recording(path=None)` / `stop_recording()` from a script. Frames are sampled in sim time
at `video_fps` (`rendering.yaml`, default 30), so playback is real time in both `human` and `human_fast`
modes, and one video continues across episode resets. `video_scale` (default 1) supersamples like
`screenshot_scale` (pyqt6 only; values above 2 slow the sim). The mp4 (`mp4v` codec) is only playable once
recording stops: press `R`, let the episode end, or call `env.close()`. The pyqt6 renderer makes Ctrl+C kill
the process immediately, so a recording still in progress is lost.

## Branches and Fork History

- Original `f1tenth_gym` branch `main` → renamed to `f1tenth_main_original` in this fork
- Original `f1tenth_gym` branch `rl_example` → renamed to `main` in this fork (active development branch)
- This fork actively extends the RL capabilities of the original project

## Vehicle Parameters

Vehicle parameters are defined in YAML files in `gymkhana/envs/params/`:
- `f1tenth_st.yaml`: 1/10 scale F1TENTH car (ST model)
- `f1tenth_std.yaml`: 1/10 scale F1TENTH car (STD model), identified with v1 of the 3D-printed tire covers
- `f1tenth_std_drift_bias.yaml`: STD model hand-tuned in simulation to drift more easily
- `f1tenth_std_covers_v2.yaml`: STD model, identified with v2 of the 3D-printed tire covers (provisional)
- `f1fifth.yaml`: 1/5 scale F1FIFTH car
- `fullscale.yaml`: Full-scale vehicle from CommonRoad

Access parameters via class methods on `GKEnv`:
```python
GKEnv.f1tenth_vehicle_params()      # ST model params
GKEnv.f1tenth_std_vehicle_params()  # STD model params (recommended for drift)
GKEnv.f1fifth_vehicle_params()      # 1/5 scale params
GKEnv.fullscale_vehicle_params()    # Full-scale params
```

The script `examples/analysis/model_validation/test_f1tenth_std_params.py` creates comparison figures and parameter YAML dumps in `figures/analysis/tire_params/`.

## Map Management

Maps are managed through a two-tier system:
- **Local `maps/` directory**: git submodule from https://github.com/TeoIlie/F1TENTH_Racetracks — used for development
- **User cache `~/.gymkhana/maps/`**: auto-downloaded from GitHub releases for pip-installed users

The download URL is configured in `gymkhana/envs/track/track_utils.py::MAPS_URL`.

### `maps/` runs in its own Python 3.8 environment

The `maps/` submodule is **not** installable into the parent simulator's uv env. Its scripts (`extract_centerline.py`, `extract_raceline.py`, `mirror_centerline.py`, `convert_to_grayscale.py`) depend on a strict pin set mirroring [ETH race_stack](https://github.com/ForzaETH/race_stack)'s Docker stack: `trajectory_planning_helpers==0.76`, `scipy==1.6.3`, `quadprog==0.1.7`, `numpy==1.22.4`. None of these have wheels for Python 3.10+, which is why the parent simulator (uv, Python 3.10–3.12) and `maps/` (pyenv, Python 3.8.18) live in entirely separate environments and never share dependencies.

Dependency management in `maps/`:
- `.python-version` → contents `maps`; pyenv-virtualenv auto-activates the venv whenever a shell is inside `maps/`
- `requirements.txt` → race_stack-style loose pins (with the critical ones — numpy, scipy, quadprog, tph — frozen)
- `requirements.lock.txt` → exact-version lockfile (preferred for reproducibility)
- **No `pyproject.toml`, no lockfile, no `setup.py`** — the directory is a script bundle, not a Python package. `pip install -e maps/` will fail by design; the correct flow is `cd maps && pip install -r requirements.lock.txt` inside the `maps` pyenv venv.

Full bootstrap (pyenv install, system apt deps, venv creation, smoke test) is documented in `maps/README.md` under the Install section. The short version: install `pyenv` + `pyenv-virtualenv`, install Ubuntu build deps (`build-essential libssl-dev libopenblas-dev gfortran ...`), `pyenv install 3.8.18`, `pyenv virtualenv 3.8.18 maps`, `cd maps`, `pip install -r requirements.lock.txt`.

**Known gotchas** (full troubleshooting in `maps/README.md`):
- `tph 0.76` hard-pins `quadprog==0.1.7`. If pip serves a stale locally-built wheel from cache, `import quadprog` raises `undefined symbol: _Z7qpgen2_...`. Fix: `pip install --no-cache-dir --force-reinstall --no-binary=quadprog quadprog==0.1.7`, then restore `cython<3` and `numpy==1.22.4` (which `--force-reinstall` will clobber).
- When regenerating the lockfile, **always** run `PYTHONPATH= pip freeze --local > requirements.lock.txt`. A sourced ROS environment otherwise leaks ~150 ROS2 packages (`ament-*`, `rclpy`, `nav2-*`, etc.) into the freeze, producing a lockfile that fails on every fresh install.

The post-training script `train/extract_global_track_norm_bounds.py` lives in the parent repo (not `maps/`) because it imports from `train.train_utils`.

## Wandb Integration

Models and training runs are logged to: https://wandb.ai/teo-altum-quinque-queen-s-university/projects

## Known Platform Issues

- **Windows**: Must use Python 3.8 due to compilation dependencies
- **macOS Big Sur+**: May need `pip3 install pyglet==1.5.11` for OpenGL framework compatibility (ignore gym version warning)
