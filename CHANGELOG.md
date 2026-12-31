# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Pretrained drift policy**: watch a trained PPO policy drift right after cloning, without training or a wandb account, with `uv run --extra inference python examples/pretrained_drift.py`. The policy is committed as `examples/pretrained/drift_policy.onnx` and needs only `onnxruntime`. It is not part of the PyPI package.

## [2.0.1] - 2026-12-29

### Fixed
- **Map downloads are safe across processes**: when several processes needed the same uncached map, one could load it half-extracted and fail with `FileNotFoundError: It could not load track ...`. An interrupted extraction could also leave a partial map that later runs treated as complete. Maps now appear in `~/.gymkhana/maps/` only once fully extracted. A partial map left by an earlier version is not repaired: if a map still fails to load, delete `~/.gymkhana/maps/<track>` and it is downloaded again.

## [2.0.0] - 2026-12-29

### Breaking changes
- **Default vehicle parameters changed**: `GKEnv.f1tenth_std_vehicle_params()` now returns the values identified from real driving data, and `GKEnv.f1tenth_vehicle_params()` has new actuator limits, so the same code gives a different simulation. For STD, peak lateral friction `tire_p_dy1` drops from 1.101 to 0.2903, `s_max` rises from 0.5 to 0.52, `sv_max` from 3.2 to 6.5531, `a_max` from 5.0 to 7.3614, steering lag is on (`T_steer`), and the unused keys `mu`, `C_Sf`, `C_Sr` and `h` are gone. For ST, `a_max` drops from 9.51 to 6.0, `s_max` rises from 0.4189 to 0.52 and `sv_max` from 3.2 to 4.95. Actions and observations normalized by these limits are scaled differently, so policies trained on 1.2.0 need its parameters (pass them as `params`) or retraining.
- **Command observation features renamed**: `curr_vel_cmd` is now `integrated_vel_cmd` and requires `accl` control, raising a `ValueError` otherwise. `prev_accl_cmd` and `curr_accl_cmd` are now `prev_throttle_cmd` and `curr_throttle_cmd`, and hold the raw longitudinal action instead of the acceleration computed from it. The `drift` observation type uses these features, so it now needs `accl` control; use `drift_real` with `speed` control.
- **`dynamic_state` includes `linear_vel_y`**: the observation has one more entry.
- **Default recovery ranges changed**: `recovery_v_range` is `[1, 5]` (was `[2, 12]`), `recovery_beta_range` is ±0.523 (was ±0.349), `recovery_r_range` is ±1.571 (was ±0.785) and `recovery_yaw_range` is ±0.96 (was ±0.785). Recovery results aren't comparable with 1.2.0 unless you set the old ranges.
- **Dynamics functions take `VehicleParams`**: `vehicle_dynamics_ks`, `_ks_cog`, `_st` and `_std` and the tire formulas are JIT-compiled and take a `VehicleParams` tuple instead of a dict. To pass a dict, use the `vehicle_dynamics_*_py` wrappers. Change parameters on a live env with `update_params`; editing the dict in place has no effect. See `docs/adr/0012-jit-dynamics-with-namedtuple-params.md`.
- **`None` reset options raise**: `env.reset(options={"poses": None})` previously fell back to a random start; it now raises a `ValueError`, as `"states": None` already did, and so does `"frenet_states": None`. Leave the key out of `options` for the default start (random, or the sampled recovery start in recover mode).
- **`TrackSpec` is a plain dataclass**: the `YamlDataClassConfig` methods it inherited (`load`, `to_dict`, `schema`, ...) are gone.
- **System identification moved out**: it now lives in [gymkhana-sysid](https://github.com/TeoIlie/gymkhana-sysid), which depends on this package. It was never part of the PyPI package. `examples/analysis/trim_bag.py` moved with it. The `sysid` dependency group is removed, and SALib is in the `train` group.

### Added
- **`frenet_states` reset option**: start cars at a Frenet pose on the active centerline, e.g. `env.reset(options={"frenet_states": {"s": 96.0, "v": 4.0, "yaw_rate": 2.0}})`. It takes the same columns as `states`, with `s, ey, ephi` in place of `x, y, yaw`. Only one of `poses`, `states`, or `frenet_states` may be passed per reset. In recover mode, a start past `recovery_s_max` raises a `ValueError`, and the env now rejects the KS and MB models and a `recovery_s_init` at or past `recovery_s_max`.
- **Dict form for reset options**: `poses`, `states`, and `frenet_states` also accept a dict keyed by column name, e.g. `{"x": x, "y": y, "yaw": yaw, "v": 4.0}`. Columns left out are 0, except the pose (`x, y, yaw`, or `s` for `frenet_states`), and STD derives the wheel speeds from `v` unless `omega_f, omega_r` are given. Unknown keys and keys the model lacks raise a `ValueError`. Array starts may now be any array-like, and a malformed `poses` raises a `ValueError` instead of an `AssertionError`.
- **`log_std` schedule for fresh training**: linearly anneals the policy's `log_std` from `init` to `end` across `total_timesteps` via a new `LogStdScheduleCallback`, mitigating the stochastic-vs-deterministic train/eval gap that arises when SB3's default `log_std_init=0` (σ=1.0 over normalized actions) lets the actor mean drift to a noise-dependent attractor — i.e. a policy that scores well on noisy rollouts but fails under deterministic eval. Configured via the `log_std_schedule` block in `train/config/rl_config.yaml` (keys `init`, `end`); comment out the block to disable. `log_std` is frozen at training start so the schedule fully controls action noise. Applies only to fresh training (`--m t`); `--m c` and `--m f` continue to use the existing `transfer_reset_log_std` knob. Scheduled target is logged to wandb as `train/log_std_scheduled`. Default `n_eval_episodes` bumped from 5 to 15 to reduce variance in eval metrics when verifying the fix.
- **Domain randomization for vehicle parameters**: per-episode multiplicative Gaussian perturbation `θ' = θ · X`, `X ~ N(1, σ)` clipped at `±dr_clip_k·σ`. Configured via the `domain_randomization` gym key as a flat `{param: sigma}` dict; wired into training configs only (eval uses nominal params). Coupled-param support: randomizing `lf`/`s_max`/`sv_max` auto-derives `lr`/`s_min`/`sv_min` to preserve wheelbase and symmetry. See `docs/adr/0011-domain-randomization-per-episode.md`.
- **First-order steering actuator lag**: optional exact zero-order-hold first-order lag on `SteeringAngleAction`, gated by the `T_steer` YAML key (seconds). When enabled, replaces the bang-bang controller with the exact closed-form solution of `δ̇ = (δ_ref − δ)/T_steer`, encoded as a steering velocity so the existing constant-sv integrator reproduces it without any dynamics-model changes. Cascades correctly with the existing `steer_buffer` dead-time and `steering_constraint` rate-clip. Currently enabled for the STD model (`f1tenth_std.yaml` and `f1tenth_std_covers_v2.yaml`, `T_steer = 0.081531`); other vehicle YAMLs ship with a commented hint for opt-in once bench-identified. Omitting or zeroing the key preserves bang-bang behaviour. See `docs/adr/0010-steering-lag-in-action-layer.md` for the discretization choice, sim2real rationale, and the wheel-marker bench-ID protocol.
- **Parameters for the v2 tire covers**: `GKEnv.f1tenth_std_covers_v2_params()` returns STD parameters identified on the car with the second version of its 3D-printed tire covers. They are provisional. The default `f1tenth_std` set was identified with the first version.
- **`drift_config` preset**: public starter config for STD-model drift environments — `from gymkhana import drift_config; gym.make("gymkhana:gymkhana-v0", config=drift_config(map="Drift"))`. Bundles the physics, control, observation, normalization, and reset settings used for drift training. Keyword args override individual fields. Available to PyPI users without access to `train/config/`. `train/config/env_config.py::_base_config` now layers training-specific keys on top of this preset to keep a single source of truth.
- **`render_config` gym option**: pass a dict of field overrides for the packaged `gymkhana/envs/rendering/rendering.yaml` (e.g. `{"window_size": 1200, "render_type": "pygame", "show_ctr_debug": True}`) directly through `gym.make(config={...})`. Omitted fields keep their yaml defaults. Makes renderer fields (window size, render backend, debug toggles, vehicle palette) tunable without editing the packaged file — needed for PyPI users who can't modify the installed source.
- **YAML packaging**: vehicle parameter and rendering YAMLs ship in built wheels regardless of git tracking state. The `uv_build` backend packages every file under `gymkhana/`, so no include rule is needed.
- **Optimal raceline generation**: `maps/extract_raceline.py` produces an optimized racing line for any map via ForzaETH's fork of TUM's `global_racetrajectory_optimization` (mincurv_iqp). The emitted `<map>_raceline.csv` now carries the optimizer's full corner-aware vx/ax profile (previously overridden with constants), which `Raceline.from_raceline_file` and `examples/waypoint_follow.py` already consume as Pure Pursuit target speeds.
- **STP (Single Track Pacejka) model**: dynamic single-track bicycle with lateral-only Pacejka Magic Formula tire model, ported from the ForzaETH f110-simulator. Shares ST's 7-element state layout. Selectable via `model='stp'` with parameters from `GKEnv.f1tenth_stp_vehicle_params()` (`f1tenth_stp.yaml`). Supports `drift_st` observation type alongside ST.
- Aggregated min/max observation tracking across parallelized environments (works with both `normalize_obs=True` and `normalize_obs=False`) for tuning normalization bounds. Now backed by an `ObsMinMaxSnapshotCallback` that periodically writes merged per-subproc trackers to `outputs/config/<run_id>/obs_min_max.yaml` and streams cumulative per-feature bounds-violation magnitudes to wandb under `obs_bounds/<feature>/over` and `.../under` for live monitoring during training.
- **Configurable instability prevention**: opt-in via `prevent_instability` gym config flag. When enabled, post-RK4 sanity checks on the standardized state revert blow-ups and truncate the episode; cumulative event count is logged to wandb under `instability/total` via a new `InstabilityCountCallback`, with end-of-run per-env breakdown printed to stdout. Detection bounds are exposed as `instability_yaw_rate_bound` and `instability_slip_bound`.
- **Raceline Frenet reference**: vector observation types accept `frenet_reference` in `observation_config`, `"centerline"` (default) or `"raceline"`, which sets the line `frenet_u`/`frenet_n` are measured against, e.g. `{"type": "drift_real", "frenet_reference": "raceline"}`. Lookahead curvatures and widths, reward progress, boundary checks, and recovery success stay centerline-based. The raceline projection only runs when requested. With `normalize_obs`, the `frenet_n` bound widens from half to the full track width, since a raceline can sit near one edge. A map without a `<map>_raceline.csv` raises a `ValueError` instead of silently falling back to the centerline.
- **`drift_real` and `drift_st` observation types**: `drift_real` holds only signals that can be measured on the real car (no steering angle or past commands) and is what `drift_config` uses. `drift_st` is for the ST and STP models.
- **`drift_real_vref` observation type**: `drift_real` plus `raceline_vxs`, the raceline's precomputed velocity profile (`vx_mps` in `<map>_raceline.csv`) sampled ahead of the car in m/s, starting at the car's own raceline arc length. Appended last, so the leading indices match `drift_real`. Requires `frenet_reference: "raceline"`. Window size is set by the new `raceline_vx_n_points` (default 15) and `raceline_vx_ds` (default 0.4 m) keys; normalized with the same `[v_min, v_max]` bound as `linear_vel_x`.
- **Stanley controller variants**: `StanleyController` takes `frenet_reference`: `"centerline"` (default) tracks the centerline at constant `target_speed`, and `"raceline"` tracks the raceline and follows its `drift_real_vref` velocity profile through a braking envelope instead of a constant speed. `create_controller` exposes two variants, whose gains are defined in `STANLEY_PRESETS` in `examples/controllers/steer_controller.py`: `"stanley"` (unchanged: centerline, gentle gains, constant speed, the recovery baseline) and `"stanley_race"` (racing gains `k=2.0`, `k_heading=2.0` on the raceline, with raceline speed tracking). The gains are now required `StanleyController` arguments, and the `K_STANLEY`, `K_SOFT_STANLEY`, and `K_HEADING_STANLEY` constants are removed.
- **Race lap-time metrics**: `examples/analysis/race_metrics.py` runs any controller (`--controller_type learned|stanley_race|stmpc|...`) for `--laps` laps on `--map` / `--track_direction` and reports per-lap, average, and best lap time, reset count, and peak `v_x`, `|v_y|`, `|beta|`. Laps are detected from arc-length wraps rather than the env's `lap_counts`, so timing is track-anchored and not capped at 2 laps. Output goes to `figures/analysis/race_metrics/<controller or run_id>/<map>_<track_direction>/metrics.txt`, so runs on different maps and directions are kept separately.
- **Car state in `info`**: `reset` and `step` now return each car's state under its agent id, e.g. `info["agent_0"]["frenet"]["s"]` or `info["agent_0"]["vehicle_state"]["slip"]`. Each entry holds `frenet` (`s, ey, ephi` on the centerline), `vehicle_state` (the standardized state, with wheel speeds on STD), `lap_count`, and `frenet_raceline` when `frenet_reference: "raceline"` is set. New read-only properties `env.unwrapped.track_length` and `env.unwrapped.raceline_length` give the lengths at which centerline and raceline `s` wrap (`raceline_length` raises a `ValueError` on maps without a raceline). Scripts can now read the car's state without touching env internals such as `_frenet_cache` or `sim.agents`, and the analysis scripts in `examples/analysis/` have been migrated to it. Existing `info` keys are unchanged.

- **Xbox controller teleop example**: `examples/teleop_example.py` lets you drive the car by hand with a gamepad, read through the Linux joystick API with no new dependencies. Left stick X steers, and right stick Y sets the target speed (up to 5 m/s forward, 2 m/s reverse), ramped at 3 m/s². Menu resets to the start line and Ctrl+C quits. Leaving the track doesn't reset the run, so the car keeps driving off-track. It resets automatically only when the car spins past 90° of slip, where the STD tire model stops being valid. Run it from the repo root with `python -m examples.teleop_example`, using `--device` (default `/dev/input/js1`) and `--map` (default `Drift`). It uses the same env config as `controller_example.py`. Linux only.
- **`inference` extra**: `pip install "gymkhana[inference]"` installs `onnxruntime`, which `gymkhana.inference` (`OnnxPolicyRunner`) imports. Before, pip users got an `ImportError`, since `onnxruntime` was only in the training dependencies.
- **Citation info**: `CITATION.cff`, plus a citation section in the README and docs, for citing the paper that introduced Gym-Khana ([arXiv:2610.20873](https://arxiv.org/abs/2610.20873)). GitHub reads `CITATION.cff` for its "Cite this repository" button.

### Changed
- **uv replaces Poetry**: dependencies are installed with `uv sync` from `uv.lock`, and `poetry.lock`, `poetry.toml` and `mise.toml` are removed. `.python-version` pins Python 3.12, which uv downloads if no matching interpreter is installed. Plain `uv sync` installs the simulator and dev tools only; add `--group train`, `mpc`, `examples` or `docs` for each feature set, and `--group cpu` for CPU-only torch (the default PyPI torch is the CUDA 12.8 build on Linux). Use `uv sync --all-groups --no-group gpu` for everything. `uv sync` removes packages from groups not passed, including a manually installed `acados_template` (install it with `uv pip install -e`, and keep it with `uv sync --inexact`). Tests that need `train` are skipped when that group is missing. CI caches numba compilation and runs tests in parallel, which cut a job from about 8–10 to 4–5 minutes. See `docs/adr/0013-uv-with-dependency-groups.md`.
- **Slimmer core dependencies**: the `gymkhana` package no longer depends on `onnx`, `yamldataclassconfig` or `requests`, and uses `opencv-python-headless` instead of `opencv-python`. Minimum versions are raised to `numpy>=1.22`, `scipy>=1.8`, `numba>=0.57`, `pillow>=9.1` and `PyYAML>=6.0`. Scripts that call `cv2.imshow` need `opencv-python` installed separately. Map downloads use `urllib`. The training group installs `stable-baselines3` without `[extra]`, which drops `ale-py` and a second opencv.
- **`ObsMinMaxSnapshotCallback` logs via SB3 logger**: bounds-violation metrics now go through `self.logger.record` + `dump` instead of direct `wandb.log`, aligning steps with PPO's own writes.
- **Per-step Frenet projection cache**: `cartesian_to_frenet` was called 2–3× per env step from independent sites (observation, boundary check, recovery success, reward, done). Now projected once per agent in `GKEnv._update_frenet_cache` immediately after `sim.step`, and all consumers read `(s, ey, ephi)` from `self._frenet_cache`. Measured **~20% end-to-end speedup** (3.03 → 2.44 ms/step) with `observation.observe` cost halved (647 → 325 µs) on the drift training config. Behaviour preserved — cached values are identical to the previous independent recomputations.
- **Debug panels on by default**: `show_ctr_debug` and `show_obs_debug` now default to `True` in `rendering.yaml`. Turn them off with `render_config`.
- **Maps download from release v1.6.0** of the F1TENTH_Racetracks repo (was v1.4.0). Maps already in `~/.gymkhana/maps/` are kept.

### Fixed
- **Example controllers no longer require acados**: `examples.controllers` imported the STMPC controller at package import, so `create_controller("stanley")`, `controller_example.py`, and the analysis scripts failed without acados installed. STMPC is now imported only when `create_controller("stmpc")` is called, which is the only path that needs acados. `STMPCController` is no longer exported from `examples.controllers`; import it from `examples.controllers.mpc.stmpc_controller`.
- **`Track.frenet_to_cartesian` wraps `s` around the lap**: an arc length below 0 or past the lap length now maps to the matching point on the track, instead of a wrong position extrapolated from the spline.

## [1.2.0] - 2026-04-11

### Added
- **Control debug panel**: real-time steering/throttle visualization (PyQt6 renderer)
- **Observation debug overlay**: live observation values overlay on the map (PyQt6 renderer)
- **ONNX export**: convert SB3 models to ONNX for sim-to-real transfer via `OnnxPolicyRunner`
- **Norm bounds extraction**: save normalization bounds to config for reuse in external packages
- **Custom neural network architecture**: configurable layer sizes via `net_arch` in RL config
- **Morris sensitivity analysis**: parameter sensitivity analysis script for STD model
- **Observation sensitivity analysis**: script for analyzing observation feature importance
- **Regression tests**: tests for action ordering and other previously encountered bugs
- **Trajectory comparison script**: compare KS, ST, STD model trajectories for sim2real validation

### Fixed
- Action ordering bug where `control_input` order affected action array mapping
- Rendering `rgb_array` mode bugfix
- Kinematic model yaw_rate bugfix
- Removed unused `abstractmethod` decorator on `CarAction.act` method

### Changed
- Refactored docstrings for consistency, correctness, and RTD readability
- Clarified supported Python versions in README
- Reorganized README for clearer table of contents
- Made unit test suite more efficient
- Moved commonroad submodule to analysis subfolder

### Removed
- Docker support (Poetry and PyPI are sufficient)
- Euclidean reward option for recovery learning

## [1.1.1] - 2026-03-15

### Fixed
- Version bump only (packaging fix)

## [1.1.0] - 2026-03-15

### Added
- **Recovery training**: dedicated training mode (`training_mode: "recover"`) with recovery-specific rewards, resets, and evaluation
- **Curriculum learning**: `CurriculumLearningCallback` that gradually expands recovery state initialization ranges as agent success rate improves
- **Transfer learning**: transfer pretrained model weights to new tasks with optional critic reset and `log_std` re-initialization
- **MPC controllers**: Kinematic MPC (KMPC) and Single-Track MPC (STMPC) via acados integration
- **Multi-map training**: train across multiple maps in parallel environments
- **Sparse width observations**: `sparse_width_obs` config to reduce observation dimensionality when track width varies little
- **P/PD controllers**: simple proportional controllers for benchmarking recovery performance
- **Performance metrics**: beta-r phase plane analysis, recovery trajectory plotting, controller comparison metrics
- PyPI publishing via `publish.yml` GitHub Actions workflow (triggered on tag push)
- ReadTheDocs documentation site with Sphinx RTD theme
- Logos, favicon, and branding assets

### Changed
- Refactored package for PyPI publishing (renamed `f1tenth_gym` to `gymkhana`)
- Migrated from Black to Ruff for linting, formatting, and import sorting with pre-commit hooks
- Refactored controllers with abstract base class
- Refactored training scripts with shared `train_common.py` and `train_utils.py`
- Updated map loading to use maintained source for better compatibility
- Reorganized project structure (analysis, figures, plans into dedicated directories)

### Fixed
- Mexico City track naming issue
- Eval env should use curriculum max ranges

## [1.0.0] - 2026-01-30

### Added
- **Drift dynamics**: Single Track Drift (STD) model with PAC2002 tire physics
- **Reverse/random driving direction**: `track_direction` config option (`normal`, `reverse`, `random`) for balanced cornering training
- **State reset**: `env.reset(options={"states": ...})` for full 7-d state initialization (STD model)
- **Arc-length visualization**: render arc-length annotations along the centerline for Frenet coordinate debugging
- **Observation types**: `FeaturesObservation` (drift) with slip angle, lookahead curvatures/widths; observation and action normalization
- **Predictive collision**: TTC-based collision checking as alternative to Frenet-based
- **Wall deflection mode**: configurable track boundary behavior (boundary vs. wall collision)
- **Progress reward gain**: configurable `progress_gain` multiplier for forward progress reward
- **Frenet projection debugging**: `debug_frenet_projection` visualization option
- **Lookahead curvature visualization**: render lookahead sampling points ahead of the vehicle
- **Wandb integration**: experiment tracking, model logging, download, and resume from wandb
- **Performance metrics**: beta-r phase plane analysis, recovery trajectory plotting
- PPO training infrastructure with SB3 and parallel environments

### Fixed
- Wraparound bug in progress tracking (robust fix with unit tests)
- Normalization logic when both actions and observations are normalized
- Reverse direction reset bug where random reset could point vehicle the wrong way due to cached reference line
- Reverse direction normalization fix where min/max curvature bounds need to be symmetric

### Changed
- Configuration logic simplified and centralized in `train/config/`
- Moved plotting files to `analysis/` folder

[Unreleased]: https://github.com/TeoIlie/Gym-Khana/compare/v2.0.1...HEAD
[2.0.1]: https://github.com/TeoIlie/Gym-Khana/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/TeoIlie/Gym-Khana/compare/v1.2.0...v2.0.0
[1.2.0]: https://github.com/TeoIlie/Gym-Khana/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/TeoIlie/Gym-Khana/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/TeoIlie/Gym-Khana/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/TeoIlie/Gym-Khana/releases/tag/v1.0.0
