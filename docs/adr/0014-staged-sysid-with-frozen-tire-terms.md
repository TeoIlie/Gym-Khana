# 0014: System identification in stages, with shift and camber tire terms frozen

- **Status:** Accepted (2026-05). Moved with the code to [gymkhana-sysid](https://github.com/TeoIlie/gymkhana-sysid)
  (2026-12), whose copy is the one kept up to date.
- **Code:** `gymkhana_sysid/` in that repo; `examples/analysis/sysid/` here before 2.0.0 (`search_spaces.py`,
  `loss.py`, `study.py`, `rollout.py`, `dataset.py`, `sensitivity.py`)

## Context

The STD model's PAC2002 tire parameters can't be measured on a 1/10 scale car, and the defaults come from a
full-size vehicle. They are identified by replaying recorded commands from motion-capture bags through the
simulator and minimizing the difference between simulated and real signals with Optuna.

A sensitivity analysis on a drift bag showed why one joint search is risky. Chassis parameters (`I_z`, `a_max`)
dominated the loss, and with those wrong, the tire friction coefficients drifted to non-physical values to absorb
the error.

## Decision

- **Three stages, run in order:** `steer_lag` (steering actuator), `vehicle_dyn` (chassis and primary tire terms),
  then `fine_tune` (tire shape and combined-slip terms). Each stage starts from the previous stage's output YAML
  through `--base-params`.
- **Eight tire terms are never searched** (`FROZEN_PARAMS`): the camber-coupled and pure-shift terms. An import-time
  check fails if a search space includes one.
- **Loss:** per-channel mean squared error times a fixed coefficient (`CHANNEL_COEFFS`), averaged over short
  overlapping windows with the start of each window discarded. Angle channels use the wrapped difference.
- **Search:** CMA-ES with a journal-file store, so parallel workers share one study and a study resumes by name.
- **Mirroring is off by default.** `--mirror` adds left/right-mirrored windows, for bags driven mostly one way.

## Rejected

- **One joint search over all parameters:** parameters that can reduce the same residual trade off against each
  other, so the result fits the data without being physically right. It remains the fallback if staging fails.
- **Normalizing each channel by its variance in the dataset:** the variance collapses on steady-state bags.
- **Returning infinity for a diverged trial:** CMA-ES can't update from a non-finite value and Optuna raised an
  error. Diverged trials are marked pruned instead.
- **Unfreezing `tire_p_vx1` or `tire_p_hx1`:** they do change the loss, but only by absorbing a constant
  longitudinal offset in the data. Fix that offset outside the tire model.

## Consequences

- If a stage ends against its bounds, or doesn't improve on its base YAML, treat that as a sign the earlier stage
  was wrong before widening the bounds.
- A parameter may appear in more than one stage; the later stage overwrites it, so stage order matters.
- `sv_min` is not searched. It is set to `-sv_max` on every trial (`SYMMETRIC_PAIRS`).
- With several bags, every window counts equally, so longer bags weigh more.
- The frozen terms are the ones that break left/right symmetry, so the model can only fit the symmetric part of
  the data.
- The replay env builds on the public `drift_config()` preset, not the training config, so editing
  `gym_config.yaml` for an experiment can't change a study. It also pins `"domain_randomization": None`
  ([0011](0011-domain-randomization-per-episode.md)).
- Bounds and coefficients in the code are authoritative. The search spaces were reshaped after the sensitivity
  report, so the report's stage names and bounds no longer match. The report is in git history:
  `git show 12cf899:docs/plan/OPTUNA_SYS_ID_SENSITIVITY_REPORT.md`.
- The plan recorded that changing `T_steer` on a live env had no effect. That no longer applies
  ([0010](0010-steering-lag-in-action-layer.md)), and `steer_lag` now searches it.
