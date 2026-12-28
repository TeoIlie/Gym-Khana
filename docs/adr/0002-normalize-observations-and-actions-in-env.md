# 0002: Normalize observations and actions inside the environment

- **Status:** Accepted (2025-11)
- **Code:** `gymkhana/envs/action.py`, `calculate_norm_bounds` in `gymkhana/envs/utils.py`,
  `VectorObservation` in `gymkhana/envs/observation.py`

## Context

Raw actions and observations have very different scales (radians, m/s, m/s²), which makes policy training
harder.

## Decision

The environment maps both to `[-1, 1]` using fixed bounds derived from vehicle parameters, track geometry
([0004](0004-multi-map-training-with-global-bounds.md)) and physical constants.

- Actions: `normalize_act` is on by default. Each action class does its own scaling.
- Observations: `normalize_obs=None` turns it on for the vector types that support it and off for the rest.

## Rejected

- **A separate observation type per normalized variant** (e.g. `drift_normalized`): a flag covers it without
  duplicating types.

## Consequences

- Policy outputs are not tanh-squashed. The original plan assumed SB3 does this, but its PPO leaves `squash_output`
  off and clips sampled actions to the action space.
- Bounds are fixed rather than learned, so a policy needs no saved running statistics to be deployed.
- Changing a bound or a vehicle limit changes what a trained policy's inputs and outputs mean.
- Actions are scaled from the live vehicle parameters, so parameter updates take effect without rebuilding the
  action objects. Unnormalized action-space limits are still set when the action is built.
- Steering actions assume symmetric limits; the env asserts `s_min == -s_max` and `sv_min == -sv_max`.
- For `speed` control, action 0 is the midpoint of `[v_min, v_max]`, not standstill.
- Observations can leave `[-1, 1]` if a bound is too tight. Use `record_obs_min_max` to check.
