# 0010: Steering lag lives in the action layer, using exact discretization

- **Status:** Accepted (2026-05)
- **Code:** `SteeringAngleAction` in `gymkhana/envs/action.py`, `T_steer` in the vehicle YAMLs

## Context

Real steering servos approach their target exponentially. The existing bang-bang control gives a linear ramp, which
hurts sim-to-real transfer.

## Decision

With `T_steer > 0`, `SteeringAngleAction` applies a first-order lag. It returns the steering velocity that lands
exactly on the analytical solution after one timestep. Without `T_steer`, bang-bang control is unchanged.

## Rejected

- **Euler discretization:** about 21% error in the update at `T = 0.025 s` and `dt = 0.01 s`, unstable once
  `dt/T >= 2`, and dependent on the timestep.
- **Adding the lag to each dynamics model:** they all integrate the same steering velocity, so one change in the
  action layer covers every model.

## Consequences

- The lag combines with the existing steering delay buffer and rate limit.
- `T_steer` is read on every step, so `update_params`, domain randomization and system identification can change it
  on a live env.
- Only steering-angle control has a lag. Steering-speed and acceleration control would need new state in `RaceCar`.

## Measuring `T_steer`

One full-lock step can't separate `T_steer` from `sv_max`, because the rate limit dominates the motion. On a
stationary car with the wheels chocked and motion-capture markers on the steered wheel:

1. **Small steps (0.05–0.10 rad):** the rate limit stays inactive, so fit `T_steer` to the exponential.
2. **Large steps (to full lock):** fit `sv_max` to the slope of the linear section.
3. **Delay:** cross-correlate the commanded and measured angles.

Sample at 200 Hz or more on a shared clock; a 5 ms clock error biases `T_steer` directly. Put the markers on the
wheel, not on a stick, whose inertia would slow the response.
