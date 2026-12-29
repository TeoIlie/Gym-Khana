# 0008: Port ForzaETH's MPC controllers behind gym bridges

- **Status:** Accepted (2026-03)
- **Code:** `examples/controllers/mpc/` (`gym_bridge.py`, `kmpc/`, `stmpc/`)

## Context

The kinematic (KMPC) and single-track (STMPC) controllers from the ForzaETH race stack are useful baselines, but
they depend on ROS and include head-to-head racing logic.

## Decision

Keep the solver code close to the original and strip out ROS, trailing and overtaking. A bridge class per
controller converts observations to MPC inputs and MPC outputs to `[steering, speed]` actions.

- **Reference line:** the centerline at a constant reference speed, not the raceline.
- **Frenet conversion:** the MPC's own converter, not the env's, so coordinates match what the solver uses
  internally.
- **State:** measured speed and steering are fed in each step instead of the MPC's own predictions.
- **Delay compensation:** off for STMPC (`steps_delay: 0`). The original returns the command predicted a few steps
  ahead to cover the real car's communication lag, which the simulator does not have; with it on, STMPC was unstable.
  KMPC keeps the original setting.

## Rejected

- **Following the raceline:** raceline files have no track widths, which the solver needs as constraints.
  Projecting them from the centerline was judged too complex for a first version.

## Consequences

- MPC lap times are not comparable with controllers that follow the raceline or its speed profile.
- The bridges need raw values: set `normalize_act=False` and `normalize_obs=False`.
- Below its minimum speed, STMPC bypasses the solver and drives straight, because the problem is infeasible from
  rest. This also applies during recovery, where zero steering can be the wrong action.
- STMPC is an untuned recovery baseline: its race and recover configs differ in one cost weight. A tuning plan
  (`STMPC_RECOVER_TUNING.md` in git history) measured about 15% recovery and listed likely causes, but was not
  carried out.
- STMPC's internal tire model is much simpler than STD's, so its acceleration limits are set conservatively to keep
  the two models in agreement.
- Both MPC controllers require acados. The controller factory offers only STMPC and imports it only when requested,
  so the non-MPC controllers work without acados.
