# 0009: STP is a separate dynamics model

- **Status:** Accepted (2026-04)
- **Code:** `gymkhana/envs/dynamic_models/single_track_pacejka/`, `gymkhana/envs/params/f1tenth_stp.yaml`

## Context

On-track system identification produces lateral Pacejka coefficients (`B, C, D, E` per axle). ST uses linear tires,
and STD uses the full PAC2002 model with wheel-speed states, so neither can use those coefficients directly.

## Decision

Add STP, ported from the f110-simulator: ST's 7-element state with lateral-only Pacejka tires and no small-angle
approximations.

## Rejected

- **Swapping the tire law inside ST:** its equations are expansions that hold only for linear tires.
- **Reusing STD:** it needs longitudinal-slip and wheel parameters that this identification doesn't provide.

## Consequences

- STP shares ST's state layout and state conversion, but has no wheel speeds.
- At low speed the model blends with the kinematic one. It blends *derivatives*, because RK4 evaluates the dynamics
  several times per step; the original blended integrated states.
- The blend thresholds (`blend_v_s`, `blend_v_b`, `blend_v_min`) follow the original simulator. The blend is centred
  on `blend_v_s`, where the model is half kinematic, and that speed is well inside the car's normal range. The YAML
  notes lower values that perform better but are less stable.
- `mu` is a separate multiplier. Set `mu: 1.0` when the identified `D` values already include friction.
