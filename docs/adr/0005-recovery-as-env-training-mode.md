# 0005: Recovery training is a mode of the environment

- **Status:** Accepted (2026-02), reward revised 2026-03
- **Code:** `training_mode` in `GKEnv`, `_sample_recovery_start`, `_check_recovery_success`,
  `_get_recovery_reward`, `train/ppo_recover.py`

## Context

Recovery policies learn to regain control from a perturbed state (sideslip, yaw rate, heading, speed) on a
straight. They need different starts, rewards and end conditions from racing, but the same simulator.

## Decision

- `training_mode` (`race` or `recover`) switches reset, reward and termination inside `GKEnv`. Recovery settings
  use their own `recovery_*` keys.
- Random starts are sampled in `GKEnv.reset`, not in the training script. SB3's vectorized envs reset
  themselves when an episode ends, so the script cannot pass `options` to those resets.
- Success requires steering, sideslip, yaw rate, their rates of change (for sideslip and yaw rate) and heading
  error all to be under thresholds.
- The reward is sparse: a success bonus, a boundary penalty and a small time penalty.

## Rejected

- **A dense penalty on the distance of (sideslip, yaw rate) from zero.** It was implemented, then removed in
  `fb340f8` with the note "it does not work". Don't re-add it without new evidence.

## Consequences

- Recovery supports one agent, Frenet boundary checks, and the ST, STP and STD models only; other setups raise a
  `ValueError`.
- The segment from `recovery_s_init` to `recovery_s_max` must be a straight on `recovery_map`. An episode is
  truncated once the car passes `recovery_s_max`, and a start beyond it raises a `ValueError`.
- Passing explicit start options to `reset` overrides the random start, which is how evaluations fix a state.
- With the default thresholds, the rate-of-change conditions are loose and rarely decide success.
