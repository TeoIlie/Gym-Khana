# 0006: Recovery curriculum widens all ranges together

- **Status:** Accepted (2026-02), off by default
- **Code:** `CurriculumRange` and `CurriculumLearningCallback` in `train/callbacks.py`,
  `GKEnv.set_recovery_ranges`

## Context

Sampling the full range of recovery starts from the beginning gives an untrained policy many states it cannot
handle.

## Decision

An SB3 callback tracks the rolling success rate. When it reaches a threshold, the speed, sideslip, yaw-rate and
heading ranges all widen together, in every parallel env at once. Each range moves by its own fixed step, sized so
that all four reach their final values after `n_stages` expansions. After an expansion the success window is
cleared, so the policy must prove itself again.

## Consequences

- Enable it with `curriculum.enabled` in `train/config/gym_config.yaml`. It only works with
  `training_mode="recover"`.
- Each range must widen by the same amount on both sides; the constructor rejects anything else.
- `min_episodes_between_expansions` must be at least `window_size`, which guarantees a full window before each
  decision.
- When enabled, evaluation uses the final (widest) ranges, so early evaluation scores look poor by design.
- The curriculum limits difficulty, not training length: training continues after the last stage.
- `max_curriculum_timestep`, if set, stops further expansions after that many timesteps.
