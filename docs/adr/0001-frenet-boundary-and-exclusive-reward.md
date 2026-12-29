# 0001: Frenet boundary checks with an exclusive race reward

- **Status:** Accepted (2025-11)
- **Code:** `GKEnv._check_boundary_frenet`, `GKEnv._get_reward`, `GKEnv._correct_wraparound_prog`

## Context

The original f1tenth reward added track progress to a collision penalty, with collisions predicted by
time-to-collision (TTC). TTC triggers before contact, while the drift reward needs to know whether the car
has actually left the track.

## Decision

`predictive_collision=False` checks the car's lateral Frenet offset against the track width. In this mode the
reward is exclusive per agent: on each step an agent earns either the out-of-bounds penalty or its progress along
the centerline, never both. `predictive_collision=True` keeps the TTC check and the additive reward.

## Consequences

- Frenet checking is the default, and recovery mode requires it ([0005](0005-recovery-as-env-training-mode.md)).
- Only the car's reference point is checked, so the outer wheels can cross the line before the episode ends.
- The check compares `|ey|` with half the total width, so it assumes the centerline is mid-track. Tracks need
  width data.
- Progress is wrapped at half a lap and clipped to a multiple of `v_max * timestep`, so crossing the start line
  or a projection jump cannot produce a large false reward.
- Driving backward adds `negative_vel_penalty` in both modes.
- A Frenet-mode race episode terminates only when the ego car leaves the track; the two-lap termination exists only
  in TTC mode. It is truncated at the step limit, or on a numerical blow-up when `prevent_instability` is on.
  Recovery episodes add their own endings ([0005](0005-recovery-as-env-training-mode.md)).
- The reward is one scalar summed over all agents, in both modes.
