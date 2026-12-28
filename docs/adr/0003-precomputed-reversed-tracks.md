# 0003: Reverse driving swaps precomputed tracks

- **Status:** Accepted (2026-01)
- **Code:** `Raceline.reversed`, `Track.set_direction`, `GKEnv._resolve_direction`

## Context

Training in both directions improves variety, but rewards, observations, boundary checks and rendering all read
the track's reference lines.

## Decision

`Track` builds regular and reversed copies of the centerline and raceline once. `track.centerline` and
`track.raceline` are references to the active copy, swapped at reset according to `track_direction`
(`normal`, `reverse` or `random`).

## Consequences

- Code reading `track.centerline` or `track.raceline` needs no direction logic, and switching costs nothing per
  step.
- Don't keep your own reference to a line across resets: it may be the wrong direction.
- Any new per-waypoint attribute must be handled in `Raceline.reversed`. Left and right widths are swapped there.
- Arc length restarts from the reversed line's own start, so the same `s` is a different place in each direction.
- The reversed raceline keeps the forward speed profile in reverse order; it is not re-optimized, so braking zones
  become acceleration zones. Treat `raceline_vxs` (`drift_real_vref`) as valid in the normal direction only.
- Recovery mode has its own key, `recovery_track_direction`.
