# 0004: Train on several maps by giving each parallel env one map

- **Status:** Accepted (2026-02)
- **Code:** `make_subprocvecenv` and `compute_global_track_bounds` in `train/train_utils.py`, `GLOBAL_*` constants
  in `gymkhana/envs/utils.py`

## Context

Policies trained on one map can overfit to its geometry. Curvature and width bounds were also computed per
track, so the same normalized value meant different things on different maps.

## Decision

- `track_pool` assigns maps to the parallel environments in turn. Each env keeps its map for the whole run, and
  PPO batches mix all of them.
- Curvature and width are normalized with hard-coded global constants shared by every env.

## Rejected

- **A random map at each reset:** loading a map is slow compared with a normal reset, and the reset function is
  bound to a track.
- **Training on maps in sequence:** needs a hand-made schedule and risks forgetting earlier maps.
- **Computing bounds at runtime from the pool:** training and evaluation could end up with different bounds.

## Consequences

- With fewer envs than maps, some maps are never used.
- A track outside the global bounds gives observations beyond `[-1, 1]`. After adding tracks, regenerate the
  constants with `train/extract_global_track_norm_bounds.py`.
- Changing the constants changes observation meanings, so existing models need retraining.
- The pool sets `map`, but recovery mode reads `recovery_map`, so a pool does not vary the map there.
