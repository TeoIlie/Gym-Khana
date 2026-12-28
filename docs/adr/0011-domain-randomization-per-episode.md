# 0011: Randomize vehicle parameters per episode, in training only

- **Status:** Accepted (2026-05)
- **Code:** `GKEnv.reset`, `GKEnv._validate_dr_config`, `train/config/env_config.py`

## Context

Policies trained on one exact set of vehicle parameters may not transfer to the real car.

## Decision

At each reset, every parameter in `domain_randomization` is multiplied by a sample from `N(1, sigma)`, clipped at
`dr_clip_k` standard deviations. Samples always start from the original parameters, so noise never accumulates.

Only the `get_*_train_config()` helpers enable it. Evaluation configs and the public `drift_config` preset use the
nominal parameters.

## Rejected

- **A dedicated random generator:** the draws use the global NumPy stream, like the other reset randomness. The
  cost is that adding a random call to `reset` changes the sequence for a given seed.

## Consequences

- Linked parameters stay consistent: randomize `lf`, `s_max` or `sv_max`, and `lr`, `s_min` or `sv_min` follow.
  Listing a derived one raises an error. (The original plan only documented this risk.)
- Unknown parameters and sigmas outside the allowed range also raise an error.
- All agents in an env share the same sampled values.
- Anything that builds on a train config but needs fixed physics must set `"domain_randomization": None`.
