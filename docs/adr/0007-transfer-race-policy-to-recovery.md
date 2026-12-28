# 0007: Transfer racing policies with a fresh optimizer

- **Status:** Accepted (2026-03)
- **Code:** `transfer_train` in `train/train_common.py` (mode `--m f`), `transfer_*` keys in
  `train/config/rl_config.yaml`

## Context

A racing policy already encodes the car's dynamics, which recovery also needs. Its optimizer state, exploration
level and value estimates are tuned to the racing reward, though.

## Decision

Load all the weights, then reset the training state: new Adam optimizer, new learning-rate schedule and a new step
count. Two more resets are configurable:

- `transfer_reset_log_std`: restores exploration.
- `transfer_reset_critic`: reinitializes the critic, keeping the actor.

## Rejected

- **Plain continued training:** old optimizer momentum and low exploration work against the new task.
- **Freezing the feature layers:** leaves very few trainable parameters. Untested.
- **Gradual unfreezing:** extra tuning for little expected gain on small networks. Untested.

## Consequences

- Source and target must have the same observation space, action space and network sizes.
- Resetting the critic makes early training noisier until it catches up.
- The plan expected transfer to beat training from scratch but recorded no results, so treat that as a hypothesis.
