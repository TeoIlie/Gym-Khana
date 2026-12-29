# Architecture decision records

Short records of design choices in Gym-Khana: what was chosen, what was rejected and why. Read the relevant ones
before changing a subsystem.

**If a record and the code disagree, trust the code** and flag the mismatch.

| Record | Decision |
|---|---|
| [0001](0001-frenet-boundary-and-exclusive-reward.md) | Frenet boundary checks with an exclusive race reward |
| [0002](0002-normalize-observations-and-actions-in-env.md) | Normalize observations and actions inside the environment |
| [0003](0003-precomputed-reversed-tracks.md) | Reverse driving swaps precomputed tracks |
| [0004](0004-multi-map-training-with-global-bounds.md) | Train on several maps by giving each parallel env one map |
| [0005](0005-recovery-as-env-training-mode.md) | Recovery training is a mode of the environment |
| [0006](0006-recovery-curriculum.md) | Recovery curriculum widens all ranges together |
| [0007](0007-transfer-race-policy-to-recovery.md) | Transfer racing policies with a fresh optimizer |
| [0008](0008-mpc-ports-behind-gym-bridges.md) | Port ForzaETH's MPC controllers behind gym bridges |
| [0009](0009-stp-as-separate-model.md) | STP is a separate dynamics model |
| [0010](0010-steering-lag-in-action-layer.md) | Steering lag lives in the action layer, using exact discretization |
| [0011](0011-domain-randomization-per-episode.md) | Randomize vehicle parameters per episode, in training only |
| [0012](0012-jit-dynamics-with-namedtuple-params.md) | JIT-compile the dynamics with NamedTuple parameters |
| [0013](0013-uv-with-dependency-groups.md) | uv with local dependency groups |
| [0014](0014-staged-sysid-with-frozen-tire-terms.md) | System identification in stages, with shift and camber tire terms frozen (moved to gymkhana-sysid) |

## Adding a record

Write one when a change involved a real choice between alternatives, or when a tried approach failed. Skip it if the
code or the user docs already explain everything.

1. Copy the format below to `NNNN-short-title.md` with the next number, and add it to the table.
2. Aim for one page. Name classes, functions and config keys instead of line numbers, and leave out tuned values and
   task lists, which go stale.
3. Don't rewrite an accepted decision. Add a new record and set the old one's status to `Superseded by NNNN`. Small
   factual corrections are fine.

```markdown
# NNNN: Decision as a short statement

- **Status:** Accepted (YYYY-MM)
- **Code:** where it lives

## Context
The problem and constraints.

## Decision
What was chosen.

## Rejected
- **Alternative:** why not.

## Consequences
- What this makes easier, harder or easy to get wrong.
```

## History

Records 0001–0014 were condensed in 2026-12 from implementation plans in `docs/plan/` and checked against the code
at that time. The full plans are in git history, last present in commit `12cf899`:
`git show 12cf899:docs/plan/<NAME>.md`.
