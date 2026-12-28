# 0012: JIT-compile the dynamics with NamedTuple parameters

- **Status:** Accepted (2026-05)
- **Code:** `VehicleParams` and `to_named_tuple` in `gymkhana/envs/params/__init__.py`,
  `gymkhana/envs/integrator.py`, `gymkhana/envs/dynamic_models/`

## Context

RK4 evaluates the dynamics four times per step, and they were plain Python. Numba's nopython mode can't take the
parameter dict.

## Decision

Compile KS, ST, STP and STD, the tire formulas and the integrator steps with Numba. Parameters are passed as
`VehicleParams`, a `NamedTuple` of floats that `RaceCar` rebuilds from the dict whenever parameters change.

## Rejected

- **`numba.typed.Dict`:** hashes a string on every lookup, in code that reads many parameters per step, and has had
  pickling problems. A `NamedTuple` pickles cleanly for `SubprocVecEnv`.
- **`jitclass` or `structref`:** more complex for no benefit here.
- **Compiling the multi-body model:** much more code for a model rarely used in RL.

## Consequences

- A new vehicle parameter used by compiled dynamics must be added to `VehicleParams`. Fields missing from a YAML
  become NaN, so misuse shows up as NaN rather than a silent zero.
- Change parameters through `update_params`. Editing the dict in place doesn't reach the dynamics.
- MB still takes the dict, and the integrator picks the path from the parameter type.
- Use the `vehicle_dynamics_*_py` wrappers to call the dynamics with a plain dict, e.g. from SciPy.
- The integrator steps use `cache=False`. They were first cached, then changed in `886fb35`, described only as a
  bugfix. Don't turn caching back on without testing it.
