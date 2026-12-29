# 0013: uv with local dependency groups

- **Status:** Accepted (2026-10)
- **Code:** `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`

## Context

Installs were several GB, mostly CUDA libraries that CPU-only users and CI didn't need. Poetry couldn't cleanly lock
CPU and GPU builds of torch side by side.

## Decision

- Use uv, with one dependency group per activity (`train`, `sysid`, `mpc`, `examples`, `docs`). Plain `uv sync`
  installs only the simulator and `dev`. The `sysid` group left with its code when it moved to
  [gymkhana-sysid](https://github.com/TeoIlie/gymkhana-sysid).
- Choose the torch build with the conflicting `cpu` and `gpu` groups. The default is PyPI's build (CUDA on Linux).
- Publish only what pip users need. `inference` is the one published extra.

## Rejected

- **A published extra for the torch build:** `gymkhana/` doesn't import torch, and pip ignores uv's index settings.
- **Making rendering optional:** PyQt6, pyqtgraph, pygame and OpenCV stay in the core package.
- **Caching the uv install in CI:** saving the cache took longer than a cold install.
- **Caching apt packages in CI** (`cache-apt-pkgs-action`): tried, then reverted in `a79d35d`. Its install failed
  on the runner image while reporting success, so a rendering library was missing and tests failed. Plain `apt-get`
  stops the job when an install fails.

## Consequences

- `cpu` and `gpu` conflict, so `--all-groups` alone fails. Use `--all-groups --no-group gpu`.
- `uv sync` removes packages outside the requested groups, including a manually installed `acados_template`.
- Tests that need an optional group must call `pytest.importorskip`.
- CI restores the Numba cache only on an exact key match, because an older cache can run stale compiled code.
