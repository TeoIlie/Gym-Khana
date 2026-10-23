# Plan: migrate to uv, simplify dependencies, speed up CI

## Context

The current install is slow and heavy:
- A full dev `.venv` is **4.7 GB**. About 3 GB of that is the CUDA torch stack (`nvidia-*`, `triton`), pulled in by `stable-baselines3` even where only CPU is needed.
- Some dependencies are in the wrong place. `onnx` is a core dependency but only `train/export_onnx.py` uses it. `onnxruntime` is imported by `gymkhana/inference/onnx_runner.py` but listed only in the `train` group, so pip users get an ImportError.
- CI takes about 8–10 minutes per matrix job:

  | Step | Time per job | Cause |
  |---|---|---|
  | Free disk space | 52–104 s | Exists only to make room for CUDA torch |
  | `poetry install --all-groups` | 134–163 s | No cache |
  | pytest | 267–304 s | Serial; 43 numba `cache=True` functions recompile cold |

Poetry can't cleanly lock both a CPU and a GPU torch build and choose between them at install time. uv can.

**Goals:**
- Move to uv, with `--extra cpu` / `--extra gpu` choosing the torch build.
- Fix and slim the dependency groups.
- Cache the uv install and numba compilation in CI, and run tests in parallel.

**Decisions already made:**
- **One PR, four commits.** Each commit passes tests on its own. Merge with a merge commit or rebase-merge, not squash.
- Branch name starts with `dev-` (e.g. `dev-uv-migration`), so `ci.yml` runs on every push. Push one commit at a time to get CI and timings per step.
- The `gpu` extra uses **cu128**. It supports the local Blackwell GPU (driver 580, CUDA 13.0) and matches today's CUDA 12 wheels.
- **Rendering stays in core.** PyQt6, pyqtgraph, pygame and opencv stay. opencv only switches to the headless build.
- **Commit 1 keeps every dependency version exactly as in `poetry.lock`.** Upgrades come later, in a separate PR.
- Groups stay as `[dependency-groups]`: local only, never published, same as Poetry groups. Only `inference` becomes a published extra.

**Before starting:** install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`). Record the baseline wheel: `poetry build -f wheel`, then `unzip -l dist/*.whl` (today: 59 entries, 8 `.yaml` files).

---

## Commit 1: Poetry → uv (same versions)

### `pyproject.toml`
- Convert with `uvx migrate-to-uv`, then review by hand:
  - `[project]`: `name`, `version = "1.2.0"`, `description`, `license = "MIT"`, `readme`, `classifiers`, `requires-python = ">=3.10,<3.13"`.
  - `authors` / `maintainers` as `{name = "..."}` tables.
  - `[project.urls]`: Homepage (was `homepage`), Repository, Documentation, Changelog.
  - Carets become PEP 440 ranges: `^1.2.3` → `>=1.2.3,<2`, `^0.15.1` → `>=0.15.1,<0.16`, `^4.9.0.80` → `>=4.9.0.80,<5`. Bare `>=` bounds stay as they are.
  - `dev`, `train`, `docs` move to `[dependency-groups]` with the same contents.
- `[tool.uv] default-groups = "all"`, so plain `uv sync` installs everything, like plain `poetry install` does today. Commit 3 narrows it.
- Build backend:
  ```toml
  [build-system]
  requires = ["uv_build>=X,<Y"]   # current uv_build series
  build-backend = "uv_build"

  [tool.uv.build-backend]
  module-name = "gymkhana"
  module-root = ""
  ```
- Leave `[tool.ruff]` and `[tool.pytest.ini_options]` unchanged.

### Lockfile with exact versions
`poetry.lock` locks 10 packages twice, split by Python version (numpy, scipy, pandas, sphinx, ipython, contourpy, docutils, markdown-it-py, myst-parser, networkx). So each pin must keep its marker.
1. A one-off script reads `poetry.lock` (`tomllib`) and writes `name==version; <markers>` for every `[[package]]`, e.g. `numpy==2.2.6; python_version == "3.10"`. Put the lines temporarily under `[tool.uv] constraint-dependencies`.
2. `uv lock`.
3. Remove the constraints, then `uv lock` again. uv keeps the versions already locked.
4. Compare `(name, version, marker)` between `poetry.lock` and `uv.lock`. The only allowed differences are packages that exist in just one of them.
5. Delete `poetry.lock` and `poetry.toml`. uv uses `.venv/` by default.

### Python version
- Add `.python-version` containing `3.12`; uv downloads it automatically. Delete `mise.toml`.

### Workflows
These must be in this commit, or CI breaks without Poetry.
- **`ci.yml`:** replace `setup-python` + `pip install poetry` + `poetry install` with the steps below. Keep "Free disk space" for now.
  ```yaml
  - uses: astral-sh/setup-uv@vN        # current major
    with:
      python-version: ${{ matrix.python-version }}
      enable-cache: true
      cache-dependency-glob: uv.lock
  - run: uv sync --locked
  - run: uv run pytest
  ```
- **`publish.yml`:** in both jobs, replace `setup-python` + `pip install poetry` + `poetry build` with `setup-uv` + `uv build`. Keep `pypa/gh-action-pypi-publish` and `id-token: write` so trusted publishing keeps working.
- **`lint.yml`:** use `setup-uv`, then `uvx ruff@0.15.6 check --ignore I .` and `uvx ruff@0.15.6 format --check .`.
- **Read the Docs** stays on pip until commit 3. Its `pip install .` now builds with `uv_build`, so check that the RTD build on the PR is green.

### Verify
- `uv build`, then compare `unzip -l dist/*.whl | awk '{print $4}' | sort` with the baseline. Every `gymkhana/**/*.yaml` must be there. If `uv_build` misses any, switch to hatchling with an explicit include.
- Compare the wheel `METADATA` `Requires-Dist` lines with the baseline. They should be the same 13 packages.
- `rm -rf .venv && uv sync && uv run pytest` passes.
- `uv run python train/ppo_race.py --m e --path <existing model.zip>` evaluates as before.

---

## Commit 2: CPU/GPU torch and faster CI

### `pyproject.toml`
```toml
[project.optional-dependencies]
cpu = ["torch>=2.10"]
gpu = ["torch>=2.10"]

[tool.uv]
conflicts = [[{ extra = "cpu" }, { extra = "gpu" }]]

[tool.uv.sources]
torch = [
  { index = "pytorch-cpu", extra = "cpu" },
  { index = "pytorch-cu128", extra = "gpu", marker = "sys_platform == 'linux'" },
]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```
- Use `uv lock --upgrade-package torch` so only torch and its CUDA dependencies change.
- Check that it resolves for macOS (`uv pip compile --python-platform macos ...`). There, `gpu` falls back to the PyPI wheel.
- Add `pytest-xdist` to `dev`.

### `ci.yml`
- Before this commit, run `uv run pytest --durations=25` and save the output for the PR description.
- Install with `uv sync --locked --extra cpu`. Delete the "Free disk space" step.
- numba cache before pytest. Add `.numba_cache/` to `.gitignore`.
  ```yaml
  env:
    NUMBA_CACHE_DIR: ${{ github.workspace }}/.numba_cache
  - uses: actions/cache@v4
    with:
      path: .numba_cache
      key: numba-${{ runner.os }}-py${{ matrix.python-version }}-${{ hashFiles('gymkhana/**/*.py', 'uv.lock') }}
      restore-keys: numba-${{ runner.os }}-py${{ matrix.python-version }}-
  ```
- Run `uv run pytest -n auto`. `tests/test_lookahead_fast_vs_slow.py` and `tests/test_curvature_validation.py` both write under `figures/`; check their file names don't collide. Group any tests that share state with `@pytest.mark.xdist_group` and `--dist loadgroup`.
- Add at the top, so the push and PR runs don't both run:
  ```yaml
  concurrency:
    group: ${{ github.workflow }}-${{ github.ref }}
    cancel-in-progress: true
  ```

### Verify
- `uv sync --extra cpu`: `torch.__version__` ends in `+cpu`, and `.venv` has no `nvidia/` directory.
- `uv sync --extra gpu`: `torch.cuda.is_available()` is `True` on the laptop. A short `ppo_race.py --m t` run uses `cuda`.
- CI: re-run the job once the caches are warm. Install should take under 30 s. Record before/after times.

---

## Commit 3: Slim dependencies

### `pyproject.toml`
- **Core:**
  - Remove `onnx`, `yamldataclassconfig`, `requests`.
  - Change `opencv-python` to `opencv-python-headless`.
  - Raise stale lower bounds: `numpy>=1.22`, `scipy>=1.8`, `numba>=0.57`, `pillow>=9.1`, `PyYAML>=6.0`. Check them against `uv.lock`.
- **New published extra:** `inference = ["onnxruntime>=1.12,<1.24"]`.
- **Groups:**
  - `dev`: `pytest`, `pytest-cov`, `pytest-xdist`, `ruff==0.15.6`, `pre-commit`, `ipykernel`, `matplotlib`. Add a comment that the ruff pin, pre-commit `rev` and `lint.yml` change together.
  - `train`: `stable-baselines3` without `[extra]` (this drops `ale-py` and a second copy of opencv/pygame). Also `tqdm`, `rich` (needed for `progress_bar=True`), `tensorboard`, `wandb`, `onnx`, `onnxruntime`. Drop `lark` if the full pytest still passes without it; otherwise keep it with a comment.
  - `sysid`: `optuna`, `optuna-dashboard`, `cmaes`, `salib`.
  - `mpc`: `casadi`.
  - `examples`: `omegaconf`, `pydantic`. Grep to confirm which examples use them.
- `default-groups = ["dev"]`.

### Code
- **`gymkhana/envs/track/track.py`:** make `TrackSpec` a plain `@dataclass` and drop the `YamlDataClassConfig` import. `load_spec` already uses `yaml.safe_load`.
- **`gymkhana/envs/track/track_utils.py`:** replace `requests.get` with `urllib.request.urlopen`. On `HTTPError` with code 404, raise `FileNotFoundError`. `urlopen` follows GitHub's redirects.
- **`tests/test_track.py`:** patch `urllib.request.urlopen`. The success mock works as a context manager whose `.read()` returns the tar bytes. The 404 mock raises `HTTPError(url, 404, "Not Found", None, None)`.
- **Tests that need optional groups:** add `pytest.importorskip("optuna")` in `tests/sysid/`. Add `pytest.importorskip("stable_baselines3")` in every test that imports `train.*`, SB3 or torch (grep for them).

### CI and Read the Docs
- `ci.yml`: `uv sync --locked --extra cpu --all-groups`.
- `.readthedocs.yaml`: use `build.jobs` with `uv sync --group docs`, following the RTD uv docs. Delete `docs/requirements.txt`.

### Verify
- `uv sync && uv run pytest`: passes, with train and sysid tests skipped.
- `uv sync --extra cpu --all-groups && uv run pytest -n auto`: everything passes.
- `train/export_onnx.py`, then `ppo_race.py --m e` with the ONNX model.
- In a clean venv, `pip install "dist/*.whl[inference]"`, then `python -c "import gymkhana.inference"`.
- Delete `~/.gymkhana/maps/<track>`. `gym.make` with that map downloads it again.
- `examples/waypoint_follow.py` renders, and `R` records an mp4 with headless opencv.
- `uv run --group docs sphinx-build docs docs/_build` builds.
- Compare `du -sh .venv` with the 4.7 GB baseline.

---

## Commit 4: Docs and release

- **`README.md`** (install block ~lines 55–66, pre-commit note ~line 347) and **`docs/installation.rst`** ("Using poetry" becomes "Using uv"; remove the mise and distro notes; keep the pip and acados sections):
  ```bash
  # install uv: https://docs.astral.sh/uv/getting-started/installation/
  uv sync                                  # simulator + tests
  uv sync --extra cpu --group train        # + RL training on CPU
  uv sync --extra gpu --group train        # + RL training on GPU (CUDA 12.8, driver >= 570)
  uv sync --extra cpu --all-groups         # everything (CI)
  pip install "gymkhana[inference]"        # pip users running ONNX policies
  ```
  Add one sentence: uv downloads the pinned Python 3.12 automatically. pip users who want CPU-only torch run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.
- **`docs/training.rst`:** the CPU/GPU install variants.
- **`CLAUDE.md`:** Installation, Virtual Environment, and the `maps/` section ("parent's poetry env").
- **`maps/README.md`:** lines ~68 and ~178 say "poetry env"; change to "uv env".
- Bump `version` to `1.3.0`: `onnx` leaves core and `inference` is new.
- CHANGELOG `[Unreleased]` via the `document-change` skill.

---

## Expected results (estimates, measured in the PR)
- **CI per job:** about 8–10 minutes now. With warm caches, roughly 3–4 minutes.
- **Local installs:** a full CPU dev environment drops from 4.7 GB to about 1.5 GB. Plain `uv sync` is about 1 GB.

## Files touched
- **Config:** `pyproject.toml`, `uv.lock` (new), `.python-version` (new), `.gitignore`.
- **Removed:** `poetry.lock`, `poetry.toml`, `mise.toml`, `docs/requirements.txt`.
- **CI:** `.github/workflows/{ci,lint,publish}.yml`, `.readthedocs.yaml`.
- **Code:** `gymkhana/envs/track/track.py`, `gymkhana/envs/track/track_utils.py`.
- **Tests:** `tests/test_track.py`, `tests/sysid/*.py`, and the train-dependent tests.
- **Docs:** `README.md`, `docs/installation.rst`, `docs/training.rst`, `CLAUDE.md`, `maps/README.md`, `CHANGELOG.md`.
