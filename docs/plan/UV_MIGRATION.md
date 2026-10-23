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
- Move to uv, with `uv sync --group cpu` opting into the CPU-only torch build.
- Fix and slim the dependency groups.
- Cache the uv install and numba compilation in CI, and run tests in parallel.

**Decisions already made:**
- **One PR, four commits.** Each commit passes tests on its own. Merge with a merge commit or rebase-merge, not squash.
- Branch name starts with `dev-` (e.g. `dev-uv-migration`), so `ci.yml` runs on every push. Push one commit at a time to get CI and timings per step.
- **Torch build is chosen with uv-only groups, not published extras.** Nothing in `gymkhana/` imports torch, and pip ignores uv's index sources, so an extra could not pick the build for pip users anyway. Plain `uv sync` keeps PyPI torch, which on Linux is already the CUDA 12.8 build. `--group cpu` switches to the CPU wheel.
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

## Commit 2: CPU torch option and faster CI

### `pyproject.toml`
```toml
[dependency-groups]
cpu = ["torch"]
gpu = ["torch"]

[tool.uv]
default-groups = ["dev", "train", "docs"]
conflicts = [[{ group = "cpu" }, { group = "gpu" }]]

[tool.uv.sources]
torch = [{ index = "pytorch-cpu", group = "cpu" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```
- `uv sync` (or `--group gpu`) installs PyPI torch; `uv sync --group cpu` installs `torch+cpu`.
- The `gpu` group and the `conflicts` entry are required. Without them the group-conditioned source applies to every resolution and the CUDA build disappears from the lock.
- `default-groups` lists groups explicitly, so `cpu` is never on by default. `--all-groups` is refused because `cpu` and `gpu` conflict; use `--all-groups --no-group gpu` instead.
- Lock with `uv lock --upgrade-package torch==2.10.0`, so the only change is the added `+cpu` build. Unpinned, uv moves torch to the latest release.
- Add `pytest-xdist` to `dev`.

### `ci.yml`
- Install with `uv sync --locked --group cpu`. Delete the "Free disk space" step.
- numba cache (`actions/cache@v6`) keyed on `gymkhana/**/*.py` and `uv.lock`, with `NUMBA_CACHE_DIR` set at job level. Add `.numba_cache/` to `.gitignore`.
- No `restore-keys`: only an exact key match restores the numba cache. After an edit, numba's own checks (mtime, size, function bytecode) miss constant-only edits that keep the file size and edits to called functions in other files, so an older cache could run stale code.
- Install the apt packages with `awalsh128/cache-apt-pkgs-action` instead of `apt-get`, so a slow mirror doesn't add minutes.
- numba checks each cached function against its source file's mtime, and checkout gives fresh mtimes. Before pytest, `touch -t 202001010000` every `gymkhana/**/*.py` so a restored cache stays valid.
- Turn off the `setup-uv` cache. A cold install takes ~20 s, while saving the 3.7 GB cache took 65–97 s.
- Run `uv run --no-sync pytest -n logical`. Without `--no-sync`, `uv run` re-syncs to the default groups and reinstalls CUDA torch. Private-repo runners have 2 vCPUs on 1 physical core, so `-n auto` starts only one worker. The two tests that write under `figures/` use different file names; the rest use `tmp_path`.
- Add a `concurrency` group with `cancel-in-progress: true`.

### Verify
- `uv sync --group cpu`: `torch.__version__` ends in `+cpu`, and `.venv` has no `nvidia`/`triton` packages.
- `uv export --frozen` shows `nvidia-*` and `triton` for plain `uv sync`, and none for `--group cpu`.
- `uv run --group cpu pytest -n auto` passes.
- CI: re-run the job once the caches are warm. Record before/after step times.

---

## Commit 3: Slim dependencies

### `pyproject.toml`
- **Core:**
  - Remove `onnx`, `yamldataclassconfig`, `requests`.
  - Change `opencv-python` to `opencv-python-headless`. Pin it to the locked opencv (`uv lock --upgrade-package opencv-python-headless==4.13.0.92`); otherwise uv picks a newer opencv. opencv stays for the `R`-key / `--record` video recorder (`cv2.VideoWriter`), `cv2.dilate` in map resets and `cv2.resize` in rendering.
  - Raise stale lower bounds: `numpy>=1.22`, `scipy>=1.8`, `numba>=0.57`, `pillow>=9.1`, `PyYAML>=6.0`. Check them against `uv.lock`.
- **New published extra:** `inference = ["onnxruntime>=1.12,<1.24"]`.
- **Groups:**
  - `dev`: `pytest`, `pytest-cov`, `pytest-xdist`, `ruff==0.15.6`, `pre-commit`, `ipykernel`, `matplotlib`. Add a comment that the ruff pin, pre-commit `rev` and `lint.yml` change together.
  - `train`: `stable-baselines3` without `[extra]` (this drops `ale-py` and a second copy of opencv/pygame). Also `tqdm`, `rich` (needed for `progress_bar=True`), `tensorboard`, `wandb`, `onnx`, `onnxruntime`. `onnx` is needed: `torch.onnx.export(..., dynamo=False)` fails with "Module onnx is not installed!" without it. `lark` is dropped; the full pytest passes without it.
  - `sysid`: `optuna`, `optuna-dashboard`, `cmaes`, `salib`.
  - `mpc`: `casadi`.
  - `examples`: `omegaconf`, `pydantic`. Grep to confirm which examples use them.
- `default-groups = ["dev"]`.

### Code
- **`gymkhana/envs/track/track.py`:** make `TrackSpec` a plain `@dataclass` and drop the `YamlDataClassConfig` import. `load_spec` already uses `yaml.safe_load`.
- **`gymkhana/envs/track/track_utils.py`:** replace `requests.get` with `urllib.request.urlopen`. On `HTTPError` with code 404, raise `FileNotFoundError`. `urlopen` follows GitHub's redirects.
- **`tests/test_track.py`:** patch `urllib.request.urlopen`. The success mock works as a context manager whose `.read()` returns the tar bytes. The 404 mock raises `HTTPError(url, 404, "Not Found", None, None)`.
- **Tests that need optional groups** (found by running pytest with only `dev` installed):
  - Module-level `pytest.importorskip("stable_baselines3")`: `test_train_common`, `test_training_utils`, `test_obs_min_max`, `test_instability`, `test_curriculum_callback`, `test_stanley_controller` (`examples.controllers` imports the SB3-based `LearnedController`).
  - Module-level `pytest.importorskip("optuna")`: `tests/sysid/test_study.py`, `tests/sysid/test_search_spaces.py`.
  - Inside the test function: `test_gymkhana_env::test_multi_map_environment_creation_and_execution`, `test_domain_randomization::test_make_eval_env_disables_train_only_features`.
  - `train.config.env_config` only needs core, so tests that import just that need no guard.

### CI and Read the Docs
- `ci.yml`: `uv sync --locked --all-groups --no-group gpu` (all groups, CPU torch).
- `.readthedocs.yaml`: RTD's built-in uv support (`python.install: - method: uv, command: sync, groups: [docs]`), with `tools.python: "3.12"` to match `.python-version`. Delete `docs/requirements.txt`. The docs use autodoc (`docs/api/`), so the project itself must be installed, which `uv sync` does.

### Verify
- `uv sync && uv run pytest`: passes, with train and sysid tests skipped.
- `uv sync --all-groups --no-group gpu && uv run pytest -n auto`: everything passes.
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
  uv sync --group train                    # + RL training (GPU on Linux: CUDA 12.8, driver >= 570)
  uv sync --group train --group cpu        # + RL training, CPU-only torch
  uv sync --all-groups --no-group gpu      # everything, CPU torch (CI)
  pip install "gymkhana[inference]"        # pip users running ONNX policies
  ```
  Add one sentence: uv downloads the pinned Python 3.12 automatically. pip users who want CPU-only torch run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.
- **`docs/training.rst`:** the CPU/GPU install variants (`--group cpu`).
- **`CLAUDE.md`:** Installation, Virtual Environment, and the `maps/` section ("parent's poetry env").
- **`maps/README.md`:** lines ~68 and ~178 say "poetry env". `maps/` is a submodule (`TeoIlie/F1TENTH_Racetracks`), so the fix is a commit in that repo plus a submodule bump; left out of this PR.
- **acados:** a uv `.venv` has no `pip`, and `uv sync` removes packages not in the lock. Document `uv pip install -e .../acados_template` after `uv sync --group mpc` (so it reuses the locked casadi), and `uv sync --inexact` to keep it. `uv pip install` does not hit the `vcs_versioning` error from Known Issues.
- **pyenv:** pyenv reads the root `.python-version` too; note that pyenv users without a 3.12 need `.venv`/`uv run` or `pyenv install 3.12`.
- No version bump in this PR; set it at release time. `onnx`/`requests` leaving core and the `TrackSpec` method removal are breaking for pip users, so strict semver says 2.0.0.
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
