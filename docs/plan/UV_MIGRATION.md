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

Poetry 2.5 can't cleanly lock both a CPU and a GPU torch build and choose between them at install time. uv can.

**Goals:**
- Move to uv, with `--extra cpu` / `--extra gpu` choosing the torch build.
- Fix and slim the dependency groups.
- Cache the uv install and numba compilation in CI, and run tests in parallel.

**Decisions already made:**
- The `gpu` extra uses **cu128**. It supports the local Blackwell GPU (driver 580, CUDA 13.0) and matches today's CUDA 12 wheels.
- **Rendering stays in core.** PyQt6, pyqtgraph, pygame and opencv are not moved to an extra. opencv is only switched to the headless build.
- **PR 1 keeps every dependency version exactly as in `poetry.lock`.** Upgrades come later, in their own PR.

The work is split into 4 PRs, merged in order. Each must pass CI on its own.

---

## PR 1: Poetry → uv (tool change only, same versions)

### `pyproject.toml`
- **Metadata:** move `[tool.poetry]` to `[project]`:
  - `name`, `version = "1.2.0"`, `description`, `license = "MIT"`, `readme`, `classifiers`
  - `requires-python = ">=3.10,<3.13"`
  - `authors` and `maintainers` as `{name = "..."}` tables
  - `[project.urls]` for Homepage, Repository, Documentation and Changelog
- **Core dependencies:** move `[tool.poetry.dependencies]` to `[project] dependencies`, translating carets to PEP 440 ranges:
  - `gymnasium>=0.29.1,<0.30`, `pygame>=2.5.2,<3`, `opencv-python>=4.9.0.80,<5`
  - `yamldataclassconfig>=1.5.0,<2`, `requests>=2.31.0,<3`, `pyqtgraph>=0.13.7,<0.14`
  - `PyQt6>=6.7.1,<7`, `onnx>=1.20.1,<2`
  - Bare `>=` bounds stay as they are.
- **Groups:** move the Poetry groups to `[dependency-groups]` (`dev`, `train`, `docs`) with the same contents and translated ranges.
  - The caret `^0.x` rule caps the minor version, e.g. `ruff>=0.15.1,<0.16`.
  - `stable-baselines3[extra]>=2.7.0,<3`.
- **Build backend:**
  ```toml
  [build-system]
  requires = ["uv_build>=0.9,<0.10"]   # use the current uv_build series at implementation time
  build-backend = "uv_build"

  [tool.uv.build-backend]
  module-name = "gymkhana"
  module-root = ""
  ```
- **Leave `[tool.ruff]` and `[tool.pytest.ini_options]` unchanged.**
- **Shortcut:** `uvx migrate-to-uv` does most of this conversion. Review its output by hand, especially the authors, the `include` rule, and the groups.

### Lockfile with exact versions
1. Generate `name==version` lines from `poetry.lock` with a one-off script (`tomllib`, `[[package]]` entries). Put them temporarily under `[tool.uv] constraint-dependencies`.
2. Run `uv lock`.
3. Remove the temporary constraints and run `uv lock` again. uv keeps the versions already in the lock.
4. Check: a script compares the package versions in `poetry.lock` and `uv.lock`. The only allowed differences are packages that exist in just one of them.
5. Delete `poetry.lock` and `poetry.toml`. uv uses `.venv/` inside the project by default.

### Python version
- Add `.python-version` containing `3.12`. uv downloads that interpreter automatically.
- Delete `mise.toml`.

### CI files
- **`.github/workflows/ci.yml`** (keep "Free disk space" for now; PR 2 removes it):
  ```yaml
  - uses: astral-sh/setup-uv@v6        # current major at implementation time
    with:
      python-version: ${{ matrix.python-version }}
      enable-cache: true
      cache-dependency-glob: uv.lock
  - name: Install
    run: uv sync --locked --all-groups
  - name: Test with pytest
    run: uv run pytest
  ```
  Remove `actions/setup-python`, `pip install poetry` and `poetry install`.
- **`.github/workflows/publish.yml`:** in both jobs, replace `setup-python` + `pip install poetry` + `poetry build` with `setup-uv` + `uv build`. Keep `pypa/gh-action-pypi-publish` and its `id-token` permissions so trusted publishing keeps working.
- **`.github/workflows/lint.yml`:** replace the `setup-python` + `pip install ruff==0.15.6` steps with `setup-uv`, then `uvx ruff@0.15.6 check --ignore I .` and `uvx ruff@0.15.6 format --check .`.

### Docs
- **`README.md`:** rewrite the install block (~lines 55–66) as:
  ```bash
  # install uv: https://docs.astral.sh/uv/getting-started/installation/
  uv sync --all-groups
  source .venv/bin/activate   # or prefix commands with `uv run`
  ```
  - Replace the mise/Poetry paragraph with one sentence: uv downloads the pinned Python 3.12 automatically.
  - Line ~334: change "`poetry install` provides `pre-commit`" to `uv sync`.
- **`docs/installation.rst`:** same rewrite at lines 27–75. The "Using poetry (recommended)" section becomes "Using uv (recommended)". Remove the mise and distro admonitions; uv's managed Python covers them. Keep the `pip install -e .` and acados sections.
- **`CLAUDE.md`:** update Installation, Virtual Environment, and the "Known gotchas" note about the Python 3.8 maps env that mentions Poetry.
- **`maps/README.md`:** only changes if it refers to the parent's Poetry setup. The maps env itself stays on pyenv.
- **`CHANGELOG.md`:** an `[Unreleased]` entry, written with the `document-change` skill.

### Verify PR 1
- Build both wheels:
  - Old: `git stash` / checkout `main`, then `poetry build`.
  - New: `uv build`.
- Compare `unzip -l dist/*.whl | awk '{print $4}' | sort` between the two. The new wheel must contain every `gymkhana/**/*.yaml` file (params, `rendering.yaml`, etc.). If `uv_build` misses any, switch to hatchling with an explicit include.
- `rm -rf .venv && uv sync --all-groups && uv run pytest` passes locally.
- `uv run python train/ppo_race.py --m e --path <existing model.zip>` evaluates as before.
- CI is green on 3.10, 3.11 and 3.12.

---

## PR 2: CPU/GPU torch split and CI speed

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
- Check that `uv lock` resolves for macOS (`uv pip compile --python-platform macos ...`). On macOS the `gpu` extra falls back to the PyPI wheel.

### `ci.yml`
- Install with `uv sync --locked --extra cpu --all-groups`.
- **Delete the "Free disk space" step** and its comment.
- **numba cache** (before pytest):
  ```yaml
  env:
    NUMBA_CACHE_DIR: ${{ github.workspace }}/.numba_cache
  - uses: actions/cache@v4
    with:
      path: .numba_cache
      key: numba-${{ runner.os }}-py${{ matrix.python-version }}-${{ hashFiles('gymkhana/**/*.py', 'uv.lock') }}
      restore-keys: numba-${{ runner.os }}-py${{ matrix.python-version }}-
  ```
  Add `.numba_cache/` to `.gitignore`.
- **Parallel tests:**
  - Add `pytest-xdist` to the `dev` group and run `uv run pytest -n auto`.
  - First run `uv run pytest --durations=25` and record the baseline in the PR description.
  - Both `tests/test_lookahead_fast_vs_slow.py` and `tests/test_curvature_validation.py` write under `figures/`. Check that their file names don't collide. If any tests share state, group them with `@pytest.mark.xdist_group` plus `--dist loadgroup`.
- **Cancel superseded runs:** add this at the top of the workflow.
  ```yaml
  concurrency:
    group: ${{ github.workflow }}-${{ github.ref }}
    cancel-in-progress: true
  ```

### Docs
- README, `docs/installation.rst`, `docs/training.rst` and `CLAUDE.md`: document the two install variants.
  ```bash
  uv sync --extra cpu --all-groups   # simulate, evaluate, tests, CI
  uv sync --extra gpu --all-groups   # GPU training (CUDA 12.8 wheels, NVIDIA driver >= 570)
  ```
  - Note: pip users who want CPU-only torch should first run `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- CHANGELOG entry.

### Verify PR 2
- **CPU:** `uv sync --extra cpu --all-groups`. Then `uv run python -c "import torch; print(torch.__version__)"` shows `+cpu`, and `.venv` contains no `nvidia/` directory.
- **GPU:** `uv sync --extra gpu --all-groups`. Then `torch.cuda.is_available()` is `True` on the laptop, and a short `ppo_race.py --m t` run uses `cuda` (SB3's `device="auto"` in `train/train_common.py:127`).
- **CI:**
  - The first run fills the caches. A second run (re-run the job) shows Install under 30 s and a much shorter pytest step.
  - Record the before and after times in the PR description.

---

## PR 3: Fix and slim the dependency groups

### `pyproject.toml`
- **Core `dependencies`:**
  - Remove `onnx`.
  - Change `opencv-python` to `opencv-python-headless`.
  - Raise stale lower bounds to what Python 3.10 actually needs: `numpy>=1.22`, `scipy>=1.8`, `numba>=0.57`, `pillow>=9.1`, `PyYAML>=6.0`. Check these against the versions in `uv.lock`.
- **New published extra `inference = ["onnxruntime>=1.12,<1.24"]`.** This fixes the missing dependency behind `gymkhana/inference/onnx_runner.py`.
- **`train` group:**
  - `stable-baselines3>=2.7.0,<3` (drop `[extra]`, which removes `ale-py` and the duplicate opencv/pygame).
  - `tqdm`, `rich`: SB3 needs them for `progress_bar=True` in `train/train_common.py:169,316` and `train/ppo_example.py:50`.
  - `tensorboard`, `wandb`, `onnx` (for `train/export_onnx.py`), `onnxruntime`.
  - Remove `lark`. Nothing imports it; it was added in commit `0f306a7` "to fix pytest". Run the full pytest without it to confirm, and keep it with a comment if anything fails.
  - Move `omegaconf` and `pydantic` out (see `examples` below).
- **New `sysid` group:** `optuna`, `optuna-dashboard`, `cmaes`, `salib` (moved from `dev`).
- **New `mpc` group:** `casadi` (moved from `train`; only examples import it).
- **New `examples` group:** `omegaconf`, `pydantic`. First confirm with grep which example scripts use them.
- **`dev` group:** `pytest`, `pytest-cov`, `pytest-xdist`, `ruff==0.15.6`, `pre-commit`, `ipykernel`, `matplotlib`.
- **`[tool.uv] default-groups = ["dev"]`.**

### Tests
- In `tests/sysid/test_study.py` and `tests/sysid/test_search_spaces.py`, add `pytest.importorskip("optuna")` before the optuna imports, so `uv sync` without `sysid` still runs pytest.
- `tests/test_train_common.py` and the other train-dependent tests (`test_curriculum_callback.py`, `test_training_utils.py`) need the same guard via `pytest.importorskip("stable_baselines3")`. Grep for every test that imports `train.*`, SB3 or torch.

### CI and docs
- CI keeps `--extra cpu --all-groups`, so every test still runs.
- Docs list the install combinations:
  ```bash
  uv sync                                  # simulator + tests
  uv sync --extra cpu --group train        # + RL training on CPU
  uv sync --extra gpu --group train        # + RL training on GPU
  uv sync --extra cpu --all-groups         # everything (CI)
  pip install "gymkhana[inference]"        # pip users running ONNX policies
  ```
- CHANGELOG: note the new `inference` extra and that `onnx` is no longer a core dependency.

### Verify PR 3
- `uv sync` alone, then `uv run pytest`: passes, with train and sysid tests skipped.
- `uv sync --extra cpu --all-groups && uv run pytest -n auto`: everything passes.
- Run `uv run python train/export_onnx.py ...` and `ppo_race.py --m e` with an ONNX model.
- In a clean venv, `pip install dist/*.whl[inference]` followed by `python -c "import gymkhana.inference"` works.
- Compare `du -sh .venv` with the 4.7 GB baseline.

---

## PR 4: Remove small dependencies and clean up docs

### Replace `yamldataclassconfig`
- **`gymkhana/envs/track/track.py:13,22`:** `TrackSpec` inherits from `YamlDataClassConfig` but never uses its methods. `Track.load_spec` (line 119) already uses `yaml.safe_load` and `TrackSpec(name=..., **map_metadata)`, and line 324 also constructs it directly.
  - Change it to a plain `@dataclass class TrackSpec:` and remove the import.
- Remove the dependency from `pyproject.toml`.

### Replace `requests` with `urllib.request`
- **`gymkhana/envs/track/track_utils.py:47`:**
  ```python
  try:
      with urllib.request.urlopen(tracks_url) as resp:
          content = resp.read()
  except urllib.error.HTTPError as e:
      if e.code == 404:
          raise FileNotFoundError(f"No map exists for {track_name}.") from e
      raise
  ```
  `urlopen` follows redirects by default, which GitHub release downloads need.
- **`tests/test_track.py:115,141`:** patch `gymkhana.envs.track.track_utils.urllib.request.urlopen` instead of `requests.get`.
  - Success test: make the mock usable as a context manager, with `.read()` returning `tar_bytes`, and assert the call URL.
  - 404 test: make the mock raise `urllib.error.HTTPError(url, 404, "Not Found", None, None)`.
- Remove `requests` from `pyproject.toml`.

### Docs build
- **`.readthedocs.yaml`:** install with uv from the lockfile instead of `docs/requirements.txt`, using `build.jobs` with `uv sync --group docs` per the RTD uv docs.
- Delete `docs/requirements.txt`. The docs use no `automodule`, so they don't need rendering libraries.
- **Verify:** build the docs locally with `uv run --group docs sphinx-build docs docs/_build`, and check the RTD build on the PR.

### Single ruff version
- `ruff==0.15.6` in `dev` (from PR 3), pre-commit `rev: v0.15.6`, and `uvx ruff@0.15.6` in `lint.yml` all agree.
- Add a comment in `pyproject.toml` that these three must change together.

### Release
- Bump `version` to `1.3.0`, since PR 3 changes what installs: `onnx` moves out of core and `inference` is a new extra.
- Write the CHANGELOG entries for everything with the `document-change` skill.

### Verify PR 4
- Full pytest passes.
- Delete `~/.gymkhana/maps/<some track>`, then `gym.make(..., config=drift_config(map="<that track>"))` downloads it again through urllib.
- A render-mode-human example still runs (`examples/waypoint_follow.py`), and pressing `R` still records an mp4 with headless opencv.
- The RTD build is green.

---

## Expected results (estimates, measured in the PRs)
- **CI per job:** about 8–10 minutes now. With warm caches, roughly 3–4 minutes: install under 30 s, no disk cleanup step, and pytest helped by xdist and numba caching. The actual pytest gain depends on the `--durations` baseline.
- **Local installs:** a full CPU dev environment drops from 4.7 GB to about 1.5 GB. Plain `uv sync` is about 1 GB.

## Files touched (summary)
- **Config:** `pyproject.toml`, `uv.lock` (new), `.python-version` (new), `.gitignore`.
- **Removed:** `poetry.lock`, `poetry.toml`, `mise.toml`, `docs/requirements.txt`.
- **CI:** `.github/workflows/{ci,lint,publish}.yml`, `.readthedocs.yaml`.
- **Code:** `gymkhana/envs/track/track.py`, `gymkhana/envs/track/track_utils.py`.
- **Tests:** `tests/test_track.py`, `tests/sysid/*.py`, and the train-dependent tests.
- **Docs:** `README.md`, `docs/installation.rst`, `docs/training.rst`, `CLAUDE.md`, `CHANGELOG.md`.
