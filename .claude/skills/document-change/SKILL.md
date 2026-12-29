---
name: document-change
description: Document a finished change in CHANGELOG.md, docs/, (for headline features) README.md, and (for real design choices) a decision record in docs/adr/. Use after implementing a user-facing feature, config option, behaviour change, or user-visible fix, before reporting the work as done. Also use for a refactor or internal change that chose between real design alternatives or dropped an approach it tried; that needs only the decision record. Skip for other refactors, tests, and internal-only changes.
---

# Document a change

Read the branch's diff (`git diff main...HEAD` plus uncommitted changes), then update the files below.
The changelog says what changed, the docs say how to use it, and the README only points to it.

## 1. `CHANGELOG.md` (always)

- Add the entry under `## [Unreleased]` in `### Added`, `### Changed`, or `### Fixed`. If the branch
  already has an entry for this feature, update that entry instead.
- Match the existing entries: a **bold title**, then what it does and why, how to enable it (config key,
  YAML file, CLI flag, in backticks), the default, and `See docs/adr/<NNNN-title>.md.` if it has a decision record. Keep it
  to one paragraph.
- Call out breaking changes (renamed/removed config keys, changed defaults, changed obs/action layout) and
  tell the user they need a MAJOR version bump.
- Edit only the root file; `docs/changelog.md` includes it.

## 2. `docs/` (anything a user configures or runs)

Add or extend a section on the matching page:

| Change | Page |
|---|---|
| `gym.make` options: obs, actions, rewards, resets, collision, rendering, maps | `configuration.rst` |
| Training scripts, callbacks, curriculum, wandb | `training.rst` |
| Domain randomization, actuator models, ONNX export | `sim2real.rst` |
| Pure Pursuit, Stanley, PD, MPC | `controllers.rst` |
| Analysis and comparison scripts | `analysis.rst` |
| New modules, package layout, vehicle param files | `architecture.rst` |
| Install steps, platform bugs | `installation.rst`, `known_issues.rst` |

- Write for users: what it is, when to use it, a minimal example, defaults, caveats.
- Match the page's heading underlines and `.. code-block::` style.
- Add a bullet to the Features list in `docs/index.rst` only for major capabilities.
- Build and fix any warnings your edit introduces:
  `cd docs && make clean && make html 2>&1 | grep -iE "warning|error"`

## 3. `README.md` (headline features only)

Update the README only for something a new user should see on the front page, such as a new model,
training mode, or workflow. Add a few lines under the matching `##` section that link to the docs, and add
the heading to the Table of Contents. If the change adds a `gym.make()` option, also add it to the
numbered `gym.make()` Options list. If unsure, skip the README.

## 4. `docs/adr/` (real design choices only)

Add a decision record if the change chose between real alternatives, or if an approach was tried and dropped.
Follow the format and numbering in `docs/adr/README.md`, and add the record to its table. If the change reverses an
earlier decision, mark that record as superseded. Skip this for routine changes, and don't commit implementation
plans.

A refactor or internal change with nothing user-facing can still need a record. For such a change, do only this
section and skip sections 1 to 3.

## Report

List each file updated with one line on what was added, plus anything skipped and why. If the change
affects commands or architecture, say whether `CLAUDE.md` needs updating too.
