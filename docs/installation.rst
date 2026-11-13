.. image:: assets/logo.png
   :width: 20
   :align: left
   :alt: logo

Installation
============

Gym-Khana is a pure Python package and requires Python 3.10-3.12.

.. tip::

   We recommend installing inside a virtual environment to avoid dependency conflicts.

System prerequisites
--------------------

On Linux, the default ``pyqt6`` renderer needs ``libxcb-cursor``, which pip cannot install. Without it,
rendering aborts with ``Could not load the Qt platform plugin "xcb"``.

.. code:: bash

   sudo apt install libxcb-cursor0      # Debian / Ubuntu
   sudo dnf install xcb-util-cursor     # Fedora
   sudo pacman -S xcb-util-cursor       # Arch

.. note::

   The same error appears, along with ``could not connect to display``, when no display is available, for
   example over SSH or in tmux. In that case, installing the package does not help. Use one of these options
   instead.

   **Option 1: show the window on the machine's desktop.** This needs a logged-in desktop session. Set
   ``DISPLAY`` to that session's display number, which varies by machine. To find it, look for an entry like
   ``:1`` in the output of ``who``, or run ``echo $DISPLAY`` in a terminal on the desktop.

   .. code:: bash

      DISPLAY=:1 python train/ppo_race.py --m e

   **Option 2: skip the window and record a video** to ``figures/videos/``, then copy it to your own machine to watch.

   .. code:: bash

      QT_QPA_PLATFORM=offscreen python train/ppo_race.py --m e --record

Using uv (recommended)
----------------------

Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`_, then:

.. code:: bash

   git clone --recurse-submodules https://github.com/TeoIlie/Gym-Khana.git
   cd Gym-Khana
   uv sync  # simulator, examples, tests and dev tools
   source .venv/bin/activate  # or prefix commands with `uv run`

uv creates the virtual environment at ``.venv/`` and installs the exact versions in ``uv.lock``. It uses
the Python 3.12 pinned in ``.python-version``, and downloads it if none is installed, so no separate Python
manager is needed.

.. note::

   pyenv also reads ``.python-version``. If you use pyenv (for example for the ``maps/`` environment)
   and have no 3.12 installed through it, a bare ``python`` in the repo root fails with
   ``version '3.12' is not installed``. Activate ``.venv`` or use ``uv run``, which do not go through
   pyenv, or run ``pyenv install 3.12``.

Dependency groups
~~~~~~~~~~~~~~~~~

Plain ``uv sync`` installs the simulator and the dev tools (pytest, ruff, pre-commit, matplotlib), which is
enough to run the simulator and most examples. Each ``--group`` adds one optional feature set:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Group
     - Adds
   * - ``train``
     - RL training: stable-baselines3, torch, wandb, tensorboard, and ``onnx``/``onnxruntime`` for ONNX export
   * - ``sysid``
     - System identification in ``examples/analysis/sysid``: optuna, optuna-dashboard, cmaes, SALib, wandb
   * - ``mpc``
     - casadi, for the MPC controllers (acados is installed separately, see :ref:`additional-dependencies`)
   * - ``examples``
     - omegaconf and pydantic, used by some example scripts
   * - ``docs``
     - Sphinx and its theme, to build these docs
   * - ``gpu`` / ``cpu``
     - Which torch build to install, see :ref:`torch-build` below

.. code:: bash

   uv sync                                      # simulator + dev tools
   uv sync --group train --group sysid          # + RL training and system identification

.. note::

   ``uv sync`` makes ``.venv`` match exactly the groups you pass and removes everything else, so list
   every group you use each time. A plain ``uv sync`` after ``uv sync --group train`` uninstalls the
   training dependencies. ``uv run`` does not remove anything.

Tests that need the ``train`` or ``sysid`` group are skipped when it is not installed, and show as
skipped in the pytest summary.

.. _torch-build:

GPU or CPU torch
~~~~~~~~~~~~~~~~

Torch comes with the ``train`` group. Add ``gpu`` or ``cpu`` to choose its build; with neither, you get
``gpu``. Rerun with the other group to switch.

.. code:: bash

   uv sync --group train --group sysid --group gpu   # CUDA 12.8 on Linux, NVIDIA driver 570+
   uv sync --group train --group sysid --group cpu   # CPU only
   uv sync --all-groups --no-group cpu               # everything, GPU
   uv sync --all-groups --no-group gpu               # everything, CPU (what CI runs)

``--all-groups`` alone fails because ``gpu`` and ``cpu`` conflict. Check the build with
``python -c "import torch; print(torch.cuda.is_available())"``.

Using pip
---------

The PyPI package contains the gym environment only:

.. code:: bash

   pip install gymkhana
   pip install "gymkhana[inference]"  # + onnxruntime, to run exported ONNX policies (gymkhana.inference)

To work from a clone without uv, install it in editable mode inside a virtual environment. This installs
the core dependencies only; dependency groups need uv (or pip 25.1+ with ``pip install --group``).

.. code:: bash

   python3 -m venv gym_env
   source gym_env/bin/activate
   git clone --recurse-submodules https://github.com/TeoIlie/Gym-Khana.git
   cd Gym-Khana
   pip install -e .

pip installs torch from PyPI, which is the CUDA build on Linux. For CPU-only torch, install it first with
``pip install torch --index-url https://download.pytorch.org/whl/cpu``.

Pre-commit hooks
----------------

``uv sync`` provides ``pre-commit``, but the git hook is wired up once per clone with ``pre-commit install``. After that, ruff runs on staged files at every commit. Run ``pre-commit run --all-files`` to check the whole repo.

.. code:: bash

   pre-commit install

.. _additional-dependencies:

Additional dependencies
-----------------------

.. note::

   MPC controllers require dependencies that cannot be installed via pip alone. These are optional — the core environment and RL training work without them.

For the reference MPC implementation see the ForzaETH `race_stack <https://github.com/ForzaETH/race_stack>`_.

**acados** (build from source) — see the official `installation docs <https://docs.acados.org/installation/index.html>`_ and `Python interface docs <https://docs.acados.org/python_interface/index.html>`_:

.. code:: bash

   # Clone and build (~/software is only an example install directory)
   git clone https://github.com/acados/acados.git --recurse-submodules ~/software/acados
   cd ~/software/acados && mkdir build && cd build
   cmake -DACADOS_WITH_QPOASES=ON ..
   make install -j$(nproc)

   # Environment variables (add to shell profile)
   export ACADOS_SOURCE_DIR=~/software/acados
   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/software/acados/lib

Install the ``acados_template`` Python interface into ``.venv`` in editable mode. Sync the ``mpc``
group first so it uses the locked ``casadi``:

.. code:: bash

   uv sync --group mpc  # plus any other groups you use
   uv pip install -e ~/software/acados/interfaces/acados_template

.. note::

   ``acados_template`` is not in ``uv.lock``, so a later ``uv sync`` removes it. Pass ``--inexact`` to
   keep it (``uv sync --inexact --group mpc ...``), or reinstall it after syncing. ``uv run`` leaves it
   in place.

.. warning::

   If ``pip install -e`` fails with ``ModuleNotFoundError: No module named 'vcs_versioning'``, see
   :ref:`acados-vcs-versioning` in Known Issues. ``uv pip install`` is not affected.

.. tip::

   **VSCode debugging**: If your IDE reports ``ModuleNotFoundError`` for ``acados_template`` or ``casadi`` when debugging, ensure that:

   1. Your virtual environment is selected as the Python interpreter (``Ctrl+Shift+P`` → *Python: Select Interpreter*).
   2. ``acados_template`` is installed into that virtual environment with ``pip install -e`` as shown above (this lets acados use the virtualenv's ``casadi``).
