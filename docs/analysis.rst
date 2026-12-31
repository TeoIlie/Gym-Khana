.. image:: assets/logo.png
   :width: 20
   :align: left
   :alt: logo

Analysis
========

Tire parameters
---------------

Parameters for the 1/10 scale F1TENTH car with the STD model are defined in ``gymkhana/envs/gymkhana_env.py`` as ``f1tenth_std_vehicle_params()``. They are identified from driving data of the real car with the first version (v1) of its 3D-printed tire covers. To identify parameters for your own car, see :ref:`system-identification`.

To keep a history of parameter choices, the script ``examples/analysis/model_validation/test_f1tenth_std_params.py`` plots the response of these parameters next to the full-scale car's for reference, and saves the figures with a parameter YAML dump in a dated folder under ``figures/analysis/tire_params/``.

Analysis scripts
----------------

Scripts in ``examples/analysis/`` provide tools for evaluating trained policies and visualizing vehicle dynamics.

**Phase plane analysis**

``beta_r_traj_Drift_large_plot.py``
   Collects sideslip angle (beta) and yaw rate (r) trajectories from a trained policy running on the Drift_large map over multiple laps, then plots them in a phase plane colored by arc-length position. Useful for visualizing steady-state drifting behavior.

``beta_r_traj_IMS_plot.py``
   Tests controller stability by initializing the vehicle at four extreme beta-r states (one per quadrant) on the IMS straight and observing convergence trajectories toward equilibrium at the origin.

``frenet_u_n_phase_plane.py``
   Runs multiple episodes and collects Frenet coordinate trajectories (heading error and lateral deviation), then visualizes phase plane vector fields showing the learned system dynamics with velocity-colored arrows.


**Recovery performance evaluation**

``beta_r_avg_plot.py``
   Evaluates recovery capability across a grid of initial (beta, r, velocity, yaw) conditions. Generates heatmaps showing recovery success rates per state for a given controller. Supports multiple controller types via ``--controller_type`` (``learned``, ``stanley``, ``stmpc``, ``steer``) and saves comparison metrics against a Stanley baseline.

``race_metrics.py``
   Runs a controller for ``--laps`` laps and reports per-lap, average, and best lap time, the number of
   resets, and peak ``v_x``, ``|v_y|``, and ``|beta|`` over timed laps. Laps are detected from the Frenet
   arc length wrapping at the start/finish line, so timing does not depend on the reset pose. Every reset
   is a rolling start on the start line, and the out-lap is never timed. Supports ``--controller_type``
   ``learned`` (with ``--run_id``), ``stanley_race``, ``stanley``, ``steer``, and
   ``stmpc``, plus ``--map``, ``--track_direction``, and ``--render``:

   .. code:: bash

      python examples/analysis/race_metrics.py --controller_type stanley_race --laps 10

``run_all_beta_r.sh``
   Batch script that runs ``beta_r_avg_plot.py`` for multiple learned controller configurations (drift and recover models) to systematically compare their recovery performance.


**Value function visualization**

``critic_value_3d_plot.py``
   Visualizes the PPO critic (value function) as a 3D surface over the track map. Creates a grid of positions and queries the trained model's value network to show expected returns. Usage: ``python3 critic_value_3d_plot.py --model-path /path/to/model.zip``

All analysis outputs are saved to ``figures/analysis/``.
