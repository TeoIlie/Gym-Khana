.. image:: assets/logo.png
   :width: 20
   :align: left
   :alt: logo

Controllers
===========

In addition to training Deep Reinforcement Learning policies, Gym-Khana includes several example classical controllers for path tracking and vehicle stabilization.

Pure Pursuit
------------

A Pure Pursuit waypoint follower that tracks the raceline using a lookahead circle intersection method.

Source: ``examples/waypoint_follow.py``

.. code:: bash

   cd examples
   python3 waypoint_follow.py

The ``PurePursuitPlanner`` class finds the nearest point on the raceline trajectory, projects a lookahead circle forward, and computes the steering angle from the Ackermann geometry. It also includes render callbacks for visualizing the lookahead point and local plan.

Stanley and PD Controllers
--------------------------

Source: ``examples/controllers/steer_controller.py``

Three steering controllers are provided, all operating on Frenet-frame observations:

``PDSteerController``
   Path tracking controller that minimizes lateral deviation (``frenet_n``) and heading error (``frenet_u``) with proportional gains.

``PDStabilityController``
   Recovery controller that directly minimizes sideslip angle (beta) and yaw rate (r) to stabilize an out-of-control vehicle. Useful as a baseline for comparing against learned recovery policies.

``StanleyController``
   Stanley path tracking controller with speed-adaptive cross-track error correction. Combines heading error correction with a nonlinear cross-track term that provides aggressive low-speed corrections and gentle high-speed corrections:

   .. code::

      delta = k_heading * theta_e + arctan(k * e / (|v| + k_soft))

   By default it tracks the centerline at a constant ``target_speed``. Set
   ``frenet_reference="raceline"`` to track the raceline instead, which also follows the raceline's
   velocity profile from the ``drift_real_vref`` observation (see :doc:`configuration`) in place of
   a constant speed. ``create_controller`` offers two variants,
   whose gains are defined in ``STANLEY_PRESETS``:

   - ``"stanley"``: centerline, gentle gains (``k=0.1``, ``k_heading=1.0``), constant speed. The
     baseline for the recovery analysis.
   - ``"stanley_race"``: racing gains (``k=2.0``, ``k_heading=2.0``) on the raceline, with raceline speed tracking. Requires a map
     that ships a ``<map>_raceline.csv``.

   .. code:: python

      from examples.controllers import create_controller

      controller = create_controller("stanley_race", map="Drift")

MPC Controllers
---------------

Model Predictive Control implementations.

Source: ``examples/controllers/mpc/``

.. note::

   MPC controllers require ``acados`` built from source. See :ref:`additional-dependencies` in the Installation guide for setup instructions.

**Kinematic MPC** (``examples/controllers/mpc/kmpc/``)
   Uses the kinematic single-track model for trajectory optimization. Suitable for low-speed scenarios.

   Example usage:

   .. code:: bash

      cd examples
      python3 kmpc_race_example.py

**Single-Track MPC** (``examples/controllers/mpc/stmpc/``)
   Uses the single-track dynamic model for trajectory optimization. Handles higher speeds and tire slip dynamics.

   Example usage:

   .. code:: bash

      cd examples
      python3 stmpc_race_example.py

Both MPC controllers use a ``GymBridge`` interface (``examples/controllers/mpc/gym_bridge.py``) that translates between the Gym observation/action format and the MPC solver's state/input representation.

Manual Teleop (Xbox Controller)
-------------------------------

Drive the car by hand with a gamepad, e.g. to probe the vehicle dynamics or try out a track before
writing a controller.

Source: ``examples/teleop_example.py``

.. code:: bash

   python -m examples.teleop_example --device /dev/input/js1 --map Drift

Run it from the repository root. It uses the same environment config as ``controller_example.py``
(``get_config`` with ``normalize_act=False``), so actions are a steering angle in rad and a target speed
in m/s.

- **Left stick left/right**: steering, up to ``±s_max``.
- **Right stick up/down**: target speed, up to 5 m/s forward and 2 m/s in reverse. The commanded speed
  ramps toward the target at 3 m/s², so letting go of the stick slows the car smoothly.
- **Menu**: reset to the start line. **Ctrl+C**: quit.

Leaving the track or reaching the env's step limit is ignored, and the car keeps driving (off-track
included) until you press Menu or quit. The status line marks ``[OFF TRACK]``. The one automatic reset is
a spin: once ``|slip|`` exceeds π/2 the car is sliding backwards relative to its heading, which is outside
what the STD tire model handles (it gains energy and never settles), so the example resets to the start
line.

Speed limits, ramp rate, and stick deadzone are constants at the top of the file. The controller is
read through the Linux joystick API (``/dev/input/jsN``) with no extra dependencies, so this example is
Linux only. Your user needs read access to the device, which usually means being in the ``input``
group. The button and axis indices assume the standard ``xpad`` layout used by Xbox controllers.
