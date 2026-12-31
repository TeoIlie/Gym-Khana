.. image:: assets/logo.png
   :width: 20
   :align: left
   :alt: logo

Quickstart
==========

After :doc:`installing <installation>` Gym-Khana, try the included examples.

.. _pretrained-policy:

Try a pretrained drift policy
-----------------------------

The repository includes a trained PPO policy, so you can watch the car drift without training anything. From the root of a clone, run:

.. code:: bash

   uv run --extra inference python examples/pretrained_drift.py

A window opens and the car drifts around the ``Drift`` map for about four laps. If you installed the clone with pip instead of uv:

.. code:: bash

   pip install -e ".[inference]"
   python examples/pretrained_drift.py

To use the policy in your own code, copy the environment config from ``make_config()`` in the example. The policy only works with the observations it was trained on, so ``sparse_width_obs=True`` is required on top of ``drift_config``.

.. note::

   The policy and the example are in the repository, not in the PyPI package. The policy is an ONNX file (``examples/pretrained/drift_policy.onnx``), which runs without torch or Stable-Baselines3 but can't be used to continue training. To train your own, see :doc:`training`.

Running examples
----------------

.. code:: bash

   cd examples
   python3 waypoint_follow.py        # Pure Pursuit waypoint following
   python3 controller_example.py     # P controller centerline following
   python3 drift_debug.py            # Drift debugging with visualization

Environment basics
------------------

.. tip::

   An environment can be instantiated without extra arguments. By default it spawns two agents on the Spielberg map using the single-track model.

The ego agent index is 0.

``reset(options)`` returns ``(obs, info)``. Pass ``"poses"`` as a ``(num_agents, 3)`` array of ``[x, y, yaw]`` per agent.

``step(action)`` returns ``(obs, reward, terminated, truncated, info)``. The action is a ``(num_agents, 2)`` array of control inputs per agent (see :doc:`api/action`). The reward is the physics timestep. ``terminated`` flips on collision or after 2 laps; ``truncated`` flips at ``max_episode_steps``. ``info["agent_0"]`` holds the car's Frenet pose, vehicle state, and lap count (see :ref:`reading-car-state`).

A working example is in ``examples/waypoint_follow.py``.

Drifting in one line
--------------------

For an STD-model drift environment with sensible defaults, use the ``drift_config`` preset:

.. code:: python

   import gymnasium as gym
   from gymkhana import drift_config

   env = gym.make("gymkhana:gymkhana-v0", config=drift_config(map="Drift"), render_mode="human")
   obs, info = env.reset()

   for _ in range(1000):
       action = env.action_space.sample()
       obs, reward, terminated, truncated, info = env.step(action)
       env.render()
       if terminated or truncated:
           obs, info = env.reset()

   env.close()

Pass keyword args to override individual fields (e.g. ``drift_config(map="Drift", num_agents=2)``). See :doc:`configuration` for the full list of preset defaults and override options.

Simulation loop
---------------

.. code:: python

   import gymnasium as gym
   import numpy as np
   from your_custom_policy import planner  # your policy/motion planner

   env = gym.make('gymkhana:gymkhana-v0', render_mode='human')

   # reset with initial poses for 2 agents
   poses = np.array([[0.0, 0.0, 0.0],   # ego agent
                      [2.0, 0.0, 0.0]])   # 2nd agent
   obs, info = env.reset(options={'poses': poses})

   my_planner = planner()
   done = False

   while not done:
       actions = my_planner.plan(obs)
       obs, reward, terminated, truncated, info = env.step(actions)
       done = terminated or truncated

   env.close()
