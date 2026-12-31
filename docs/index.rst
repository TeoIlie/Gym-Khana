.. image:: assets/logo.png
   :width: 20
   :align: left
   :alt: logo

Gym-Khana Documentation
========================

Gym-Khana is a fast Gymnasium environment for training autonomous 1/10th scale racing agents to race, drift, and recover, built for :doc:`Sim2Real transfer <sim2real>`. Parameters identified from real driving data and domain randomization help policies carry over to a real car. It supports RL training with SB3 and wandb, as well as classical controllers like MPC and Pure Pursuit.

The name is a nod to the late, great Ken Block's Gymkhana video series (see `Gymkhana 5 <https://www.youtube.com/watch?v=LuDN2bCIyus>`_).

GitHub repository: https://github.com/TeoIlie/Gym-Khana

.. image:: ../figures/F1TENTH_PPO_Drift.gif
   :width: 600
   :align: center
   :alt: PPO agent drifting on the Spielberg circuit

Built on top of `f1tenth_gym <https://github.com/f1tenth/f1tenth_gym>`_ from UPenn (`original docs <https://f1tenth-gym.readthedocs.io>`_).

Features
--------

- **Realistic vehicle dynamics**: Kinematic, single-track, multi-body, and single-track drift (PAC2002 tire) models
- **Fast simulation**: Numba JIT-compiled dynamics for faster-than-real-time execution
- **RL integration**: SB3 and wandb support with parallel training via SubprocVecEnv
- **Drift training**: STD model with Pacejka tire physics for learning aggressive driving
- **Recovery training**: Train policies to stabilize an out-of-control vehicle with curriculum learning
- **System identification**: Fit vehicle and tire parameters to real driving data with the companion repo `gymkhana-sysid <https://github.com/TeoIlie/gymkhana-sysid>`__ (see :ref:`system-identification`)
- **Deterministic**: Seeded randomness and simultaneous agent stepping for reproducible experiments
- **Multi-agent support**: Multiple competing vehicles in the same environment
- **LiDAR simulation**: Accurate ray-casting for perception research
- **Configurable observations & actions**: Multiple types with normalization support
- **Visualization**: Real-time rendering with debug overlays (Frenet projection, lookahead curvatures, track lines)

See :doc:`installation` to get started, then watch a :ref:`pretrained policy drift <pretrained-policy>`.

Citation
--------

Gym-Khana was introduced in `Race to Recovery: Designing Advanced Safety Systems for Autonomous Driving via Learning Autonomous Racing <https://arxiv.org/abs/2610.20873>`_. If you use it in your research, please cite:

.. code-block:: bibtex

   @misc{ilie2026racetorecovery,
     title         = {Race to Recovery: Designing Advanced Safety Systems for Autonomous Driving via Learning Autonomous Racing},
     author        = {Teodor Ilie and Kleber Cabral and Sidney Givigi},
     year          = {2026},
     eprint        = {2610.20873},
     archivePrefix = {arXiv},
     primaryClass  = {cs.RO},
     url           = {https://arxiv.org/abs/2610.20873}
   }

.. toctree::
   :caption: GETTING STARTED
   :maxdepth: 2

   installation
   quickstart

.. toctree::
   :caption: USER GUIDE
   :maxdepth: 2

   configuration
   training
   sim2real
   architecture
   controllers
   analysis
   known_issues

.. toctree::
   :caption: API REFERENCE
   :maxdepth: 2

   api/env
   api/base_classes
   api/dynamic_models
   api/observation
   api/action
   api/track

.. toctree::
   :caption: PROJECT
   :maxdepth: 1

   changelog
