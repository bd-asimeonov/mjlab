## Added:

- Added ``SimulationCfg.substep_callback``, an optional callback function that
  is called after each physics substep in the simulation.
- Added a ``mujoco_with_kinematics`` simulation backend, with the
  ``MuJoCoSimulationWithKinematics`` and ``MuJoCoSimDataWithKinematics`` classes.
  The base ``mujoco`` backend mirrors what ``mujoco.rollout`` produces and omits
  derived body kinematics; the new backend adds ``xpos``/``xquat``/``subtree_com``/
  ``cvel`` to ``sim.data`` for entity.data accessors. The sim owns a
  ``MuJoCoKinematics`` engine internally and refreshes those fields (and the scratch
  ``mj_data``) inside ``step()``/``reset()``/``forward()``, so callers just drive the
  sim — no separate kinematics object to manage. Select it via ``cfg.sim.backend``.
- Added ``SimulationCfg.sensor_context_backend`` and
  ``mjlab.sensor.register_sensor_context_backend`` to let external code plug
  in an alternative camera-sensor rendering backend for the MuJoCo CPU
  simulation path.


## Changed:

- ``MuJoCoKinematics`` is now the single engine for CPU-backend derived
  kinematics. In addition to ``body_xpos``/``body_xmat`` it now also computes
  ``body_xquat``, ``subtree_com``, and ``cvel`` (via ``mj_kinematics`` →
  ``mj_comPos`` → ``mj_comVel``), accepts an optional ``scratch_mjdata`` so callers
  can reuse an existing ``MjData``, and publishes these fields into ``sim.data``
  when that data is a ``MuJoCoSimDataWithKinematics``. The derived fields were moved
  off the base ``MuJoCoSimData`` onto that subclass. ``MuJoCoSimulation.step()`` and
  ``forward()`` no longer refresh them inline (``mujoco.rollout`` does not write them
  back); consumers refresh externally via a ``MuJoCoKinematics`` instance.


## Fixed:

- Fixed ``MuJoCoSimulation._run_rollout`` writing back ``data.time`` with a
  shape that failed to broadcast into the per-env time column of the state
  buffer, raising ``ValueError`` on step.
  