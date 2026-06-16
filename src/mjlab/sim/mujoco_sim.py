"""MuJoCo simulation using mujoco.rollout."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco.rollout
import numpy as np
import psutil
import torch

from mjlab.sim.sim import SimulationCfg

if TYPE_CHECKING:
  from mjlab.sensor.mujoco_sensor_context import MuJoCoSensorContext


@dataclass
class MuJoCoSimData:
  """Simulation data container for the MuJoCo backend.

  Mirrors the mjwarp.Data interface for the subset of fields the MuJoCo path uses:
  nworld, time, qpos, qvel, ctrl, sensordata, mocap_pos/mocap_quat (initialized
  from model defaults), and zeroed xfrc/qfrc buffers that the native viewer reads
  when rendering.
  """

  nworld: int
  time: torch.Tensor  # [N]
  qpos: torch.Tensor  # [N, nq]
  qvel: torch.Tensor  # [N, nv]
  ctrl: torch.Tensor  # [N, nu]
  sensordata: torch.Tensor  # [N, nsensordata]

  # mocap_pos and mocap_quat flow into mujoco.rollout via control_spec.
  mocap_pos: torch.Tensor  # [N, nmocap, 3]
  mocap_quat: torch.Tensor  # [N, nmocap, 4]

  # xfrc_applied and qfrc_applied are placeholder buffers for the native viewer
  # only — they do not flow into rollout.
  xfrc_applied: torch.Tensor  # [N, nbody, 6]
  qfrc_applied: torch.Tensor  # [N, nv]


# TODO: MuJoCoModelBridge should be expanded to expose more information from the MjModel. jnt_range
# is just a starting point.
@dataclass
class MuJoCoModelBridge:
  """Model bridge for the MuJoCo backend.

  Mirrors the mjwarp.Model interface for the subset of fields entity.initialize()
  reads: jnt_range.
  """

  jnt_range: torch.Tensor  # [N, njnt, 2]


class MuJoCoSimulation:
  """MuJoCo simulation using mujoco.rollout.

  Mirrors the Simulation interface for the subset of methods ManagerBasedRlEnv uses.
  The following features are not supported: heterogeneous worlds, domain randomization, and raycast
  sensors.

  Physics always runs on CPU via mujoco.rollout. The public tensors (data.qpos,
  data.qvel, etc.) live on ``device``, which may be a GPU. step() shuttles state
  between the device tensors and the float64 numpy rollout buffers; the float32↔
  float64 conversion already requires a copy on both paths, so there is no
  meaningful performance difference between CPU and GPU devices.
  """

  def __init__(
    self,
    num_envs: int,
    cfg: SimulationCfg,
    model: mujoco.MjModel | None = None,
    device: str = "cpu",
    *,
    spec: mujoco.MjSpec | None = None,
  ) -> None:
    """Initialize MuJoCoSimulation.

    Args:
        num_envs: Number of parallel simulation environments.
        cfg: Simulation configuration; ``cfg.mujoco`` is applied to the compiled
            model to set physics options (timestep, solver, etc.).
        model: Pre-compiled :class:`mujoco.MjModel`. Mutually exclusive with
            ``spec``.
        device: PyTorch device for public tensors, e.g. ``"cpu"`` or
            ``"cuda:0"``. Physics always runs on CPU regardless of this value.
        spec: :class:`mujoco.MjSpec` to compile into a model. Mutually exclusive
            with ``model``.

    Raises:
        ValueError: If neither ``model`` nor ``spec`` is provided.
    """
    if cfg.backend != "mujoco":
      msg = f'For MuJoCoSimulation, cfg.backend must be "mujoco", got "{cfg.backend}"'
      raise ValueError(msg)

    if spec is not None:
      compiled = spec.compile()
      cfg.mujoco.apply(compiled)
      mj_model = compiled
    elif model is not None:
      cfg.mujoco.apply(model)
      mj_model = model
    else:
      raise ValueError("Either model or spec must be provided.")

    self._mj_model = mj_model
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    # Scratch MjData for the native viewer only (see mj_data property for details).
    self._mj_data = mj_data

    self.cfg = cfg
    self.num_envs = num_envs
    self.device = device

    nsensordata = mj_model.nsensordata
    ntime = mujoco.mj_stateSize(mj_model, mujoco.mjtState.mjSTATE_TIME)
    self._nstate = mujoco.mj_stateSize(mj_model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    # FULLPHYSICS state layout: time(1) + qpos(nq) + qvel(nv) + act + ...
    self._slice_time = slice(0, ntime)
    self._slice_qpos = slice(self._slice_time.stop, self._slice_time.stop + mj_model.nq)
    self._slice_qvel = slice(self._slice_qpos.stop, self._slice_qpos.stop + mj_model.nv)

    if self._nstate < self._slice_qvel.stop:
      msg = f"FULLPHYSICS state size {self._nstate} < expected minimum {self._slice_qvel.stop}"
      raise ValueError(msg)

    # The control vector contains ctrl, mocap_pos, and mocap_quat
    self._ctrl_spec = int(
      mujoco.mjtState.mjSTATE_CTRL
      | mujoco.mjtState.mjSTATE_MOCAP_POS
      | mujoco.mjtState.mjSTATE_MOCAP_QUAT
    )
    _ncontrol = mujoco.mj_stateSize(mj_model, self._ctrl_spec)

    _ctrl_size = mujoco.mj_stateSize(mj_model, mujoco.mjtState.mjSTATE_CTRL)
    _mocap_pos_size = mujoco.mj_stateSize(mj_model, mujoco.mjtState.mjSTATE_MOCAP_POS)
    _mocap_quat_size = mujoco.mj_stateSize(mj_model, mujoco.mjtState.mjSTATE_MOCAP_QUAT)
    self._slice_ctrl = slice(0, _ctrl_size)
    self._slice_mocap_pos = slice(
      self._slice_ctrl.stop,
      self._slice_ctrl.stop + _mocap_pos_size,
    )
    self._slice_mocap_quat = slice(
      self._slice_mocap_pos.stop,
      self._slice_mocap_pos.stop + _mocap_quat_size,
    )
    if self._slice_mocap_quat.stop != _ncontrol:
      msg = (
        f"ctrl_buf layout mismatch: expected {_ncontrol}, "
        f"got {self._slice_mocap_quat.stop}"
      )
      raise ValueError(msg)

    default_state = np.zeros(self._nstate, dtype=np.float64)
    mujoco.mj_getState(
      mj_model, mj_data, default_state, mujoco.mjtState.mjSTATE_FULLPHYSICS
    )
    # Replicate the single default state across all envs.
    default_state_tiled = np.tile(default_state, (num_envs, 1))  # [N, nstate]

    # Pre-computed defaults on the target device; copy_ in reset() avoids
    # repeated float64→float32 conversions at runtime.
    self._default_time = torch.tensor(
      default_state_tiled[:, self._slice_time].squeeze(-1),
      dtype=torch.float32,
      device=device,
    )
    self._default_qpos = torch.tensor(
      default_state_tiled[:, self._slice_qpos], dtype=torch.float32, device=device
    )
    self._default_qvel = torch.tensor(
      default_state_tiled[:, self._slice_qvel], dtype=torch.float32, device=device
    )
    self._default_mocap_pos = torch.tensor(
      np.tile(mj_data.mocap_pos, (num_envs, 1, 1)),
      dtype=torch.float32,
      device=device,
    )
    self._default_mocap_quat = torch.tensor(
      np.tile(mj_data.mocap_quat, (num_envs, 1, 1)),
      dtype=torch.float32,
      device=device,
    )

    self._data = MuJoCoSimData(
      nworld=num_envs,
      time=self._default_time.clone(),
      qpos=self._default_qpos.clone(),
      qvel=self._default_qvel.clone(),
      ctrl=torch.zeros(num_envs, mj_model.nu, dtype=torch.float32, device=device),
      sensordata=torch.zeros(num_envs, nsensordata, dtype=torch.float32, device=device),
      mocap_pos=self._default_mocap_pos.clone(),
      mocap_quat=self._default_mocap_quat.clone(),
      xfrc_applied=torch.zeros(
        num_envs, mj_model.nbody, 6, dtype=torch.float32, device=device
      ),
      qfrc_applied=torch.zeros(
        num_envs, mj_model.nv, dtype=torch.float32, device=device
      ),
    )

    # [njnt, 2] → [N, njnt, 2]; use repeat() so each env has a writable copy.
    jnt_range = torch.tensor(mj_model.jnt_range, dtype=torch.float32, device=device)
    self._model = MuJoCoModelBridge(
      jnt_range=jnt_range.unsqueeze(0).repeat(num_envs, 1, 1)
    )

    nthread = min(
      num_envs, psutil.cpu_count(logical=True) or 1
    )  # psutil.cpu_count() returns None if undetermined
    self._rollout = mujoco.rollout.Rollout(nthread=nthread)
    self._thread_data = [mujoco.MjData(mj_model) for _ in range(nthread)]

    self._sensor_context: "MuJoCoSensorContext | None" = None

    # Pre-allocated float64 numpy buffers for mujoco.rollout (always CPU).
    self._state_buf = np.zeros((num_envs, self._nstate), dtype=np.float64)
    self._ctrl_buf = np.zeros((num_envs, 1, _ncontrol), dtype=np.float64)
    self._result_state_buf = np.zeros((num_envs, 1, self._nstate), dtype=np.float64)
    self._result_sensordata_buf = np.zeros((num_envs, 1, nsensordata), dtype=np.float64)

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mj_data(self) -> mujoco.MjData:
    """Scratch MjData for the native viewer.

    The sim never writes to this buffer; mujoco.rollout advances its own
    per-thread MjData. The native viewer is responsible for syncing the
    current sim state (qpos, qvel, ctrl, mocap_pos/quat, xfrc_applied)
    into this buffer and calling mj_forward before each rendered frame.
    """
    return self._mj_data

  @property
  def data(self) -> MuJoCoSimData:
    return self._data

  @property
  def model(self) -> MuJoCoModelBridge:
    return self._model

  @property
  def expanded_fields(self) -> set[str]:
    return set()

  def _run_rollout(self) -> None:
    """Pack current state into numpy buffers and run mujoco.rollout for one step.

    Results are stored in self._result_state_buf and self._result_sensordata_buf.
    """
    # The float32->float64 upcast into _state_buf/_ctrl_buf copies on all paths.
    # .cpu() is a no-op on CPU tensors; on GPU tensors it does a device-to-host transfer.
    self._state_buf[:, self._slice_qpos] = self._data.qpos.cpu().numpy()
    self._state_buf[:, self._slice_qvel] = self._data.qvel.cpu().numpy()
    self._ctrl_buf[:, 0, self._slice_ctrl] = self._data.ctrl.cpu().numpy()
    if self._mj_model.nmocap > 0:
      self._ctrl_buf[:, 0, self._slice_mocap_pos] = (
        self._data.mocap_pos.cpu().numpy().reshape(self.num_envs, -1)
      )
      self._ctrl_buf[:, 0, self._slice_mocap_quat] = (
        self._data.mocap_quat.cpu().numpy().reshape(self.num_envs, -1)
      )

    self._rollout.rollout(
      model=self._mj_model,
      data=self._thread_data,
      initial_state=self._state_buf,
      control=self._ctrl_buf,
      control_spec=self._ctrl_spec,
      nstep=1,
      state=self._result_state_buf,
      sensordata=self._result_sensordata_buf,
    )

  def _store_rollout_results(
    self, update_state: bool = True, update_sensordata: bool = True
  ) -> None:
    """Store the results from a rollout.

    Args:
        update_state (bool, optional): Whether to update the state (time,
          qpos, qvel). Defaults to True.
        update_sensordata (bool, optional): Whether to update sensordata.
          Defaults to True.
    """
    if update_state:
      # copy_() casts float64→float32 and handles host-to-device transfer in one call.
      self._data.time.copy_(
        torch.from_numpy(self._result_state_buf[:, 0, self._slice_time].squeeze(-1))
      )
      self._data.qpos.copy_(
        torch.from_numpy(self._result_state_buf[:, 0, self._slice_qpos])
      )
      self._data.qvel.copy_(
        torch.from_numpy(self._result_state_buf[:, 0, self._slice_qvel])
      )

    if update_sensordata and self._result_sensordata_buf.shape[-1] > 0:
      self._data.sensordata.copy_(
        torch.from_numpy(self._result_sensordata_buf[:, 0, :])
      )

  def step(self) -> None:
    """Advance physics by one step for all envs via mujoco.rollout."""
    self._run_rollout()
    self._store_rollout_results(update_state=True, update_sensordata=True)

  def forward(self) -> None:
    """Update sensordata for all envs via a one-step rollout.

    time, qpos, and qvel are not modified.
    """
    if self._data.sensordata.shape[-1] == 0:
      return
    self._run_rollout()
    self._store_rollout_results(update_state=False, update_sensordata=True)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    """Restore default time, qpos, qvel, ctrl, mocap_pos, and mocap_quat for the specified envs.

    Args:
        env_ids: 1D integer tensor of environment indices to reset. Resets all
            environments when ``None``.
    """
    if env_ids is None:
      self._data.time.copy_(self._default_time)
      self._data.qpos.copy_(self._default_qpos)
      self._data.qvel.copy_(self._default_qvel)
      self._data.ctrl.zero_()
      self._data.mocap_pos.copy_(self._default_mocap_pos)
      self._data.mocap_quat.copy_(self._default_mocap_quat)
    else:
      self._data.time[env_ids] = self._default_time[env_ids]
      self._data.qpos[env_ids] = self._default_qpos[env_ids]
      self._data.qvel[env_ids] = self._default_qvel[env_ids]
      self._data.ctrl[env_ids] = 0.0
      self._data.mocap_pos[env_ids] = self._default_mocap_pos[env_ids]
      self._data.mocap_quat[env_ids] = self._default_mocap_quat[env_ids]

  def sense(self) -> None:
    """Render all camera sensors via the attached MuJoCoSensorContext.

    Non-camera sensordata is populated by mujoco.rollout during step(); this
    method only drives camera rendering. No-op when no context is attached.
    """
    if self._sensor_context is not None:
      self._sensor_context.render_all()

  def set_sensor_context(self, ctx: "MuJoCoSensorContext | None") -> None:
    """Attach a MuJoCoSensorContext (or detach by passing None)."""
    self._sensor_context = ctx

  def close(self) -> None:
    """Release simulation resources, including any attached sensor context."""
    if self._sensor_context is not None:
      self._sensor_context.close()
      self._sensor_context = None

  def expand_model_fields(self, fields: tuple[str, ...]) -> None:
    """No-op: per-env model copies are not implemented for the MuJoCo backend."""

  def recompute_constants(self, level: object) -> None:
    """No-op: no per-env constants to recompute for the MuJoCo backend."""


class MuJoCoKinematics:
  """Class to compute kinematic data from MjData that MuJoCoSimulation does not compute.

  This class is only intended for use by the viewer, which requires kinematic data for
  all bodies. RL training with the MuJoCo backend should use sensors to compute kinematic
  data.
  """

  def __init__(self, sim: MuJoCoSimulation):
    num_envs = sim.num_envs
    mj_model = sim.mj_model
    self.scratch_mjdata: mujoco.MjData = mujoco.MjData(mj_model)
    self.body_xpos: np.ndarray = np.empty((num_envs, mj_model.nbody, 3))
    self.body_xmat: np.ndarray = np.empty((num_envs, mj_model.nbody, 3, 3))
    self._on_cpu: bool = torch.device(sim.device).type == "cpu"
    if self._on_cpu:
      # On CPU, forward() assigns views into data.qpos/data.qvel; no buffer needed.
      # Placeholders satisfy the type annotation until the first forward() call.
      self.qpos: np.ndarray = np.empty((0,))
      self.qvel: np.ndarray = np.empty((0,))
    else:
      self.qpos = np.empty((num_envs, mj_model.nq))
      self.qvel = np.empty((num_envs, mj_model.nv))

    self.mocap_pos: np.ndarray | None
    self.mocap_quat: np.ndarray | None
    if mj_model.nmocap > 0:
      self.mocap_pos = np.empty((num_envs, mj_model.nmocap, 3))
      self.mocap_quat = np.empty((num_envs, mj_model.nmocap, 4))
    else:
      self.mocap_pos = None
      self.mocap_quat = None

    self.ctrl: np.ndarray | None
    if mj_model.nu > 0:
      self.ctrl = np.empty((num_envs, mj_model.nu))
    else:
      self.ctrl = None

  def forward(self, sim: MuJoCoSimulation) -> None:
    """Compute forward kinematics based on current sim state.

    Args:
        sim (MuJoCoSimulation): The simulation.
    """
    mj_model = sim.mj_model
    data = sim.data
    if self._on_cpu:
      self.qpos = data.qpos.numpy()
      self.qvel = data.qvel.numpy()
    else:
      np.copyto(self.qpos, data.qpos.cpu().numpy())
      np.copyto(self.qvel, data.qvel.cpu().numpy())
    for i in range(sim.num_envs):
      self.scratch_mjdata.qpos[:] = self.qpos[i]
      self.scratch_mjdata.qvel[:] = self.qvel[i]
      mujoco.mj_kinematics(mj_model, self.scratch_mjdata)
      self.body_xpos[i] = self.scratch_mjdata.xpos
      self.body_xmat[i] = self.scratch_mjdata.xmat.reshape(mj_model.nbody, 3, 3)
    if self.mocap_pos is not None:
      np.copyto(self.mocap_pos, data.mocap_pos.cpu().numpy())
    if self.mocap_quat is not None:
      np.copyto(self.mocap_quat, data.mocap_quat.cpu().numpy())
    if self.ctrl is not None:
      np.copyto(self.ctrl, data.ctrl.cpu().numpy())
