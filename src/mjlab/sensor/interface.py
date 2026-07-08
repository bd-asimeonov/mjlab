"""Common public interface shared by the sensor context backends.

mjlab ships one built-in CPU sensor context backend:
:class:`mjlab.sensor.mujoco_sensor_context.MuJoCoSensorContext`, which drives
``mujoco.Renderer`` sequentially per env to populate camera sensor data for
the MuJoCo simulation backend.

:class:`mjlab.sensor.camera_sensor.CameraSensor` and
:class:`mjlab.sim.mujoco_sim.MuJoCoSimulation` depend only on this protocol's
surface, touching no other members of the concrete backend. This module
extrapolates that shared surface into an explicit :class:`typing.Protocol`
definition, so the contract is checked statically.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
  import mujoco
  import torch

  from mjlab.sensor.camera_sensor import CameraSensor
  from mjlab.sim.mujoco_sim import MuJoCoSimData


class RenderSensorContextProtocol(Protocol):
  """Public interface common to all sensor context backends.

  This is the surface :class:`mjlab.sensor.camera_sensor.CameraSensor` and
  :class:`mjlab.sim.mujoco_sim.MuJoCoSimulation` rely on when rendering camera
  sensors without knowing which backend is active. The built-in
  :class:`mjlab.sensor.mujoco_sensor_context.MuJoCoSensorContext` backend
  structurally satisfies it, as must any additional backend added in the
  future.
  """

  # Constructor.

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    sim_data: MuJoCoSimData,
    camera_sensors: list[CameraSensor],
    device: str,
  ) -> None:
    """Construct a sensor context backend.

    Args:
        mj_model: Compiled MuJoCo model shared by all envs.
        sim_data: Simulation data providing qpos/mocap state to render from.
        camera_sensors: Camera sensors to render for.
        device: Device the returned tensors should live on.

    The constructor must call ``camera_sensor.set_context(self)`` for every
    sensor in ``camera_sensors`` to wire up its back-reference. Without this,
    ``CameraSensor._compute_data`` raises ``RuntimeError`` the first time the
    sensor is read, since it looks up its backend through that reference.
    """
    ...

  # Properties.

  @property
  def has_cameras(self) -> bool:
    """Whether any camera sensors were configured."""
    ...

  # Methods.

  def render_all(self) -> None:
    """Render all configured cameras for every env, populating their buffers."""
    ...

  def get_rgb(self, cam_idx: int) -> torch.Tensor:
    """Return the most recently rendered RGB tensor for the given camera."""
    ...

  def get_depth(self, cam_idx: int) -> torch.Tensor:
    """Return the most recently rendered depth tensor for the given camera."""
    ...

  def get_segmentation(self, cam_idx: int) -> torch.Tensor:
    """Return the most recently rendered segmentation tensor for the camera."""
    ...

  def close(self) -> None:
    """Release backend resources (e.g. EGL/GL contexts)."""
    ...


if TYPE_CHECKING:
  # Static conformance check: the concrete backend must satisfy the protocol.
  # This assignment fails type checking if MuJoCoSensorContext's public
  # surface drifts from the interface above. Never executed at runtime.
  from mjlab.sensor.mujoco_sensor_context import MuJoCoSensorContext

  def _assert_backends_conform(mujoco_ctx: MuJoCoSensorContext) -> None:
    _mujoco: RenderSensorContextProtocol = mujoco_ctx
