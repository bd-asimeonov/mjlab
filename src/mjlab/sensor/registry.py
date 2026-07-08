"""Registry for pluggable sensor context backends for mujoco.

mjlab ships one built-in sensor context backend for MuJoCo, called
``mujoco`` (:class:`mjlab.sensor.mujoco_sensor_context.MuJoCoSensorContext`),
which :class:`mjlab.scene.scene.Scene` dispatches to directly. This module
lets *external* code add further sensor context backends without mjlab
importing them: a backend registers its class here, and the consumer looks
it up by name when the desired backend is not the built-in one.

A sensor context backend class is any type satisfying
:class:`mjlab.sensor.interface.RenderSensorContextProtocol`. Registration is
import-triggered, so the consumer must import the module that calls
:func:`register_sensor_context_backend` before looking up the backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from mjlab.sensor.interface import RenderSensorContextProtocol


# Name of the built-in sensor context backend. This name cannot be used for
# externally-registered sensor context backends.
SENSOR_CONTEXT_MUJOCO = "mujoco"
BUILTIN_SENSOR_CONTEXTS = (SENSOR_CONTEXT_MUJOCO,)


_SENSOR_CONTEXT_REGISTRY: dict[str, type[RenderSensorContextProtocol]] = {}


def register_sensor_context_backend(
  name: str, sensor_context_cls: type[RenderSensorContextProtocol]
) -> None:
  """Register a sensor context backend class under ``name``.

  Args:
    name: The value that selects this sensor context backend. Must not
      collide with the built-in ``"mujoco"`` name.
    sensor_context_cls: The class implementing
      :class:`RenderSensorContextProtocol` for this backend.

  Raises:
    ValueError: If ``name`` is the built-in backend or already registered
      with a different class.
  """
  if name in BUILTIN_SENSOR_CONTEXTS:
    msg = f"{name!r} is a built-in sensor context backend and cannot be overridden."
    raise ValueError(msg)
  existing = _SENSOR_CONTEXT_REGISTRY.get(name)
  if existing is not None and existing != sensor_context_cls:
    msg = (
      f"Sensor context backend {name!r} is already registered with a different class."
    )
    raise ValueError(msg)
  _SENSOR_CONTEXT_REGISTRY[name] = sensor_context_cls


def get_sensor_context_backend(name: str) -> type[RenderSensorContextProtocol]:
  """Look up a registered sensor context backend class by name.

  Returns:
    The sensor context backend class.

  Raises:
    ValueError: If no sensor context backend is registered under ``name``,
      listing the registered names to aid debugging.
  """
  try:
    return _SENSOR_CONTEXT_REGISTRY[name]
  except KeyError:
    known = sorted(_SENSOR_CONTEXT_REGISTRY)
    msg = (
      f"Unknown sensor context backend {name!r}. The built-in sensor context "
      f"backend is 'mujoco'; registered sensor context backends are {known}. "
      "Did you forget to import the module that registers it?"
    )
    raise ValueError(msg) from None
