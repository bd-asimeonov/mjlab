# Boston Dynamics, Inc. Confidential Information.
# Copyright 2026. All Rights Reserved.
"""Tests for CameraSensor on the MuJoCo backend (MuJoCoSensorContext)."""

from __future__ import annotations

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import CameraSensorCfg, CameraSensorData
from mjlab.sensor.mujoco_sensor_context import MuJoCoSensorContext
from mjlab.sim.mujoco_sim import MuJoCoSimulation
from mjlab.sim.sim import SimulationCfg


@pytest.fixture(scope="module")
def device() -> str:
  return get_test_device()


SCENE_WITH_CAMERA_XML = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <geom name="floor" type="plane" size="10 10 0.1" pos="0 0 0"
            rgba="0.5 0.5 0.5 1"/>
      <geom name="red_box" type="box" size="0.5 0.5 0.5" pos="0 0 0.5"
            rgba="1 0 0 1"/>
      <camera name="overhead_cam" pos="0 0 3" quat="1 0 0 0"
              fovy="45" resolution="32 24"/>
    </worldbody>
  </mujoco>
"""


def _make_mujoco_scene_and_sim(
  device: str,
  sensors: tuple,
  xml: str = SCENE_WITH_CAMERA_XML,
  num_envs: int = 2,
) -> tuple[Scene, MuJoCoSimulation]:
  entity_cfg = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_string(xml))
  scene_cfg = SceneCfg(
    num_envs=num_envs,
    env_spacing=5.0,
    entities={"world": entity_cfg},
    sensors=sensors,
  )
  scene = Scene(scene_cfg, device)
  sim = MuJoCoSimulation(
    num_envs=num_envs,
    cfg=SimulationCfg(backend="mujoco"),
    spec=scene.spec,
    device=device,
  )
  scene.initialize(sim.mj_model, sim.model, sim.data)  # type: ignore[arg-type]
  if scene.sensor_context is not None:
    sim.set_sensor_context(scene.sensor_context)  # type: ignore[arg-type]
  return scene, sim


def test_rgb_shape_and_device(device: str):
  """RGB output is a uint8 tensor with shape [N, H, W, 3]."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=32,
    height=24,
    data_types=("rgb",),
  )
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))

  sim.sense()
  data = scene["test_cam"].data

  assert isinstance(data, CameraSensorData)
  assert data.rgb is not None
  assert data.rgb.shape == (2, 24, 32, 3)
  assert data.rgb.dtype == torch.uint8
  assert data.rgb.device.type == torch.device(device).type
  assert data.depth is None
  assert data.segmentation is None


def test_depth_shape(device: str):
  """Depth output has shape [N, H, W, 1] matching the warp path."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=32,
    height=24,
    data_types=("depth",),
  )
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))

  sim.sense()
  data = scene["test_cam"].data
  assert data.depth is not None
  assert data.depth.shape == (2, 24, 32, 1)
  assert data.depth.dtype == torch.float32


def test_segmentation_shape(device: str):
  """Segmentation output has shape [N, H, W, 2] int32."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=32,
    height=24,
    data_types=("segmentation",),
  )
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))

  sim.sense()
  data = scene["test_cam"].data
  assert data.segmentation is not None
  assert data.segmentation.shape == (2, 24, 32, 2)
  assert data.segmentation.dtype == torch.int32


def test_rgb_is_not_all_zeros(device: str):
  """The colored scene should produce some non-zero pixels."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=32,
    height=24,
    data_types=("rgb",),
  )
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))

  sim.sense()
  data = scene["test_cam"].data
  assert data.rgb is not None
  assert data.rgb.any(), "RGB is all zeros — rendering may have failed"


def test_rgb_and_depth_together(device: str):
  """Requesting rgb + depth on one camera populates both."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=32,
    height=24,
    data_types=("rgb", "depth"),
  )
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))

  sim.sense()
  data = scene["test_cam"].data
  assert data.rgb is not None
  assert data.depth is not None
  assert data.rgb.shape == (2, 24, 32, 3)
  assert data.depth.shape == (2, 24, 32, 1)


def test_context_type_is_mujoco(device: str):
  """Scene wires up MuJoCoSensorContext when running on the mujoco backend."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=16,
    height=12,
    data_types=("rgb",),
  )
  scene, _ = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))
  assert isinstance(scene.sensor_context, MuJoCoSensorContext)


def test_sense_without_cameras_is_noop(device: str):
  """sim.sense() does not crash when no cameras are attached."""
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=())
  assert scene.sensor_context is None
  sim.sense()  # should be a no-op


def test_resolution_larger_than_default_auto_sizes_buffer(device: str):
  """Camera resolution above the model's default offscreen buffer is auto-expanded."""
  # mjlab's scene.xml sets offwidth=1920, offheight=1080; pick larger.
  width = 2560
  height = 1440
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=width,
    height=height,
    data_types=("rgb",),
  )
  scene, _ = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))
  assert isinstance(scene.sensor_context, MuJoCoSensorContext)
  mj_model = scene.sensor_context._mj_model
  assert mj_model.vis.global_.offwidth >= width
  assert mj_model.vis.global_.offheight >= height


def test_use_shadows_false_restores_model_after_render(device: str):
  """use_shadows=False must not permanently mutate mj_model.light_castshadow."""
  cam_cfg = CameraSensorCfg(
    name="test_cam",
    camera_name="world/overhead_cam",
    width=16,
    height=12,
    data_types=("rgb",),
    use_shadows=False,
  )
  scene, sim = _make_mujoco_scene_and_sim(device, sensors=(cam_cfg,))
  assert isinstance(scene.sensor_context, MuJoCoSensorContext)
  mj_model = scene.sensor_context._mj_model

  original_castshadow = mj_model.light_castshadow.copy()
  assert original_castshadow.any(), (
    "Test scene must have at least one shadow-casting light"
  )

  sim.sense()

  assert (mj_model.light_castshadow == original_castshadow).all()


def test_mismatched_settings_raise(device: str):
  """Cameras with different shared options raise ValueError."""
  xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="10 10 0.1" pos="0 0 0"/>
        <camera name="c1" pos="0 0 3" quat="1 0 0 0" resolution="16 12"/>
        <camera name="c2" pos="0 0 3" quat="1 0 0 0" resolution="16 12"/>
      </worldbody>
    </mujoco>
  """
  cam1 = CameraSensorCfg(
    name="cam1",
    camera_name="world/c1",
    width=16,
    height=12,
    data_types=("rgb",),
    use_shadows=False,
  )
  cam2 = CameraSensorCfg(
    name="cam2",
    camera_name="world/c2",
    width=16,
    height=12,
    data_types=("rgb",),
    use_shadows=True,
  )
  with pytest.raises(ValueError, match="use_shadows"):
    _make_mujoco_scene_and_sim(device, sensors=(cam1, cam2), xml=xml)
