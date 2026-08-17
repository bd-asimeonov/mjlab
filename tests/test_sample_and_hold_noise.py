"""Tests for the sample-and-hold observation noise model."""

import pytest
import torch
from conftest import get_test_device

from mjlab.utils.noise.noise_cfg import (
  ConstantNoiseCfg,
  SampleAndHoldNoiseModelCfg,
)
from mjlab.utils.noise.noise_model import SampleAndHoldNoiseModel

NUM_ENVS = 8
FEAT = 3


@pytest.fixture(autouse=True)
def _seed():
  torch.manual_seed(0)


@pytest.fixture
def device():
  return get_test_device()


def _zero_noise() -> ConstantNoiseCfg:
  """Inner noise that leaves the observation unchanged (candidate == data)."""
  return ConstantNoiseCfg(bias=0.0, operation="add")


def _model(cfg: SampleAndHoldNoiseModelCfg, device: str) -> SampleAndHoldNoiseModel:
  return SampleAndHoldNoiseModel(cfg, NUM_ENVS, device)


def _obs(step: float, device: str) -> torch.Tensor:
  return torch.full((NUM_ENVS, FEAT), float(step), device=device)


def test_update_period_one_refreshes_every_step(device):
  """update_period=1, hold_prob=0 => held tracks the input on every step."""
  model = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(), update_period=1, hold_prob=0.0
    ),
    device,
  )
  for i in range(10):
    out = model(_obs(i, device))
    assert torch.allclose(out, _obs(i, device))


def test_large_period_freezes_at_initial(device):
  """A huge update_period latches the first input and never refreshes."""
  model = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(),
      update_period=10_000,
      hold_prob=0.0,
      per_env_phase=False,
    ),
    device,
  )
  first = model(_obs(0, device))
  assert torch.allclose(first, _obs(0, device))
  for i in range(1, 500):
    out = model(_obs(i, device))
    assert torch.allclose(out, _obs(0, device))


def test_reset_subset_relatches_only_those_envs(device):
  """reset(env_ids) re-latches only the given envs on the next call."""
  model = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(),
      update_period=10_000,
      hold_prob=0.0,
      per_env_phase=False,
    ),
    device,
  )
  # Latch env value 0 everywhere.
  model(_obs(0, device))
  # Frozen despite changing input.
  frozen = model(_obs(1, device))
  assert torch.allclose(frozen, _obs(0, device))

  reset_ids = torch.tensor([0, 2, 5], device=device)
  model.reset(reset_ids)

  out = model(_obs(9, device))
  for env in range(NUM_ENVS):
    expected = 9.0 if env in {0, 2, 5} else 0.0
    assert torch.allclose(
      out[env], torch.full((FEAT,), expected, device=device)
    ), f"env {env} expected {expected}"

  # Reset envs stay frozen at their new latch on subsequent steps.
  out2 = model(_obs(11, device))
  for env in range(NUM_ENVS):
    expected = 9.0 if env in {0, 2, 5} else 0.0
    assert torch.allclose(out2[env], torch.full((FEAT,), expected, device=device))


def test_hold_prob_one_never_refreshes(device):
  """hold_prob=1.0 skips every scheduled refresh after the initial latch."""
  model = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(), update_period=1, hold_prob=1.0
    ),
    device,
  )
  model(_obs(0, device))
  for i in range(1, 50):
    out = model(_obs(i, device))
    assert torch.allclose(out, _obs(0, device))


def test_update_period_range_like_scalar_at_bounds(device):
  """A degenerate range (1,1) refreshes every step; (huge,huge) freezes -- proving the range
  path drives the per-env period tensor the same way the scalar does."""
  fast = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(), update_period_range=(1, 1), hold_prob=0.0
    ),
    device,
  )
  for i in range(10):
    assert torch.allclose(fast(_obs(i, device)), _obs(i, device))

  frozen = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(),
      update_period_range=(10_000, 10_000),
      hold_prob=0.0,
      per_env_phase=False,
    ),
    device,
  )
  frozen(_obs(0, device))
  for i in range(1, 200):
    assert torch.allclose(frozen(_obs(i, device)), _obs(0, device))


def test_update_period_range_samples_per_env_within_bounds(device):
  """A non-degenerate range gives envs distinct periods, all within [lo, hi]."""
  lo, hi = 2, 50
  model = _model(
    SampleAndHoldNoiseModelCfg(
      noise_cfg=_zero_noise(), update_period_range=(lo, hi), hold_prob=0.0
    ),
    device,
  )
  assert model._period.min().item() >= lo
  assert model._period.max().item() <= hi
  assert model._period.unique().numel() > 1  # not all identical

  # Reset re-samples; periods stay within bounds.
  before = model._period.clone()
  model.reset(torch.arange(NUM_ENVS, device=device))
  assert model._period.min().item() >= lo
  assert model._period.max().item() <= hi
  assert not torch.equal(before, model._period)  # seed 0 => a re-draw differs


def test_cfg_validation():
  with pytest.raises(ValueError):
    SampleAndHoldNoiseModelCfg(noise_cfg=_zero_noise(), update_period=0)
  with pytest.raises(ValueError):
    SampleAndHoldNoiseModelCfg(noise_cfg=_zero_noise(), hold_prob=1.5)
  with pytest.raises(ValueError):
    SampleAndHoldNoiseModelCfg(noise_cfg=_zero_noise(), update_period_range=(0, 5))
  with pytest.raises(ValueError):
    SampleAndHoldNoiseModelCfg(noise_cfg=_zero_noise(), update_period_range=(9, 3))


if __name__ == "__main__":
  import sys

  sys.exit(pytest.main([__file__, "-v"]))
