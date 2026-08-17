from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

if TYPE_CHECKING:
  from mjlab.utils.noise import noise_cfg


class NoiseModel:
  """Base class for noise models."""

  def __init__(
    self, noise_model_cfg: noise_cfg.NoiseModelCfg, num_envs: int, device: str
  ):
    self._noise_model_cfg = noise_model_cfg
    self._num_envs = num_envs
    self._device = device

    # Validate configuration.
    if not hasattr(noise_model_cfg, "noise_cfg") or noise_model_cfg.noise_cfg is None:
      raise ValueError("NoiseModelCfg must have a valid noise_cfg")

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset noise model state. Override in subclasses if needed."""

  def __call__(self, data: torch.Tensor) -> torch.Tensor:
    """Apply noise to input data."""
    assert self._noise_model_cfg.noise_cfg is not None
    return self._noise_model_cfg.noise_cfg.apply(data)


class NoiseModelWithAdditiveBias(NoiseModel):
  """Noise model with additional additive bias that is constant for the duration
  of the entire episode."""

  def __init__(
    self,
    noise_model_cfg: noise_cfg.NoiseModelWithAdditiveBiasCfg,
    num_envs: int,
    device: str,
  ):
    super().__init__(noise_model_cfg, num_envs, device)

    # Validate bias configuration.
    if (
      not hasattr(noise_model_cfg, "bias_noise_cfg")
      or noise_model_cfg.bias_noise_cfg is None
    ):
      raise ValueError("NoiseModelWithAdditiveBiasCfg must have a valid bias_noise_cfg")

    self._bias_noise_cfg = noise_model_cfg.bias_noise_cfg
    self._sample_bias_per_component = noise_model_cfg.sample_bias_per_component

    # Initialize bias tensor.
    self._bias = torch.zeros((num_envs, 1), device=self._device)
    self._num_components: int | None = None
    self._bias_initialized = False

  @override
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset bias values for specified environments."""
    indices = slice(None) if env_ids is None else env_ids
    # Sample new bias values.
    self._bias[indices] = self._bias_noise_cfg.apply(self._bias[indices])

  def _initialize_bias_shape(self, data_shape: torch.Size) -> None:
    """Initialize bias tensor shape based on data and configuration."""
    if self._sample_bias_per_component and not self._bias_initialized:
      *_, self._num_components = data_shape
      # Expand bias to match number of components.
      self._bias = self._bias.repeat(1, self._num_components)
      self._bias_initialized = True
      # Resample bias with new shape.
      self.reset()

  @override
  def __call__(self, data: torch.Tensor) -> torch.Tensor:
    """Apply noise and additive bias to input data."""
    self._initialize_bias_shape(data.shape)
    noisy_data = super().__call__(data)
    return noisy_data + self._bias


class SampleAndHoldNoiseModel(NoiseModel):
  """Emit a held value that only refreshes on a sparse schedule.

  Models an intermittently-updated / very-low-rate sensor: on a refresh step the held value is
  replaced by ``noise_cfg.apply(data)``; otherwise the previously held value is returned. Keeps
  only O(feat) state per env (the held value plus a step counter, refresh flag, and phase),
  unlike the delay buffer which stores a rolling history.
  """

  def __init__(
    self,
    noise_model_cfg: noise_cfg.SampleAndHoldNoiseModelCfg,
    num_envs: int,
    device: str,
  ):
    super().__init__(noise_model_cfg, num_envs, device)

    self._update_period_scalar = noise_model_cfg.update_period
    self._update_period_range = noise_model_cfg.update_period_range
    self._hold_prob = noise_model_cfg.hold_prob
    self._per_env_phase = noise_model_cfg.per_env_phase

    self._held: torch.Tensor | None = None
    self._step = torch.zeros(num_envs, dtype=torch.long, device=self._device)
    self._needs_refresh = torch.ones(num_envs, dtype=torch.bool, device=self._device)
    # Per-env refresh period (>=1) and phase offset. Both are re-sampled on reset.
    self._period = torch.full(
      (num_envs,), self._update_period_scalar, dtype=torch.long, device=self._device
    )
    self._phase = torch.zeros(num_envs, dtype=torch.long, device=self._device)
    self._resample_schedule(slice(None))

  def _resample_schedule(self, indices: torch.Tensor | slice) -> None:
    """(Re-)sample the per-env period and phase for the given envs."""
    n = self._num_envs if isinstance(indices, slice) else int(indices.numel())
    if n == 0:
      return
    if self._update_period_range is not None:
      lo, hi = self._update_period_range
      self._period[indices] = torch.randint(
        lo, hi + 1, (n,), device=self._device, dtype=torch.long
      )
    if self._per_env_phase:
      period = self._period[indices]
      # Uniform phase in [0, period); envs with period 1 get phase 0.
      phase = (torch.rand(n, device=self._device) * period).to(torch.long)
      self._phase[indices] = torch.where(period > 1, phase, torch.zeros_like(phase))

  @property
  def held(self) -> torch.Tensor | None:
    """The currently held (last-emitted) value per env, or None before the first call.

    Exposed for debug visualization: lets a viewer draw the exact stale value the policy sees.
    """
    return self._held

  @override
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Re-latch the given envs on their next call (does not clear the held buffer)."""
    indices = slice(None) if env_ids is None else env_ids
    self._step[indices] = 0
    self._needs_refresh[indices] = True
    self._resample_schedule(indices)

  @override
  def __call__(self, data: torch.Tensor) -> torch.Tensor:
    """Return the held value, refreshing it on scheduled (non-skipped) steps."""
    candidate = self._noise_model_cfg.noise_cfg.apply(data)

    # First call (or shape changed): latch the initial value for every env.
    if self._held is None or self._held.shape != data.shape:
      self._held = candidate.clone()
      self._needs_refresh[:] = False
      self._step += 1
      return self._held

    scheduled = ((self._step + self._phase) % self._period) == 0
    if self._hold_prob > 0.0:
      skip = torch.rand(self._num_envs, device=self._device) < self._hold_prob
      scheduled = scheduled & ~skip
    # Envs just out of reset always refresh so their first frame latches the true value.
    refresh = scheduled | self._needs_refresh

    mask = refresh.reshape((self._num_envs,) + (1,) * (data.ndim - 1))
    self._held = torch.where(mask, candidate, self._held)

    self._needs_refresh[refresh] = False
    self._step += 1
    return self._held
