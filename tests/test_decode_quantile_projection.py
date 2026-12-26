"""The quantile projection is needed for prefill, but not autoregression."""

from unittest.mock import Mock

import pytest
import torch

from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module


class _TinyModel(TimesFM_2p5_200M_torch_module):
  """Use the real forward and decode methods with small deterministic heads."""

  def __init__(self):
    torch.nn.Module.__init__(self)
    self.p, self.o, self.os, self.q = 2, 4, 8, 2
    self.m, self.x, self.aridx = 2, 0, 1
    self.tokenizer = torch.nn.Identity()
    self.stacked_xf = torch.nn.ModuleList()
    self.output_projection_point = Mock(side_effect=lambda x: x.repeat(1, 1, 2))
    self.output_projection_quantiles = Mock(side_effect=lambda x: x.repeat(1, 1, 4))


@pytest.mark.parametrize("horizon", [4, 5, 12])
def test_decode_only_projects_quantiles_during_prefill(horizon):
  model = _TinyModel()
  inputs = torch.arange(16, dtype=torch.float32).reshape(2, 8)
  masks = torch.zeros_like(inputs, dtype=torch.bool)
  point, spread, future = model.decode(horizon, inputs, masks)

  steps = (horizon - 1) // model.o
  assert point.shape == (2, 4, 4, 2)
  assert spread.shape == (2, 8, 2)
  if steps:
    assert future.shape == (2, steps, 4, 2)
  else:
    assert future is None
  assert model.output_projection_point.call_count == steps + 1
  model.output_projection_quantiles.assert_called_once()


def test_forward_still_returns_all_quantiles_by_default():
  model = _TinyModel()
  inputs = torch.ones(2, 3, 2)
  (_, _, _, spread), _ = model(inputs, torch.zeros_like(inputs, dtype=torch.bool))
  assert spread.shape == (2, 3, 16)


@pytest.mark.parametrize("horizon", [4, 12])
def test_disabled_spread_skips_both_prefill_and_autoregression(horizon):
  model = _TinyModel()
  inputs = torch.arange(16, dtype=torch.float32).reshape(2, 8)
  masks = torch.zeros_like(inputs, dtype=torch.bool)
  expected_point, _, expected_future = model.decode(horizon, inputs, masks)
  model.output_projection_quantiles.reset_mock()

  point, spread, future = model.decode(
    horizon, inputs, masks, project_quantiles=False
  )
  model.output_projection_quantiles.assert_not_called()
  assert spread is None
  torch.testing.assert_close(point, expected_point)
  torch.testing.assert_close(future, expected_future)
