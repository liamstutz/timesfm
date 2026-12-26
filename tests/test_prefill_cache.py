"""Check cache lifetime at the TimesFM 2.5 output patch boundary."""

from dataclasses import replace
from unittest import mock

import pytest
import torch

from timesfm.timesfm_2p5 import timesfm_2p5_torch as tfm


@pytest.fixture
def model(monkeypatch):
  # Keep real attention and rotary embeddings while shrinking the hidden layers.
  cls = tfm.TimesFM_2p5_200M_torch_module
  config = cls.config
  stack = config.stacked_transformers
  small = replace(
    config,
    tokenizer=replace(config.tokenizer, hidden_dims=16, output_dims=16),
    stacked_transformers=replace(
      stack, num_layers=2, transformer=replace(
        stack.transformer, model_dims=16, hidden_dims=16, num_heads=2
      )
    ),
    output_projection_point=replace(
      config.output_projection_point, input_dims=16, hidden_dims=16
    ),
    output_projection_quantiles=replace(
      config.output_projection_quantiles, input_dims=16, hidden_dims=16
    ),
  )
  monkeypatch.setattr(cls, "config", small)
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(0)
    return cls().eval()


@pytest.mark.parametrize("horizon", [1, 128, 129, 256])
def test_only_autoregression_needs_a_cache(model, horizon):
  inputs = torch.linspace(-1, 1, 256).reshape(2, 128)
  masks = torch.zeros_like(inputs, dtype=torch.bool)
  masks[0, :40] = True
  expected_points, expected_spread, _ = model.decode(model.o + 1, inputs, masks)
  with mock.patch.object(tfm.util, "DecodeCache", wraps=tfm.util.DecodeCache) as cache:
    points, spread, future = model.decode(horizon, inputs, masks)

  assert cache.call_count == (model.x if horizon > model.o else 0)
  assert (future is None) == (horizon <= model.o)
  torch.testing.assert_close(points, expected_points)
  torch.testing.assert_close(spread, expected_spread)
