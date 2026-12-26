"""Regression tests for the storage retained by the prefill quantile spread."""

import torch

from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module


class _SmallDecoder:
  """Exercise decode with known projection outputs and no transformer layers."""

  decode = TimesFM_2p5_200M_torch_module.decode
  p, o, os, q = 2, 4, 8, 2
  m, x, aridx = 2, 0, 1

  def __call__(self, inputs, masks, caches):
    batch, patches, _ = inputs.shape
    point = inputs.new_zeros(batch, patches, self.o * self.q)
    spread = inputs.new_zeros(batch, patches, self.os * self.q)
    spread[:, -1] = 1
    return (None, None, point, spread), caches


def test_prefill_spread_keeps_only_last_patch():
  inputs = torch.arange(16, dtype=torch.float32).reshape(2, 8)
  masks = torch.zeros_like(inputs, dtype=torch.bool)
  _, spread, _ = _SmallDecoder().decode(4, inputs, masks)

  expected = inputs.mean(dim=1) + inputs.std(dim=1, correction=0)
  torch.testing.assert_close(spread, expected[:, None, None].expand(2, 8, 2))
  assert spread.untyped_storage().nbytes() == spread.numel() * spread.element_size()
