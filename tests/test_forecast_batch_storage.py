"""Check output shape and memory lifetime across TimesFM 2.5 batches."""

import weakref

import numpy as np
import pytest

from timesfm.configs import ForecastConfig
from timesfm.timesfm_2p5.timesfm_2p5_base import TimesFM_2p5


@pytest.mark.parametrize("count", [1, 4, 9])
@pytest.mark.parametrize("channels", [1, 3, 10])
def test_forecast_only_retains_requested_rows(count, channels):
  model = TimesFM_2p5()
  model.forecast_config = ForecastConfig(max_context=4, max_horizon=2)
  model.global_batch_size = 4
  prior_batches = []

  def decode(horizon, values, masks):
    del masks
    # Each decode can own a larger backing array than its visible outputs.
    assert not any(ref() is not None for ref in prior_batches)
    backing = np.zeros((len(values), horizon + 4, 10), dtype=np.float32)
    backing[:] = np.asarray(values)[:, -1, None, None] + np.arange(10)
    prior_batches.append(weakref.ref(backing))
    return backing[:, :, 5], backing[:, :, :channels]

  model.compiled_decode = decode
  inputs = [np.array([float(i)]) for i in range(count)]
  points, quantiles = model.forecast(2, inputs)
  expected = np.arange(count)[:, None, None] + np.arange(channels)
  np.testing.assert_array_equal(quantiles, np.repeat(expected, 6, axis=1))
  np.testing.assert_array_equal(points, np.repeat(np.arange(count)[:, None] + 5, 6, axis=1))
  assert len(inputs) == count
  for output in (points, quantiles):
    assert output.dtype == np.float32
    assert output.flags.owndata
