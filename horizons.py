"""Compare requested-horizon decoding with the original on the same weights."""
import copy
import numpy as np
from real import ForecastConfig, benchmark, model
from timesfm.timesfm_2p5 import original_torch


def pair_for(limit, continuous, flip, backcast, context):
    config = ForecastConfig(max_context=context, max_horizon=limit,
                            use_continuous_quantile_head=continuous,
                            force_flip_invariance=flip, return_backcast=backcast)
    base = copy.copy(model)
    original_torch.TimesFM_2p5_200M_torch.compile(base, config)
    model.compile(config)
    return [base.forecast, model.forecast]


def data(context):
    t = np.arange(context)
    return [(100 + 25 * np.sin(t * 2 * np.pi / 288)
             + np.random.default_rng(42).normal(size=context)).astype(np.float32)]


if __name__ == '__main__':
    for context, limit, continuous, flip, backcast in [
            (512, 512, True, True, True), (2048, 1024, False, False, False)]:
        pair = pair_for(limit, continuous, flip, backcast, context)
        for h in [12, 128, 129, 256, limit]:
            a, b = [method(h, data(context)) for method in pair]
            print(context, limit, h, [np.abs(x-y).max().item() for x,y in zip(a,b)], flush=True)
            for x, y in zip(a, b):
                assert np.isfinite(x).all() and np.isfinite(y).all()
                np.testing.assert_array_equal(x, y, strict=True)
