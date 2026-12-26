"""Measure per-forecast DecodeCache allocations on the pretrained CPU model."""
import csv
import sys
from unittest.mock import patch
import numpy as np
from paired import load_package

libraries = [load_package("baseline"), load_package("cache/src")]
models = []
for library in libraries:
    model = library.TimesFM_2p5_200M_torch(torch_compile=False)
    model.load_checkpoint("weights")
    models.append(model)


def forecast(model, inputs, steps):
    util = model.model.decode.__globals__["util"]
    constructor = util.DecodeCache
    sizes = []

    def track(**kwargs):
        sizes.append(sum(kwargs[name].nbytes for name in ("key", "value")))
        return constructor(**kwargs)

    with patch.object(util, "DecodeCache", track):
        outputs = model.forecast(horizon=steps, inputs=inputs.copy())
    return outputs, len(sizes), sum(sizes)


writer = csv.writer(sys.stdout)
writer.writerow(["series", "context", "max_horizon", "steps", "flip",
                 "before_count", "after_count", "before_kv_bytes", "after_kv_bytes"])
for batch, context in [(1, 512), (4, 2048), (8, 512)]:
    inputs = [np.cos(np.arange(context - i * 49) / 24 + i) for i in range(batch)]
    inputs[0][10:12] = np.nan
    for maximum, horizon, flip in [(128, 1, False), (128, 128, False),
                                    (128, 24, True), (256, 129, False)]:
        for library, model in zip(libraries, models, strict=True):
            model.compile(library.ForecastConfig(
                max_context=context, max_horizon=maximum,
                per_core_batch_size=batch, use_continuous_quantile_head=True,
                force_flip_invariance=flip, normalize_inputs=True,
                return_backcast=True, fix_quantile_crossing=True,
            ))
        a, before_count, before_bytes = forecast(models[0], inputs, horizon)
        b, after_count, after_bytes = forecast(models[1], inputs, horizon)
        for original, patched in zip(a, b, strict=True):
            assert np.isfinite(original).all()
            np.testing.assert_array_equal(original, patched)
        assert before_count == 20 * (1 + flip)
        assert after_count == (0 if maximum <= 128 else before_count)
        writer.writerow([batch, context, maximum, horizon, flip, before_count,
                         after_count, before_bytes, after_bytes])
        sys.stdout.flush()
