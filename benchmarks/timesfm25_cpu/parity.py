"""Check pretrained predictions, including padded inputs and flip invariance."""

from itertools import product

from paired import load_package
import numpy as np

libraries = [load_package("baseline"), load_package("project/src")]
models = []
for library in libraries:
    model = library.TimesFM_2p5_200M_torch(torch_compile=False)
    model.load_checkpoint("weights")
    models.append(model)

inputs = [np.sin(np.arange(n) / 12.0) for n in (123, 256, 333)]
inputs[0][2:5] = np.nan
for continuous, flip, backcast, normalize in product([False, True], repeat=4):
    for library, model in zip(libraries, models, strict=True):
        model.compile(library.ForecastConfig(
            max_context=256, max_horizon=384, per_core_batch_size=2,
            use_continuous_quantile_head=continuous,
            force_flip_invariance=flip, return_backcast=backcast,
            normalize_inputs=normalize, fix_quantile_crossing=True,
        ))
    for horizon in (12, 129, 384):
        results = [m.forecast(horizon=horizon, inputs=inputs.copy()) for m in models]
        for original, patched in zip(*results, strict=True):
            np.testing.assert_equal(np.isfinite(original).all(), True)
            np.testing.assert_array_equal(original, patched)
        print(continuous, flip, backcast, normalize, horizon, "identical", flush=True)
