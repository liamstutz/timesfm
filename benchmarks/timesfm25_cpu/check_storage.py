"""Compare batch assembly with real pretrained TimesFM 2.5 weights."""
from itertools import product
import numpy as np
from paired import load_package

libraries = [load_package("baseline"), load_package("buffer/src")]
models = []
for library in libraries:
    model = library.TimesFM_2p5_200M_torch(torch_compile=False)
    model.load_checkpoint("weights")
    models.append(model)

inputs = [np.cos(np.arange(n) / 12.0) for n in (123, 256, 333, 50, 120)]
inputs[0][2:5] = np.nan
for head, backcast, quantiles in product(
    [False, True], [False, True], [None, (0.1, 0.5, 0.9), (0.5,)]
):
    for library, model in zip(libraries, models, strict=True):
        model.compile(library.ForecastConfig(
            max_context=256, max_horizon=256, per_core_batch_size=2,
            use_continuous_quantile_head=head, output_quantiles=quantiles,
            return_backcast=backcast, normalize_inputs=True,
        ))
    for horizon in (12, 256):
        outputs = [m.forecast(horizon, inputs.copy()) for m in models]
        for before, after in zip(*outputs, strict=True):
            assert np.isfinite(before).all() and before.dtype == after.dtype
            np.testing.assert_array_equal(before, after)
        print(head, backcast, quantiles, horizon, "identical", flush=True)
