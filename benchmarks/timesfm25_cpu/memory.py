"""Measure NumPy output assembly in forecast() with a synthetic decoder."""
import csv
import gc
import sys
import tracemalloc
from importlib import import_module

import numpy as np
from paired import load_package


def make_model(root, indices):
    package = load_package(root)
    model = import_module("timesfm.timesfm_2p5.timesfm_2p5_base").TimesFM_2p5()
    model.forecast_config = package.ForecastConfig(max_context=32, max_horizon=1024)
    model.global_batch_size = 32

    def decode(horizon, values, masks):
        # Match the point view and advanced indexing in the PyTorch decoder.
        full = np.empty((len(values), horizon, 10), dtype=np.float32)
        full[:] = np.asarray(values)[:, -1, None, None] + np.arange(10)
        return full[..., 5], full[..., indices]

    model.compiled_decode = decode
    return model


def measure(model, inputs):
    gc.collect()
    tracemalloc.start()
    outputs = model.forecast(1024, inputs)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return outputs, current, peak


writer = csv.writer(sys.stdout)
writer.writerow(["series", "channels", "pair", "first", "before_bytes", "after_bytes",
                 "before_peak_bytes", "after_peak_bytes"])
for indices in [list(range(10)), [1, 5, 9]]:
    models = [make_model(root, indices) for root in ["baseline", "buffer/src"]]
    for count in (1, 32, 1025):
        inputs = [np.full(32, float(i)) for i in range(count)]
        for model in models:
            model.forecast(1024, inputs[:1])
        for trial in range(6):
            first = trial % 2
            results = {}
            for index in [first, 1 - first]:
                results[index] = measure(models[index], inputs)
            for a, b in zip(results[0][0], results[1][0], strict=True):
                np.testing.assert_array_equal(a, b)
            writer.writerow([count, len(indices), trial + 1, first, results[0][1],
                             results[1][1], results[0][2], results[1][2]])
            del a, b, results
