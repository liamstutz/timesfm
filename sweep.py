"""Compare two local TimesFM source trees. See HORIZONS.md for setup."""

import importlib
import sys
import time

import numpy as np
import torch


def load_package(source):
    # Keep separate module objects for each implementation in this process.
    for key in list(sys.modules):
        if key == "timesfm" or key.startswith("timesfm."):
            del sys.modules[key]
    sys.path.insert(0, source)
    try:
        return importlib.import_module("timesfm")
    finally:
        sys.path.pop(0)


def compare(models, inputs, horizon):
    def run(index):
        return models[index].forecast(horizon=horizon, inputs=inputs.copy())

    for reference, candidate in zip(run(0), run(1), strict=True):
        np.testing.assert_equal(np.isfinite(reference).all(), True)
        np.testing.assert_array_equal(reference, candidate)

    samples = [[], []]
    for trial in range(10):
        for index in (trial % 2, 1 - trial % 2):
            start = time.perf_counter()
            _ = run(index)
            samples[index].append((time.perf_counter() - start) * 1000)
    return samples


def main():
    packages = [load_package("baseline"), load_package("combined/src")]
    models = []
    for package in packages:
        model = package.TimesFM_2p5_200M_torch(torch_compile=False)
        model.load_checkpoint("weights")
        models.append(model)

    print(torch.__version__, torch.get_num_threads())
    for batch, context in [(1, 512), (4, 2048)]:
        for package, model in zip(packages, models, strict=True):
            model.compile(package.ForecastConfig(
                max_context=context,
                max_horizon=1024,
                per_core_batch_size=batch,
                use_continuous_quantile_head=True,
            ))
        inputs = [np.sin(np.arange(context) / 24 + i) + i for i in range(batch)]
        for horizon in [24, 129, 336, 720, 1024]:
            samples = compare(models, inputs, horizon)
            before, after = np.median(samples, axis=1)
            wins = sum(x > y for x, y in zip(*samples, strict=True))
            print(batch, context, horizon, round(before, 2), round(after, 2),
                  round(before / after, 3), wins, flush=True)
            with open("paired-samples.log", "a", encoding="utf-8") as log:
                print(samples, file=log)


if __name__ == "__main__":
    main()
