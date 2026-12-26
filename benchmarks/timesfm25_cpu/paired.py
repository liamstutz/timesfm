"""Paired CPU latency of the TimesFM 2.5 quantile projection change alone."""
import argparse
import csv
import importlib
import statistics
import sys
import time

import numpy as np
import torch


def load_package(directory):
    for name in list(sys.modules):
        if name == "timesfm" or name.startswith("timesfm."):
            del sys.modules[name]
    sys.path.insert(0, directory)
    try:
        return importlib.import_module("timesfm")
    finally:
        sys.path.pop(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--output", default="trials.csv")
    args = parser.parse_args()
    libraries = [load_package("baseline"), load_package("project/src")]
    models = []
    for library in libraries:
        model = library.TimesFM_2p5_200M_torch(torch_compile=False)
        model.load_checkpoint("weights")
        models.append(model)
    print(torch.__version__, torch.get_num_threads(), "threads", flush=True)

    with open(args.output, "x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "context", "horizon", "pair", "first",
                         "original_ms", "patched_ms"])
        for batch, context in [(1, 512), (4, 2048), (8, 512)]:
            inputs = [
                np.cos(np.arange(context) / 24 + i) + i for i in range(batch)
            ]
            for horizon in [128, 256, 512, 1024]:
                for library, model in zip(libraries, models, strict=True):
                    model.compile(library.ForecastConfig(
                        max_context=context, max_horizon=horizon,
                        per_core_batch_size=batch,
                        use_continuous_quantile_head=False,
                    ))

                def forecast(index):
                    return models[index].forecast(horizon=horizon, inputs=inputs.copy())

                reference, candidate = forecast(0), forecast(1)
                for a, b in zip(reference, candidate, strict=True):
                    np.testing.assert_equal(np.isfinite(a).all(), True)
                    np.testing.assert_array_equal(a, b)

                samples = [[], []]
                for trial in range(args.pairs):
                    first = trial % 2
                    for index in (first, 1 - first):
                        start = time.perf_counter_ns()
                        output = forecast(index)
                        samples[index].append((time.perf_counter_ns() - start) / 1e6)
                        for a, b in zip(reference, output, strict=True):
                            np.testing.assert_array_equal(a, b)
                    writer.writerow([batch, context, horizon, trial + 1, first,
                                     samples[0][-1], samples[1][-1]])
                    stream.flush()
                before, after = map(statistics.median, samples)
                wins = sum(a > b for a, b in zip(*samples, strict=True))
                print(batch, context, horizon, round(before, 2), round(after, 2),
                      round(before / after, 3), wins, flush=True)


if __name__ == "__main__":
    main()
