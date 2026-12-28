"""Benchmark one bounded-decoding change on rolling ETTh1 windows."""
import argparse
import csv
import importlib
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch


def load_model(source, checkpoint, torch_compile=False):
    # The source trees differ only in the PyTorch decoder module.
    for name in list(sys.modules):
        if name == "timesfm" or name.startswith("timesfm."):
            del sys.modules[name]
    sys.path.insert(0, str(source.resolve()))
    try:
        package = importlib.import_module("timesfm")
    finally:
        sys.path.pop(0)
    model = package.TimesFM_2p5_200M_torch(torch_compile=torch_compile)
    model.load_checkpoint(str(checkpoint))
    model.model.eval()
    if next(model.model.parameters()).device.type != "cpu":
        raise RuntimeError("This benchmark requires CPU inference")
    return package, model


def read_data(path, columns):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    times = np.asarray([row["date"].replace(" ", "T") for row in rows], dtype="datetime64[h]")
    if not np.all(np.diff(times) == np.timedelta64(1, "h")):
        raise ValueError("Expected contiguous hourly samples")
    data = np.asarray([[float(row[col]) for row in rows] for col in columns], dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Expected finite CSV values")
    return times, data


def check_equal(before, after):
    for a, b in zip(before, after, strict=True):
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite upstream predictions")
        np.testing.assert_array_equal(a, b, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--compiled", action="store_true",
                        help="Use torch.compile and run the single-series smoke workloads.")
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("--pairs must be at least 2")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    packages_and_models = [
        load_model(p, args.checkpoint, torch_compile=args.compiled)
        for p in (args.baseline, args.candidate)
    ]
    print(platform.machine(), platform.python_version(), np.__version__, torch.__version__, flush=True)

    fields = ["series", "context", "horizon", "pair", "start", "end", "first", "upstream_ms", "patch_ms"]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, fields)
        out.writeheader()
        workloads = [(("OT",), 512)]
        if not args.compiled:
            workloads.append((("OT", "HUFL", "MUFL", "LUFL"), 2048))
        for columns, context in workloads:
            num_series = len(columns)
            times, data = read_data(args.data, columns)
            for package, model in packages_and_models:
                model.compile(package.ForecastConfig(
                    max_context=context,
                    max_horizon=512 if args.compiled else 1024,
                    per_core_batch_size=num_series,
                    use_continuous_quantile_head=True,
                    normalize_inputs=True,
                    force_flip_invariance=False,
                    infer_is_positive=False,
                ))
            def forecast(i, horizon, inputs):
                return packages_and_models[i][1].forecast(horizon=horizon, inputs=inputs)

            horizons = (24, 129, 512) if args.compiled else (24, 168, 1024)
            for horizon in horizons:
                for warmup in range(3 if args.compiled else 2):
                    end = len(times) - 48 * (warmup + 1)
                    inputs = list(data[:, end-context:end].copy())
                    check_equal(forecast(0, horizon, inputs), forecast(1, horizon, inputs))

                timings = []
                for pair in range(args.pairs):
                    end = len(times) - 24 * (pair + 1)
                    inputs = list(data[:, end-context:end].copy())
                    order = (pair % 2, 1 - pair % 2)
                    elapsed, predictions = [None, None], [None, None]
                    for i in order:
                        start = time.perf_counter_ns()
                        predictions[i] = forecast(i, horizon, inputs)
                        elapsed[i] = (time.perf_counter_ns() - start) / 1e6
                    check_equal(*predictions)
                    timings.append(elapsed)
                    out.writerow(dict(
                        series=num_series, context=context, horizon=horizon, pair=pair + 1,
                        start=times[end-context], end=times[end-1],
                        first="baseline" if order[0] == 0 else "candidate",
                        upstream_ms=f"{elapsed[0]:.4f}", patch_ms=f"{elapsed[1]:.4f}",
                    ))
                    handle.flush()
                median = np.median(timings, axis=0)
                wins = sum(after < before for before, after in timings)
                print(num_series, context, horizon, median.round(2), wins, flush=True)


if __name__ == "__main__":
    main()
