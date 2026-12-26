"""Measure TimesFM 2.5 forecast input preparation. No model weights required.

Run from the patched checkout with the baseline available in Git:
  python benchmark_context.py
Requires Python 3.11+ and NumPy. Uses synthetic 5-minute load histories.
"""
import argparse
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

BASE = "ea457bd17a31c7df4d392ceef30bcb170ae1272a"
SOURCE = "src/timesfm/timesfm_2p5/timesfm_2p5_base.py"
CONTEXT = 2048
BATCH = 32


def load_model(name, source):
    # Load only the original configs and base, avoiding optional backend imports.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp, name, "timesfm_2p5")
        dest.mkdir(parents=True)
        (dest.parent / "configs.py").write_bytes(Path("src/timesfm/configs.py").read_bytes())
        (dest / "base.py").write_bytes(source)
        sys.path.insert(0, tmp)
        try:
            mod = __import__(name + ".timesfm_2p5.base", fromlist=["base"])
        finally:
            sys.path.pop(0)
    model = mod.TimesFM_2p5()
    model.global_batch_size = BATCH
    model.forecast_config = mod.ForecastConfig(max_context=CONTEXT, max_horizon=12)
    return model


def check(models, inputs):
    captured = []
    def capture(h, values, masks):
        captured.append((np.stack(values), np.stack(masks)))
        return np.zeros((BATCH, h)), np.zeros((BATCH, h, 10))
    for model in models:
        model.compiled_decode = capture
        model.forecast(12, inputs)
    for left, right in zip(*captured):
        np.testing.assert_array_equal(left, right, strict=True)


def measure(models, inputs):
    check(models, inputs)
    def decode(h, values, masks):
        return np.zeros((BATCH, h)), np.zeros((BATCH, h, 10))
    def run(index):
        models[index].forecast(12, inputs)
    samples = [[], []]
    peaks = [[], []]
    for model in models:
        model.compiled_decode = decode
    for i in range(3):
        run(0)
        run(1)
    for i in range(20):
        for index in (i % 2, 1 - i % 2):
            start = time.perf_counter_ns()
            run(index)
            samples[index].append((time.perf_counter_ns() - start) / 1e6)
    for i in range(3):
        for index in (0, 1):
            tracemalloc.start()
            run(index)
            peaks[index].append(tracemalloc.get_traced_memory()[1] / 2**20)
            tracemalloc.stop()
    ms = list(map(statistics.median, samples))
    mib = list(map(statistics.median, peaks))
    print(f"{ms[0]:.3f} -> {ms[1]:.3f} ms ({ms[0]/ms[1]:.2f}x), "
          f"{mib[0]:.3f} -> {mib[1]:.3f} MiB", flush=True)


if __name__ == "__main__":
    print(platform.python_version(), np.__version__, platform.machine())
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-file", type=Path, help="Local copy of the pinned base module")
    path = parser.parse_args().baseline_file
    before = path.read_bytes() if path else subprocess.check_output(["git", "show", BASE + ":" + SOURCE])
    models = [load_model("baseline", before), load_model("patched", Path(SOURCE).read_bytes())]
    rng = np.random.default_rng(42)
    for length, mode in [(1024, "short"), (2048, "exact"), (8192, "clean"),
                         (105120, "clean"), (105120, "1% gaps"),
                         (105120, "boundary gap"), (525600, "clean")]:
        day = np.sin(np.arange(length) * 2 * np.pi / 288)
        data = (100 + 25 * day + rng.normal(size=(BATCH, length))).astype(np.float32)
        if mode == "1% gaps":
            data[rng.random(data.shape) < 0.01] = np.nan
        if mode == "boundary gap":
            data[:, -CONTEXT-2:-CONTEXT+2] = np.nan
        print(length, mode, end=": ")
        measure(models, list(data))
