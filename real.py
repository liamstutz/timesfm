"""CPU forecast benchmark. See REAL.md for setup."""
import time
import sys
import numpy as np
import torch
from timesfm import ForecastConfig, TimesFM_2p5_200M_torch
from timesfm.timesfm_2p5 import patched_base

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
model = TimesFM_2p5_200M_torch(torch_compile=False)
model.load_checkpoint(sys.argv[1])
model.model.eval()
print(torch.__version__, np.__version__, model.model.device, flush=True)
assert model.model.device.type == "cpu"
rng = np.random.default_rng(42)


def benchmark(pair, inputs, horizon, repeats=10):
    def run(i):
        start = time.perf_counter()
        output = pair[i](horizon, inputs)
        return (time.perf_counter() - start) * 1e3, output
    for _ in range(2):
        _, reference = run(0)
        _, other = run(1)
        for a, b in zip(reference, other, strict=True):
            assert np.isfinite(a).all()
            np.testing.assert_array_equal(a, b, strict=True)
    timings = np.zeros((2, repeats))
    for i in range(repeats):
        for side in (i % 2, 1 - i % 2):
            timings[side, i], output = run(side)
            for a, b in zip(reference, output, strict=True):
                np.testing.assert_array_equal(a, b, strict=True)
    print('ms', timings.round(2).tolist(), flush=True)
    med = np.median(timings, axis=1)
    print('median', med, 'speedup', med[0]/med[1], 'wins', sum(timings[0]>timings[1]), flush=True)


if __name__ == "__main__":
    model.compile(ForecastConfig(max_context=2048, max_horizon=12, per_core_batch_size=32))
    for length, gaps in [(105120, False), (105120, True), (525600, False)]:
        day = np.sin(np.arange(length) * 2 * np.pi / 288)
        data = (100 + 25 * day + rng.normal(size=(32, length))).astype(np.float32)
        if gaps:
            data[rng.random(data.shape) < 0.01] = np.nan
        print(length, gaps, flush=True)
        benchmark([model.forecast, patched_base.TimesFM_2p5.forecast.__get__(model)], list(data), 12)
