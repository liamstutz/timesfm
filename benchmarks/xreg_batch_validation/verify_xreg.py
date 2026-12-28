"""Validate TimesFM #610 against real pretrained forecasts and JAX XReg."""
import argparse
import csv
import importlib.util
from pathlib import Path

import jax
import numpy as np
import sklearn
import torch
from timesfm import ForecastConfig, TimesFM_2p5_200M_torch
from timesfm.timesfm_2p5 import timesfm_2p5_base as upstream


def load_patched_method(path):
    spec = importlib.util.spec_from_file_location("timesfm.timesfm_2p5.xreg_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TimesFM_2p5.forecast_with_covariates


def load_windows(path, horizon):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    times = np.array([row["date"].replace(" ", "T") for row in rows], dtype="datetime64[h]")
    assert np.all(np.diff(times) == np.timedelta64(1, "h"))
    times = times.astype("int64")
    lengths = (96, 160)
    anchors = (len(rows) - 192, len(rows) - 72)
    inputs, weekday, daylight = [], [], []
    for name, end, length in zip(("OT", "HUFL"), anchors, lengths, strict=True):
        start = end - length
        inputs.append(np.array([row[name] for row in rows[start:end]], dtype=np.float32))
        hours = times[start : end + horizon]
        weekday.append(((hours // 24 + 3) % 7).tolist())
        daylight.append(np.cos(2 * np.pi * (hours % 24) / 24).tolist())
    return inputs, {"daily_cycle": daylight}, {"weekday": weekday}


def check_equal(a, b, horizon, series_count):
    for i, (group_a, group_b) in enumerate(zip(a, b, strict=True)):
        assert len(group_a) == len(group_b) == series_count
        for value_a, value_b in zip(group_a, group_b, strict=True):
            assert np.isfinite(value_a).all() and np.isfinite(value_b).all()
            assert value_a.shape == ((horizon,) if i == 0 else (horizon, 10))
            np.testing.assert_array_equal(value_a, value_b, strict=True)


def must_raise(call, error, expect_message=None):
    try:
        call()
    except error as exc:
        if expect_message is not None:
            assert expect_message in str(exc), str(exc)
        return type(exc).__name__
    raise AssertionError(f"Expected {error.__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patched-module", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    model = TimesFM_2p5_200M_torch(torch_compile=False)
    model.load_checkpoint(str(args.checkpoint))
    model.compile(ForecastConfig(
        max_context=128, max_horizon=128, per_core_batch_size=2,
        return_backcast=True, normalize_inputs=True,
    ))
    before = upstream.TimesFM_2p5.forecast_with_covariates.__get__(model)
    after = load_patched_method(args.patched_module).__get__(model)
    print(f"Torch {torch.__version__}; JAX {jax.__version__}; NumPy {np.__version__}; sklearn {sklearn.__version__}", flush=True)
    for horizon in (12, 24):
        inputs, numerical, categorical = load_windows(args.data, horizon)
        for mode in ("timesfm + xreg", "xreg + timesfm"):
            for ridge in (0.0, 0.1):
                kwargs = dict(
                    inputs=inputs,
                    dynamic_numerical_covariates=numerical,
                    dynamic_categorical_covariates=categorical,
                    xreg_mode=mode,
                    ridge=ridge,
                    force_on_cpu=True,
                )
                check_equal(before(**kwargs), after(**kwargs), horizon, 2)
                print(f"valid: {mode}; horizon={horizon}; ridge={ridge}; exact", flush=True)
            kwargs["ridge"] = 0.1
            correct = before(**kwargs)
            weekdays = categorical["weekday"]
            overlong = {**kwargs, "dynamic_categorical_covariates": {"weekday": [*weekdays, weekdays[-1]]}}
            check_equal(correct, before(**overlong), horizon, 2)
            must_raise(lambda: after(**overlong), ValueError, "'weekday' has 3 series, expected 2")
            short = {**kwargs, "dynamic_numerical_covariates": {"daily_cycle": numerical["daily_cycle"][:1]}}
            must_raise(lambda: before(**short), IndexError)
            must_raise(lambda: after(**short), ValueError, "'daily_cycle' has 1 series, expected 2")
            print(f"invalid: {mode}; horizon={horizon}; extra silently ignored upstream; short raises IndexError upstream; both correctly rejected by patch", flush=True)


if __name__ == "__main__":
    main()
