"""Paired XReg fit and optional pretrained forecast timings on ETTh1."""
import argparse
import csv
import hashlib
import importlib.util
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import numpy as np
import sklearn
from timesfm.utils import xreg_lib as baseline

def candidate_module(path):
    spec = importlib.util.spec_from_file_location("candidate_xreg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def read_data(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    hours = np.array([r["date"] for r in rows], dtype="datetime64[h]")
    assert np.all(np.diff(hours) == np.timedelta64(1, "h"))
    fields = ["OT", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
    return hours.astype("int64"), np.array([[float(r[k]) for r in rows] for k in fields])

def windows(data, batch, horizon=24, equal_lengths=False):
    hours, series = data
    anchor = len(hours) - 168
    targets, context_num, horizon_num, context_cat, horizon_cat = [], [], [], [], []
    for i in range(batch):
        # All windows have the same forecast origin. Vary series and history.
        length = 128 if equal_lengths else 96 + (i * 17) % 161
        start = anchor - length
        targets.append(series[i % len(series), start:anchor].astype(np.float32))
        h = hours[start:anchor + horizon]
        cycle = np.cos(2 * np.pi * (h % 24) / 24)
        weekday = (h // 24 + 3) % 7
        context_num.append(cycle[:length])
        horizon_num.append(cycle[length:])
        context_cat.append(weekday[:length])
        horizon_cat.append(weekday[length:])
    return targets, context_num, horizon_num, context_cat, horizon_cat

def assert_equal(a, b):
    if isinstance(a, (list, tuple)):
        assert type(a) == type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_equal(x, y)
    else:
        x, y = np.asarray(a), np.asarray(b)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_array_equal(x, y, strict=True)

def measure_pair(before, after, label, warmups, pairs, rows):
    for _ in range(warmups):
        assert_equal(before(), after())
    times = []
    for i in range(pairs):
        outputs, durations = {}, {}
        for name, fn in ([("before", before), ("after", after)] if i % 2 == 0 else [("after", after), ("before", before)]):
            t0 = perf_counter()
            outputs[name] = fn()
            # Outputs are NumPy-host arrays (debug output may also contain JAX arrays).
            jax.block_until_ready(outputs[name])
            durations[name] = (perf_counter() - t0) * 1000
        assert_equal(outputs["before"], outputs["after"])
        times.append((durations["before"], durations["after"]))
        rows.append([*label, i, "before-first" if i % 2 == 0 else "after-first", durations["before"],durations["after"]])
    orig, new = map(median, zip(*times))
    print(f"{label}: {orig:.3f} -> {new:.3f} ms, {orig/new:.2f}x, "
          f"{sum(x>y for x,y in times)}/{pairs} faster, exact", flush=True)

def run(args):
    mod = candidate_module(args.candidate)
    data = read_data(args.data)
    print(f"JAX {jax.__version__} {jax.devices()}; NumPy {np.__version__}; sklearn {sklearn.__version__}; CPU affinity {len(os.sched_getaffinity(0))}", flush=True)
    print(f"ETTh1 sha256 {hashlib.sha256(args.data.read_bytes()).hexdigest()}", flush=True)
    records = []
    if args.checkpoint is None:
        for batch in [1, 16, 64, 128]:
            targets, cn, hn, cc, hc = windows(data, batch)
            config = dict(targets=targets, train_lens=list(map(len, targets)), test_lens=list(map(len, hn)),
                          train_dynamic_numerical_covariates={"daily_cycle":cn}, test_dynamic_numerical_covariates={"daily_cycle":hn},
                          train_dynamic_categorical_covariates={"weekday":cc}, test_dynamic_categorical_covariates={"weekday":hc})
            b = baseline.BatchedInContextXRegLinear(**config)
            c = mod.BatchedInContextXRegLinear(**config)
            for debug in [False, True]:
                options = dict(ridge=0.1, debug_info=debug, force_on_cpu=True,
                               assert_covariates=True, assert_covariate_shapes=True)
                measure_pair(lambda: b.fit(**options), lambda: c.fit(**options),
                             ("xreg_fit", batch, str(debug)), args.warmups, args.pairs, records)
    else:
        import torch
        from timesfm import ForecastConfig, TimesFM_2p5_200M_torch
        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        model = TimesFM_2p5_200M_torch(torch_compile=False)
        model.load_checkpoint(str(args.checkpoint))
        model.compile(ForecastConfig(max_context=128, max_horizon=128, per_core_batch_size=8, return_backcast=True, normalize_inputs=True))
        for batch in [1,16]:
            targets, cn, hn, cc, hc = windows(data, batch, equal_lengths=True)
            for mode in ["xreg + timesfm","timesfm + xreg"]:
                config = dict(inputs=targets,
                              dynamic_numerical_covariates={"daily_cycle":[np.concatenate((x,y)) for x,y in zip(cn,hn)]},
                              dynamic_categorical_covariates={"weekday":[np.concatenate((x,y)) for x,y in zip(cc,hc)]},
                              xreg_mode=mode, ridge=0.1, force_on_cpu=True)
                cls = baseline.BatchedInContextXRegLinear
                def after():
                    baseline.BatchedInContextXRegLinear = mod.BatchedInContextXRegLinear
                    try:
                        return model.forecast_with_covariates(**config)
                    finally:
                        baseline.BatchedInContextXRegLinear = cls
                measure_pair(lambda: model.forecast_with_covariates(**config), after,
                             ("pretrained_forecast", batch, mode), args.warmups, args.pairs, records)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["workload","batch","mode","pair","order","baseline_ms","candidate_ms"])
        writer.writerows(records)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--warmups",type=int,default=2)
    parser.add_argument("--pairs",type=int,default=8)
    run(parser.parse_args())
