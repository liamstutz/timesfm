"""Measure horizon-aware decoding, including an equal-horizon control."""
from horizons import benchmark, pair_for, data

for context, limit, continuous, flip in [(512, 512, True, True), (2048, 1024, False, False)]:
    pair = pair_for(limit, continuous, flip, False, context)
    inputs = data(context)
    for h in (12, 129, limit):
        print('context, limit, requested, continuous, flip:', context, limit, h, continuous, flip, flush=True)
        benchmark(pair, inputs, h)
