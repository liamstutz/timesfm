# TimesFM 2.5 inference on CPU

Each experiment compares **one change** against [the same upstream commit](https://github.com/google-research/timesfm/commit/ea457bd17a31c7df4d392ceef30bcb170ae1272a). The changes were measured independently. Their speedups cannot be multiplied. All model runs use Google's pretrained TimesFM 2.5 200M PyTorch checkpoint, synthetic inputs and CPU eager inference. The output assembly memory test uses a stand-in decoder to isolate NumPy allocations.

## Main findings

- With the continuous head disabled, the projection change reduced median forecast latency by 7.8% to 16.4% across 12 workloads. It won 273 of 288 pairs. With the head enabled, changes ranged from a 1.6% slowdown to an 8.6% reduction in latency. It won 109 of 144 pairs.
- At 1,025 series and ten channels, peak traced allocations during output assembly dropped from 87.91 to 46.58 MiB in the synthetic decoder test. There was no meaningful saving for one exact batch of 32.
- With four series and 2,048 context steps, a single prefill-only decode avoided 50 MiB of key and value tensor allocations. Longer horizons still used the cache.

## [Skip unused quantile projections](https://github.com/liamstutz/timesfm/commit/30bf4a112d5e37edf196928fa3c83afdf13a21bc)

The continuous spread head contributes only during prefill when the feature is enabled. The patch skips that projection in autoregressive steps and throughout decoding when the feature is disabled. The ordinary point projection still returns its quantile channels.

Each row sets the maximum horizon to the requested horizon. The two tables use separate runs and different pair counts. The 128-step enabled case is a control because it still needs the prefill projection. In a separate 48-case comparison, point and quantile predictions matched exactly with combinations of missing data, padding, flip invariance, normalization, backcasts, horizons and both head settings. The local test selection passed 91 tests with two skips.

### Continuous head disabled

| Series | Context | Horizon | Upstream ms | Patch ms | Speedup | Faster pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128 | 221.83 | 192.76 | 1.151× | 22/24 |
| 1 | 512 | 256 | 368.20 | 317.07 | 1.161× | 20/24 |
| 1 | 512 | 512 | 635.99 | 555.06 | 1.146× | 21/24 |
| 1 | 512 | 1024 | 1225.62 | 1081.65 | 1.133× | 23/24 |
| 4 | 2048 | 128 | 1488.18 | 1278.00 | 1.164× | 23/24 |
| 4 | 2048 | 256 | 1679.02 | 1470.70 | 1.142× | 24/24 |
| 4 | 2048 | 512 | 2140.44 | 1922.77 | 1.113× | 24/24 |
| 4 | 2048 | 1024 | 3123.53 | 2752.49 | 1.135× | 23/24 |
| 8 | 512 | 128 | 852.10 | 712.44 | 1.196× | 23/24 |
| 8 | 512 | 256 | 1115.31 | 985.86 | 1.131× | 23/24 |
| 8 | 512 | 512 | 1707.23 | 1512.09 | 1.129× | 23/24 |
| 8 | 512 | 1024 | 2997.91 | 2764.15 | 1.085× | 24/24 |

### Continuous head enabled

| Series | Context | Horizon | Upstream ms | Patch ms | Speedup | Faster pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128 | 215.87 | 213.81 | 1.010× | 9/12 |
| 1 | 512 | 256 | 367.25 | 340.95 | 1.077× | 11/12 |
| 1 | 512 | 512 | 681.77 | 644.79 | 1.057× | 11/12 |
| 1 | 512 | 1024 | 1237.15 | 1131.12 | 1.094× | 12/12 |
| 4 | 2048 | 128 | 1628.82 | 1655.03 | 0.984× | 6/12 |
| 4 | 2048 | 256 | 1819.39 | 1836.66 | 0.991× | 6/12 |
| 4 | 2048 | 512 | 2284.95 | 2191.19 | 1.043× | 9/12 |
| 4 | 2048 | 1024 | 3290.14 | 3071.77 | 1.071× | 10/12 |
| 8 | 512 | 128 | 825.91 | 808.26 | 1.022× | 7/12 |
| 8 | 512 | 256 | 1184.59 | 1146.76 | 1.033× | 10/12 |
| 8 | 512 | 512 | 1857.00 | 1782.39 | 1.042× | 8/12 |
| 8 | 512 | 1024 | 3193.82 | 2977.82 | 1.073× | 10/12 |

## [Write each decoded batch directly into the result](https://github.com/liamstutz/timesfm/commit/dd4fad8e497eac0f2d9966336e9e1878567cb61f)

The original forecast method holds every batch until concatenation. A point view can keep its entire backing tensor alive. The patch allocates final arrays after seeing the first decoded shapes, copies only requested rows and releases batch views before the next decode. With pretrained weights, 24 comparisons across three quantile selections, two head settings, backcasts on and off and two horizons produced exactly equal point and quantile arrays with the same dtypes. Five series at batch size two exercise partial padding. Nine storage regressions failed upstream. The patched test selection passed 94 tests with two skips.

The table reports median peak traced allocations from six alternating pairs per case using Python tracemalloc and NumPy. A synthetic decoder produces a float32 point view and an indexed quantile copy for a 1,024-step horizon and batch size 32. Each trial checks equality. Tracing begins after setup and stops before comparisons. These figures describe the output assembly experiment only. They exclude model weights and native PyTorch workspaces and do not estimate process RSS.

| Series | Channels | Upstream peak MiB | Patch peak MiB | Peak reduction |
|---:|---:|---:|---:|---:|
| 1 | 10 | 3.89 | 2.57 | 33.9% |
| 32 | 10 | 3.88 | 3.90 | -0.5% |
| 1025 | 10 | 87.91 | 46.58 | 47.0% |
| 1 | 3 | 2.14 | 1.67 | 21.9% |
| 32 | 3 | 2.13 | 2.15 | -0.9% |
| 1025 | 3 | 57.79 | 17.68 | 69.4% |

## [Skip attention caches when prefill is sufficient](https://github.com/liamstutz/timesfm/commit/10ba7a3a9215ef378f5e7f5f4f7c8132df7374b5)

A single output patch covers up to 128 steps. When the configured maximum fits that patch, attention can use the current keys and values directly. When decoding requires a later patch, the cache stays in place. The two short-horizon regressions failed upstream. The patched test selection passed 89 tests with two skips.

The instrumented run sums actual key and value tensor sizes at cache construction across all layers. Flip invariance performs two decodes. The table measures cumulative cache allocations per forecast, not peak resident memory. Each row checked exact equality of point and quantile predictions, including backcasts. The 129-step request with maximum 256 is the control.

| Series | Context | Max | Requested | Flip | Upstream MiB | Patch MiB |
|---:|---:|---:|---:|:---|---:|---:|
| 1 | 512 | 128 | 1 | False | 3.12 | 0.00 |
| 1 | 512 | 128 | 128 | False | 3.12 | 0.00 |
| 1 | 512 | 128 | 24 | True | 6.25 | 0.00 |
| 1 | 512 | 256 | 129 | False | 3.91 | 3.91 |
| 4 | 2048 | 128 | 1 | False | 50.00 | 0.00 |
| 4 | 2048 | 128 | 128 | False | 50.00 | 0.00 |
| 4 | 2048 | 128 | 24 | True | 100.00 | 0.00 |
| 4 | 2048 | 256 | 129 | False | 53.12 | 53.12 |
| 8 | 512 | 128 | 1 | False | 25.00 | 0.00 |
| 8 | 512 | 128 | 128 | False | 25.00 | 0.00 |
| 8 | 512 | 128 | 24 | True | 50.00 | 0.00 |
| 8 | 512 | 256 | 129 | False | 31.25 | 31.25 |

### Cache change latency with continuous head enabled

| Series | Context | Horizon | Upstream ms | Patch ms | Speedup | Faster pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 128 | 209.95 | 201.56 | 1.042× | 19/24 |
| 4 | 2048 | 128 | 1551.94 | 1567.59 | 0.990× | 16/24 |
| 8 | 512 | 128 | 850.23 | 821.48 | 1.035× | 20/24 |

## Measurement details

Each latency row uses one untimed forecast per version followed by paired trials that alternate which runs first. Times cover the public forecast call, including input preparation and output assembly. The harness excludes weight loading, model configuration, synthetic input creation and output comparisons. Every timed forecast is compared against the finite upstream warmup outputs for exact array equality. Speedup divides the upstream median by the patch median. Faster pairs count strictly lower patch latency. The scripts record milliseconds and the first version in each pair, with 0 for upstream and 1 for the patch.

These measurements are from a shared Linux x86-64 CPU environment with three PyTorch threads. Other tasks ran during portions of the experiment. Small differences can reflect contention and scheduling. No GPU, Flax, predictive accuracy or production throughput claims follow from these results. Local tests used the available CPU regression suite, excluding optional model loading tests. OpenAI Codex assisted with implementation, testing, benchmarking and this report.

## Regression checks

Each branch was tested separately. Results below use the upstream test directory with that branch's new tests and the project's documented exclusion for the optional Flax model loading module.

| Change | Passed | Skipped |
|---|---:|---:|
| Projection | 214 | 2 |
| Batch storage | 217 | 2 |
| Cache | 212 | 2 |

## Reproduce

Use Python 3.12.16 in a fresh virtual environment and a full clone of the fork with all remote branches. Check out this benchmark branch and run from the repository root. The raw samples are here beside their scripts. The commands write new samples in a separate directory.

```sh
set -eu
pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.3.5 huggingface_hub==0.36.2 safetensors==0.8.0
mkdir weights baseline project buffer cache
curl -fL https://huggingface.co/google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors -o weights/model.safetensors
echo '2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8  weights/model.safetensors' | sha256sum -c -
git archive ea457bd17a31c7df4d392ceef30bcb170ae1272a src/timesfm | tar -x -C project
cp -r project/src/timesfm baseline/
cp -r project/src buffer/
cp -r project/src cache/
module=src/timesfm/timesfm_2p5
git show 30bf4a112d5e37edf196928fa3c83afdf13a21bc:$module/timesfm_2p5_torch.py > project/$module/timesfm_2p5_torch.py
git show dd4fad8e497eac0f2d9966336e9e1878567cb61f:$module/timesfm_2p5_base.py > buffer/$module/timesfm_2p5_base.py
git show 10ba7a3a9215ef378f5e7f5f4f7c8132df7374b5:$module/timesfm_2p5_torch.py > cache/$module/timesfm_2p5_torch.py
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir rerun
scripts=benchmarks/timesfm25_cpu
python "$scripts/parity.py"
python "$scripts/paired.py" --pairs 24 --output rerun/three.csv
python "$scripts/enabled.py" --pairs 12 --output rerun/enabled.csv
python "$scripts/memory.py" > rerun/memory.csv
python "$scripts/check_storage.py"
python "$scripts/check_cache.py" > rerun/cache.csv
python "$scripts/cache_latency.py" --pairs 24 --output rerun/latency.csv
```
