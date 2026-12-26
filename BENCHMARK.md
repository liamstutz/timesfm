# TimesFM 2.5 input preparation for long histories

This fork-only benchmark compares [upstream ea457bd1](https://github.com/google-research/timesfm/commit/ea457bd17a31c7df4d392ceef30bcb170ae1272a) with [the patch](https://github.com/liamstutz/timesfm/commit/fb336f2e85ff7a0655e9a673e78cfbf29714687d). Both run the actual forecast method with the same zero-output decoder. This measures CPU input preparation and output assembly. It excludes model inference, data generation, model loading and GPU transfers.

## Reproduce

Use a full clone with Python 3.12 and NumPy 2.3.5 installed. The script reads the baseline module from Git and uses the patched module from this branch.

```sh
git clone --branch benchmark-forecast-history https://github.com/liamstutz/timesfm.git
cd timesfm
python benchmark_context.py
```

## Observations

The CPU reported AMD EPYC 9V74. Python 3.12.16 on x86-64. Each batch contains 32 synthetic float32 load series with a daily cycle and seeded Gaussian noise, sampled every five minutes. The forecast context is 2,048 observations. For each workload the script compares input values and masks exactly, warms up each version three times, then alternates execution order over 20 timed calls per version. The table reports median batch latency and median peak traced allocations from three separate runs. Memory excludes the caller's existing input arrays and is not total process RSS.

| Samples per series | Workload | Before (ms) | After (ms) | Before (MiB) | After (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | Short | 2.754 | 2.760 | 0.353 | 0.353 |
| 2,048 | Exact context | 0.265 | 0.273 | 0.356 | 0.356 |
| 8,192 | Complete | 0.325 | 0.300 | 1.106 | 0.356 |
| 105,120 | One year, complete | 1.579 | 0.324 | 13.104 | 0.356 |
| 105,120 | One year, 1% randomly missing | 13.239 | 1.145 | 15.808 | 3.417 |
| 105,120 | One year, gap crossing window start | 9.815 | 9.897 | 15.812 | 15.812 |
| 525,600 | Five 365-day years, complete | 7.753 | 0.368 | 65.234 | 0.356 |

Previously each visible slice retained its full history until decode. The patch copies only the tail for long 1D NumPy inputs when its first value is present. A missing first value can depend on an earlier observation, so those series still use the original path. No speedup is expected there or for short inputs. Timings vary by hardware and load. These results do not measure forecasting accuracy or end-to-end model speed.

The recorded run used `python benchmark_context.py --baseline-file original.py` with a byte-verified copy of the same upstream module. OpenAI Codex assisted with the patch, tests, measurements and documentation.
