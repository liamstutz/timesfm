# Bulk host transfer for TimesFM 2.5 XReg

This AI-assisted experiment compares [upstream ea457bd1](https://github.com/google-research/timesfm/commit/ea457bd17a31c7df4d392ceef30bcb170ae1272a) and the [four-line patch 86352019](https://github.com/liamstutz/timesfm/commit/863520192f27aefd7036536864905b7f7d15a6fb). The existing regression solver stays unchanged. The patch transfers the fitted vector (and context fits, if requested) to host memory before reconstructing the ragged series, avoiding one JAX indexing operation per series per fitted vector.

## Component results: regression fit, not transformer inference

| Batch | Debug/context fits | Upstream median (ms) | Patch median (ms) | Speedup | Faster pairs |
|---:|:---:|---:|---:|---:|---:|
| 1 | No | 1.956 | 1.889 | 1.04× | 6/8 |
| 1 | Yes | 1.900 | 1.784 | 1.07× | 8/8 |
| 16 | No | 3.384 | 2.722 | 1.24× | 8/8 |
| 16 | Yes | 3.871 | 2.681 | 1.44× | 8/8 |
| 64 | No | 8.323 | 5.842 | 1.42× | 8/8 |
| 64 | Yes | 11.623 | 5.974 | 1.95× | 8/8 |
| 128 | No | 14.499 | 10.853 | 1.34× | 8/8 |
| 128 | Yes | 20.494 | 10.375 | 1.98× | 8/8 |

The component benchmark measures the public `BatchedInContextXRegLinear.fit` call, including creation of the regression design matrix, solving, and reconstructing NumPy outputs. It uses recorded ETTh1 transformer temperature and useful/useless load channels, calendar features (weekday and cosine of hour), 24-step horizons, ragged contexts between 96 and 256 observations, and ridge=0.1. Workloads cycle through seven measured fields with differing context lengths, all ending at a common forecast origin. These are throughput workloads with repeated series/windows, not an independent statistical forecast sample. This patch does not change the joint regression fitting behavior discussed in upstream issue #577.

All 64 timed comparisons produced exactly equal fitted values, with matching shapes and dtypes and finite outputs. With debug enabled we also compared context fits and the returned padded matrices and targets. The single-series categorical encoder emitted expected warnings about previously unseen weekdays for both versions. Two untimed warmups per version and eight matched pairs per workload alternated execution order. Input construction and output comparisons were excluded from timings. [Raw component samples](fit_samples.csv).

## Full pretrained forecast control

The same upstream TimesFM 2.5 checkpoint was loaded into the CPU PyTorch model. Only the XReg class was switched between timed calls. The maximum context and horizon were configured to 128, per-core batch size to 8, input normalization and backcast enabled, actual horizon 24, and contexts 128. This run uses eager PyTorch and the same calendar covariates.

| Batch | XReg order | Upstream median (ms) | Patch median (ms) | Speedup | Faster pairs |
|---:|:---|---:|---:|---:|---:|
| 1 | xreg + timesfm | 309.935 | 312.529 | 0.99× | 4/8 |
| 1 | timesfm + xreg | 315.458 | 305.778 | 1.03× | 6/8 |
| 16 | xreg + timesfm | 625.624 | 622.850 | 1.00× | 6/8 |
| 16 | timesfm + xreg | 626.145 | 625.919 | 1.00× | 6/8 |

All 32 paired full forecast calls returned exactly equal finite point and quantile arrays, with identical shapes and dtypes. There is **no reliable end-to-end inference speedup** in these measured workloads; transformer computation dominates. [Raw forecast samples](forecast_samples.csv).

## Verification

- A warmed 16-series debug fit performed 32 one-dimensional JAX slice operations before the patch and zero afterwards. The operation-count diagnostic exits nonzero on the baseline and zero on the patch, using the concrete array implementation in JAX 0.7.2. This is not a stable public-API unit test and is kept on the benchmark branch.
- Four new parameterized correctness cases cover ragged contexts and horizons, an empty horizon, optional context fits and optional row subsampling, exact affine predictions within numerical tolerance, and independent writable outputs. These pass on both implementations because the change is a performance optimization, not a prediction fix. All 11 focused XReg tests passed on both versions.
- The candidate passed the repository's 2.5 test command: 212 passed, two CUDA tests skipped. Flax model-loading tests excluded per AGENTS.md because the Flax extra was not installed. The MLX / 3.0 suites and GPU latency, memory, and parity are not measured.

## Reproduce

Environment: Linux x86-64, AMD EPYC 9V74 virtual CPU (9 logical CPUs available), Python 3.12.16, JAX and jaxlib 0.7.2 CPU, NumPy 2.3.5, sklearn 1.8.0, PyTorch 2.8.0+cpu, three PyTorch intra-op threads, one inter-op thread, and one OpenBLAS/MKL/OMP thread. Model weights and source data are not redistributed here.

```sh
git clone --branch benchmark-xreg-host-transfer https://github.com/liamstutz/timesfm.git
cd timesfm
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 jax==0.7.2 jaxlib==0.7.2 scikit-learn==1.8.0 huggingface_hub==0.36.2 safetensors==0.8.0 pytest==9.2.0
python timesfm-forecasting/scripts/check_system.py --model v2.5
mkdir -p baseline candidate weights
git archive ea457bd17a31c7df4d392ceef30bcb170ae1272a | tar -xf - -C baseline
git archive 863520192f27aefd7036536864905b7f7d15a6fb | tar -xf - -C candidate
curl -fL https://huggingface.co/google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors -o weights/model.safetensors
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv -o ETTh1.csv
sha256sum -c <<'HASHES'
2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8  weights/model.safetensors
f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066  ETTh1.csv
HASHES
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
script=benchmarks/xreg_host_transfer/benchmark_xreg_transfer.py
PYTHONPATH=baseline/src python "$script" --candidate candidate/src/timesfm/utils/xreg_lib.py --data ETTh1.csv --output local_fit.csv
PYTHONPATH=baseline/src python "$script" --candidate candidate/src/timesfm/utils/xreg_lib.py --data ETTh1.csv --checkpoint weights/model.safetensors --output local_forecast.csv
# This baseline check is expected to exit nonzero.
PYTHONPATH=baseline/src python benchmarks/xreg_host_transfer/check_device_slices.py
PYTHONPATH=candidate/src python benchmarks/xreg_host_transfer/check_device_slices.py
# New tests pass under both; use the candidate test file with baseline code.
PYTHONPATH=baseline/src python -m pytest -q candidate/tests/test_xreg_lib.py
(cd candidate && PYTHONPATH=src python -m pytest -q tests/ --ignore=tests/test_model_loading.py)
```

## Sources and scope

Data: Haoyi Zhou and colleagues, [Electricity Transformer Dataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07) (Informer, AAAI 2021). Checkpoint: [Google TimesFM 2.5 200M PyTorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch/tree/1d952420fba87f3c6dee4f240de0f1a0fbc790e3).

The CPU result represents one environment, one data source, a small number of features and a single ridge penalty. The patch does not change the linear algebra or the model itself; it does not imply accuracy improvements or GPU speedups. OpenAI Codex assisted with implementation, tests, benchmark and documentation.
