# TimesFM 2.5 bounded decoding on hourly transformer data

This experiment isolates the [bounded-decoding patch](https://github.com/liamstutz/timesfm/commit/c4387360f8370d6c828a3a5309326104d0b69edf) against [upstream ea457bd1](https://github.com/google-research/timesfm/commit/ea457bd17a31c7df4d392ceef30bcb170ae1272a). The two source trees differ only in the PyTorch decoder. The patch avoids generating autoregressive patches beyond the requested horizon. Both versions compile a forecast configuration with a maximum of 1,024 steps and use the same pretrained TimesFM 2.5 200M checkpoint. PyTorch graph compilation is disabled for the first experiment. A compiled CPU follow-up is included below.

## Results

| Series | Context | Forecast steps | Upstream ms | Patch ms | Speedup | Faster pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 24 | 622.86 | 118.10 | 5.27× | 8/8 |
| 1 | 512 | 168 | 696.89 | 192.30 | 3.62× | 8/8 |
| 1 | 512 | 1024 | 665.19 | 653.72 | 1.02× | 6/8 |
| 4 | 2048 | 24 | 1572.83 | 758.13 | 2.07× | 8/8 |
| 4 | 2048 | 168 | 1807.39 | 936.14 | 1.93× | 8/8 |
| 4 | 2048 | 1024 | 1721.24 | 1713.64 | 1.00× | 5/8 |

Every timed pair produced exactly equal point and quantile forecasts, including shape and dtype. The test also checked that the upstream predictions were finite. Each row uses two untimed warmups per version and eight paired forecasts with alternating execution order. The matched inputs are rolling windows ending one day apart. The single-series workload uses oil temperature (`OT`). The four-series workload batches temperature with three measured useful-load channels (`HUFL`, `MUFL`, and `LUFL`) as independent univariate inputs. One and seven days correspond to 24 and 168 output steps. The 1,024-step control needs all eight 128-step output patches in both versions.

Timings cover the public forecast call, including preparation, inference, and output assembly. They exclude CSV loading, window preparation, model loading, and output comparisons. Setup uses normalized inputs, the continuous quantile head, and a batch size equal to the number of series. The benchmark ran on an AMD EPYC 9V74 x86-64 virtual CPU with Python 3.12.16, three intra-op PyTorch threads, one inter-op thread, and one OpenBLAS thread. The results cover one dataset and CPU eager inference. They do not measure forecasting accuracy, CUDA, or compiled inference. A caller whose configured maximum is already close to the requested horizon has less excess work to remove.

[Raw paired measurements](paired_etth1.csv) record the window boundaries, execution order, and latency for every trial.

## Reproduce

Run in a fresh Linux checkout with a CPU-only Python environment. Clone the fork with its public branch refs, then use the pinned commits rather than floating branch names.

```sh
set -eu
git clone --branch benchmark-etth1-bounded-decode https://github.com/liamstutz/timesfm.git
cd timesfm
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 huggingface_hub==0.36.2 safetensors==0.8.0
python timesfm-forecasting/scripts/check_system.py --model v2.5
mkdir baseline candidate weights
git archive ea457bd17a31c7df4d392ceef30bcb170ae1272a src/timesfm | tar -x --strip-components=1 -C baseline
cp -R baseline/timesfm candidate/
module=src/timesfm/timesfm_2p5/timesfm_2p5_torch.py
git show c4387360f8370d6c828a3a5309326104d0b69edf:"$module" > "candidate/${module#src/}"
curl -fL https://huggingface.co/google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors -o weights/model.safetensors
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv -o ETTh1.csv
sha256sum -c <<'HASHES'
2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8  weights/model.safetensors
f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066  ETTh1.csv
HASHES
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python benchmarks/etth1_bounded_decode/benchmark_ett.py \
  --baseline baseline --candidate candidate --checkpoint weights \
  --data ETTh1.csv --output local_etth1_timings.csv
```

## Compiled CPU follow-up

This follow-up turns on the model's default `torch.compile` backend. It uses one oil-temperature series, 512 context steps and a configured maximum of **512 steps** in both revisions. After three untimed warmups per version and horizon, eight paired forecasts alternate execution order. Cold compilation and model loading are outside the timed region. All 24 timed pairs returned exactly equal finite point and quantile arrays, with matching shapes and dtypes.

| Forecast steps | Upstream ms | Patch ms | Speedup | Faster pairs |
|---:|---:|---:|---:|---:|
| 24 | 304.38 | 104.57 | 2.91× | 8/8 |
| 129 | 330.93 | 176.87 | 1.87× | 8/8 |
| 512 | 306.29 | 297.74 | 1.03× | 5/8 |

The full 512-step control has the same number of autoregressive steps in both revisions. Its smaller difference should not be interpreted as a reliable speedup. These timings use a different maximum horizon from the eager experiment. They measure the effect of the patch within the compiled setting. [Raw compiled timings](paired_etth1_compiled.csv).

After the same setup, run:

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= TORCHINDUCTOR_COMPILE_THREADS=2 \
  python benchmarks/etth1_bounded_decode/benchmark_ett.py --compiled \
  --baseline baseline --candidate candidate --checkpoint weights \
  --data ETTh1.csv --output local_etth1_compiled.csv
```

## Regression checks

All eight focused decode cases failed on upstream and passed with the patch. The patched source passed 44 selected pytest cases covering requested patch counts, flip invariance, input handling, normalization, base utilities, and forecast configuration. Two CUDA cases were skipped. The full project suite was not run in this experiment.

To rerun the focused case using either source tree after setup:

```sh
python -m pip install pytest==9.2.0
git show c4387360f8370d6c828a3a5309326104d0b69edf:tests/test_decode_horizon.py > test_decode_horizon.py
PYTHONPATH="$PWD/baseline" CUDA_VISIBLE_DEVICES= python -m pytest -q test_decode_horizon.py
PYTHONPATH="$PWD/candidate" CUDA_VISIBLE_DEVICES= python -m pytest -q test_decode_horizon.py
```

The baseline command is expected to fail.

## Sources

Data comes from Haoyi Zhou and colleagues' [Electricity Transformer Dataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07), associated with [Informer (AAAI 2021)](https://arxiv.org/abs/2012.07436). Download the original CSV from the pinned source. The weights and source data are not included on this branch.

OpenAI Codex assisted with the patch, benchmarking, and documentation.
