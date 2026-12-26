# TimesFM 2.5 CPU forecast latency

The pretrained checkpoint is google/timesfm-2.5-200m-pytorch at Hugging Face revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3. The inputs are synthetic five-minute load traces. The benchmark covers the public forecast method, including preprocessing, PyTorch inference, output conversion and assembly. It excludes installation, model loading, compilation, data generation and verification. These are CPU results with torch.compile disabled. No GPU or compiled-backend conclusions follow.

## Reproduction

Use a fresh clone of the fork on an x86-64 Linux CPU with Python 3.12.16. All scripts live on this benchmark branch. The commands below put the reference implementation and the two independent patches in separate modules. The checkpoint is downloaded separately and is never included in this repository.

```sh
git clone --branch benchmark-pretrained-forecast https://github.com/liamstutz/timesfm.git
cd timesfm
python -m venv .venv
. .venv/bin/activate
pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.3.5 huggingface_hub==0.36.2 safetensors==0.8.0
curl -fL https://huggingface.co/google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors -o model.safetensors
echo '2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8  model.safetensors' | sha256sum -c -
module=src/timesfm/timesfm_2p5
git show fb336f2e85ff7a0655e9a673e78cfbf29714687d:$module/timesfm_2p5_base.py > $module/patched_base.py
cp $module/timesfm_2p5_torch.py $module/original_torch.py
export PYTHONPATH=src
python real.py model.safetensors
git show c4387360f8370d6c828a3a5309326104d0b69edf:$module/timesfm_2p5_torch.py > $module/timesfm_2p5_torch.py
python horizons.py model.safetensors
python latency.py model.safetensors
git show 5d077273f747820fa4a589591fe74d86a0acf502:$module/timesfm_2p5_torch.py > $module/spread_torch.py
python storage.py model.safetensors
git restore $module/timesfm_2p5_torch.py
```

Both comparisons use upstream ea457bd17a31c7df4d392ceef30bcb170ae1272a. Each version uses the same loaded parameters and inputs. After two warmups per version, ten pairs alternate execution order. Output equality is checked outside the timed region against the original point and quantile arrays. Timings are medians in milliseconds, using four intra-op threads and one inter-op thread on an AMD EPYC 9V74 virtual CPU. Variability can exceed the effect of a small patch. The raw logs show each call.

## Input history patch

The first experiment uses 32 float32 series per call, context 2,048 and horizon 12 with flip invariance enabled. It compares the original forecast method to the window-copy optimization alone. The model still has to process the same 2,048 observations per series. Reducing preprocessing allocations can therefore save memory without materially changing latency.

| Samples per series | Missing data | Before (ms) | After (ms) | Faster pairs |
| ---: | --- | ---: | ---: | ---: |
| 105,120 | None | 8,845.67 | 8,791.59 | 3/10 |
| 105,120 | 1% random gaps | 9,253.44 | 9,036.52 | 6/10 |
| 525,600 | None | 8,923.41 | 8,753.23 | 6/10 |

The first two workloads overlapped other checks, including the first decoder timing run. These small differences are within run-to-run variability. There is no convincing end-to-end latency improvement from the input patch in this experiment. See history.txt.

## Decoder patch

A caller can compile once for a large maximum and request a shorter forecast. The original PyTorch implementation always decoded up to the configured maximum. The patch stops at the last 128-step patch needed for this request and keeps the original cache dimensions. The two experiments use batch size one. The 512 context uses continuous quantiles and flip invariance. The 2,048 context uses neither. Both controls request the full configured maximum.

The first run (concurrent.txt) overlapped the long-history benchmark and other checks. The table below uses the separate repeat (isolated.txt) after those jobs finished. See equality.txt for ten additional comparisons, including backcasts and the 128/129-step boundary. All timing calls checked exact array equality.

| Context | Maximum | Requested | Before (ms) | After (ms) | Speed ratio | Faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 512 | 12 | 504.10 | 172.85 | 2.92× | 10/10 |
| 512 | 512 | 129 | 570.94 | 310.93 | 1.84× | 10/10 |
| 512 | 512 | 512 | 502.14 | 508.46 | 0.99× | 3/10 |
| 2,048 | 1,024 | 12 | 590.02 | 173.07 | 3.41× | 10/10 |
| 2,048 | 1,024 | 129 | 591.27 | 238.55 | 2.48× | 10/10 |
| 2,048 | 1,024 | 1,024 | 633.55 | 604.25 | 1.05× | 8/10 |

The speed ratio is baseline median divided by patched median. All 40 short-request pairs were faster in the isolated repeat. The two full-limit controls show much smaller differences in opposite directions. A caller already configured to generate just one output patch should not expect the same improvement.

## Quantile spread patch

The PyTorch decoder returned a slice retaining storage for every past patch. Selecting the last patch and its statistics before reversing normalization keeps only the returned spread. The test compares all decoder outputs exactly, including a partially masked context. See storage.txt for raw bytes reported by PyTorch.

| Batch | Context | Requested | Before | After |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 12 | 40 KiB | 40 KiB |
| 2 | 512 | 129 | 1.25 MiB | 80 KiB |
| 32 | 2,048 | 12 | 80 MiB | 1.25 MiB |

This measures retained backing storage for one returned tensor. It does not measure total peak memory or imply a proportional latency change. The original projection still computes all patches.

## Scope

All benchmarks use the public pretrained model and synthetic inputs. No training, cloud GPU, or private data was used. Timing gains depend on hardware, batch size, requested horizon and configured maximum. None of these experiments measures accuracy on a forecasting dataset. The three patches were also applied together locally, with 106 selected pytest cases passing and two CUDA cases skipped. OpenAI Codex assisted with the patches, testing, benchmarks and documentation.
