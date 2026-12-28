# TimesFM 2.5 covariate batch validation

Follow-up evidence for [TimesFM PR #610](https://github.com/google-research/timesfm/pull/610). This compares upstream `ea457bd17a31c7df4d392ceef30bcb170ae1272a` and PR head `caa830f898748a80dedefcfab2610b195c54735e` with a pretrained TimesFM 2.5 200M PyTorch checkpoint and the JAX XReg backend. Both revisions use the same loaded model. The script calls the upstream and patched `forecast_with_covariates` methods against that model, since this PR changes only input validation in that method.

## Results

| Case | Upstream | PR #610 |
|---|---|---|
| Valid batch with two context lengths, mixed numerical and categorical features, two XReg orderings, 12- and 24-step forecasts, and two ridge settings | All outputs finite | Exact equality for all eight cases, including point and quantile shapes and dtypes |
| Three weekday covariate series for two inputs, with a valid numerical covariate batch | Silently ignores the extra series | Raises a named `ValueError` before the fit |
| One numerical covariate series for two inputs | Raises `IndexError` while inferring horizons | Raises a named `ValueError` before indexing |

The two invalid cases were reproduced for both horizons and both XReg orderings. The recorded inputs are oil temperature and high useful load from one electricity transformer. The calendar covariates are weekday and an hour-of-day cosine. The data is used to verify behavioral parity, without measuring model accuracy or latency. See [run output](pretrained.log).

The two focused regression tests failed on the upstream source and passed on the patch. Running `pytest -q tests --ignore=tests/test_model_loading.py` on the PR source gave **210 passed, 2 skipped**. The excluded loader file requires the Flax optional dependencies. The environment used Python 3.12.16 on Linux x86-64, AMD EPYC 9V74 CPU, three PyTorch intra-op threads and one inter-op thread.

## Reproduce

Use a fresh clone with the public fork refs and Python 3.12. On Linux, the following prepares a CPU environment and pins the model and dataset by commit and SHA-256.

```sh
set -eu
git clone --branch verify-timesfm-xreg-batches https://github.com/liamstutz/timesfm.git
cd timesfm
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 jax==0.7.2 scikit-learn==1.8.0 huggingface_hub==0.36.2 safetensors==0.8.0 pytest==9.2.0
python timesfm-forecasting/scripts/check_system.py --model v2.5
mkdir baseline candidate weights
git archive ea457bd17a31c7df4d392ceef30bcb170ae1272a src | tar -x -C baseline
git archive caa830f898748a80dedefcfab2610b195c54735e src tests timesfm-forecasting | tar -x -C candidate
curl -fL https://huggingface.co/google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors -o weights/model.safetensors
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv -o ETTh1.csv
sha256sum -c <<'HASHES'
2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8  weights/model.safetensors
f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066  ETTh1.csv
HASHES
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
PYTHONPATH="$PWD/baseline/src" python benchmarks/xreg_batch_validation/verify_xreg.py \
  --patched-module candidate/src/timesfm/timesfm_2p5/timesfm_2p5_base.py \
  --checkpoint weights --data ETTh1.csv
(cd candidate && PYTHONPATH="$PWD/src" python -m pytest -q tests --ignore=tests/test_model_loading.py)
```

The [Electricity Transformer Dataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07) accompanies Haoyi Zhou and colleagues’ [Informer (AAAI 2021)](https://arxiv.org/abs/2012.07436). This branch contains the verification script and test output. Download the checkpoint and the original CSV separately from the pinned sources.

OpenAI Codex assisted with implementation, testing, and documentation.
