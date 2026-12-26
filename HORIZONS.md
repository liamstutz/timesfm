# TimesFM 2.5 CPU latency by requested horizon

This experiment measures the public forecast call on the pretrained 200M PyTorch checkpoint with a maximum horizon of 1,024. The fork combines bounded decoding, last-patch spread rescaling and input tail selection. The synthetic inputs fit the context exactly, so the input shortcut stays inactive. This comparison cannot isolate the contribution of each change.

Each row uses one untimed check of finite, exactly equal point and quantile arrays followed by ten paired trials with alternating order. Times include input preparation, inference and output assembly. They exclude loading weights, compilation, synthetic data generation and equality checks. The ratio divides the baseline median by the fork median. Wins count strictly faster fork calls. Treat small differences as noise on a shared CPU.

| Series | Context | Forecast steps | Baseline ms | Fork ms | Speedup | Wins / 10 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 24 | 1294.52 | 227.85 | 5.681× | 10 |
| 1 | 512 | 129 | 1278.36 | 340.23 | 3.757× | 10 |
| 1 | 512 | 336 | 1310.05 | 522.08 | 2.509× | 10 |
| 1 | 512 | 720 | 1266.7 | 911.27 | 1.39× | 10 |
| 1 | 512 | 1024 | 1193.78 | 1170.85 | 1.02× | 6 |
| 4 | 2048 | 24 | 3083.71 | 1556.88 | 1.981× | 10 |
| 4 | 2048 | 129 | 3287.3 | 1840.56 | 1.786× | 10 |
| 4 | 2048 | 336 | 3172.18 | 2043.62 | 1.552× | 10 |
| 4 | 2048 | 720 | 3125.13 | 2611.51 | 1.197× | 10 |
| 4 | 2048 | 1024 | 3042.59 | 2998.1 | 1.015× | 5 |

When a request fits in the first 128 steps, the fork avoids seven autoregressive steps. A 1,024-step request needs the full decode in both implementations. A larger context and batch increase the work shared by both paths. These results describe CPU inference only, with torch.compile disabled. They do not measure predictive accuracy or live trading latency.

## Reproduce

Use a fresh full clone of liamstutz/timesfm with all remote branches, Python 3.12.16 and a fresh virtual environment on Linux x86-64. Run from the repository root. The checkpoint remains local. The three-way file merge reconstructs the combined decoder from two independent commits.

```sh
set -eu
pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.3.5 huggingface_hub==0.36.2 safetensors==0.8.0
mkdir weights baseline combined
curl -fL https://huggingface.co/google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/model.safetensors -o weights/model.safetensors
echo '2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8  weights/model.safetensors' | sha256sum -c -
git archive ea457bd17a31c7df4d392ceef30bcb170ae1272a src/timesfm | tar -x -C combined
cp -r combined/src/timesfm baseline/
module=src/timesfm/timesfm_2p5
git show fb336f2e85ff7a0655e9a673e78cfbf29714687d:$module/timesfm_2p5_base.py > combined/$module/timesfm_2p5_base.py
git show c4387360f8370d6c828a3a5309326104d0b69edf:$module/timesfm_2p5_torch.py > combined/bounded.py
git show 5d077273f747820fa4a589591fe74d86a0acf502:$module/timesfm_2p5_torch.py > combined/spread.py
git merge-file -p combined/bounded.py baseline/timesfm/timesfm_2p5/timesfm_2p5_torch.py combined/spread.py > combined/$module/timesfm_2p5_torch.py
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python sweep.py
```

## Paired samples in milliseconds

```csv
series,context,horizon,trial,baseline_ms,fork_ms
1,512,24,1,1682.6494,249.7176
1,512,24,2,1222.7841,273.6003
1,512,24,3,1223.1168,218.5330
1,512,24,4,1275.7284,218.2924
1,512,24,5,1316.3630,252.8724
1,512,24,6,1300.2325,233.0491
1,512,24,7,1734.7791,264.7295
1,512,24,8,1288.8071,222.6477
1,512,24,9,1177.5579,205.0906
1,512,24,10,1301.3935,198.8692
1,512,129,1,1319.2207,351.8141
1,512,129,2,1355.9856,328.3565
1,512,129,3,1289.9645,333.8297
1,512,129,4,1207.3998,350.1376
1,512,129,5,1170.5960,372.7244
1,512,129,6,1240.6256,341.3112
1,512,129,7,1189.5141,326.1308
1,512,129,8,1292.5604,331.7438
1,512,129,9,1288.6991,339.1519
1,512,129,10,1268.0207,347.3347
1,512,336,1,1299.3364,624.6253
1,512,336,2,1345.7325,666.9016
1,512,336,3,1528.0051,544.1693
1,512,336,4,1269.4167,649.3608
1,512,336,5,1381.3945,505.0641
1,512,336,6,1113.1105,486.2195
1,512,336,7,1100.7487,492.7476
1,512,336,8,1348.2277,501.8054
1,512,336,9,1320.7605,535.5372
1,512,336,10,1235.4073,508.6270
1,512,720,1,1310.9040,1001.1965
1,512,720,2,1310.0566,922.9213
1,512,720,3,1259.8519,881.5960
1,512,720,4,1229.6503,864.2363
1,512,720,5,1273.5444,897.2203
1,512,720,6,1165.8959,882.7886
1,512,720,7,1220.2080,989.2257
1,512,720,8,1288.4496,929.7614
1,512,720,9,1207.5622,921.6834
1,512,720,10,1297.2282,900.8655
1,512,1024,1,1193.5549,1260.3039
1,512,1024,2,1157.7921,1167.1982
1,512,1024,3,1159.5684,1167.4726
1,512,1024,4,1176.9654,1175.5254
1,512,1024,5,1331.1868,1174.2373
1,512,1024,6,1226.1738,1176.6704
1,512,1024,7,1193.9979,1138.8817
1,512,1024,8,1320.2410,1137.0464
1,512,1024,9,1213.7319,1215.5543
1,512,1024,10,1188.6584,1161.8747
4,2048,24,1,3078.8374,1593.0455
4,2048,24,2,2992.7824,1491.7810
4,2048,24,3,2962.1546,1444.1753
4,2048,24,4,3152.2086,1426.5631
4,2048,24,5,3088.1221,1732.3989
4,2048,24,6,3043.0847,1685.2731
4,2048,24,7,3079.2931,1520.7200
4,2048,24,8,3129.4877,1484.5171
4,2048,24,9,3173.7924,1658.6618
4,2048,24,10,3325.1683,1640.4217
4,2048,129,1,3209.6845,1893.0238
4,2048,129,2,3472.2149,1821.6333
4,2048,129,3,3567.4472,1859.4905
4,2048,129,4,3551.7117,1997.3252
4,2048,129,5,2985.5613,1745.8247
4,2048,129,6,3305.8207,1745.1994
4,2048,129,7,3268.7759,1809.6340
4,2048,129,8,3389.7696,1933.5203
4,2048,129,9,3247.7389,1807.9258
4,2048,129,10,3261.4306,1860.4835
4,2048,336,1,3130.6887,2110.5020
4,2048,336,2,3283.3430,2102.3160
4,2048,336,3,3258.2242,2092.0862
4,2048,336,4,3243.1032,2136.9123
4,2048,336,5,2993.2338,1978.4330
4,2048,336,6,3411.1943,1969.1828
4,2048,336,7,3213.6621,2167.0016
4,2048,336,8,3043.7578,1963.3246
4,2048,336,9,2937.7339,1955.2442
4,2048,336,10,3118.7830,1995.1484
4,2048,720,1,3818.2986,2772.3732
4,2048,720,2,3216.5815,2544.4813
4,2048,720,3,3076.7056,2580.9492
4,2048,720,4,2941.3600,2640.2803
4,2048,720,5,3084.0276,2479.0396
4,2048,720,6,3074.6139,2526.9316
4,2048,720,7,3061.0703,2582.7480
4,2048,720,8,3166.2328,2871.9339
4,2048,720,9,3170.8594,3074.0632
4,2048,720,10,3185.4241,2882.1331
4,2048,1024,1,2980.9326,2944.5748
4,2048,1024,2,3242.0510,2969.6599
4,2048,1024,3,3090.3288,3214.2984
4,2048,1024,4,3128.4073,3309.7227
4,2048,1024,5,2917.4646,3129.9015
4,2048,1024,6,2986.1122,3003.3281
4,2048,1024,7,2994.8422,2992.8697
4,2048,1024,8,2930.5938,2954.1980
4,2048,1024,9,3142.5923,3121.6845
4,2048,1024,10,3250.1448,2873.8203
```

AI disclosure: OpenAI Codex assisted with the implementation, benchmark execution and write-up. These measurements come from a local run on synthetic inputs using pretrained weights. No upstream endorsement is implied.
