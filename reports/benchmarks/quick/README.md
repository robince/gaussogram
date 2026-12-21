# Transform runtime benchmark

Run: 2026-12-21T22:10:17Z on macOS-27.2.1-arm64-arm-64bit-Mach-O; arm64.

Warm forward calls include Python overhead and output allocation. Setup and one-shot
timings are separate. Shading shows the interquartile range of batch-average timings.
Methods differ in resolution, boundary handling, precision and output size;
these are implementation comparisons, not equal-accuracy comparisons.

Full configuration, versions, warnings, thread settings, and raw samples: [results.json](results.json).
Machine-readable phase timings: [results.csv](results.csv).

![comparison.png](comparison.png)

![gaussogram.png](gaussogram.png)

| Method and settings | N | Forward ms | Setup ms | One-shot ms | Coefficients | Output MiB |
|---|---:|---:|---:|---:|---:|---:|
| gaussogram dyadic_real bpo=1 gaussian top=wide | 256 | 0.0011 | 0.0148 | 0.0017 | 129 | 0.002 |
| gaussogram dyadic_real bpo=4 gaussian top=wide | 256 | 0.0010 | 0.0187 | 0.0017 | 129 | 0.002 |
| gaussogram dyadic_dual_real bpo=1 gaussian top=wide | 256 | 0.0013 | 0.0227 | 0.0021 | 255 | 0.004 |
| gaussogram dyadic_dual_real bpo=4 gaussian top=wide | 256 | 0.0012 | 0.0351 | 0.0020 | 255 | 0.004 |
| dwt wavelet=haar | 256 | 0.0173 | — | — | 256 | 0.002 |
| dwt wavelet=sym8 | 256 | 0.0138 | — | — | 256 | 0.002 |
| cwt wavelet=cmor1.5-1.0, voices=12 | 256 | 3.5912 | — | — | 18688 | 0.285 |
| stockwell  | 256 | 0.1805 | — | — | 33024 | 0.504 |
| stft window=64, overlap=0.5 | 256 | 0.0346 | — | — | 231 | 0.004 |
| gaussogram dyadic_real bpo=1 gaussian top=wide | 1024 | 0.0037 | 0.0459 | 0.0045 | 513 | 0.008 |
| gaussogram dyadic_real bpo=4 gaussian top=wide | 1024 | 0.0034 | 0.0605 | 0.0041 | 513 | 0.008 |
| gaussogram dyadic_dual_real bpo=1 gaussian top=wide | 1024 | 0.0050 | 0.0778 | 0.0062 | 1023 | 0.016 |
| gaussogram dyadic_dual_real bpo=4 gaussian top=wide | 1024 | 0.0045 | 0.1225 | 0.0056 | 1023 | 0.016 |
| dwt wavelet=haar | 1024 | 0.0233 | — | — | 1024 | 0.008 |
| dwt wavelet=sym8 | 1024 | 0.0267 | — | — | 1024 | 0.008 |
| cwt wavelet=cmor1.5-1.0, voices=12 | 1024 | 12.7516 | — | — | 99328 | 1.516 |
| stockwell  | 1024 | 3.1742 | — | — | 525312 | 8.016 |
| stft window=64, overlap=0.5 | 1024 | 0.0382 | — | — | 1023 | 0.016 |
| gaussogram dyadic_real bpo=1 gaussian top=wide | 4096 | 0.0166 | 0.1698 | 0.0177 | 2049 | 0.031 |
| gaussogram dyadic_real bpo=4 gaussian top=wide | 4096 | 0.0154 | 0.2296 | 0.0164 | 2049 | 0.031 |
| gaussogram dyadic_dual_real bpo=1 gaussian top=wide | 4096 | 0.0236 | 0.2989 | 0.0252 | 4095 | 0.062 |
| gaussogram dyadic_dual_real bpo=4 gaussian top=wide | 4096 | 0.0211 | 0.4749 | 0.0228 | 4095 | 0.062 |
| dwt wavelet=haar | 4096 | 0.0338 | — | — | 4096 | 0.031 |
| dwt wavelet=sym8 | 4096 | 0.0692 | — | — | 4096 | 0.031 |
| cwt wavelet=cmor1.5-1.0, voices=12 | 4096 | 56.1425 | — | — | 495616 | 7.562 |
| stockwell  | 4096 | 59.2325 | — | — | 8392704 | 128.062 |
| stft window=64, overlap=0.5 | 4096 | 0.0527 | — | — | 4191 | 0.064 |
