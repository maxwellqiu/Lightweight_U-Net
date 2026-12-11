# Discarded run: session fcd6624e (2026-12-11 18:44 UTC)

Standard Colab T4 runtime: Intel Xeon @ 2.00GHz with **2 logical CPUs**, but 4 CPU threads requested.
The thread oversubscription invalidates the CPU timings, so this run is not used. GPU timings are kept here only for reference.

| Model | CPU median [IQR] ms | GPU median [IQR] ms |
|---|---|---|
| U-Net | 321.6 [308.8, 370.0] | 6.15 [6.12, 6.22] |
| Attention U-Net | 347.1 [331.4, 368.6] | 6.77 [6.70, 6.80] |
| ResNet18-UNet | 126.9 [122.7, 133.3] | 3.38 [3.30, 3.50] |
| MobileNetV2-UNet | 74.6 [69.8, 85.0] | 5.91 [5.74, 6.20] |

The notebook now asserts `os.cpu_count() >= 4` and runs on a High-RAM T4 runtime.
