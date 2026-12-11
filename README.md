# Patient-Independent Evaluation of Accuracy–Efficiency Trade-offs in Breast Ultrasound Segmentation

Code, data splits, per-image results and analysis scripts for the manuscript of the same title (in preparation). The study compares a MobileNetV2-UNet (ImageNet-pretrained MobileNetV2 encoder, depthwise-separable decoder, 2.38 M parameters) with U-Net, Attention U-Net and an ImageNet-pretrained ResNet18-UNet on BUS-BRA. All models are trained with the same protocol and evaluated on a **patient-level** split.

> **Earlier version.** This work follows our Research Square preprint *Lightweight U-Net for Breast Ultrasound Image Segmentation* ([doi:10.21203/rs.3.rs-6768159/v1](https://doi.org/10.21203/rs.3.rs-6768159/v1)). That preprint used a different model and an **image-level** split, so images of one patient could fall in both training and evaluation sets, and it reported validation-set scores. Its numbers are not comparable to the results below. Its notebooks and README are kept unchanged in [`legacy-v1/`](legacy-v1/) for reference only.

## Data split

- `splits/{train,val,test}.csv`: grouped by the BUS-BRA `Case` (patient) identifier and stratified by the patient's pathology. Code in `utils/splits.py`: `sklearn.model_selection.train_test_split`, seed 42, 70/15/15 of patients.
- `python scripts/verify_splits.py` checks the overlaps. Its output is in `results/v2/verify_splits_output.txt`. There is zero patient and zero image overlap for train–val, train–test and val–test.

| Split | Patients | Images | Images benign / malignant | Patients benign / malignant |
|---|---|---|---|---|
| Train | 744 | 1,315 | 889 / 426 | 505 / 239 |
| Val | 160 | 282 | 191 / 91 | 108 / 52 |
| Test | 160 | 278 | 188 / 90 | 109 / 51 |

BUS-BRA has 1,064 patients and 1,875 images. 811 patients have two images.

## Protocol

- **Input:** grayscale image replicated to 3 channels, resized to 256×256 and scaled to [0, 1]. No ImageNet mean/std normalisation is applied, for any model.
- **Training:**
  - Adam (lr 1e-4, weight decay 5e-4), batch size 8, 80 epochs, `ReduceLROnPlateau` (factor 0.1, patience 3) on validation TA-IoU.
  - Pretrained encoders are fully fine-tuned. There is no early stopping.
  - Each model is trained 3 times, with seeds 43–45.
- **Loss:** 0.5 · BCE-with-logits + 0.5 · (1 − soft Dice). The soft Dice is per image, with a squared denominator (Σp² + Σg²) and ε = 1e-6 in both numerator and denominator, averaged over the batch (`utils/metric.py`).
- **Checkpoint selection:** the epoch with the highest validation TA-IoU.
- **Metrics:** per test image, from sigmoid probabilities thresholded at 0.5.
  - Dice.
  - IoU@0.5: foreground IoU (`iou50`).
  - TA-IoU (`miou_mt`): the IoU averaged over thresholds 0.50:0.05:0.95. Earlier versions called this "mIoU".

## Results (held-out test split, 160 patients / 278 images)

| Model | Dice (%) | IoU@0.5 (%) | TA-IoU (%) | Params (M) | GMACs |
|---|---|---|---|---|---|
| U-Net | 83.90 ± 0.57 | 75.02 ± 0.72 | 71.55 ± 0.49 | 7.76 | 13.75 |
| Attention U-Net | 85.13 ± 0.61 | 76.79 ± 0.83 | 72.86 ± 0.79 | 7.89 | 13.95 |
| ResNet18-UNet | **87.69 ± 0.51** | **80.14 ± 0.61** | **76.62 ± 0.45** | 12.69 | 3.43 |
| MobileNetV2-UNet | 87.54 ± 0.14 | 79.72 ± 0.19 | 75.91 ± 1.28 | **2.38** | **0.50** |

Each value is the image-averaged metric, given as mean ± sample std over the 3 training seeds (`scripts/make_table1.py`; output in `results/v2/table1_output.txt`).

**Patient-level comparisons** (`scripts/stats.py`; output in `results/v2/stats_output.txt`):
- The unit is the patient (n = 160). Each patient's value is the per-image Dice averaged over seeds, then over that patient's images.
- Primary test: paired t-test. Sensitivity analysis: Wilcoxon signed-rank test.
- Holm correction is applied over the 3 comparisons of MobileNetV2-UNet with each baseline.
- The 95% CI comes from a patient bootstrap: 10,000 resamples, percentile method, `numpy.random.default_rng(0)`.
- This analysis plan was fixed after the results were first seen.

| MobileNetV2-UNet minus | Δ Dice (pp) | 95% bootstrap CI | t-test p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|
| U-Net | +3.54 | [+2.37, +4.80] | 1.8e-7 | 9.9e-7 |
| Attention U-Net | +2.23 | [+1.21, +3.33] | 1.6e-4 | 8.2e-3 |
| ResNet18-UNet | −0.21 | [−0.65, +0.26] | 0.38 | 5.7e-3 (favours ResNet18-UNet) |

A non-significant t-test does not show that the two models are equivalent.

**Speckle robustness:**
- Simulated multiplicative speckle I·(1+n), n ~ N(0, σ²), clipped to [0, 1], for σ² ≤ 0.20 (`utils/evaluate.py`).
- Figure: `results/v2/speckle_degradation.pdf`, showing the mean ± 1 SD over the 3 seeds. Values are in `results/v2/speckle_*.csv`.

**Latency** (batch 1, float32, random weights; `experiments/v2/6_latency_retiming_v2.ipynb`). Each device was timed in 3 independent Colab sessions, with 200 timed passes per model after 10 warm-ups. The table shows the median over sessions of the per-session medians, with the range across sessions in brackets:

| Model | CPU, 4 threads (ms) | T4 GPU (ms) |
|---|---|---|
| U-Net | 150.5 [110.7, 153.5] | 5.97 [5.93, 6.01] |
| Attention U-Net | 163.0 [120.0, 175.1] | 6.56 [6.55, 6.64] |
| ResNet18-UNet | 58.7 [43.5, 59.1] | 3.65 [3.40, 4.13] |
| MobileNetV2-UNet | 26.4 [22.1, 27.1] | 6.23 [5.93, 6.38] |

- **MobileNetV2-UNet vs ResNet18-UNet, within each session:** 45.0–50.8% of the latency on CPU, but 154–175% on the T4 GPU, so there is no GPU-latency advantage.
- **Per-session files:** `results/v2/timing/{cpu,gpu}_session_*.json`. Run `python summarize_timing.py` inside `results/v2/timing/` to reproduce the summary (`timing_summary.txt`).
- **Discarded run:** an earlier run on the standard T4 VM used 4 threads on 2 logical CPUs, so its CPU timings are invalid (`DISCARDED_session_fcd6624e.md`). The single-session numbers from the first analysis (`results/v2/cpu_latency.json`, `gpu_latency_all.json`) are superseded.

## Hardware

- **Training:** Google Colab GPUs (A100, L4 or T4, assigned by availability). The GPU used for each run was not logged.
- **Inference benchmarks:**
  - CPU: Colab CPU High-RAM runtimes with 8 logical CPUs (2 sessions on Intel Xeon @ 2.20 GHz, 1 on AMD EPYC 7B12), 4 threads, PyTorch 2.14.1.
  - GPU: NVIDIA Tesla T4, PyTorch 2.14.1, CUDA 13.0.
  - Pinned versions are in `requirements.txt`.

## Reproduce

1. `experiments/v2/1_mobilenetv2_unet_v2.ipynb` … `4_resnet18_unet_v2.ipynb`: train each model and write the per-image results (clean and speckle) for the test and validation splits.
2. `experiments/v2/5_analysis_v2.ipynb`: parameters, MACs, the first latency measurement, and the merged per-image file.
3. `experiments/v2/6_latency_retiming_v2.ipynb`: latency over 3 independent sessions.
4. From `results/v2/`:
   - `python ../../scripts/make_table1.py U-Net_per_image.csv Attention_U-Net_per_image.csv ResNet18-UNet_per_image.csv MobileNetV2-UNet_per_image.csv`
   - `python ../../scripts/stats.py *_per_image.csv`
   - `python ../../scripts/make_speckle_fig.py`
5. `python scripts/verify_splits.py`

## Data

BUS-BRA (Gómez-Flores et al., *Medical Physics*, 2024) is a public, de-identified dataset. Download it from the authors' release. The notebooks fetch it with `kagglehub`.

## Citation

The manuscript citation will be added on publication. Earlier preprint:

```bibtex
@article{qiu2025lightweight,
  title   = {Lightweight U-Net for Breast Ultrasound Image Segmentation},
  author  = {Qiu, Wenyang and Hamburg, Ethan and Zhou, Yinkun and Esmaeili Salehani, Yaser},
  journal = {Research Square preprint},
  year    = {2025},
  doi     = {10.21203/rs.3.rs-6768159/v1}
}
```

## License

For academic research purposes.
