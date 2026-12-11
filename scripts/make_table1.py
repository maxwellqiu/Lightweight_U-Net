"""Build Table 1 (segmentation panel) of the paper from the per-image result files.

Usage:
    python make_table1.py U-Net_per_image.csv Attention_U-Net_per_image.csv \
                          ResNet18-UNet_per_image.csv MobileNetV2-UNet_per_image.csv

Each CSV has one row per (model, seed, image, sigma2), as written by utils/evaluate.py.
For every model: per-seed mean over clean test images (x100), then mean and
sample std (ddof=1) over seeds. The best mean in each column is set in bold.
Columns: Dice, IoU@0.5 (`iou50`, foreground IoU of the sigmoid probabilities
thresholded at 0.5) and TA-IoU (`miou_mt`, IoU averaged over thresholds
0.50:0.05:0.95). Also prints the image-averaged Dice gaps quoted in the text,
computed from unrounded values.
"""
import sys
import pandas as pd

ORDER = ["U-Net", "Attention U-Net", "ResNet18-UNet", "MobileNetV2-UNet"]
PRETRAINED = {"ResNet18-UNet", "MobileNetV2-UNet"}
METRICS = ["dice", "iou50", "miou_mt"]


def summarise(df):
    clean = df[df.sigma2 == 0]
    per_seed = clean.groupby(["model", "seed"])[METRICS].mean() * 100
    n_seeds = per_seed.groupby("model").size()
    if (n_seeds != 3).any():
        print(f"WARNING: expected 3 seeds per model, got {n_seeds.to_dict()}", file=sys.stderr)
    n_img = clean.groupby("model").image_file.nunique()
    if (n_img != 278).any():
        print(f"WARNING: expected 278 test images per model, got {n_img.to_dict()}", file=sys.stderr)
    return per_seed.groupby("model").mean(), per_seed.groupby("model").std(ddof=1)


def latex_rows(mean, std):
    models = [m for m in ORDER if m in mean.index]
    best = {m: mean.loc[models, m].idxmax() for m in METRICS}
    rows = []
    for model in models:
        name = model + (r"$^\dagger$" if model in PRETRAINED else "")
        cells = []
        for m in METRICS:
            v = f"{mean.loc[model, m]:.2f}\\pm{std.loc[model, m]:.2f}"
            cells.append(f"$\\mathbf{{{v}}}$" if best[m] == model else f"${v}$")
        rows.append(f"{name} & " + " & ".join(cells) + r"\\")
    return rows


if __name__ == "__main__":
    df = pd.concat([pd.read_csv(f) for f in sys.argv[1:]], ignore_index=True)
    mean, std = summarise(df)
    print("% ---- Table 1, segmentation panel ----")
    print("\n".join(latex_rows(mean, std)))
    if "MobileNetV2-UNet" in mean.index:
        print("\n% ---- Dice gaps for Sec. 4.1 (MobileNetV2-UNet minus baseline, pp) ----")
        for b in ORDER[:3]:
            if b in mean.index:
                print(f"% {b:16s} {mean.loc['MobileNetV2-UNet', 'dice'] - mean.loc[b, 'dice']:+.2f}")
