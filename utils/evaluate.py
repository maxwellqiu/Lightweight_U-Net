"""
Per-image test-set evaluation, clean and under simulated speckle.

Writes one row per (model, seed, image, sigma2) so that the paper's table,
the speckle figure, and the patient-level statistics all come from one file.

    from utils.evaluate import evaluate_per_image
    evaluate_per_image(model, test_df, device, model_name="MobileNetV2-UNet",
                       seed=43, out_csv="results/per_image.csv")

Metrics per image (sigmoid output, no batch averaging):
    dice, prec, iou50 : thresholded at 0.5
    miou_mt           : lesion IoU averaged over thresholds 0.5..0.95 (step 0.05)
                        -- this is what utils/metric.py calls "mIoU"
"""

import os
import zlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

def add_speckle(img, sigma2, seed):
    """Eq. (2): I' = I(1 + n), n ~ N(0, sigma2), clipped to [0, 1].
    One noise field per image, shared by the three replicated grey channels,
    applied to the 256x256 network input. Seeded per image so every model and
    training seed sees the same realisation."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n = torch.randn((1, *img.shape[-2:]), generator=g) * (sigma2 ** 0.5)
    return (img * (1.0 + n.to(img.device))).clamp(0.0, 1.0)

SIGMA2_LEVELS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
MT_THRESHOLDS = np.arange(0.5, 0.96, 0.05)


def _per_sample(probs, tgt):
    """Return dict of per-sample metric arrays (no .mean())."""
    def counts(bp):
        tp = (bp * tgt).sum((1, 2, 3))
        fp = (bp * (1 - tgt)).sum((1, 2, 3))
        fn = ((1 - bp) * tgt).sum((1, 2, 3))
        return tp, fp, fn

    tp, fp, fn = counts((probs > 0.5).float())
    out = {
        "dice":  2 * tp / (2 * tp + fp + fn + 1e-6),
        "prec":  tp / (tp + fp + 1e-6),
        "iou50": tp / (tp + fp + fn + 1e-6),
    }
    ious = []
    for t in MT_THRESHOLDS:
        tp_t, fp_t, fn_t = counts((probs > t).float())
        ious.append(tp_t / (tp_t + fp_t + fn_t + 1e-6))
    out["miou_mt"] = torch.stack(ious).mean(0)
    return {k: v.cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def evaluate_per_image(model, test_df, device, model_name, seed,
                       out_csv, dataset_cls, transform, batch_size=8,
                       sigma2_levels=SIGMA2_LEVELS):
    """Evaluate `model` on every image of `test_df` at every noise level."""
    model.eval().to(device)
    ds = dataset_cls(test_df, (256, 256), transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    files = test_df["image_file"].tolist() if "image_file" in test_df \
        else [os.path.basename(p) for p in test_df["image_path"]]
    cases = test_df["case"].tolist()

    rows = []
    for s2 in sigma2_levels:
        i0 = 0
        for imgs, msks in loader:
            imgs, msks = imgs.to(device), msks.to(device)
            if s2 > 0:
                # seed per image, identical for every model / training seed
                imgs = torch.stack([
                    add_speckle(im, s2, seed=zlib.crc32(files[i0 + k].encode()))
                    for k, im in enumerate(imgs)])
            m = _per_sample(torch.sigmoid(model(imgs)), msks)
            for k in range(imgs.shape[0]):
                rows.append({"model": model_name, "seed": seed,
                             "image_file": files[i0 + k], "case": cases[i0 + k],
                             "sigma2": s2,
                             **{key: float(m[key][k]) for key in m}})
            i0 += imgs.shape[0]

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    header = not os.path.exists(out_csv)
    df.to_csv(out_csv, mode="a", index=False, header=header)
    clean = df[df.sigma2 == 0]
    print(f"{model_name} seed {seed}: Dice {100*clean.dice.mean():.2f}  "
          f"IoU@0.5 {100*clean.iou50.mean():.2f}  "
          f"mIoU(mt) {100*clean.miou_mt.mean():.2f}  "
          f"Prec {100*clean.prec.mean():.2f}  (n={len(clean)})")
    return df
