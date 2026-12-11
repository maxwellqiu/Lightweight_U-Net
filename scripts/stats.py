"""
Patient-level statistics for the paper, from the per-image result files.

    python scripts/stats.py results/v2/*_per_image.csv

Produces:
  1. Table 1 numbers: mean +/- std over training seeds of the image-averaged
     metric (Dice, IoU@0.5 = `iou50`, TA-IoU = `miou_mt`, the IoU averaged over
     thresholds 0.50:0.05:0.95), and the image-averaged Dice differences.
  2. Paired tests, patient as the independent unit:
       per-image Dice -> mean over seeds -> mean within patient
       -> primary: paired t-test; sensitivity: Wilcoxon signed-rank;
          MobileNetV2-UNet vs each baseline, Holm correction over these
          3 comparisons (family = 3), applied to each test separately.
     The analysis plan was fixed after the results were first seen (post hoc).
  3. Bootstrap 95% CI of the patient-level Dice difference (proposed minus
     each baseline, percentage points): 10,000 resamples of patients with
     replacement, percentile interval, numpy default_rng(0).
  4. Speckle: Dice and retention per sigma2, mean and std over seeds (for the
     figure), plus the same 3 comparisons at sigma2 = 0.20 as a separate
     Holm family of 3.
"""

import sys
import numpy as np
import pandas as pd
from scipy import stats

PROPOSED = "MobileNetV2-UNet"
BASELINES = ["U-Net", "Attention U-Net", "ResNet18-UNet"]
METRICS = ["dice", "iou50", "miou_mt"]
LABELS = {"dice": "Dice", "iou50": "IoU@0.5", "miou_mt": "TA-IoU"}


def table1(df):
    clean = df[df.sigma2 == 0]
    per_seed = clean.groupby(["model", "seed"])[METRICS].mean() * 100
    print("\n== Table 1 (mean ± std over seeds, %) ==")
    for m in [*BASELINES, PROPOSED]:
        r = per_seed.loc[m]
        print(f"{m:18s} " + "  ".join(
            f"{LABELS[k]}: {r[k].mean():5.2f} ± {r[k].std(ddof=1):.2f}" for k in METRICS))
    img = clean.groupby(["model", "image_file"]).dice.mean().unstack("model") * 100
    print("\nImage-averaged Dice difference (proposed − baseline, pp, unrounded inputs):")
    for b in BASELINES:
        print(f"  {PROPOSED} vs {b:18s} {(img[PROPOSED] - img[b]).mean():+.2f}")


def holm(pvals):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def patient_values(df, sigma2=0.0, metric="dice"):
    d = df[df.sigma2 == sigma2]
    per_img = d.groupby(["model", "image_file", "case"])[metric].mean().reset_index()
    per_pat = per_img.groupby(["model", "case"])[metric].mean().unstack("model")
    return per_pat                                     # rows = patients


def paired_tests(per_pat, label):
    n = len(per_pat)
    print(f"\n== Paired tests, {label}: n = {n} patients, "
          f"Holm family = {len(BASELINES)} ==")
    print(f"{'comparison':40s} {'Δ (pp)':>8s} {'t p_raw':>9s} {'t p_adj':>9s} "
          f"{'W p_raw':>9s} {'W p_adj':>9s}")
    rows = []
    for b in BASELINES:
        a, c = per_pat[PROPOSED].values, per_pat[b].values
        rows.append((b, 100 * (a - c).mean(), stats.ttest_rel(a, c).pvalue,
                     stats.wilcoxon(a, c, zero_method="wilcox").pvalue))
    t_adj = holm([r[2] for r in rows])
    w_adj = holm([r[3] for r in rows])
    for (b, delta, pt, pw), ta, wa in zip(rows, t_adj, w_adj):
        print(f"{PROPOSED} vs {b:18s} {delta:+8.2f} {pt:9.2e} {ta:9.2e} "
              f"{pw:9.2e} {wa:9.2e}")
    print("Δ = mean patient-level Dice difference (proposed − baseline). "
          "Primary: paired t-test; sensitivity: Wilcoxon.")


def bootstrap_ci(per_pat, n_boot=10_000, seed=0):
    print(f"\n== Bootstrap 95% CI of patient-level Dice difference "
          f"({n_boot:,} resamples of n = {len(per_pat)} patients) ==")
    for b in BASELINES:
        diff = 100 * (per_pat[PROPOSED] - per_pat[b]).values
        rng = np.random.default_rng(seed)
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"{PROPOSED} vs {b:18s} Δ {diff.mean():+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]"
              f"  baseline better on {(diff < 0).sum()}/{len(diff)} patients")


def speckle(df):
    print("\n== Speckle sweep (Dice %, mean over seeds and images) ==")
    tab = (df.groupby(["model", "sigma2"]).dice.mean().unstack("sigma2") * 100)
    print(tab.round(2).to_string())
    ret = tab.div(tab[0.0], axis=0)
    print("\n== Retention relative to clean ==")
    print(ret.round(4).to_string())
    # Variability over training seeds: per-seed image-averaged Dice and retention.
    seed_dice = df.groupby(["model", "seed", "sigma2"]).dice.mean().unstack("sigma2") * 100
    seed_ret = seed_dice.div(seed_dice[0.0], axis=0)
    dice_sd = seed_dice.groupby("model").std(ddof=1)
    ret_sd = seed_ret.groupby("model").std(ddof=1)
    print("\n== Speckle Dice, std over seeds (pp) ==")
    print(dice_sd.round(2).to_string())
    return tab, ret, dice_sd, ret_sd


if __name__ == "__main__":
    files = sys.argv[1:] or ["results/per_image.csv"]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n_seeds = df.groupby("model").seed.nunique()
    assert (n_seeds == n_seeds.iloc[0]).all(), n_seeds
    table1(df)
    clean = patient_values(df, 0.0)
    paired_tests(clean, "clean test split")
    bootstrap_ci(clean)
    tab, ret, dice_sd, ret_sd = speckle(df)
    paired_tests(patient_values(df, 0.20), "sigma2 = 0.20")
    tab.to_csv("results/speckle_dice.csv")
    ret.to_csv("results/speckle_retention.csv")
    dice_sd.to_csv("results/speckle_dice_sd.csv")
    ret_sd.to_csv("results/speckle_retention_sd.csv")
