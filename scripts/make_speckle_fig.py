"""Fig. 1: Dice and Dice retention under simulated speckle (full text width).

    cd results/v2 && python ../../scripts/make_speckle_fig.py

Reads speckle_{dice,retention}{,_sd}.csv written by scripts/stats.py.
Lines: mean over 3 training seeds (seeds 43-45); shaded band: +/-1 SD over
the 3 seeds. Markers and line styles differ per model so the figure stays
readable in grayscale print.
"""
import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["U-Net", "Attention U-Net", "ResNet18-UNet", "MobileNetV2-UNet"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
STYLES = ["-", "--", "-.", ":"]

load = lambda f, k=1: pd.read_csv(f, index_col=0) * k
panels = [(load("speckle_dice.csv"), load("speckle_dice_sd.csv"), "Dice (%)"),
          (load("speckle_retention.csv", 100), load("speckle_retention_sd.csv", 100),
           "Dice retention (%)")]
x = [float(c) for c in panels[0][0].columns]

plt.rcParams.update({"font.size": 10, "font.family": "serif", "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7))
for ax, (mean, sd, ylab) in zip(axes, panels):
    for name, c, mk, ls in zip(ORDER, COLORS, MARKERS, STYLES):
        m, s = mean.loc[name].values, sd.loc[name].values
        ax.fill_between(x, m - s, m + s, color=c, alpha=0.18, linewidth=0)
        ax.plot(x, m, color=c, marker=mk, markersize=4.5, linewidth=1.6, linestyle=ls,
                label=name)
    ax.set_xlabel(r"Speckle variance $\sigma^2$")
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.02), handlelength=2.6)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("speckle_degradation.pdf", bbox_inches="tight")
fig.savefig("speckle_degradation.png", dpi=200, bbox_inches="tight")
