"""Figure: test Rank-1 of every training run (seed) against average pooling, one panel per backbone.
Reads results/val_test_runs.csv (one row per trained model). Run from the repo folder:
    python report/make_test_figure.py
Writes results/test_accuracy.pdf and .png (Figure 1).
"""
import os
import matplotlib.pyplot as plt
import pandas as pd

runs = pd.read_csv("results/val_test_runs.csv")
AVERAGE_POOLING = {"S224": 90.23, "L384": 92.56}  # test Rank-1, no training (Table 1)
COLORS = {"S224": "#257de0", "L384": "#f47230"}
TITLES = {"S224": "MegaDescriptor-S-224", "L384": "MegaDescriptor-L-384"}
ROWS = [("Self-attention", "Self-attention"),
        ("Self-attention + ArcFace (s=16, m=0.5)", "Self-attention\n+ ArcFace")]
INK, MUTED = "#333333", "#777777"
STEP = 0.17  # vertical spread for runs with the same accuracy

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.55), sharex=True)

for ax, bb in zip(axes, ["S224", "L384"]):
    c, base = COLORS[bb], AVERAGE_POOLING[bb]
    labels = ["Average pooling"] + [label for _, label in ROWS]
    ys = list(range(len(labels)))[::-1]  # first row at the top
    ax.axvline(base, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.plot(base, ys[0], marker="*", ms=9, color=c, mec="white", mew=0.7, ls="none", zorder=4)
    ax.annotate(f"{base:.2f}", (1.01, ys[0]), xycoords=("axes fraction", "data"), va="center",
                fontsize=6.8, color=INK)
    for (method, _), y in zip(ROWS, ys[1:]):
        test = runs[(runs["bb"] == bb) & (runs["method"] == method)]["test"]
        for value, count in test.round(2).value_counts().items():  # ties sit one above the other
            offsets = [(k - (count - 1) / 2) * STEP for k in range(count)]
            ax.plot([value] * count, [y + o for o in offsets], marker="o", ms=3.8, color=c, alpha=0.5,
                    mec="none", ls="none", zorder=3)
        ax.plot([test.mean()] * 2, [y - 0.3, y + 0.3], color=c, lw=2.0, solid_capstyle="round", zorder=2)
        ax.annotate(f"{test.mean():.2f}", (1.01, y), xycoords=("axes fraction", "data"), va="center",
                    fontsize=6.8, color=INK)
    ax.set_yticks(ys, labels)
    ax.set_ylim(ys[-1] - 0.55, ys[0] + 0.55)
    ax.set_title(TITLES[bb], loc="left", fontsize=7.3, color=INK, pad=3)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#444444", length=2.5)
    ax.tick_params(axis="y", length=0, labelsize=6.9)

axes[-1].set(xlim=(85.5, 94.5), xticks=[86, 88, 90, 92, 94], xlabel="Test Rank-1 (%)")
axes[0].annotate("mean", (1.01, 1.0), xycoords="axes fraction", fontsize=6.3, color=MUTED, va="bottom")
handles = [plt.Line2D([], [], color="#666666", marker="o", ms=3.8, alpha=0.5, mec="none", ls="none",
                      label="one seed"),
           plt.Line2D([], [], color="#666666", marker="|", ms=8, mew=2.0, ls="none", label="mean of 5 seeds"),
           plt.Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="average pooling")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.3,
           columnspacing=1.2, bbox_to_anchor=(0.55, 0.0))
fig.tight_layout(pad=0.3, rect=(0, 0.06, 0.95, 1))
os.makedirs("results", exist_ok=True)
fig.savefig("results/test_accuracy.pdf")
fig.savefig("results/test_accuracy.png", dpi=300)
