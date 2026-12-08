"""
Figures for the final presentation's results slides.

Reads results/val_test_runs.csv (from src/experiments/compute_numbers.py) and results/frame_removal_runs.csv
(from src/experiments/frame_removal_experiment.py). Run from the repo folder:

    python -m src.experiments.results_for_presentation

Writes:
    results/seed_results.png         test Rank-1 of every seed, S-224 (seed chosen by validation ringed)
    results/larger_backbone.png      the same for S-224 and L-384
    results/frame_weight_effect.png  validation Rank-1 after removing highest/random/lowest-weighted frames, S-224
    results/final_improvement.png    ablation: frame weights only vs. value layer only, both backbones
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 13})


def seed_figure(runs, out, bbs):

    BASE = {"S224": 90.23, "L384": 92.56}
    COL = {"S224": "#257de0", "L384": "#f47230"}
    NAME = {"S224": "MegaDescriptor-S-224", "L384": "MegaDescriptor-L-384"}
    INK, MUTED = "#333333", "#777777"
    ROWS = [("Self-attention", "Self-attention"),
            ("Self-attention + ArcFace (s=16, m=0.5)", "Self-attention\n+ ArcFace")]
    STEP = 0.14
    fig, axes = plt.subplots(len(bbs), 1, figsize=(10, 4.3 * len(bbs) ** 0.8), sharex=True, squeeze=False)
    for ax, bb in zip(axes[:, 0], bbs):
        C, base = COL[bb], BASE[bb]
        ys = [2, 1, 0]
        ax.axvline(base, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.plot(base, ys[0], marker="*", ms=17, color=C, mec="white", mew=1, ls="none", zorder=4)
        ax.annotate(f"{base:.2f}", (1.01, ys[0]), xycoords=("axes fraction", "data"), va="center", color=INK)
        labels = ["Average pooling\n(20 frames)"]
        for (method, short), y in zip(ROWS, ys[1:]):
            r = runs[(runs.bb == bb) & (runs.method == method)].copy()
            labels.append(f"{short}\n(~{r.eff_frames.mean():.1f} frames)")
            r["t"] = r.test.round(2)
            chosen = r.loc[r.val.idxmax()]
            right = chosen.test > r.test.mean()
            for value, g in r.groupby("t"):
                n = len(g)
                for k, (_, row) in enumerate(g.iterrows()):
                    yy = y + (k - (n - 1) / 2) * STEP
                    ax.plot(value, yy, marker="o", ms=8, color=C, alpha=0.5, mec="none", ls="none", zorder=3)
                    if row.weights == chosen.weights:
                        seed = row.weights.split("seed")[-1].split(".")[0]
                        ax.plot(value, yy, marker="o", ms=15, mfc="none", mec=INK, mew=1.6, ls="none", zorder=5)
                        ax.annotate(f"seed {seed}: {row.test:.2f}%", (value, yy), xytext=(10 if right else -10, 12),
                                    textcoords="offset points", ha="left" if right else "right", va="bottom", fontsize=10.5, color=INK)
            ax.plot([r.test.mean()] * 2, [y - 0.28, y + 0.28], color=C, lw=3.2, solid_capstyle="round", zorder=2)
            ax.annotate(f"{r.test.mean():.2f}", (1.01, y), xycoords=("axes fraction", "data"), va="center", color=INK)
        ax.set_yticks(ys, labels)
        ax.set_ylim(-0.55, 2.55)
        ax.set_title(NAME[bb], loc="left", color=INK, fontsize=13)
        ax.annotate("mean", (1.01, 1.0), xycoords="axes fraction", fontsize=11, color=MUTED, va="bottom")
        ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ["left", "bottom"]: ax.spines[s].set_color("#999999")
        ax.tick_params(axis="y", length=0)
    ax.set(xlim=(85.5, 94.5), xticks=[86, 88, 90, 92, 94])
    ax.set_xlabel("Test Rank-1 (%)")
    h = [plt.Line2D([], [], color="#666", marker="o", ms=8, alpha=0.5, mec="none", ls="none", label="one seed"),
         plt.Line2D([], [], color="#666", marker="o", ms=11, mfc="none", mec=INK, mew=1.6, ls="none", label="seed chosen by validation"),
         plt.Line2D([], [], color="#666", marker="|", ms=14, mew=3, ls="none", label="mean of 5 seeds"),
         plt.Line2D([], [], color=MUTED, lw=1.2, ls=(0, (4, 3)), label="average pooling")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.52, 0.0))
    fig.tight_layout(rect=(0, 0.07 / len(bbs) ** 0.6, 0.95, 1))
    fig.savefig(out, dpi=250)
    plt.close(fig)


def frame_removal_figure(d, out, BBS):

    d = d[d.scorer == "model"]
    m = d.groupby(["bb", "k", "removed"]).agg(rank1=("rank1", "mean"), w=("weight_removed", "mean")).reset_index()
    INK, MUTED = "#333333", "#777777"
    STYLE = {"highest-weighted": ("#257de0", "o", "Highest-weighted frames"),
             "random": ("#f47230", "s", "Random frames"),
             "lowest-weighted": ("#00b894", "^", "Lowest-weighted frames")}
    NAME = {"S224": "MegaDescriptor-S-224", "L384": "MegaDescriptor-L-384"}
    fig, axes = plt.subplots(1, len(BBS), figsize=(5.8 * len(BBS) + 1.5, 4.8), squeeze=False)
    axes = axes[0]
    for ax, bb in zip(axes, BBS):
        g = m[m.bb == bb]
        full = g[g.k == 0].rank1.iloc[0]
        for key, (c, mk, lab) in STYLE.items():
            s = pd.concat([g[g.k == 0], g[g.removed == key]]).sort_values("k")
            ax.plot(s.k, s.rank1, color=c, marker=mk, ms=8, lw=2, label=lab, zorder=3)
        hi = g[(g.removed == "highest-weighted") & (g.k == 5)].iloc[0]
        ra = g[(g.removed == "random") & (g.k == 5)].iloc[0]
        ax.annotate(f"top 5 = {hi.w*100:.0f}% of weight\n{hi.rank1:.2f}% vs. random {ra.rank1:.2f}%",
                    (5, hi.rank1), xytext=(-25, -70), textcoords="offset points",
                    ha="right", va="top", fontsize=10.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.set_title(NAME[bb], loc="left", color=INK, fontsize=13)
        ax.set_xticks([0, 1, 3, 5, 10])
        ax.set_xlabel("Frames removed (out of 20)")
        lo = min(g.rank1) - 2.5
        ax.set_ylim(lo, max(g.rank1) + 1)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ["left", "bottom"]: ax.spines[s].set_color("#999999")
    axes[0].set_ylabel("Validation Rank-1 (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=250)
    plt.close(fig)


def ablation_figure(runs, out):

    BASE = {"S224": 90.23, "L384": 92.56}
    COL = {"S224": "#257de0", "L384": "#f47230"}
    NAME = {"S224": "MegaDescriptor-S-224", "L384": "MegaDescriptor-L-384"}
    INK, MUTED = "#333333", "#777777"
    ROWS = [("Average pooling", "Average pooling\n(equal weights, no value layer)"),
            ("Self-attention", "Self-attention\n(learned weights + value layer)"),
            ("Self-attention without value layer", "Frame weights only\n(learned weights)"),
            ("Average pooling + value layer", "Value layer only\n(average, then learned layer)")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ys = [3, 2, 1, 0]
    for bb, dy in [("S224", 0.16), ("L384", -0.16)]:
        c = COL[bb]
        for (method, _), y in zip(ROWS, ys):
            yy = y + dy
            if method == "Average pooling":
                m = BASE[bb]
                ax.plot(m, yy, marker="*", ms=15, color=c, mec="white", mew=1, ls="none", zorder=4)
            else:
                t = runs[(runs.bb == bb) & (runs.method == method)].test
                ax.plot(t, [yy] * len(t), marker="o", ms=6.5, color=c, alpha=0.4, mec="none", ls="none", zorder=3)
                m = t.mean()
                ax.plot([m, m], [yy - 0.12, yy + 0.12], color=c, lw=3.2, solid_capstyle="round", zorder=4)
            up = bb == "S224"
            ax.annotate(f"{m:.2f}", (m, yy), xytext=(0, 10 if up else -10), textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=10.5, color=INK)
    for bb in BASE:
        ax.axvline(BASE[bb], color=COL[bb], lw=1, ls=(0, (4, 3)), alpha=0.7, zorder=1)
    ax.set_yticks(ys, [l for _, l in ROWS])
    ax.set_ylim(-0.7, 3.6)
    ax.set(xlim=(79.5, 95.5), xticks=range(80, 96, 2))
    ax.set_xlabel("Test Rank-1 (%)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    for s in ["left", "bottom"]: ax.spines[s].set_color("#999999")
    ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], color=COL[b], marker="o", ms=8, ls="none", label=NAME[b]) for b in COL]
    h += [plt.Line2D([], [], color="#666", marker="o", ms=7, alpha=0.4, mec="none", ls="none", label="one seed"),
          plt.Line2D([], [], color="#666", marker="|", ms=13, mew=3, ls="none", label="mean of 5 seeds"),
          plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="average pooling")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    runs = pd.read_csv("results/val_test_runs.csv")
    removal = pd.read_csv("results/frame_removal_runs.csv")
    os.makedirs("results", exist_ok=True)
    seed_figure(runs, "results/seed_results.png", ["S224"])
    seed_figure(runs, "results/larger_backbone.png", ["S224", "L384"])
    frame_removal_figure(removal, "results/frame_weight_effect.png", ["S224"])
    ablation_figure(runs, "results/final_improvement.png")
    print("Wrote results/seed_results.png, results/larger_backbone.png, "
          "results/frame_weight_effect.png, results/final_improvement.png")
