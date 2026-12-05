"""
Choose ArcFace's scale s and margin m for self-attention WITHOUT using the validation or test videos.

1. Hold out 20% of the TRAINING videos (by video, the same share from every bear, fixed seed): 202 videos.
2. For every combination of s and m in a grid fixed before seeing any result, train on the other 80%
   (3 seeds) and score Rank-1 by matching the held-out videos (queries) against the 80% (gallery), the
   same way as the baseline.
3. Pick the combination with the best average held-out Rank-1 (on a tie: the better worst seed, then
   the first in the grid). Then train it on all 1,001 training videos with the printed
   python -m core.train_attention command (one run per seed). The report's choice: s = 16, m = 0.5.

Validation and test videos are never used here. Every run is saved to results/attention_tuning_arcface.csv.

Run from the repo folder:
    python -m core.tune_attention
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd

from core.core_objective import calculate_rank1_accuracy
from core.logging_utils import get_logger
from core.train_attention import load_video_features, score_rank1, train_model

# Grid fixed before seeing any result
ARCFACE_SCALES = [16, 32, 64]
ARCFACE_MARGINS = [0.1, 0.3, 0.5]
SEEDS = [0, 1, 2]
HELDOUT_SHARE = 0.2

SETTINGS = [{"model_name": "self_attention", "loss": "arcface", "arcface_scale": s, "arcface_margin": m}
            for s, m in itertools.product(ARCFACE_SCALES, ARCFACE_MARGINS)]

# How each setting is passed to python -m core.train_attention
FLAGS = {"model_name": "--model", "loss": "--loss", "arcface_scale": "--arcface-scale",
         "arcface_margin": "--arcface-margin"}


def heldout_split(video_df, share=HELDOUT_SHARE, seed=0):
    """Mark `share` of each bear's training videos as "heldout" (they stop being training videos)."""
    df = video_df.copy()
    rng = np.random.default_rng(seed)
    for _, group in df[df["split"] == "train"].groupby("identity"):
        chosen = rng.choice(group.index.to_numpy(), size=round(len(group) * share), replace=False)
        df.loc[chosen, "split"] = "heldout"
    return df


def describe(settings):
    return ", ".join(f"{k} {v}" for k, v in settings.items() if k != "model_name")


def run_search(settings_list, video_features, labels, df, device):
    """Train every setting with every seed on the 80%, score on the held-out 20%. One row per run."""
    rows = []
    for settings in settings_list:
        for seed in SEEDS:
            model = train_model(video_features, labels, df, seed=seed, device=device, verbose=False, **settings)
            acc = score_rank1(model, video_features, df, query_split="heldout", device=device)
            rows.append({**settings, "seed": seed, "heldout_rank1": acc})
            print(f"  {settings['model_name']}, {describe(settings)}, seed {seed}: held-out Rank-1 {acc:.2f}%", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Choose ArcFace's s and m for self-attention on held-out training "
                                                 "videos (validation and test never used). Run from the repo folder.")
    parser.add_argument("--device", default="cpu", help='"cpu" or "cuda" (default: %(default)s)')
    args = parser.parse_args()

    get_logger("core.core_objective").setLevel("WARNING")  # one line per run below instead of the Rank-1 log
    video_features, labels, video_df = load_video_features()
    df = heldout_split(video_df)
    counts = df["split"].value_counts()
    print(f"Training videos used for fitting: {counts['train']}, held out: {counts['heldout']} "
          f"(validation and test not used)\n")

    # Reference: mean pooling on the same held-out split (no training)
    keep = df["split"].isin(["train", "heldout"]).to_numpy(copy=True)
    mean_emb = video_features[keep].mean(dim=1).numpy()
    mean_acc = calculate_rank1_accuracy(mean_emb, df[keep].reset_index(drop=True), query_split="heldout")
    print(f"Mean pooling (reference): held-out Rank-1 {mean_acc:.2f}%\n")

    runs = run_search(SETTINGS, video_features, labels, df, args.device)
    os.makedirs("results", exist_ok=True)
    out = "results/attention_tuning_arcface.csv"
    runs.round(2).to_csv(out, index=False)  # saved before the summary, so no run is lost
    print(f"\nSaved every run to {out}")

    keys = ["loss", "arcface_scale", "arcface_margin"]
    table = runs.groupby(keys, sort=False).agg(
        heldout_rank1=("heldout_rank1", "mean"), lowest=("heldout_rank1", "min"),
        highest=("heldout_rank1", "max")).round(2)
    print("\nself_attention:\n" + table.to_string())
    best = dict(zip(keys, table.sort_values(["heldout_rank1", "lowest"], ascending=False, kind="stable").index[0]))
    command = " ".join(f"{FLAGS[k]} {v:g}" if isinstance(v, float) else f"{FLAGS[k]} {v}"
                       for k, v in {"model_name": "self_attention", **best}.items())
    print(f"Best: {describe(best)} (held-out Rank-1 {table['heldout_rank1'].max():.2f}%; mean pooling {mean_acc:.2f}%)")
    print(f"Next: python -m core.train_attention {command} --seed 0")


if __name__ == "__main__":
    main()
