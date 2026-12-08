"""
Frame-removal test (the proposal's second question): do self-attention's frame weights mark the frames
that matter? (report, Section "Self-Attention Uses Only a Few Frames")

For each trained plain self-attention model (5 seeds per backbone), each validation video's frame weights
are w_j = mean_i A_ij, the average attention frame j receives (report, Eq. 2). From each validation video
we remove the k highest-weighted, the k lowest-weighted, or k random frames (20 random draws), and match
the shortened video against the training videos (all 20 frames) again. Test videos are never used.

Two scorers:
    model         the same self-attention model embeds the shortened video and the gallery
    mean pooling  plain average of the remaining frames, gallery averaged the same way
Margin = cosine similarity to the most similar video of the right bear minus that of the most similar
video of any other bear (positive = correct match, larger = more confident).

From the repo folder:
    python -m src.experiments.frame_removal_experiment
Writes results/frame_removal_runs.csv (one row per backbone, seed, k, removal and scorer).
"""
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from src.core.evaluate_attention import load_model_with_settings as load_model  # noqa: E402
from src.core.train_attention import load_video_features  # noqa: E402

torch.set_grad_enabled(False)
BACKBONES = [("S224", "data/polarbear_embeddings.npz", "models"),
             ("L384", "data/polarbear_embeddings_L384.npz", "models/L384")]
KS = [1, 3, 5, 10]
RANDOM_DRAWS = 20


def rank1_and_margin(query, gallery, query_ids, gallery_ids):
    """Rank-1 (%) and mean margin, cosine nearest neighbour like the baseline."""
    sim = F.normalize(query.double(), dim=1) @ F.normalize(gallery.double(), dim=1).T
    correct = gallery_ids[sim.argmax(dim=1)] == query_ids
    same = query_ids[:, None] == gallery_ids[None, :]
    right = sim.masked_fill(~same, float("-inf")).max(dim=1).values
    wrong = sim.masked_fill(same, float("-inf")).max(dim=1).values
    return float(correct.double().mean() * 100), float((right - wrong).mean())


def keep_frames(videos, keep):
    """videos [n, T, d], keep [n, T'] frame indices -> [n, T', d]."""
    return torch.gather(videos, 1, keep.unsqueeze(-1).expand(-1, -1, videos.shape[-1]))


def main():
    rows = []
    for bb, npz, folder in BACKBONES:
        feats, labels, df = load_video_features(npz)
        d, frames = feats.shape[-1], feats.shape[1]
        train = torch.tensor(df["split"].eq("train").to_numpy(copy=True))
        val = torch.tensor(df["split"].eq("validation").to_numpy(copy=True))
        query, query_ids, gallery_ids = feats[val], labels[val], labels[train]
        mean_gallery = feats[train].mean(dim=1)
        for seed in range(5):
            _, _, sa = load_model(f"{folder}/temporal_attention_seed{seed}.pt", d, 13)
            sa.eval()
            model_gallery = sa(feats[train])[1]
            weights = sa.temporal_attention(query)[1].mean(dim=1)              # [videos, frames]
            order = weights.argsort(dim=1, descending=True)                  # highest weight first

            def score(kept, k, removed, share):
                for scorer, q, g in [("model", sa(kept)[1], model_gallery),
                                     ("mean pooling", kept.mean(dim=1), mean_gallery)]:
                    r1, margin = rank1_and_margin(q, g, query_ids, gallery_ids)
                    rows.append({"bb": bb, "seed": seed, "k": k, "removed": removed, "scorer": scorer,
                                 "rank1": r1, "margin": margin, "weight_removed": share})

            score(query, 0, "none (full video)", 0.0)
            gen = torch.Generator().manual_seed(seed)
            for k in KS:
                top_share = float(torch.gather(weights, 1, order[:, :k]).sum(dim=1).mean())
                low_share = float(torch.gather(weights, 1, order[:, -k:]).sum(dim=1).mean())
                score(keep_frames(query, order[:, k:]), k, "highest-weighted", top_share)
                score(keep_frames(query, order[:, :frames - k]), k, "lowest-weighted", low_share)
                for _ in range(RANDOM_DRAWS):
                    keep = torch.rand(len(query), frames, generator=gen).argsort(dim=1)[:, k:]
                    share = float(torch.gather(weights, 1, keep).sum(dim=1).mean())
                    score(keep_frames(query, keep), k, "random", 1 - share)

    runs = pd.DataFrame(rows)
    # random: average the draws first, so every seed counts once
    runs = runs.groupby(["bb", "seed", "k", "removed", "scorer"], as_index=False, sort=False).mean()
    os.makedirs("results", exist_ok=True)
    runs.to_csv("results/frame_removal_runs.csv", index=False)
    pd.set_option("display.width", 200)
    for scorer in ["model", "mean pooling"]:
        for value in ["rank1", "margin"]:
            table = (runs[runs["scorer"] == scorer]
                     .pivot_table(index=["bb", "k"], columns="removed", values=value, aggfunc="mean", sort=False))
            print(f"\n{value} with {scorer} as scorer (validation, average of 5 seeds):")
            print(table.round(3 if value == "margin" else 2).to_string())
    share = runs[runs["removed"] == "highest-weighted"].groupby(["bb", "k"])["weight_removed"].mean()
    print("\nShare of the weight in the k highest-weighted frames:\n" + (share * 100).round(1).to_string())


if __name__ == "__main__":
    main()
