"""
Ablation of self-attention: frame weights vs. value layer, each taken out of trained self-attention AND
each trained on its own from scratch (report, Table 2).

Models trained on their own (same settings as self-attention: Adam, lr 0.001, batch 64, 40 epochs,
cross-entropy, seeds 0-4), for example:
    python -m src.core.train_attention --model weights_only_attention --seed 0  (src/core/weights_only_attention.py)
    python -m src.core.train_attention --model value_pooling --seed 0           (src/core/value_pooling.py)
    add --embeddings data/polarbear_embeddings_L384.npz --out models/L384/<name>_seed0.pt for L-384
Then, from the repo folder:
    python report/ablation_experiment.py
Writes results/ablation_runs.csv (one row per model and seed).
"""
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from src.core.core_objective import calculate_rank1_accuracy  # noqa: E402
from src.core.evaluate_attention import load_model_with_settings as load_model  # noqa: E402
from src.core.logging_utils import get_logger  # noqa: E402
from src.core.train_attention import load_video_features, score_rank1  # noqa: E402
from src.core.value_pooling import ValuePoolingModel  # noqa: E402

get_logger("core.core_objective").setLevel("WARNING")
torch.set_grad_enabled(False)
BACKBONES = [("S224", "data/polarbear_embeddings.npz", "models"),
             ("L384", "data/polarbear_embeddings_L384.npz", "models/L384")]
SPLITS = ["validation", "test"]


def rank1(z, df, split):
    keep = df["split"].isin(["train", split]).to_numpy(copy=True)
    return calculate_rank1_accuracy(z[keep], df[keep].reset_index(drop=True), split)


def eff_frames(w):
    return float((1 / (w ** 2).sum(dim=1)).mean())


def train_acc(model, feats, labels, train):
    return float((model(feats[train])[0].argmax(1) == labels[train]).float().mean() * 100)


def main():
    rows = []
    for bb, npz, folder in BACKBONES:
        feats, labels, df = load_video_features(npz)
        d = feats.shape[-1]
        train = df["split"].eq("train").to_numpy(copy=True)
        val = df["split"].eq("validation").to_numpy(copy=True)
        mean = feats.mean(dim=1)
        rows.append({"bb": bb, "method": "1 Average pooling", "seed": "-", "eff_frames": 20.0,
                     **{s: rank1(mean.numpy(), df, s) for s in SPLITS}})
        for seed in range(5):
            _, _, sa = load_model(f"{folder}/temporal_attention_seed{seed}.pt", d, 13)
            sa.eval()
            w_all = sa.temporal_attention(feats)[1].mean(dim=1)          # w_j = mean_i A_ij
            rows.append({"bb": bb, "method": "2 Self-attention (full)", "seed": seed,
                         "eff_frames": eff_frames(w_all[val]), "train_acc": train_acc(sa, feats, labels, train),
                         **{s: score_rank1(sa, feats, df, s) for s in SPLITS}})
            z = (w_all.unsqueeze(-1) * feats).sum(dim=1).numpy()
            rows.append({"bb": bb, "method": "3 Weights only, from self-attention", "seed": seed,
                         "eff_frames": eff_frames(w_all[val]), **{s: rank1(z, df, s) for s in SPLITS}})
            z = sa.temporal_attention.value(mean).numpy()
            rows.append({"bb": bb, "method": "4 Value layer, from self-attention", "seed": seed,
                         "eff_frames": 20.0, **{s: rank1(z, df, s) for s in SPLITS}})

            _, _, wo = load_model(f"{folder}/weights_only_attention_seed{seed}.pt", d, 13)
            wo.eval()
            rows.append({"bb": bb, "method": "5 Weights only, trained alone", "seed": seed,
                         "eff_frames": eff_frames(wo.frame_weights(feats[val])),
                         "train_acc": train_acc(wo, feats, labels, train),
                         **{s: score_rank1(wo, feats, df, s) for s in SPLITS}})
            _, _, vp = load_model(f"{folder}/value_pooling_seed{seed}.pt", d, 13)
            vp.eval()
            rows.append({"bb": bb, "method": "6 Value layer, trained alone", "seed": seed, "eff_frames": 20.0,
                         "train_acc": train_acc(vp, feats, labels, train),
                         **{s: score_rank1(vp, feats, df, s) for s in SPLITS}})
            torch.manual_seed(seed)                                       # same layer, random starting weights
            untrained = ValuePoolingModel(d, 13).eval()
            rows.append({"bb": bb, "method": "7 Value layer, untrained (control)", "seed": seed, "eff_frames": 20.0,
                         **{s: score_rank1(untrained, feats, df, s) for s in SPLITS}})

    runs = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    runs.to_csv("results/ablation_runs.csv", index=False)
    pd.set_option("display.width", 220)
    summary = runs.groupby(["bb", "method"], sort=False).agg(
        val=("validation", "mean"), val_lo=("validation", "min"), val_hi=("validation", "max"),
        test=("test", "mean"), test_lo=("test", "min"), test_hi=("test", "max"),
        eff_frames=("eff_frames", "mean"), train_acc=("train_acc", "mean")).round(2)
    print(summary.to_string())
    base = runs[runs["method"] == "1 Average pooling"].set_index("bb")
    print("\nRuns above / equal to / below average pooling (5 seeds x validation and test):")
    for (bb, method), g in runs[runs["method"] != "1 Average pooling"].groupby(["bb", "method"], sort=False):
        diff = pd.concat([g[s] - base.loc[bb, s] for s in SPLITS]).round(6)
        print(f"  {bb} {method}: {(diff > 0).sum()} above, {(diff == 0).sum()} equal, {(diff < 0).sum()} below")


if __name__ == "__main__":
    main()
