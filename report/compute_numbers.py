"""
Numbers for report.tex: validation and test Rank-1 of every trained model (Table 1, Figure 1), the
effective number of frames and the largest frame weight (Section 3.2), and the zoo-mate counts
(Section 3.4). Table 3 comes from ablation_experiment.py and Table 2 from frame_removal_experiment.py.

Needs the trained weights in models/ and models/L384/, and data/polarbear_embeddings_L384.npz.
Run from the repo folder:
    python report/compute_numbers.py
Writes results/val_test_runs.csv (one row per trained model, used by make_test_figure.py).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from src.core.core_objective import calculate_rank1_accuracy  # noqa: E402
from src.core.evaluate_attention import load_model_with_settings as load_model, method_label  # noqa: E402
from src.core.logging_utils import get_logger  # noqa: E402
from src.core.train_attention import load_video_features, score_rank1  # noqa: E402

get_logger("core.core_objective").setLevel("WARNING")
torch.set_grad_enabled(False)
BACKBONES = [("S224", "data/polarbear_embeddings.npz", "models"),
             ("L384", "data/polarbear_embeddings_L384.npz", "models/L384")]
ZOO = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 4, 9: 4, 10: 5, 11: 5, 12: 5}  # animal_db.csv


def rank1(z, df, split):
    keep = df["split"].isin(["train", split]).to_numpy(copy=True)
    return calculate_rank1_accuracy(z[keep], df[keep].reset_index(drop=True), split)


def frame_weights(model, x):
    if hasattr(model, "frame_weights"):
        return model.frame_weights(x)
    if hasattr(model, "temporal_attention"):
        return model.temporal_attention(x)[1].mean(dim=1)  # self-attention: w_j = mean_i A_ij
    return torch.full(x.shape[:2], 1 / x.shape[1])          # value layer after averaging: equal weights


def main():
    rows = []
    for bb, npz, folder in BACKBONES:
        feats, labels, df = load_video_features(npz)
        val = df["split"].eq("validation").to_numpy(copy=True)
        mean = feats.mean(dim=1).numpy()
        print(f"{bb} average pooling: validation {rank1(mean, df, 'validation'):.2f}, test {rank1(mean, df, 'test'):.2f}")
        for path in sorted(glob.glob(f"{folder}/*_seed*.pt")):
            name, settings, model = load_model(path, feats.shape[-1], len(labels.unique()))
            model.eval()
            w = frame_weights(model, feats[val])
            rows.append({"bb": bb, "method": method_label(name, settings), "weights": os.path.basename(path),
                         "val": score_rank1(model, feats, df, "validation"), "test": score_rank1(model, feats, df, "test"),
                         "eff_frames": float((1 / (w ** 2).sum(dim=1)).mean()),
                         "top_w": float(w.max(dim=1).values.mean())})
        if bb == "S224":
            zoo_counts(feats, df, load_model(f"{folder}/temporal_attention_seed2.pt", 768, 13)[2].eval())

    runs = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    runs.to_csv("results/val_test_runs.csv", index=False)
    pd.set_option("display.width", 250)
    print(runs.groupby(["bb", "method"], sort=False).agg(
        val=("val", "mean"), val_lo=("val", "min"), val_hi=("val", "max"), test=("test", "mean"),
        test_lo=("test", "min"), test_hi=("test", "max"), eff_frames=("eff_frames", "mean"),
        top_w=("top_w", "mean")).round(2).to_string())


def zoo_counts(feats, df, model):
    """Closest other bear (between training-video averages) and mistakes that land on a zoo-mate."""
    ids = df["identity"].astype(int).to_numpy()
    train = df["split"].eq("train").to_numpy(copy=True)
    for label, z in [("average pooling", feats.mean(dim=1).numpy()), ("self-attention seed 2", model(feats)[1].numpy())]:
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
        c = np.stack([z[train & (ids == b)].mean(0) for b in range(13)])
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        sim = c @ c.T
        np.fill_diagonal(sim, -np.inf)
        closest = sim.argmax(1)
        print(f"{label}: closest other bear is a zoo-mate for {sum(ZOO[b] == ZOO[closest[b]] for b in range(13))} of 13")
    for path in [None] + sorted(glob.glob("models/temporal_attention_seed*.pt")):
        z = feats.mean(dim=1).numpy() if path is None else load_model(path, 768, 13)[2].eval()(feats)[1].numpy()
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
        q = df["split"].eq("validation").to_numpy(copy=True)
        pred = ids[train][(z[q] @ z[train].T).argmax(1)]
        wrong = pred != ids[q]
        mates = sum(ZOO[a] == ZOO[b] for a, b in zip(ids[q][wrong], pred[wrong]))
        print(f"  {path or 'average pooling'}: {wrong.sum()} validation mistakes, {mates} to a zoo-mate")


if __name__ == "__main__":
    main()
