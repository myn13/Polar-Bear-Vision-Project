"""
Mean pooling vs the trained models, on the validation videos.

Loads the weights that train_attention.py saved and scores each model the same way as the baseline in
core_objective.py: validation videos are the queries, training videos the gallery, cosine nearest
neighbour on the video embedding. The test split is never used here (test scores for the report:
src/experiments/compute_numbers.py).

Trained models depend on the random seed, so pass one weights file per seed: the summary gives each
method's average and lowest/highest over its runs, and a second file keeps every run's score.

Run from the repo folder:
    python -m src.core.evaluate_attention                                  (plain self-attention, seeds 0-4)
    python -m src.core.evaluate_attention --weights "models/*_seed*.pt" --out results/validation_comparison.csv
    python -m src.core.evaluate_attention --embeddings data/polarbear_embeddings_L384.npz \
        --weights "models/L384/*_seed*.pt" --out results/attention_comparison_L384.csv
The default output, results/attention_comparison_runs.csv, is what core/evaluate_test.py and
notebooks/plotting_results.ipynb pick the best self-attention seed from.
"""

import argparse
import glob
import os

import pandas as pd
import torch

from .core_objective import aggregate_video_embeddings, calculate_rank1_accuracy
from .train_attention import MODELS, build_model, load_video_features, score_on_validation

LABELS = {"self_attention": "Self-attention", "value_pooling": "Average pooling + value layer",
          "weights_only_attention": "Self-attention without value layer"}
DEFAULT_SETTINGS = {"loss": "classifier"}


def load_model(weights, feature_dim, num_classes, device="cpu"):
    """A trained model from the weights train_attention.py saved (used by core/evaluate_test.py and
    notebooks/plotting_results.ipynb). load_model_with_settings also returns its name and settings."""
    return load_model_with_settings(weights, feature_dim, num_classes, device)[2]


def load_model_with_settings(weights, feature_dim, num_classes, device="cpu"):
    """
    A trained model from the weights train_attention.py saved. Newer files store their settings,
    including the model name; older files are just the parameters (plain classifier), and the
    model is recognized from the parameter names. Returns (model name, settings, model).
    """
    saved = torch.load(weights, map_location=device)
    has_settings = "state_dict" in saved
    state = saved["state_dict"] if has_settings else saved
    settings = dict(DEFAULT_SETTINGS)
    if has_settings:
        settings.update({k: v for k, v in saved.items() if k not in ("state_dict", "model")})
    names = [saved["model"]] if has_settings and "model" in saved else list(MODELS)
    for name in names:
        model = build_model(name, feature_dim, num_classes)
        if set(model.state_dict()) == set(state):
            model.load_state_dict(state)
            return name, settings, model.to(device)
    raise ValueError(f"{weights} does not match any model in train_attention.MODELS")


def method_label(name, settings):
    label = LABELS[name]
    if settings["loss"] == "arcface":
        label += f" + ArcFace (s={settings['arcface_scale']:g}, m={settings['arcface_margin']:g})"
    return label


def compare(embeddings_path, weights_paths, device="cpu"):
    """
    Rank-1 on validation: mean pooling, and each trained model once per weights file (one per seed).
    Returns (summary, runs): summary has one row per method, with a trained method's average and
    lowest/highest over its runs; runs has one row per file.
    """
    mean_embs, mean_df = aggregate_video_embeddings(embeddings_path)
    n = int((mean_df["split"] == "validation").sum())
    mean_acc = calculate_rank1_accuracy(mean_embs, mean_df, query_split="validation")

    video_features, labels, video_df = load_video_features(embeddings_path)
    rows = []
    for weights in weights_paths:
        name, settings, model = load_model_with_settings(weights, video_features.shape[-1], len(labels.unique()), device)
        acc = score_on_validation(model, video_features, video_df, device)
        order = (list(LABELS).index(name), settings["loss"] == "arcface")
        rows.append({"method": method_label(name, settings), "weights": weights, "rank1": acc, "order": order})
    # fixed order: by model, then cross-entropy before ArcFace
    runs = pd.DataFrame(rows).sort_values("order", kind="stable").drop(columns="order").reset_index(drop=True)

    summary = [{"method": "Mean pooling", "runs": 1, "rank1_pct": round(mean_acc, 2),
                "lowest": round(mean_acc, 2), "highest": round(mean_acc, 2), "videos": n}]
    for label in runs["method"].unique():
        accs = runs.loc[runs["method"] == label, "rank1"]
        summary.append({"method": label, "runs": len(accs), "rank1_pct": round(accs.mean(), 2),
                        "lowest": round(accs.min(), 2), "highest": round(accs.max(), 2), "videos": n})

    runs = runs.assign(rank1_pct=runs["rank1"].round(2),
                       correct=(runs["rank1"] * n / 100).round().astype(int),
                       videos=n).drop(columns="rank1")
    return pd.DataFrame(summary), runs


def main():
    parser = argparse.ArgumentParser(
        description="Compare mean pooling and the trained models on the validation videos "
                    "(the test split is never used). Run from the repo folder: python -m src.core.evaluate_attention")
    parser.add_argument("--embeddings", default="data/polarbear_embeddings.npz", help="frame embeddings (default: %(default)s)")
    parser.add_argument("--weights", nargs="+", default=["models/temporal_attention_seed*.pt"],
                        help="one or more trained weights files, e.g. one per seed; a quoted pattern like "
                             '"models/*_seed*.pt" works in any shell (default: %(default)s)')
    parser.add_argument("--device", default="cpu", help='"cpu" or "cuda" (default: %(default)s)')
    parser.add_argument("--out", default="results/attention_comparison.csv",
                        help="where to save the summary table; every run's score goes next to it in *_runs.csv "
                             "(default: %(default)s)")
    args = parser.parse_args()

    weights = []
    for w in args.weights:
        found = sorted(glob.glob(w)) if any(c in w for c in "*?[") else [w]
        found = [p.replace("\\", "/") for p in found]  # forward slashes, so the saved CSV also works on macOS/Linux
        missing = [p for p in found if not os.path.exists(p)]
        if not found or missing:
            parser.error(f"no weights at {w}; train first with: python -m src.core.train_attention")
        weights += [p for p in found if p not in weights]

    summary, runs = compare(args.embeddings, weights, args.device)
    print("\nEvery run:\n" + runs.to_string(index=False))
    print("\nSummary:\n" + summary.to_string(index=False))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    runs_out = "{}_runs{}".format(*os.path.splitext(args.out))
    summary.to_csv(args.out, index=False)
    runs.to_csv(runs_out, index=False)
    print(f"\nSaved {args.out} and {runs_out}")


if __name__ == "__main__":
    main()
