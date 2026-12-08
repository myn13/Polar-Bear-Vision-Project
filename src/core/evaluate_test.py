"""
Test Rank-1 of mean pooling, learned attention, and learned attention trained with ArcFace (presentation,
"Mean pooling vs. learned attention"). For each learned model, only the checkpoint (seed) with the best
validation Rank-1 is scored on the test split:
- learned attention: the runs in results/attention_comparison_runs.csv (run python -m src.core.evaluate_attention first);
- ArcFace: ARCFACE_WEIGHTS, scored on validation here.
Run from the repo folder: python -m src.core.evaluate_test
The bar chart of the output is drawn by src/notebooks/plotting_results.ipynb.
"""
import glob
import os
import pandas as pd
import torch

from .core_objective import aggregate_video_embeddings, calculate_rank1_accuracy
from .evaluate_attention import load_model
from .train_attention import load_video_features, score_on_validation

ARCFACE_WEIGHTS = "models/temporal_attention_arcface_s16_m0.5_seed*.pt"  # s and m chosen by src/core/tune_attention.py


def embed(model, feats, device):
    """Video embeddings of a trained model (the second output when it returns (logits, embeddings))."""
    model.eval()
    with torch.no_grad():
        out = model(feats.to(device))
        return (out[1] if isinstance(out, tuple) else out).cpu().numpy()


def main():
    embeddings_path = "data/polarbear_embeddings.npz"
    val_runs_path = "results/attention_comparison_runs.csv"
    out_path = "results/test_attention_comparison.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    val_runs = pd.read_csv(val_runs_path)
    best_row = val_runs.loc[val_runs["rank1_pct"].idxmax()]
    best_weights = best_row["weights"]
    print(f"Best validation checkpoint: {best_weights} ({best_row['rank1_pct']:.2f}% val)")

    mean_embs, mean_df = aggregate_video_embeddings(embeddings_path)
    n_test = int((mean_df["split"] == "test").sum())
    mean_acc = calculate_rank1_accuracy(mean_embs, mean_df, query_split="test")

    feats, labels, vid_df = load_video_features(embeddings_path)
    num_classes = len(labels.unique())
    model = load_model(best_weights, feats.shape[-1], num_classes, device)
    attn_acc = calculate_rank1_accuracy(embed(model, feats, device), vid_df, query_split="test")
    results = [
        {"method": "Mean pooling", "weights": "N/A", "rank1_pct": round(mean_acc, 2), "videos": n_test},
        {"method": "Learned attention", "weights": best_weights, "rank1_pct": round(attn_acc, 2), "videos": n_test},
    ]

    # Learned attention + ArcFace: the same rule, best validation checkpoint first
    arcface_paths = sorted(p.replace("\\", "/") for p in glob.glob(ARCFACE_WEIGHTS))  # same slashes on Windows
    if arcface_paths:
        val_accs = [score_on_validation(load_model(w, feats.shape[-1], num_classes, device), feats, vid_df, device)
                    for w in arcface_paths]
        best = max(range(len(arcface_paths)), key=lambda i: val_accs[i])  # first one on a tie
        print(f"Best validation ArcFace checkpoint: {arcface_paths[best]} ({val_accs[best]:.2f}% val)")
        model = load_model(arcface_paths[best], feats.shape[-1], num_classes, device)
        arc_acc = calculate_rank1_accuracy(embed(model, feats, device), vid_df, query_split="test")
        results.append({"method": "Learned attention + ArcFace", "weights": arcface_paths[best],
                        "rank1_pct": round(arc_acc, 2), "videos": n_test})
    else:
        print(f"No ArcFace checkpoints match {ARCFACE_WEIGHTS}; skipping that row")
    results = pd.DataFrame(results)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    results.to_csv(out_path, index=False)
    print("\nTest Summary:\n" + results.to_string(index=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
