"""
How many frames does mean pooling need? (video slide 9). Each video has 20 evenly spaced frames; here mean
pooling uses only k of them, again evenly spaced (k = 4 keeps frames 1, 7, 14, 20), and the baseline is
scored on the validation videos as usual (the test split is never used).

Uses only data/polarbear_embeddings.npz. Run from the repo folder:
    python -m src.experiments.frame_count
Writes results/frame_count.csv (validation Rank-1 for every k from 1 to 20).
"""
import os

import numpy as np
import pandas as pd

from src.core.core_objective import calculate_rank1_accuracy

EMBEDDINGS = "data/polarbear_embeddings.npz"
OUT = "results/frame_count.csv"


def video_embeddings(embeddings, frames, k):
    """Mean of k evenly spaced frames of every video, scaled to length 1 (as in core_objective)."""
    vectors, rows = [], []
    for (identity, sequence, split), group in frames.groupby(["identity", "sequence", "split"]):
        order = group.sort_values("member").index.to_numpy()  # frame order (file names end in F000, F005, ...)
        keep = order[np.round(np.linspace(0, len(order) - 1, k)).astype(int)]
        v = embeddings[keep].mean(axis=0)
        vectors.append(v / np.linalg.norm(v))
        rows.append({"identity": identity, "sequence": sequence, "split": split})
    return np.array(vectors), pd.DataFrame(rows)


def main():
    data = np.load(EMBEDDINGS)
    frames = pd.DataFrame({c: data[c] for c in ("member", "identity", "sequence", "split")})
    results = []
    for k in range(1, 21):
        embs, videos = video_embeddings(data["embeddings"], frames, k)
        results.append({"frames_per_video": k, "validation_rank1_pct": round(calculate_rank1_accuracy(embs, videos), 2),
                        "videos": int((videos["split"] == "validation").sum())})
    table = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
