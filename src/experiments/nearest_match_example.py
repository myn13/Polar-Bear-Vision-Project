"""
The matching example on video slide 4: one validation video, averaged over its 20 frames (mean pooling),
and the training videos closest to it by cosine similarity. The closest one decides the predicted bear.

Uses only data/polarbear_embeddings.npz. Run from the repo folder:
    python -m src.experiments.nearest_match_example                      (video 000C01T004, as on the slide)
    python -m src.experiments.nearest_match_example --query 003C01T010
Writes results/nearest_match_example.csv (the 5 closest training videos, closest first).
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.core.core_objective import aggregate_video_embeddings

OUT = "results/nearest_match_example.csv"


def main():
    parser = argparse.ArgumentParser(description="Closest training videos to one validation video (mean pooling, cosine).")
    parser.add_argument("--query", default="000C01T004", help="validation video (default: %(default)s)")
    parser.add_argument("--embeddings", default="data/polarbear_embeddings.npz", help="frame embeddings (default: %(default)s)")
    args = parser.parse_args()

    embs, videos = aggregate_video_embeddings(args.embeddings)  # one unit-length vector per video
    query = videos.index[(videos["sequence"] == args.query) & (videos["split"] == "validation")]
    if len(query) != 1:
        parser.error(f"{args.query} is not a validation video")
    train = videos.index[videos["split"] == "train"]
    cosine = embs[train] @ embs[query[0]]  # unit-length vectors: dot product = cosine similarity
    closest = np.argsort(-cosine)[:5]

    table = pd.DataFrame({
        "rank": range(1, len(closest) + 1),
        "query_video": args.query,
        "query_bear": videos.loc[query[0], "identity"],
        "training_video": videos.loc[train[closest], "sequence"].values,
        "training_bear": videos.loc[train[closest], "identity"].values,
        "cosine": cosine[closest].round(3),
    })
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
