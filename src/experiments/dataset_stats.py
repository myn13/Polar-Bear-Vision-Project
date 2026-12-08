"""
The dataset numbers on presentation slide 3 and video slide 3: bears, zoos, videos, frames, videos per bear,
frames per video, and how the sampled frames are split into train / validation / test.

Counts every frame in data/PolarBearVidID/ (you download it; README, Setup step 2) and reads
data/splits/*.csv (made by src/core/preprocess.py). Run from the repo folder:
    python -m src.experiments.dataset_stats
Writes results/dataset_stats.csv (one row per number).
"""
import glob
import os

import pandas as pd

from .zoo_analysis import load_zoos

DATASET = "data/PolarBearVidID"
OUT = "results/dataset_stats.csv"


def main():
    names = [os.path.basename(p) for p in glob.glob(os.path.join(DATASET, "*", "*.jpg"))]
    if not names:
        raise SystemExit(f"No frames in {DATASET}/: download the dataset first (README, Setup step 2)")
    # file names look like 007C02T023F012.jpg: bear 007, camera 02, tracklet 023, frame 012
    frames = pd.DataFrame({"bear": [n[:3] for n in names], "video": [n.split("F")[0] for n in names]})
    frames_per_video = frames.groupby("video").size()
    videos_per_bear = frames.groupby("bear")["video"].nunique()

    sampled = pd.concat(pd.read_csv(f"data/splits/{s}.csv") for s in ("train", "validation", "test"))
    videos_per_split = sampled.groupby("split")["sequence"].nunique()

    rows = [
        ("bears", frames["bear"].nunique()),
        ("zoos", load_zoos().nunique()),
        ("videos", frames["video"].nunique()),
        ("frames", len(frames)),
        ("videos per bear, lowest", videos_per_bear.min()),
        ("videos per bear, highest", videos_per_bear.max()),
        ("videos per bear, average", round(videos_per_bear.mean(), 1)),
        ("frames per video, lowest", frames_per_video.min()),
        ("frames per video, highest", frames_per_video.max()),
        ("frames per video, average", round(frames_per_video.mean(), 1)),
        ("sampled frames per video", sampled.groupby("sequence").size().max()),
        ("sampled frames", len(sampled)),
        ("train videos", videos_per_split["train"]),
        ("validation videos", videos_per_split["validation"]),
        ("test videos", videos_per_split["test"]),
    ]
    table = pd.DataFrame(rows, columns=["number", "value"], dtype=object)  # keeps 13 as 13, not 13.0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
