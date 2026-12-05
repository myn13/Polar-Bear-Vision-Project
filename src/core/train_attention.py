import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

from core.learned_attention import VideoReIDModel  # original self-attention model / from Cindy's code
from core.value_pooling import ValuePoolingModel  # average pooling + value layer, trained on its own
from core.weights_only_attention import WeightsOnlyAttentionModel  # self-attention without the value layer
from core.arcface import ArcFaceHead
from core.core_objective import calculate_rank1_accuracy

# The models --model can train, and the file name each one's weights are saved under
MODELS = {"self_attention": VideoReIDModel, "value_pooling": ValuePoolingModel,
          "weights_only_attention": WeightsOnlyAttentionModel}
WEIGHTS_PREFIX = {"self_attention": "temporal_attention", "value_pooling": "value_pooling",
                  "weights_only_attention": "weights_only_attention"}


def build_model(model_name, feature_dim, num_classes):
    return MODELS[model_name](feature_dim=feature_dim, num_classes=num_classes)

# Training loop

# Groups MegaDescriptor frame embeddings (from Shizuka's notebook) into one [num_frames, feature_dim] tensor per video

def load_video_features(npz_path="data/polarbear_embeddings.npz"):
    data = np.load(npz_path)
    embeddings = data["embeddings"]
    df = pd.DataFrame({
        "identity": data["identity"],
        "sequence": data["sequence"],
        "split": data["split"],
        "frame": pd.Series(data["member"]).str.extract(r"F(\d+)\.jpg$", expand=False).astype(int)
    })

    video_features = []
    video_df = []
    for (identity, sequence, split), group in df.groupby(["identity", "sequence", "split"]):
        group = group.sort_values("frame")
        video_features.append(embeddings[group.index])  # [num_frames, feature_dim]
        video_df.append({"identity": identity, "sequence": sequence, "split": split})

    video_features = torch.tensor(np.stack(video_features))  # [num_videos, num_frames, feature_dim]
    video_df = pd.DataFrame(video_df)

    identity_to_label = {identity: i for i, identity in enumerate(sorted(video_df["identity"].unique()))}
    labels = torch.tensor(video_df["identity"].map(identity_to_label).values)

    return video_features, labels, video_df


# trains model to predict which bear is in each video

def train_model(video_features, labels, video_df, num_epochs=40, batch_size=64, seed=0, lr=0.001, device="cpu",
                model_name="self_attention", loss="classifier", arcface_scale=64.0, arcface_margin=0.5,
                verbose=True):
    """
    loss: "classifier" trains with the model's own classifier layer (plain cross-entropy over the bears).
    "arcface" sends the model's video embedding to an ArcFace head instead (core/arcface.py), which
    trains for matching; the model's own classifier layer is then unused.
    """
    torch.manual_seed(seed)

    train_idx = torch.tensor(video_df.index[video_df["split"] == "train"].values)

    # Initialize model, loss function, and optimizer
    num_classes = len(labels.unique())
    model = build_model(model_name, video_features.shape[-1], num_classes).to(device)
    params = list(model.parameters())
    head = None
    if loss == "arcface":
        head = ArcFaceHead(video_features.shape[-1], num_classes, scale=arcface_scale, margin=arcface_margin).to(device)
        params += list(head.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params, lr=lr)

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        shuffled_idx = train_idx[torch.randperm(len(train_idx))]

        for batch_idx in shuffled_idx.split(batch_size):
            optimizer.zero_grad()

            # Forward pass
            batch = video_features[batch_idx].to(device)
            batch_labels = labels[batch_idx].to(device)
            outputs, embeddings = model(batch)
            if head is not None:
                outputs = head(embeddings, batch_labels)  # ArcFace scores instead of the model's classifier
            batch_loss = criterion(outputs, batch_labels)

            # Backward pass and optimization
            batch_loss.backward()
            optimizer.step()

        if verbose:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {batch_loss.item():.4f}')

    return model


def score_rank1(model, video_features, video_df, query_split="validation", device="cpu"):
    """
    Rank-1 the same way as the baseline: cosine nearest neighbour on the video embedding, `query_split`
    videos as queries, training videos as the gallery. Only those two groups go through the model.
    """
    keep = video_df["split"].isin(["train", query_split]).to_numpy(copy=True)  # copy: pandas returns a read-only array
    model.eval()
    with torch.no_grad():
        _, video_embeddings = model(video_features[keep].to(device))
    return calculate_rank1_accuracy(video_embeddings.cpu().numpy(), video_df[keep].reset_index(drop=True),
                                    query_split=query_split)


def score_on_validation(model, video_features, video_df, device="cpu"):
    """Rank-1 on validation (validation videos as queries, training videos as the gallery; test never used)."""
    return score_rank1(model, video_features, video_df, query_split="validation", device=device)


def main():
    parser = argparse.ArgumentParser(
        description="Train a model on the training videos, then score it on validation "
                    "(validation videos are the queries, training videos the gallery; the test split is never used). "
                    "Run from the repo folder: python -m core.train_attention")
    parser.add_argument("--model", choices=list(MODELS), default="self_attention",
                        help="self_attention: Cindy's model; value_pooling: average pooling + a learned value layer; "
                             "weights_only_attention: self-attention without the value layer (default: %(default)s)")
    parser.add_argument("--embeddings", default="data/polarbear_embeddings.npz", help="frame embeddings (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=40, help="default: %(default)s")
    parser.add_argument("--batch-size", type=int, default=64, help="default: %(default)s")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="default: %(default)s")
    parser.add_argument("--device", default="cpu", help='"cpu" or "cuda" (default: %(default)s)')
    parser.add_argument("--loss", choices=["classifier", "arcface"], default="classifier",
                        help="classifier: plain cross-entropy over the bears; arcface: train for matching "
                             "(Deng et al., CVPR 2019) (default: %(default)s)")
    parser.add_argument("--arcface-scale", type=float, default=64.0,
                        help="ArcFace scale s; choose it with python -m core.tune_attention (report: 16) (default: %(default)s)")
    parser.add_argument("--arcface-margin", type=float, default=0.5,
                        help="ArcFace margin m in radians; choose it the same way (report: 0.5) (default: %(default)s)")
    parser.add_argument("--out", default=None,
                        help="where to save the weights (default: models/<model>[_arcface_s<s>_m<m>]_seed<seed>.pt)")
    args = parser.parse_args()
    if args.out is None:
        arc = f"_arcface_s{args.arcface_scale:g}_m{args.arcface_margin:g}" if args.loss == "arcface" else ""
        args.out = f"models/{WEIGHTS_PREFIX[args.model]}{arc}_seed{args.seed}.pt"

    video_features, labels, video_df = load_video_features(args.embeddings)
    model = train_model(video_features, labels, video_df, num_epochs=args.epochs, batch_size=args.batch_size,
                        seed=args.seed, lr=args.lr, device=args.device, model_name=args.model, loss=args.loss,
                        arcface_scale=args.arcface_scale, arcface_margin=args.arcface_margin)

    score_on_validation(model, video_features, video_df, device=args.device)

    # Saved with its settings, so evaluate_attention.py can rebuild and label it
    # (load the parameters with torch.load(path)["state_dict"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    settings = {"model": args.model, "loss": args.loss}
    if args.loss == "arcface":
        settings.update(arcface_scale=args.arcface_scale, arcface_margin=args.arcface_margin)
    torch.save({**settings, "state_dict": model.state_dict()}, args.out)
    print(f"Saved weights to {args.out}")


if __name__ == "__main__":
    main()
