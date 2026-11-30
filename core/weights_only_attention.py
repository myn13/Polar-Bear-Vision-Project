"""
Self-attention without the value layer, trained on its own: learned frame weights only.

Follow-up to taking self-attention apart (report, Table 2): applying the frame weights of trained
self-attention to the original frame embeddings lowered accuracy, but those weights were trained together
with a value layer. This model trains the frame weights from scratch, with no value layer.

It is VideoReIDModel (learned_attention.py) with the value layer replaced by the identity:

    A   = softmax(Q K^T / sqrt(d))      the same query and key layers as self-attention
    z   = mean_i (A X)_i = sum_j w_j x_j, with w_j = mean_i A_ij
                                        a weighted average of the ORIGINAL frame embeddings

The classifier (Linear d -> 13) only provides the training signal; matching uses z, like the baseline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightsOnlyAttentionModel(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super().__init__()
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.scale = feature_dim ** 0.5
        self.fc = nn.Linear(feature_dim, num_classes)

    def frame_weights(self, video_features):
        """w_j = average attention frame j receives, [videos, frames] (each row sums to 1)."""
        scores = torch.bmm(self.query(video_features), self.key(video_features).transpose(1, 2)) / self.scale
        return F.softmax(scores, dim=-1).mean(dim=1)

    def forward(self, video_features):                                 # [videos, frames, feature_dim]
        weights = self.frame_weights(video_features)                   # [videos, frames]
        video_representation = (weights.unsqueeze(-1) * video_features).sum(dim=1)
        output = self.fc(video_representation)
        return output, video_representation
