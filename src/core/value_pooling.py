"""
Average pooling + a learned value layer, trained on its own.

Follow-up to taking self-attention apart (report, Table 2): self-attention learns frame weights AND a
value layer, and applying only its trained value layer to the plain average beat average pooling. That
result came from models trained with queries and keys. This model trains the same combination from
scratch, without queries and keys, with every frame weighted equally:

    z = W_V * mean_t(x_t) + b_V      (the same as averaging the value vectors W_V x_t + b_V with equal weights)

The value layer (Linear d -> d) and the classifier (Linear d -> 13) are the same layers as in
VideoReIDModel (learned_attention.py). The classifier only provides the training signal; matching uses
the video embedding z, like the baseline.
"""

import torch.nn as nn


class ValuePoolingModel(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super().__init__()
        self.value = nn.Linear(feature_dim, feature_dim)
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, video_features):                                  # [videos, frames, feature_dim]
        video_representation = self.value(video_features.mean(dim=1))   # [videos, feature_dim]
        output = self.fc(video_representation)
        return output, video_representation
