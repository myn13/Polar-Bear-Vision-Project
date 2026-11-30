"""
ArcFace loss head, from Deng, Guo, Xue & Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep
Face Recognition", CVPR 2019 (https://arxiv.org/abs/1801.07698).

MegaDescriptor itself was trained with ArcFace (see docs/megadescriptor.md). Here it trains the small
attention models on top of the frozen embeddings, so training rewards what the matching test measures:
videos of the same bear close together (cosine), other bears far away. It is only used during
training; matching uses the model's video embedding, as before.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """
    One learned "home" direction per bear. For a video embedding x and bear j, theta_j is the angle
    between x and bear j's home (both made length 1). The scores passed to cross-entropy are

        s * cos(theta_y + m)    for the video's own bear y (it must win by an extra angle m)
        s * cos(theta_j)        for every other bear

    When theta_y + m would pass 180 degrees, cos(theta_y + m) stops falling as the angle grows, so the
    own-bear score uses cos(theta_y) - m * sin(m) instead (the fallback in the authors' insightface code).
    """
    def __init__(self, feature_dim, num_classes, scale=64.0, margin=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, feature_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale, self.margin = scale, margin
        self.threshold = math.cos(math.pi - margin)  # beyond this, theta + m would pass 180 degrees
        self.fallback = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        cos = F.linear(F.normalize(embeddings), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt(1 - cos ** 2)
        cos_margin = cos * math.cos(self.margin) - sin * math.sin(self.margin)  # cos(theta + m)
        cos_margin = torch.where(cos > self.threshold, cos_margin, cos - self.fallback)
        own_bear = F.one_hot(labels, cos.shape[1]).bool()
        return self.scale * torch.where(own_bear, cos_margin, cos)
