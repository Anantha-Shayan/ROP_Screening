"""EfficientNet-B0 with a 512-D embedding and an optional clinical branch."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from rop.prepare import LABELS

EMBED_DIM = 512
CLINICAL_DIM = 3
CLINICAL_HIDDEN = 16


class RopNet(nn.Module):
    """Image branch -> 512-D embedding -> head.

    In fusion mode a small clinical network is concatenated to the embedding before
    the head. The embedding itself is image-only in both modes, so similar-case search
    behaves the same either way.
    """

    def __init__(self, mode: str = "image", pretrained: bool = True,
                 n_classes: int = len(LABELS), dropout: float = 0.3):
        super().__init__()
        if mode not in ("image", "fusion"):
            raise ValueError(f"mode must be 'image' or 'fusion', got {mode!r}")
        self.mode = mode

        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        n_feat = backbone.classifier[1].in_features  # 1280

        self.embed = nn.Sequential(
            nn.Linear(n_feat, EMBED_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        head_in = EMBED_DIM
        if mode == "fusion":
            self.clinical = nn.Sequential(
                nn.Linear(CLINICAL_DIM, CLINICAL_HIDDEN),
                nn.ReLU(inplace=True),
            )
            head_in += CLINICAL_HIDDEN
        self.head = nn.Linear(head_in, n_classes)

    def forward(self, image: torch.Tensor, clinical: torch.Tensor):
        x = self.pool(self.features(image)).flatten(1)
        emb = self.embed(x)
        h = emb if self.mode == "image" else torch.cat([emb, self.clinical(clinical)], dim=1)
        return self.head(h), emb

    def set_backbone_trainable(self, flag: bool) -> None:
        for p in self.features.parameters():
            p.requires_grad = flag

    def param_groups(self, backbone_lr: float, head_lr: float):
        """Low learning rate for pretrained layers, higher for the new ones."""
        new = [p for n, p in self.named_parameters() if not n.startswith("features.")]
        return [
            {"params": list(self.features.parameters()), "lr": backbone_lr},
            {"params": new, "lr": head_lr},
        ]
