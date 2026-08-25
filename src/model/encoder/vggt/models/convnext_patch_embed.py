from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


_CONVNEXT_CHANNELS = {
    "tiny": (96, 192, 384, 768),
    "small": (96, 192, 384, 768),
    "base": (128, 256, 512, 1024),
    "large": (192, 384, 768, 1536),
}


class ConvNeXtPatchEmbed(nn.Module):
    """Convert hierarchical ConvNeXt maps into VGGT-compatible patch tokens."""

    def __init__(
        self,
        variant: str,
        embed_dim: int,
        patch_size: int = 14,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if variant not in _CONVNEXT_CHANNELS:
            choices = ", ".join(sorted(_CONVNEXT_CHANNELS))
            raise ValueError(f"Unknown ConvNeXt variant '{variant}'; choose one of {choices}")
        if embed_dim % 4:
            raise ValueError("ConvNeXt embed_dim must be divisible by four")

        constructor = getattr(models, f"convnext_{variant}")
        weights = (
            models.get_model_weights(f"convnext_{variant}").DEFAULT
            if pretrained
            else None
        )
        network = constructor(weights=weights)
        self.features = network.features
        self.patch_size = patch_size

        branch_dim = embed_dim // 4
        self.projections = nn.ModuleList(
            nn.Conv2d(channels, branch_dim, kernel_size=1)
            for channels in _CONVNEXT_CHANNELS[variant]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )
        self.token_norm = nn.LayerNorm(embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        target_shape = (
            images.shape[-2] // self.patch_size,
            images.shape[-1] // self.patch_size,
        )
        features = []
        x = images
        projection_index = 0
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in (1, 3, 5, 7):
                projected = self.projections[projection_index](x)
                projected = F.interpolate(
                    projected,
                    size=target_shape,
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                features.append(projected)
                projection_index += 1

        tokens = self.fusion(torch.cat(features, dim=1)).flatten(2).transpose(1, 2)
        return self.token_norm(tokens)
