"""
MobileViT block: local feature extraction (depthwise conv) + global Transformer.

Author: Md Firoz Kabir
"""

import torch
import torch.nn as nn
from einops import rearrange


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        a, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class MobileViTBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, patch_size: int = 2,
                 depth: int = 2, heads: int = 4, mlp_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.patch_size = patch_size

        self.local_repr = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

        self.transformers = nn.ModuleList(
            [TransformerBlock(out_channels, heads, mlp_dim, dropout) for _ in range(depth)]
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(2 * out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        residual = x
        x = self.local_repr(x)

        ph, pw = self.patch_size, self.patch_size
        b, c, h, w = x.shape

        # Unfold to (b, c, num_patches, p) → (b, num_patches, p, c)
        x = rearrange(x, "b c (h ph) (w pw) -> b (ph pw) (h w) c", ph=ph, pw=pw)

        for t in self.transformers:
            for i in range(x.size(1)):
                x[:, i] = t(x[:, i])

        x = rearrange(x, "b (ph pw) (h w) c -> b c (h ph) (w pw)",
                       ph=ph, pw=pw, h=h // ph, w=w // pw)

        # Fuse with residual via 1x1 conv → concat → 3x3 conv
        x = torch.cat([self.fusion[0:3](x), residual if residual.size(1) == x.size(1)
                       else x], dim=1)
        return self.fusion[3:](x)
