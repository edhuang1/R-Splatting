"""Compact view-invariant appearance autoencoder for VSNF."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AppearanceEncoder(nn.Module):
    """Encodes an RGB image into a view-invariant hyperspherical appearance code.

    Uses strided convolutions without InstanceNorm so global color cast,
    brightness, and haze contrast are preserved, then aggregates multi-scale
    spatial mean and standard deviation statistics (invariant to 2D spatial layout).
    """

    def __init__(self, latent_dim: int = 32, input_size: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_size = input_size

        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )

        # Multi-scale spatial (mean, std) across RGB (3) + stages (32 + 64 + 64)
        stats_dim = 2 * (3 + 32 + 64 + 64)
        self.head = nn.Sequential(
            nn.Linear(stats_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, latent_dim),
        )

    @staticmethod
    def _pool_stats(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1))
        std = torch.sqrt(x.var(dim=(-2, -1), unbiased=False) + 1e-6)
        return torch.cat([mean, std], dim=-1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if img.dim() == 3:
            img = img.unsqueeze(0)
        x0 = F.interpolate(
            img,
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        )
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        stats = torch.cat(
            [
                self._pool_stats(x0),
                self._pool_stats(x1),
                self._pool_stats(x2),
                self._pool_stats(x3),
            ],
            dim=-1,
        )
        return F.normalize(self.head(stats), dim=-1, eps=1e-8)


class FeatureMapDecoder(nn.Module):
    """Decodes a compact appearance code z into a small 2D appearance feature map F."""

    def __init__(self, latent_dim: int = 32, feature_dim: int = 32, map_size: int = 16):
        super().__init__()
        if map_size != 16:
            raise ValueError(f"Expected map_size=16, got {map_size}")
        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.map_size = map_size

        self.seed = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.SiLU(inplace=True),
        )
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 48, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(48, feature_dim, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        h = self.seed(z).view(z.shape[0], 64, 4, 4)
        return self.net(h)


class AppearanceAutoEncoder(nn.Module):
    """Compact encoder-decoder producing view-invariant latents and feature maps."""

    def __init__(
        self,
        latent_dim: int = 32,
        feature_dim: int = 32,
        input_size: int = 256,
        map_size: int = 16,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.encoder = AppearanceEncoder(latent_dim=latent_dim, input_size=input_size)
        self.decoder = FeatureMapDecoder(
            latent_dim=latent_dim, feature_dim=feature_dim, map_size=map_size
        )

    def encode(self, img: torch.Tensor) -> torch.Tensor:
        return self.encoder(img)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, img: torch.Tensor):
        z = self.encoder(img)
        feature_map = self.decoder(z)
        return z, feature_map
