"""Lightweight Medium Appearance Generator mapping Gaussian noise to unit-sphere latents."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AppearanceGenerator(nn.Module):
    """StyleGAN-style mapping network projecting noise eps ~ N(0, I) to S^(d-1)."""

    def __init__(
        self,
        noise_dim: int = 32,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.latent_dim = latent_dim

        layers = []
        in_dim = noise_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.mapping = nn.Sequential(*layers)

    def forward(self, eps: torch.Tensor) -> torch.Tensor:
        if eps.dim() == 1:
            eps = eps.unsqueeze(0)
        return F.normalize(self.mapping(eps), dim=-1, eps=1e-8)

    def sample(self, batch_size: int, device, seed: int = None) -> torch.Tensor:
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))
            eps = torch.randn((batch_size, self.noise_dim), generator=gen, device=device)
        else:
            eps = torch.randn((batch_size, self.noise_dim), device=device)
        return self.forward(eps)
