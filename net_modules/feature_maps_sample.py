"""Bilinear sampling of per-Gaussian appearance features from a 2D feature map."""

import torch
import torch.nn.functional as F


def sample_appearance_features(
    feature_map: torch.Tensor, uv_coord: torch.Tensor
) -> torch.Tensor:
    """Sample per-Gaussian features via bounded 2D coordinates tanh(u_i, v_i) in [-1, 1]^2.

    Args:
        feature_map: Tensor of shape [1, C, H, W].
        uv_coord: Unconstrained per-Gaussian 2D coordinates of shape [N, 2].

    Returns:
        Sampled features of shape [N, C].
    """
    n_points = uv_coord.shape[0]
    grid = torch.tanh(uv_coord).view(1, 1, n_points, 2)
    sampled = F.grid_sample(
        feature_map,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    # [1, C, 1, N] -> [N, C]
    return sampled.squeeze(0).squeeze(1).transpose(0, 1).contiguous()
