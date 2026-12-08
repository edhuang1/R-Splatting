#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from math import exp, log
import torch
import torch.nn.functional as F
from torch.autograd import Variable

try:
    from fused_ssim import fused_ssim as _fused_ssim
except Exception:
    _fused_ssim = None


def fast_ssim(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Use FastGS fused_ssim on CUDA when available, otherwise fall back to ssim."""
    if _fused_ssim is not None and img1.is_cuda and img2.is_cuda:
        x1 = img1.unsqueeze(0) if img1.dim() == 3 else img1
        x2 = img2.unsqueeze(0) if img2.dim() == 3 else img2
        return _fused_ssim(x1, x2)
    return ssim(img1, img2)


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


def multi_positive_infonce(
    query: torch.Tensor,
    pos_keys: torch.Tensor,
    neg_keys: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Supervised multi-positive contrastive loss (log-outside SupCon, >= 0).

    Averaging log-probabilities across all positives prevents sub-cluster
    fragmentation within a single appearance (unlike log-inside sum_p exp),
    driving every view of appearance k onto one tight cluster on S^{d-1}.
    """
    q = F.normalize(query.reshape(-1), dim=0, eps=1e-8)
    if pos_keys.numel() == 0 or neg_keys.numel() == 0:
        return q.sum() * 0.0

    pos = F.normalize(pos_keys.detach(), dim=-1, eps=1e-8)
    neg = F.normalize(neg_keys.detach(), dim=-1, eps=1e-8)

    pos_logits = torch.matmul(pos, q) / temperature
    neg_logits = torch.matmul(neg, q) / temperature

    all_logits = torch.cat([pos_logits, neg_logits], dim=0)
    log_denom = torch.logsumexp(all_logits, dim=0)
    # Subtract log(|P|) constant so optimal all-aligned loss is 0
    return (log_denom - pos_logits).mean() - log(float(pos.shape[0]))


def generator_sinkhorn_ot_loss(
    gen_latents: torch.Tensor,
    mode_targets: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 5,
    neg_keys: torch.Tensor = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Balanced Sinkhorn Optimal Transport objective for the Medium Appearance Generator.

    Enforces uniform marginal mass (1/C) across all C observed appearance modes so
    every noise region maps cleanly onto the appearance manifold and mode collapse
    to a single appearance is mathematically prevented. Optional external-scene
    negatives (neg_keys) further repel generated codes from out-of-domain scenes.
    """
    g = F.normalize(gen_latents, dim=-1, eps=1e-8)
    if mode_targets.numel() == 0:
        return g.sum() * 0.0
    t = F.normalize(mode_targets.detach(), dim=-1, eps=1e-8)

    K, C = g.shape[0], t.shape[0]
    sim = torch.matmul(g, t.t())  # [K, C]

    with torch.no_grad():
        log_P = sim / eps
        log_r = -torch.log(torch.tensor(float(K), device=g.device, dtype=g.dtype))
        log_c = -torch.log(torch.tensor(float(C), device=g.device, dtype=g.dtype))
        for _ in range(n_iters):
            log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True) + log_r
            log_P = log_P - torch.logsumexp(log_P, dim=0, keepdim=True) + log_c
        P = log_P.exp()

    ot_loss = 1.0 - (P * sim).sum()

    # Optional contrastive repulsion against external-scene negatives (tilde_z in Eq. 9)
    if neg_keys is not None and neg_keys.numel() > 0:
        neg = F.normalize(neg_keys.detach(), dim=-1, eps=1e-8)
        pos_logits = sim.max(dim=1, keepdim=True).values / temperature  # [K, 1]
        neg_logits = torch.matmul(g, neg.t()) / temperature  # [K, N_neg]
        all_logits = torch.cat([pos_logits, neg_logits], dim=1)
        repel = (torch.logsumexp(all_logits, dim=1) - pos_logits.squeeze(1)).mean()
        return ot_loss + 0.1 * repel
    return ot_loss
