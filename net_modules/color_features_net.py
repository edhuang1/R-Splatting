"""View-Shared Neural Field (VSNF) MLP predicting affine SH modulators."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from net_modules.embedder import get_embedder

SH_C0 = 0.28209479177387814


def _sh_basis_deg2(dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate 9 degree-2 real spherical harmonic basis functions for unit directions [..., 3]."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    return torch.stack(
        [
            torch.ones_like(x),
            y,
            z,
            x,
            x * y,
            y * z,
            3.0 * z * z - 1.0,
            x * z,
            x * x - y * y,
        ],
        dim=-1,
    )


def eval_directional_bg(
    bg_sh: torch.Tensor, viewpoint_camera, grid_size: int = 64
):
    """Evaluate degree-2 SH directional far-water veiling background B_inf(d, z^m).

    Args:
        bg_sh: [9, 3] degree-2 SH logits predicted by bg_branch(z^m).
        viewpoint_camera: Camera or MiniCam with FoVx, FoVy, image_height, image_width, world_view_transform.
        grid_size: Low-res ray grid size (SH degree 2 is ultra-smooth, bilinear upsample is exact to <1e-5).

    Returns:
        bg_map: [3, H, W] directional background in (0, 1).
        bg_mean: [3] view-mean background color for Rasterizer pass 1.
    """
    device = bg_sh.device
    dtype = bg_sh.dtype
    tanfovx = math.tan(float(viewpoint_camera.FoVx) * 0.5)
    tanfovy = math.tan(float(viewpoint_camera.FoVy) * 0.5)
    H = int(viewpoint_camera.image_height)
    W = int(viewpoint_camera.image_width)

    u = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=dtype) * tanfovx
    v = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=dtype) * tanfovy
    yy, xx = torch.meshgrid(v, u, indexing="ij")
    d_cam = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)  # [G, G, 3]
    d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # world_view_transform[:3, :3] maps row world vectors -> cam vectors; transpose maps cam -> world
    w2c_rot = viewpoint_camera.world_view_transform[:3, :3].to(device=device, dtype=dtype)
    d = d_cam @ w2c_rot.t()  # [G, G, 3]
    basis = _sh_basis_deg2(d)  # [G, G, 9]
    logits = torch.einsum("hwk,kc->chw", basis, bg_sh).unsqueeze(0)  # [1, 3, G, G]
    bg_low = torch.sigmoid(logits)
    bg_mean = bg_low.mean(dim=(0, 2, 3))
    bg_map = F.interpolate(bg_low, size=(H, W), mode="bilinear", align_corners=True)[0]
    return bg_map, bg_mean


def apply_beer_lambert_medium(
    dc: torch.Tensor,
    shs: torch.Tensor,
    xyz: torch.Tensor,
    cam_center: torch.Tensor,
    spatial_lr_scale: float,
    bg_sh: torch.Tensor,
    beta_d: torch.Tensor,
    beta_b: torch.Tensor,
):
    """Apply Jaffe-McGlamery / Beer-Lambert range transport in SH space.

    For intrinsic radiance J_i = C0 * dc_i + 0.5 + sum_{k>=1} shs_{i,k} Y_k(d):
        I_i(d) = J_i(d) * exp(-beta_d * d_norm) + B_inf(d_i) * (1 - exp(-beta_b * d_norm)).
    At d_norm -> 0 (or beta -> 0) this is exact identity; at d_norm -> inf it matches B_inf(d_i).
    """
    cam_c = cam_center.to(device=xyz.device, dtype=xyz.dtype).view(1, 3)
    vec = xyz.detach() - cam_c  # [N, 3]
    dist = vec.norm(dim=-1, keepdim=True)  # [N, 1]
    dirs = vec / dist.clamp_min(1e-6)  # [N, 3]
    scale_ref = max(float(spatial_lr_scale), 1e-4)
    d_norm = (dist / scale_ref).clamp(0.0, 5.0)  # [N, 1], ~1.0 at median scene depth

    use_bf16 = xyz.is_cuda and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        basis = _sh_basis_deg2(dirs)  # [N, 9]
        b_inf = torch.sigmoid(basis @ bg_sh).float()  # [N, 3]

    t_d = torch.exp(-d_norm * beta_d.view(1, 3))  # [N, 3]
    w_b = 1.0 - torch.exp(-d_norm * beta_b.view(1, 3))  # [N, 3]
    dc_shift = (0.5 * (t_d - 1.0) + b_inf * w_b) / SH_C0  # [N, 3]

    dc_out = dc * t_d.unsqueeze(1) + dc_shift.unsqueeze(1)
    shs_out = shs * t_d.unsqueeze(1) if shs is not None else None
    return dc_out, shs_out


class AppearanceModulatorMLP(nn.Module):
    """Predicts Beer-Lambert view-shared affine SH modulation (v_i^m, b_i^m) per Gaussian.

    Under underwater radiative transfer I = v * J + b, each Gaussian receives a 3-channel RGB
    transmittance scale v_i^m (broadcast across all SH bands) and a 3-channel DC backscatter
    offset b_i^m, combining a global branch from z^m with a compact spatial branch from
    (ell_i^m, e_i, PE(X_i)). Also predicts a degree-2 SH directional far-water veiling dome
    B_inf(d, z^m) and Beer-Lambert range coefficients (beta_d(z^m), beta_b(z^m)).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        feature_dim: int = 32,
        embed_dim: int = 32,
        sh_degree: int = 3,
        pos_multires: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
    ):
        super().__init__()
        self.sh_coeffs = (sh_degree + 1) ** 2
        self.embed_fn, pos_dim = get_embedder(pos_multires)
        out_dim = 6  # 3 RGB transmittance scale + 3 RGB DC backscatter bias

        # Global appearance skip branch: z^m -> global Beer-Lambert RGB scale & DC shift
        self.global_branch = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, out_dim),
        )

        # Appearance-conditioned degree-2 SH veiling dome B_inf(d, z^m) (27) + range betas (beta_d, beta_b) (6)
        self.bg_branch = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 9 * 3 + 6),
        )

        # Spatially varying per-Gaussian branch: (ell_i^m, e_i, PE(X_i)) -> residual (6ch)
        in_dim = feature_dim + embed_dim + pos_dim
        layers = []
        cur = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(cur, hidden_dim))
            layers.append(nn.SiLU(inplace=True))
            cur = hidden_dim
        self.local_trunk = nn.Sequential(*layers)
        self.local_head = nn.Linear(cur, out_dim)

        # Small near-zero init starts close to identity (v ~ 1, b ~ 0, beta ~ 0.018) without blocking gradients
        nn.init.normal_(self.global_branch[-1].weight, std=1e-3)
        nn.init.zeros_(self.global_branch[-1].bias)
        nn.init.normal_(self.bg_branch[-1].weight, std=1e-3)
        nn.init.zeros_(self.bg_branch[-1].bias)
        with torch.no_grad():
            self.bg_branch[-1].bias[:3].fill_(-1.5)  # DC starts near dark water; directional terms at 0
            self.bg_branch[-1].bias[27:].fill_(-1.5)  # softplus(-1.5) ~ 0.20 gives live Beer-Lambert gradients
        nn.init.normal_(self.local_head.weight, std=1e-3)
        nn.init.zeros_(self.local_head.bias)

    def predict_medium_params(self, z: torch.Tensor):
        if z.dim() == 1:
            z = z.unsqueeze(0)
        raw = self.bg_branch(z).reshape(-1)
        bg_sh = raw[:27].view(9, 3)
        beta_d = F.softplus(raw[27:30])
        beta_b = F.softplus(raw[30:33])
        return bg_sh, beta_d, beta_b

    def predict_bg_sh(self, z: torch.Tensor) -> torch.Tensor:
        return self.predict_medium_params(z)[0]

    def predict_bg(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.predict_bg_sh(z)[0])

    def forward(
        self,
        xyz: torch.Tensor,
        embedding: torch.Tensor,
        appearance_feat: torch.Tensor,
        z: torch.Tensor,
    ):
        if z.dim() == 1:
            z = z.unsqueeze(0)
        use_bf16 = xyz.is_cuda and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            global_out = self.global_branch(z)  # [1, 6]
            # Detach xyz so appearance modulation does not distort shared 3D geometry gradients
            pos_enc = self.embed_fn(xyz.detach())
            x = torch.cat([appearance_feat, embedding, pos_enc], dim=-1)
            local_out = self.local_head(self.local_trunk(x))  # [N, 6]
            out = (global_out + local_out).float()

        scale = 1.0 + out[:, :3].unsqueeze(1)  # [N, 1, 3] broadcasts over all SH bands
        dc_bias = out[:, 3:].unsqueeze(1)  # [N, 1, 3]
        return scale, dc_bias


def apply_sh_modulation(
    sh: torch.Tensor, scale: torch.Tensor, dc_bias: torch.Tensor
) -> torch.Tensor:
    """Apply affine SH modulation: sh_hat = v * sh + b (additive shift on DC band)."""
    dc_scale = scale[:, :1, :]
    dc = sh[:, :1, :] * dc_scale + dc_bias
    if sh.shape[1] == 1:
        return dc
    rest_scale = scale[:, 1:, :] if scale.shape[1] > 1 else scale
    rest = sh[:, 1:, :] * rest_scale
    return torch.cat([dc, rest], dim=1)
