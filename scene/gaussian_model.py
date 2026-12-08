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

import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2

from net_modules.color_features_net import AppearanceModulatorMLP, apply_sh_modulation
from net_modules.feature_maps_sample import sample_appearance_features
from net_modules.latent_queue import MultiAppearanceQueue
from net_modules.tinyae import AppearanceAutoEncoder
from net_modules.tinygen import AppearanceGenerator
from utils.general_utils import (
    build_rotation,
    build_scaling_rotation,
    get_expon_lr_func,
    inverse_sigmoid,
    strip_symmetric,
)
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import generator_sinkhorn_ot_loss, multi_positive_infonce
from utils.sh_utils import RGB2SH
from utils.system_utils import mkdir_p


class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            return strip_symmetric(actual_covariance)

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = F.normalize

    def __init__(self, sh_degree: int, args):
        self.device = torch.device(getattr(args, "device", "cuda:0"))
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree

        # Per-Gaussian parameters
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._opacity_eta = torch.empty(0)
        self._embedding = torch.empty(0)
        self._uv_coord = torch.empty(0)

        # Densification & PGSO conflict statistics buffers
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.xyz_gradient_accum_abs = torch.empty(0)
        self.denom = torch.empty(0)
        self.opacity_grad_ema = torch.empty(0)
        self.opacity_grad_sq_ema = torch.empty(0)
        self.opacity_grad_count = torch.empty(0)
        self.pgso_target_sigma = torch.empty(0)

        self.optimizer = None
        self.shoptimizer = None
        self.vsnf_optimizer = None
        self.percent_dense = 0.0
        self.spatial_lr_scale = 0.0
        self.scene_depth_scale = 1.0
        self.eval_mode = False
        self.setup_functions()

        # FastGS backbone configuration
        self.use_fastgs = getattr(args, "use_fastgs", True)
        self.fastgs_mult = float(getattr(args, "mult", 0.6))

        # VSNF configuration
        self.use_vsnf = getattr(args, "use_vsnf", True)
        self.use_learned_bg = getattr(args, "use_learned_bg", True)
        self.use_loo_routing = bool(getattr(args, "loo_routing", True)) and not bool(
            getattr(args, "disable_loo_routing", False)
        )
        self.latent_dim = getattr(args, "latent_dim", 32)
        self.feature_dim = getattr(args, "feature_dim", 32)
        self.embed_dim = getattr(args, "embed_dim", 32)
        self.queue_size = getattr(args, "queue_size", 50)
        self.contra_temp = getattr(args, "contra_temp", 0.07)
        self.gen_batch_size = getattr(args, "gen_batch_size", 32)

        # PGSO configuration
        self.use_pgso = getattr(args, "use_pgso", True)
        self.pgso_sigma_max = getattr(args, "pgso_sigma_max", 2.0)
        self.pgso_beta = getattr(args, "pgso_beta", 1.0)
        self.pgso_lambda_c = getattr(args, "pgso_lambda_c", 1e-4)
        self.pgso_ema_decay = getattr(args, "pgso_ema_decay", 0.95)
        self.pgso_conflict_gamma = getattr(args, "pgso_conflict_gamma", 2.0)
        self.pgso_eps_g = getattr(args, "pgso_eps_g", 1e-8)
        self.pgso_use_gate = getattr(args, "pgso_use_gate", True)
        self.pgso_use_target = getattr(args, "pgso_use_target", True)
        self.pgso_use_bound = getattr(args, "pgso_use_bound", True)
        self.pgso_prune_omega = getattr(args, "pgso_prune_omega", 0.15)
        self._last_alpha_grad = None

        # Cached view-shared modulated SH & directional far-water medium for amortized inference
        self._cached_shs = None
        self._cached_dc = None
        self._cached_shs_rest = None
        self._cached_bg = None
        self._cached_medium = None
        self._cached_latent = None
        self.latent_queue = None

        if self.use_vsnf:
            self.appearance_ae = AppearanceAutoEncoder(
                latent_dim=self.latent_dim,
                feature_dim=self.feature_dim,
                input_size=getattr(args, "encoder_input_size", 256),
                map_size=16,
            ).to(self.device)
            self.appearance_gen = AppearanceGenerator(
                noise_dim=self.latent_dim,
                latent_dim=self.latent_dim,
                hidden_dim=128,
                num_layers=3,
            ).to(self.device)
            self.modulator_mlp = AppearanceModulatorMLP(
                latent_dim=self.latent_dim,
                feature_dim=self.feature_dim,
                embed_dim=self.embed_dim,
                sh_degree=self.max_sh_degree,
                pos_multires=getattr(args, "pos_multires", 6),
                hidden_dim=getattr(args, "mlp_hidden_dim", 64),
                num_layers=2,
            ).to(self.device)
        else:
            self.appearance_ae = None
            self.appearance_gen = None
            self.modulator_mlp = None

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.get_opacity_effective(stochastic=False)

    def get_covariance(self, scaling_modifier=1.0):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # ------------------------------------------------------------------
    # PGSO: bounded stochastic opacity, reliability gate, conflict EMA
    # ------------------------------------------------------------------
    def get_opacity_sigma(self) -> torch.Tensor:
        if self.pgso_use_bound:
            return self.pgso_sigma_max * torch.sigmoid(self._opacity_eta)
        return F.softplus(self._opacity_eta)

    def get_reliability_gate(self, sigma: torch.Tensor = None) -> torch.Tensor:
        if sigma is None:
            sigma = self.get_opacity_sigma()
        if not self.pgso_use_gate:
            return torch.ones_like(sigma)
        return torch.exp(-self.pgso_beta * sigma.pow(2))

    def get_opacity_effective(
        self,
        stochastic: bool = False,
        noise_scale: float = 1.0,
        track_grad: bool = False,
    ) -> torch.Tensor:
        if not self.use_pgso:
            alpha = torch.sigmoid(self._opacity)
        else:
            sigma = self.get_opacity_sigma()
            omega = self.get_reliability_gate(sigma)
            if stochastic and noise_scale > 0.0:
                s = float(min(max(noise_scale, 0.0), 1.0))
                # Expectation-preserving interpolation between Eq. (11) (s=1) and Eq. (13) (s=0)
                denom = torch.sqrt(1.0 + (1.0 - s * s) * (math.pi / 8.0) * sigma.pow(2))
                eps = torch.randn_like(self._opacity)
                alpha = omega * torch.sigmoid(self._opacity / denom + (s * sigma) * eps)
            else:
                denom = torch.sqrt(1.0 + (math.pi / 8.0) * sigma.pow(2))
                alpha = omega * torch.sigmoid(self._opacity / denom)

        self._last_alpha_grad = None
        if track_grad and self.use_pgso and alpha.requires_grad:
            def _capture_alpha_grad(grad):
                self._last_alpha_grad = grad.detach()

            alpha.register_hook(_capture_alpha_grad)
        return alpha

    def compute_pgso_calibration_loss(self, visibility_filter: torch.Tensor) -> torch.Tensor:
        if not (self.use_pgso and self.pgso_use_target):
            return self._opacity.sum() * 0.0
        ready = (visibility_filter & (self.opacity_grad_count.squeeze(-1) >= 2.0)).unsqueeze(-1)
        sigma = self.get_opacity_sigma()
        target = self.pgso_target_sigma.detach()
        # Sum over contributing Gaussians (Eq. 14) keeps per-Gaussian gradient scale O(lambda_c) independent of N
        return self.pgso_lambda_c * ((sigma - target).pow(2) * ready).sum()

    @torch.no_grad()
    def update_pgso_conflict_stats(self, visibility_filter: torch.Tensor, radii: torch.Tensor = None):
        if not self.use_pgso:
            self._last_alpha_grad = None
            return
        # Prefer post-sigmoid dL_rec/d_alpha_i so saturated high-opacity floaters are not hidden by S'(mu) -> 0
        g = self._last_alpha_grad if self._last_alpha_grad is not None else self._opacity.grad
        self._last_alpha_grad = None
        if g is None:
            return
        active = (visibility_filter & (g.squeeze(-1) != 0)).unsqueeze(-1)

        rho = self.pgso_ema_decay
        g_norm = g
        # Normalize by 2D splat footprint area r^2 so large background Gaussians are not misclassified as high-conflict
        if radii is not None:
            area = radii.float().pow(2).clamp_min(1.0).unsqueeze(-1)
            g_norm = g_norm / area

        new_ema = rho * self.opacity_grad_ema + (1.0 - rho) * g_norm
        new_sq = rho * self.opacity_grad_sq_ema + (1.0 - rho) * g_norm.pow(2)
        self.opacity_grad_ema = torch.where(active, new_ema, self.opacity_grad_ema)
        self.opacity_grad_sq_ema = torch.where(active, new_sq, self.opacity_grad_sq_ema)
        self.opacity_grad_count = torch.where(active, self.opacity_grad_count + 1.0, self.opacity_grad_count)

        ready = active & (self.opacity_grad_count >= 2.0)
        # Bias-corrected EMA moments prevent spurious conflict on newly created Gaussians
        cnt = self.opacity_grad_count.clamp(min=1.0, max=1000.0)
        bc = (1.0 - torch.pow(torch.tensor(rho, device=g.device, dtype=g.dtype), cnt)).clamp_min(1e-6)
        m_hat = self.opacity_grad_ema / bc
        q_hat = self.opacity_grad_sq_ema / bc
        sqrt_kappa = torch.sqrt(torch.clamp(q_hat - m_hat.pow(2), min=0.0))

        # Excess-conflict dead-zone: strided subsample median avoids O(N log N) sort and GPU->CPU syncs
        ready_flat = ready.squeeze(-1)
        sk_ready = sqrt_kappa.squeeze(-1)[ready_flat]
        if sk_ready.numel() == 0:
            return
        step = max(1, sk_ready.shape[0] // 4096)
        tau_s = self.pgso_conflict_gamma * torch.median(sk_ready[::step])
        excess = torch.clamp(sqrt_kappa - m_hat.abs() - tau_s, min=0.0)
        target = self.pgso_sigma_max * torch.clamp(excess / (sqrt_kappa + self.pgso_eps_g), 0.0, 1.0)
        self.pgso_target_sigma = torch.where(ready, target, self.pgso_target_sigma)

    # ------------------------------------------------------------------
    # VSNF: appearance encoding, SH modulation, contrastive queue, cache
    # ------------------------------------------------------------------
    def init_latent_queue(self, num_appearances: int):
        if self.use_vsnf:
            self.latent_queue = MultiAppearanceQueue(
                num_appearances=num_appearances,
                latent_dim=self.latent_dim,
                queue_size=self.queue_size,
                device=self.device,
            )

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.appearance_ae.encode(image.to(self.device))

    def compute_modulated_dc_shs_from_latent(self, z: torch.Tensor):
        if not self.use_vsnf:
            return self._features_dc, self._features_rest
        feature_map = self.appearance_ae.decode(z)
        ell = sample_appearance_features(feature_map, self._uv_coord)
        scale, dc_bias = self.modulator_mlp(self._xyz, self._embedding, ell, z)
        dc_mod = self._features_dc * scale + dc_bias
        shs_mod = self._features_rest * scale
        return dc_mod, shs_mod

    def compute_modulated_sh_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_vsnf:
            return self.get_features
        dc_mod, shs_mod = self.compute_modulated_dc_shs_from_latent(z)
        return torch.cat([dc_mod, shs_mod], dim=1)

    def compute_medium_from_latent(self, z: torch.Tensor):
        if not (self.use_vsnf and self.use_learned_bg) or z is None:
            return None
        return self.modulator_mlp.predict_medium_params(z)

    def compute_bg_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        med = self.compute_medium_from_latent(z)
        return None if med is None else med[0]

    @torch.no_grad()
    def cache_appearance(
        self,
        z: torch.Tensor = None,
        ref_images=None,
        sample_noise_seed: int = None,
    ) -> torch.Tensor:
        """Evaluate the full VSNF once and cache modulated SH + directional Beer-Lambert medium."""
        if not self.use_vsnf:
            self._cached_dc = self._features_dc.detach()
            self._cached_shs_rest = self._features_rest.detach()
            self._cached_shs = self.get_features.detach()
            self._cached_bg = None
            self._cached_medium = None
            self._cached_latent = None
            return self._cached_shs

        if z is None:
            if ref_images is not None:
                if isinstance(ref_images, torch.Tensor):
                    z = self.encode_image(ref_images)
                else:
                    latents = [self.encode_image(img) for img in ref_images]
                    z = F.normalize(torch.cat(latents, dim=0).mean(dim=0, keepdim=True), dim=-1)
            else:
                z = self.appearance_gen.sample(1, self.device, seed=sample_noise_seed)

        self._cached_latent = z
        dc_mod, shs_mod = self.compute_modulated_dc_shs_from_latent(z)
        self._cached_dc = dc_mod.detach()
        self._cached_shs_rest = shs_mod.detach()
        self._cached_shs = torch.cat([self._cached_dc, self._cached_shs_rest], dim=1)
        self._cached_medium = self.compute_medium_from_latent(z)
        self._cached_bg = None if self._cached_medium is None else self._cached_medium[0]
        return self._cached_shs

    def clear_cache(self):
        self._cached_shs = None
        self._cached_dc = None
        self._cached_shs_rest = None
        self._cached_bg = None
        self._cached_medium = None
        self._cached_latent = None

    def get_cached_medium(self):
        return self._cached_medium

    def get_cached_dc_shs(self):
        if self._cached_dc is not None and self._cached_shs_rest is not None:
            return self._cached_dc, self._cached_shs_rest
        if self._cached_shs is not None:
            return self._cached_shs[:, :1, :].contiguous(), self._cached_shs[:, 1:, :].contiguous()
        return self._features_dc, self._features_rest

    def get_cached_shs(self) -> torch.Tensor:
        if self._cached_shs is None:
            return self.get_features
        return self._cached_shs

    def get_cached_bg(self, fallback_bg: torch.Tensor) -> torch.Tensor:
        if self._cached_bg is not None:
            return self._cached_bg
        return fallback_bg

    def forward_vsnf_train(
        self,
        viewpoint_camera,
        other_scene_img: torch.Tensor = None,
        gt_image: torch.Tensor = None,
        return_split: bool = False,
    ):
        """Encode training view, compute modulated SH and contrastive/generator loss."""
        if not self.use_vsnf:
            out = (self._features_dc, self._features_rest) if return_split else self.get_features
            return out, self._xyz.sum() * 0.0, None

        img = gt_image if gt_image is not None else viewpoint_camera.original_image.to(self.device)
        z_self = self.appearance_ae.encode(img)

        contra_loss = z_self.sum() * 0.0
        z_mod = z_self
        if self.latent_queue is not None:
            app_id = viewpoint_camera.appearance_id
            view_uid = viewpoint_camera.view_uid
            pos_keys = self.latent_queue.get_positives(app_id, exclude_view_uid=view_uid)
            neg_keys = self.latent_queue.get_negatives(app_id)
            z_other = None
            if other_scene_img is not None:
                with torch.no_grad():
                    z_other = self.appearance_ae.encode(other_scene_img.to(self.device))
                neg_keys = (
                    torch.cat([neg_keys, z_other], dim=0) if neg_keys.numel() > 0 else z_other
                )

            enc_loss = multi_positive_infonce(
                z_self[0], pos_keys, neg_keys, temperature=self.contra_temp
            )

            # Cross-view leave-one-out prototype routing prevents per-view exposure cheating and matches
            # test-time average-latent evaluation; tiny sphere jitter keeps modulator_mlp Lipschitz-smooth.
            if self.use_loo_routing and pos_keys.numel() > 0:
                z_proto = F.normalize(pos_keys.mean(dim=0, keepdim=True), dim=-1)
                z_jitter = F.normalize(z_proto + 0.03 * torch.randn_like(z_proto), dim=-1)
                z_mod = z_jitter.detach() + (z_self - z_self.detach())

            self.latent_queue.enqueue(app_id, z_self[0], view_uid=view_uid)

            # Balanced Sinkhorn-OT across all active appearance modes prevents generator mode collapse
            mode_targets = self.latent_queue.sample_one_per_appearance()
            gen_latents = self.appearance_gen.sample(self.gen_batch_size, self.device)
            gen_loss = generator_sinkhorn_ot_loss(
                gen_latents,
                mode_targets,
                eps=0.05,
                n_iters=5,
                neg_keys=z_other,
                temperature=self.contra_temp,
            )
            contra_loss = enc_loss + gen_loss

        dc_mod, shs_mod = self.compute_modulated_dc_shs_from_latent(z_mod)
        sh_out = (dc_mod, shs_mod) if return_split else torch.cat([dc_mod, shs_mod], dim=1)
        return sh_out, contra_loss, z_mod

    @torch.no_grad()
    def compute_sh_diversity(self, appearance_latents: list) -> float:
        """Compute SH Diversity D_SH (Eq. 23) across M+1 appearance latents."""
        num_app = len(appearance_latents)
        if num_app <= 1:
            return 0.0
        alpha = self.get_opacity_effective(stochastic=False)  # [N, 1]
        alpha_sum = alpha.sum().clamp_min(1e-8)
        descriptors = []
        for z in appearance_latents:
            sh_m = self.compute_modulated_sh_from_latent(z).reshape(self._xyz.shape[0], -1)
            descriptors.append((alpha * sh_m).sum(dim=0) / alpha_sum)

        total_dist = 0.0
        pairs = 0
        for i in range(num_app):
            for j in range(i + 1, num_app):
                total_dist += torch.norm(descriptors[i] - descriptors[j], p=2).item()
                pairs += 1
        return total_dist / max(pairs, 1)

    # ------------------------------------------------------------------
    # Initialization, optimizer, densification, pruning, checkpoints
    # ------------------------------------------------------------------
    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points), dtype=torch.float, device=self.device)
        fused_color = RGB2SH(
            torch.tensor(np.asarray(pcd.colors), dtype=torch.float, device=self.device)
        )
        n_pts = fused_point_cloud.shape[0]
        sh_coeffs = (self.max_sh_degree + 1) ** 2

        features = torch.zeros((n_pts, 3, sh_coeffs), dtype=torch.float, device=self.device)
        features[:, :3, 0] = fused_color
        print(f"Number of points at initialization: {n_pts}")

        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud.float().cuda()), 1e-7).to(self.device)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((n_pts, 4), device=self.device)
        rots[:, 0] = 1.0

        opacities = inverse_sigmoid(0.1 * torch.ones((n_pts, 1), dtype=torch.float, device=self.device))
        # eta = -4.0 -> initial sigma ~ 0.036, reliability gate omega ~ 0.999
        opacity_eta = -4.0 * torch.ones((n_pts, 1), dtype=torch.float, device=self.device)

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._opacity_eta = nn.Parameter(opacity_eta.requires_grad_(True))

        self.max_radii2D = torch.zeros((n_pts,), device=self.device)
        self.opacity_grad_ema = torch.zeros((n_pts, 1), device=self.device)
        self.opacity_grad_sq_ema = torch.zeros((n_pts, 1), device=self.device)
        self.opacity_grad_count = torch.zeros((n_pts, 1), device=self.device)
        self.pgso_target_sigma = torch.zeros((n_pts, 1), device=self.device)

        if self.use_vsnf:
            emb = torch.zeros((n_pts, self.embed_dim), dtype=torch.float, device=self.device)
            self._embedding = nn.Parameter(emb.requires_grad_(True))

            # Initialize 2D lookup coordinates smoothly from normalized 3D positions
            xyz_min = fused_point_cloud.min(dim=0).values
            xyz_span = (fused_point_cloud.max(dim=0).values - xyz_min).clamp_min(1e-6)
            norm_xyz = (fused_point_cloud - xyz_min) / xyz_span * 2.0 - 1.0
            proj = torch.tensor(
                [[0.6, 0.2, 0.2], [0.2, 0.6, -0.2]], dtype=torch.float, device=self.device
            )
            uv = (norm_xyz @ proj.t()).clamp(-0.9, 0.9)
            self._uv_coord = nn.Parameter(uv.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        n_pts = self.get_xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n_pts, 1), device=self.device)
        self.xyz_gradient_accum_abs = torch.zeros((n_pts, 1), device=self.device)
        self.denom = torch.zeros((n_pts, 1), device=self.device)

        lowfeature_lr = getattr(training_args, "lowfeature_lr", training_args.feature_lr)
        highfeature_lr = getattr(training_args, "highfeature_lr", training_args.feature_lr)

        param_groups = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xyz",
            },
            {"params": [self._features_dc], "lr": lowfeature_lr, "name": "f_dc"},
            {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity"},
            {
                "params": [self._opacity_eta],
                "lr": getattr(training_args, "opacity_eta_lr", 0.01),
                "name": "opacity_eta",
            },
            {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling"},
            {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation"},
        ]
        sh_groups = [
            {"params": [self._features_rest], "lr": highfeature_lr / 20.0, "name": "f_rest"},
        ]
        self.prune_params_names = [
            "xyz",
            "f_dc",
            "f_rest",
            "opacity",
            "opacity_eta",
            "scaling",
            "rotation",
        ]

        vsnf_groups = []
        if self.use_vsnf:
            param_groups.extend(
                [
                    {
                        "params": [self._embedding],
                        "lr": getattr(training_args, "embed_lr", lowfeature_lr),
                        "name": "embedding",
                    },
                    {
                        "params": [self._uv_coord],
                        "lr": getattr(training_args, "uv_coord_lr", 5e-3),
                        "name": "uv_coord",
                    },
                ]
            )
            mod_main_params = [
                p for n, p in self.modulator_mlp.named_parameters() if not n.startswith("bg_branch.")
            ]
            bg_params = list(self.modulator_mlp.bg_branch.parameters())
            vsnf_groups = [
                {
                    "params": list(self.appearance_ae.parameters()),
                    "lr": training_args.appearance_ae_lr,
                    "name": "appearance_ae",
                },
                {
                    "params": list(self.appearance_gen.parameters()),
                    "lr": training_args.appearance_gen_lr,
                    "name": "appearance_gen",
                },
                {
                    "params": mod_main_params,
                    "lr": training_args.modulator_mlp_lr,
                    "name": "modulator_mlp",
                },
                {
                    "params": bg_params,
                    "lr": getattr(training_args, "bg_lr", 0.005),
                    "name": "bg_branch",
                },
            ]
            self.prune_params_names.extend(["embedding", "uv_coord"])

        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)
        self.shoptimizer = torch.optim.Adam(sh_groups, lr=0.0, eps=1e-15)
        self.vsnf_optimizer = (
            torch.optim.Adam(vsnf_groups, lr=0.0, eps=1e-15) if vsnf_groups else None
        )

        max_steps = int(training_args.position_lr_max_steps)
        if max_steps <= 0:
            max_steps = int(getattr(training_args, "iterations", 30_000))
        self.schedulers = {
            "xyz": get_expon_lr_func(
                lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                lr_final=training_args.position_lr_final * self.spatial_lr_scale,
                lr_delay_mult=training_args.position_lr_delay_mult,
                max_steps=max_steps,
            ),
        }
        if self.use_vsnf:
            self.schedulers["appearance_ae"] = get_expon_lr_func(
                lr_init=training_args.appearance_ae_lr,
                lr_final=training_args.appearance_ae_lr * 0.1,
                max_steps=max_steps,
            )
            self.schedulers["appearance_gen"] = get_expon_lr_func(
                lr_init=training_args.appearance_gen_lr,
                lr_final=training_args.appearance_gen_lr * 0.1,
                max_steps=max_steps,
            )
            self.schedulers["modulator_mlp"] = get_expon_lr_func(
                lr_init=training_args.modulator_mlp_lr,
                lr_final=training_args.modulator_mlp_lr * 0.1,
                max_steps=max_steps,
            )
            self.schedulers["bg_branch"] = get_expon_lr_func(
                lr_init=getattr(training_args, "bg_lr", 0.005),
                lr_final=getattr(training_args, "bg_lr", 0.005) * 0.1,
                max_steps=max_steps,
            )
            self.schedulers["uv_coord"] = get_expon_lr_func(
                lr_init=getattr(training_args, "uv_coord_lr", 5e-3),
                lr_final=getattr(training_args, "uv_coord_lr", 5e-3) * 0.1,
                max_steps=max_steps,
            )

    def update_learning_rate(self, iteration: int):
        for opt in (self.optimizer, self.shoptimizer, self.vsnf_optimizer):
            if opt is None:
                continue
            for param_group in opt.param_groups:
                sched = self.schedulers.get(param_group["name"])
                if sched is not None:
                    param_group["lr"] = sched(iteration)

    def zero_grad_all(self):
        for opt in (self.optimizer, self.shoptimizer, self.vsnf_optimizer):
            if opt is not None:
                opt.zero_grad(set_to_none=True)

    def optimizer_step(self, iteration: int, schedule: dict = None):
        """Step Gaussian, SH, and VSNF optimizers in sync under FastGS's scaled strided schedule."""
        if not self.use_fastgs or schedule is None:
            if self.vsnf_optimizer is not None:
                self.vsnf_optimizer.step()
                self.vsnf_optimizer.zero_grad(set_to_none=True)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if self.shoptimizer is not None:
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none=True)
            return

        is_last = iteration >= schedule["iterations"]
        if iteration <= schedule["opt_phase1_end"]:
            main_now = True
            sh_now = (iteration % schedule["opt_sh_stride_1"] == 0) or is_last
        elif iteration <= schedule["opt_phase2_end"]:
            main_now = sh_now = (iteration % schedule["opt_stride_2"] == 0) or is_last
        else:
            main_now = sh_now = (iteration % schedule["opt_stride_3"] == 0) or is_last

        if main_now:
            # Synchronizing VSNF with the strided main optimizer accumulates balanced multi-view /
            # multi-appearance gradients in Phases 2-3 and prevents late single-view drift.
            if self.vsnf_optimizer is not None:
                self.vsnf_optimizer.step()
                self.vsnf_optimizer.zero_grad(set_to_none=True)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if sh_now and self.shoptimizer is not None:
            self.shoptimizer.step()
            self.shoptimizer.zero_grad(set_to_none=True)

    def construct_list_of_attributes(self):
        attrs = ["x", "y", "z", "nx", "ny", "nz"]
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            attrs.append(f"f_dc_{i}")
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            attrs.append(f"f_rest_{i}")
        attrs.append("opacity")
        attrs.append("opacity_eta")
        for i in range(self._scaling.shape[1]):
            attrs.append(f"scale_{i}")
        for i in range(self._rotation.shape[1]):
            attrs.append(f"rot_{i}")
        return attrs

    def save_ckpt_ply(self, path: str):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        opacity_eta = self._opacity_eta.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attr, "f4") for attr in self.construct_list_of_attributes()]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, opacity_eta, scale, rotation), axis=1
        )
        elements[:] = list(map(tuple, attributes))
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)

        root_path = os.path.dirname(path)
        state = {
            "use_fastgs": self.use_fastgs,
            "fastgs_mult": self.fastgs_mult,
            "use_vsnf": self.use_vsnf,
            "use_learned_bg": self.use_learned_bg,
            "spatial_lr_scale": float(self.spatial_lr_scale),
            "scene_depth_scale": float(self.scene_depth_scale),
            "use_pgso": self.use_pgso,
            "pgso_sigma_max": self.pgso_sigma_max,
            "pgso_beta": self.pgso_beta,
            "pgso_use_gate": self.pgso_use_gate,
            "pgso_use_bound": self.pgso_use_bound,
            "opacity_grad_ema": self.opacity_grad_ema.detach().cpu(),
            "opacity_grad_sq_ema": self.opacity_grad_sq_ema.detach().cpu(),
            "opacity_grad_count": self.opacity_grad_count.detach().cpu(),
            "pgso_target_sigma": self.pgso_target_sigma.detach().cpu(),
        }
        if self.use_vsnf:
            state.update(
                {
                    "appearance_ae": self.appearance_ae.state_dict(),
                    "appearance_gen": self.appearance_gen.state_dict(),
                    "modulator_mlp": self.modulator_mlp.state_dict(),
                    "embedding": self._embedding.detach().cpu(),
                    "uv_coord": self._uv_coord.detach().cpu(),
                }
            )
        torch.save(state, os.path.join(root_path, "rsplat_state.pth"))

    def load_ckpt_ply(self, path: str):
        plydata = PlyData.read(path)
        vert = plydata.elements[0]
        prop_names = {p.name for p in vert.properties}

        xyz = np.stack((np.asarray(vert["x"]), np.asarray(vert["y"]), np.asarray(vert["z"])), axis=1)
        n_pts = xyz.shape[0]
        opacities = np.asarray(vert["opacity"])[..., np.newaxis]
        if "opacity_eta" in prop_names:
            opacity_eta = np.asarray(vert["opacity_eta"])[..., np.newaxis]
        else:
            opacity_eta = np.full((n_pts, 1), -4.0, dtype=np.float32)

        features_dc = np.zeros((n_pts, 3, 1), dtype=np.float32)
        features_dc[:, 0, 0] = np.asarray(vert["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(vert["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(vert["f_dc_2"])

        extra_f_names = sorted(
            (p.name for p in vert.properties if p.name.startswith("f_rest_")),
            key=lambda x: int(x.split("_")[-1]),
        )
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((n_pts, len(extra_f_names)), dtype=np.float32)
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(vert[attr_name])
        features_extra = features_extra.reshape((n_pts, 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = sorted(
            (p.name for p in vert.properties if p.name.startswith("scale_")),
            key=lambda x: int(x.split("_")[-1]),
        )
        scales = np.stack([np.asarray(vert[name]) for name in scale_names], axis=1)

        rot_names = sorted(
            (p.name for p in vert.properties if p.name.startswith("rot_")),
            key=lambda x: int(x.split("_")[-1]),
        )
        rots = np.stack([np.asarray(vert[name]) for name in rot_names], axis=1)

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device=self.device).requires_grad_(True))
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device=self.device)
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device=self.device)
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device=self.device).requires_grad_(True)
        )
        self._opacity_eta = nn.Parameter(
            torch.tensor(opacity_eta, dtype=torch.float, device=self.device).requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.tensor(scales, dtype=torch.float, device=self.device).requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rots, dtype=torch.float, device=self.device).requires_grad_(True)
        )
        self.active_sh_degree = self.max_sh_degree

        state_path = os.path.join(os.path.dirname(path), "rsplat_state.pth")
        if os.path.isfile(state_path):
            state = torch.load(state_path, map_location="cpu")
            self.use_fastgs = state.get("use_fastgs", self.use_fastgs)
            self.fastgs_mult = float(state.get("fastgs_mult", self.fastgs_mult))
            self.use_learned_bg = bool(state.get("use_learned_bg", False))
            self.spatial_lr_scale = float(state.get("spatial_lr_scale", self.spatial_lr_scale or 1.0))
            self.scene_depth_scale = float(
                state.get("scene_depth_scale", self.spatial_lr_scale or 1.0)
            )
            self.pgso_sigma_max = state.get("pgso_sigma_max", self.pgso_sigma_max)
            self.pgso_beta = state.get("pgso_beta", self.pgso_beta)
            self.pgso_use_gate = state.get("pgso_use_gate", self.pgso_use_gate)
            self.pgso_use_bound = state.get("pgso_use_bound", self.pgso_use_bound)
            self.opacity_grad_ema = state["opacity_grad_ema"].to(self.device)
            self.opacity_grad_sq_ema = state["opacity_grad_sq_ema"].to(self.device)
            self.opacity_grad_count = state["opacity_grad_count"].to(self.device)
            self.pgso_target_sigma = state["pgso_target_sigma"].to(self.device)
            if self.use_vsnf and "appearance_ae" in state:
                self.appearance_ae.load_state_dict(state["appearance_ae"])
                self.appearance_gen.load_state_dict(state["appearance_gen"])
                self.modulator_mlp.load_state_dict(state["modulator_mlp"], strict=False)
                self._embedding = nn.Parameter(
                    state["embedding"].to(self.device).requires_grad_(True)
                )
                self._uv_coord = nn.Parameter(
                    state["uv_coord"].to(self.device).requires_grad_(True)
                )
        else:
            self.opacity_grad_ema = torch.zeros((n_pts, 1), device=self.device)
            self.opacity_grad_sq_ema = torch.zeros((n_pts, 1), device=self.device)
            self.opacity_grad_count = torch.zeros((n_pts, 1), device=self.device)
            self.pgso_target_sigma = torch.zeros((n_pts, 1), device=self.device)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(
            torch.min(torch.sigmoid(self._opacity), torch.full_like(self._opacity, 0.01))
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        # Clear PGSO conflict EMA so transient post-reset opacity recovery never triggers false conflict
        if self.use_pgso and self.opacity_grad_ema.numel() > 0:
            self.opacity_grad_ema.zero_()
            self.opacity_grad_sq_ema.zero_()
            self.opacity_grad_count.zero_()
            self.pgso_target_sigma.zero_()

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                    del self.optimizer.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group["params"][0]] = stored_state
                else:
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for opt in (self.optimizer, self.shoptimizer):
            if opt is None:
                continue
            for group in opt.param_groups:
                if group["name"] not in self.prune_params_names:
                    continue
                stored_state = opt.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                    del opt.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                    opt.state[group["params"][0]] = stored_state
                else:
                    group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._opacity_eta = optimizable_tensors["opacity_eta"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.use_vsnf:
            self._embedding = optimizable_tensors["embedding"]
            self._uv_coord = optimizable_tensors["uv_coord"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_mask]
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[valid_mask]
        self.denom = self.denom[valid_mask]
        self.max_radii2D = self.max_radii2D[valid_mask]
        self.opacity_grad_ema = self.opacity_grad_ema[valid_mask]
        self.opacity_grad_sq_ema = self.opacity_grad_sq_ema[valid_mask]
        self.opacity_grad_count = self.opacity_grad_count[valid_mask]
        self.pgso_target_sigma = self.pgso_target_sigma[valid_mask]

    @torch.no_grad()
    def prune_near_camera_floaters(self, near_frustums) -> int:
        """Prune Gaussians sitting in empty water strictly in front of training-camera SfM surfaces."""
        if not near_frustums or self._xyz.shape[0] <= 128:
            return 0
        xyz = self._xyz.detach()
        floater = torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        for w2v, tanx, tany, z_cut in near_frustums:
            if z_cut <= 0.0:
                continue
            g_cam = xyz @ w2v[:3, :3] + w2v[3, :3]
            zg = g_cam[:, 2]
            in_fov = (
                (zg > 0.0)
                & (g_cam[:, 0].abs() < zg * tanx * 1.05)
                & (g_cam[:, 1].abs() < zg * tany * 1.05)
            )
            floater |= in_fov & (zg < z_cut)
        n_prune = int(floater.sum().item())
        if n_prune > 0 and (xyz.shape[0] - n_prune) >= 128:
            self.prune_points(floater)
            return n_prune
        return 0

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for opt in (self.optimizer, self.shoptimizer):
            if opt is None:
                continue
            for group in opt.param_groups:
                if group["name"] not in self.prune_params_names:
                    continue
                assert len(group["params"]) == 1
                ext = tensors_dict[group["name"]]
                stored_state = opt.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat(
                        (stored_state["exp_avg"], torch.zeros_like(ext)), dim=0
                    )
                    stored_state["exp_avg_sq"] = torch.cat(
                        (stored_state["exp_avg_sq"], torch.zeros_like(ext)), dim=0
                    )
                    del opt.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], ext), dim=0).requires_grad_(True)
                    )
                    opt.state[group["params"][0]] = stored_state
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], ext), dim=0).requires_grad_(True)
                    )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def densification_postfix(self, new_tensors, new_pgso_stats):
        optimizable_tensors = self.cat_tensors_to_optimizer(new_tensors)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._opacity_eta = optimizable_tensors["opacity_eta"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.use_vsnf:
            self._embedding = optimizable_tensors["embedding"]
            self._uv_coord = optimizable_tensors["uv_coord"]

        # Inherit parent PGSO gradient-conflict statistics
        self.opacity_grad_ema = torch.cat((self.opacity_grad_ema, new_pgso_stats["ema"]), dim=0)
        self.opacity_grad_sq_ema = torch.cat(
            (self.opacity_grad_sq_ema, new_pgso_stats["sq_ema"]), dim=0
        )
        self.opacity_grad_count = torch.cat(
            (self.opacity_grad_count, new_pgso_stats["count"]), dim=0
        )
        self.pgso_target_sigma = torch.cat(
            (self.pgso_target_sigma, new_pgso_stats["target"]), dim=0
        )

        n_pts = self.get_xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n_pts, 1), device=self.device)
        self.xyz_gradient_accum_abs = torch.zeros((n_pts, 1), device=self.device)
        self.denom = torch.zeros((n_pts, 1), device=self.device)
        self.max_radii2D = torch.zeros((n_pts,), device=self.device)

    def _split_by_mask(self, selected_mask: torch.Tensor, N: int = 2):
        if not selected_mask.any():
            return None
        stds = self.get_scaling[selected_mask].repeat(N, 1)
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        rots = build_rotation(self._rotation[selected_mask]).repeat(N, 1, 1)
        new_tensors = {
            "xyz": torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
            + self.get_xyz[selected_mask].repeat(N, 1),
            "scaling": self.scaling_inverse_activation(
                self.get_scaling[selected_mask].repeat(N, 1) / (0.8 * N)
            ),
            "opacity": self._opacity[selected_mask].repeat(N, 1),
            "opacity_eta": self._opacity_eta[selected_mask].repeat(N, 1),
            "rotation": self._rotation[selected_mask].repeat(N, 1),
            "f_dc": self._features_dc[selected_mask].repeat(N, 1, 1),
            "f_rest": self._features_rest[selected_mask].repeat(N, 1, 1),
        }
        if self.use_vsnf:
            new_tensors["embedding"] = self._embedding[selected_mask].repeat(N, 1)
            new_tensors["uv_coord"] = self._uv_coord[selected_mask].repeat(N, 1)

        new_pgso_stats = {
            "ema": self.opacity_grad_ema[selected_mask].repeat(N, 1),
            "sq_ema": self.opacity_grad_sq_ema[selected_mask].repeat(N, 1),
            "count": self.opacity_grad_count[selected_mask].repeat(N, 1),
            "target": self.pgso_target_sigma[selected_mask].repeat(N, 1),
        }
        self.densification_postfix(new_tensors, new_pgso_stats)
        prune_filter = torch.cat(
            (
                selected_mask,
                torch.zeros(N * int(selected_mask.sum().item()), device=self.device, dtype=torch.bool),
            )
        )
        self.prune_points(prune_filter)
        return prune_filter

    def _clone_by_mask(self, selected_mask: torch.Tensor):
        if not selected_mask.any():
            return
        new_tensors = {
            "xyz": self._xyz[selected_mask],
            "f_dc": self._features_dc[selected_mask],
            "f_rest": self._features_rest[selected_mask],
            "opacity": self._opacity[selected_mask],
            "opacity_eta": self._opacity_eta[selected_mask],
            "scaling": self._scaling[selected_mask],
            "rotation": self._rotation[selected_mask],
        }
        if self.use_vsnf:
            new_tensors["embedding"] = self._embedding[selected_mask]
            new_tensors["uv_coord"] = self._uv_coord[selected_mask]

        new_pgso_stats = {
            "ema": self.opacity_grad_ema[selected_mask],
            "sq_ema": self.opacity_grad_sq_ema[selected_mask],
            "count": self.opacity_grad_count[selected_mask],
            "target": self.pgso_target_sigma[selected_mask],
        }
        self.densification_postfix(new_tensors, new_pgso_stats)

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points,), device=self.device)
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_mask = torch.logical_and(
            padded_grad >= grad_threshold,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent,
        )
        self._split_by_mask(selected_mask, N=N)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected_mask = torch.logical_and(
            torch.norm(grads, dim=-1) >= grad_threshold,
            torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent,
        )
        self._clone_by_mask(selected_mask)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity_effective(stochastic=False) < min_opacity).squeeze(-1)
        if self.use_pgso and self.pgso_use_gate and self.pgso_prune_omega > 0.0:
            low_reliability = (self.get_reliability_gate() < self.pgso_prune_omega).squeeze(-1)
            prune_mask = torch.logical_or(prune_mask, low_reliability)
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        if prune_mask.any() and not prune_mask.all():
            self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def densify_and_prune_fastgs(
        self,
        max_screen_size,
        min_opacity: float,
        extent: float,
        args,
        importance_score: torch.Tensor,
        pruning_score: torch.Tensor,
    ):
        """FastGS multi-view consistent densification (VCD) & pruning (VCP) + PGSO gating."""
        n0 = self.get_xyz.shape[0]
        owner_index = torch.arange(n0, device=self.device)

        grad_vars = self.xyz_gradient_accum / self.denom
        grad_vars[grad_vars.isnan()] = 0.0
        grads_abs = self.xyz_gradient_accum_abs / self.denom
        grads_abs[grads_abs.isnan()] = 0.0

        max_scale = torch.max(self.get_scaling, dim=1).values
        grad_qual = torch.norm(grad_vars, dim=-1) >= args.grad_thresh
        grad_abs_qual = torch.norm(grads_abs, dim=-1) >= args.grad_abs_thresh
        metric_mask = importance_score.reshape(-1) > 5

        clone_mask = (max_scale <= args.dense * extent) & grad_qual & metric_mask
        split_mask_0 = (max_scale > args.dense * extent) & grad_abs_qual & metric_mask

        if clone_mask.any():
            self._clone_by_mask(clone_mask)
            owner_index = torch.cat((owner_index, owner_index[clone_mask]), dim=0)

        split_mask = torch.zeros(self.get_xyz.shape[0], dtype=torch.bool, device=self.device)
        split_mask[:n0] = split_mask_0
        if split_mask.any():
            prune_filter = self._split_by_mask(split_mask, N=2)
            owner_index = torch.cat((owner_index, owner_index[split_mask].repeat(2)), dim=0)[
                ~prune_filter
            ]

        # Align per-Gaussian pruning scores across clone/split topology changes
        mapped_scores = pruning_score.reshape(-1)[owner_index]

        prune_mask = (self.get_opacity_effective(stochastic=False) < min_opacity).squeeze(-1)
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = prune_mask | big_points_vs | big_points_ws

        # FastGS probabilistic VCP pruning (50% budget weighted by harmfulness)
        final_prune = torch.zeros_like(prune_mask)
        to_remove = int(prune_mask.sum().item())
        remove_budget = int(0.5 * to_remove)
        if remove_budget > 0:
            inv_scores = 1.0 / (1e-6 + (1.0 - mapped_scores).clamp_min(0.0))
            positive = int((inv_scores > 0).sum().item())
            k = min(remove_budget, positive)
            if k > 0:
                sampled_indices = torch.multinomial(inv_scores.float(), k, replacement=False)
                selected = torch.zeros_like(prune_mask)
                selected[sampled_indices] = True
                final_prune = prune_mask & selected

        # PGSO reliability pruning directly removes confirmed high-conflict floaters
        if self.use_pgso and self.pgso_use_gate and self.pgso_prune_omega > 0.0:
            low_reliability = (self.get_reliability_gate() < self.pgso_prune_omega).squeeze(-1)
            final_prune = final_prune | low_reliability

        if final_prune.any() and not final_prune.all():
            self.prune_points(final_prune)

        # FastGS gentle central-opacity cap (<= 0.8) prevents logit saturation without harsh reset
        opacities_new = inverse_sigmoid(
            torch.min(torch.sigmoid(self._opacity), torch.full_like(self._opacity, 0.8))
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        torch.cuda.empty_cache()

    def final_prune_fastgs(self, min_opacity: float = 0.1, pruning_score: torch.Tensor = None):
        """FastGS post-densification VCP pruning (respecting PGSO effective opacity)."""
        prune_mask = (self.get_opacity_effective(stochastic=False) < min_opacity).squeeze(-1)
        if pruning_score is not None:
            prune_mask = prune_mask | (pruning_score.reshape(-1) > 0.9)
        if prune_mask.any() and not prune_mask.all():
            self.prune_points(prune_mask)
            torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        if viewspace_point_tensor.shape[1] >= 4:
            self.xyz_gradient_accum_abs[update_filter] += torch.norm(
                viewspace_point_tensor.grad[update_filter, 2:4], dim=-1, keepdim=True
            )
        self.denom[update_filter] += 1

    def set_eval(self, eval_mode: bool = True):
        self.eval_mode = bool(eval_mode)
        if self.use_vsnf:
            self.appearance_ae.train(not self.eval_mode)
            self.appearance_gen.train(not self.eval_mode)
            self.modulator_mlp.train(not self.eval_mode)
