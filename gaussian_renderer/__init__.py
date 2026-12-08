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

import inspect
import math
import torch

from net_modules.color_features_net import apply_beer_lambert_medium, eval_directional_bg
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

try:
    from diff_gaussian_rasterization_fastgs import (
        GaussianRasterizationSettings as FastGSRasterizationSettings,
        GaussianRasterizer as FastGSRasterizer,
    )

    FASTGS_RASTERIZER_AVAILABLE = True
except Exception:
    FastGSRasterizationSettings = None
    FastGSRasterizer = None
    FASTGS_RASTERIZER_AVAILABLE = False

try:
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings as LegacyRasterizationSettings,
        GaussianRasterizer as LegacyRasterizer,
    )

    _LEGACY_PARAMS = set(
        inspect.signature(LegacyRasterizationSettings.__new__).parameters.keys()
    )
    _LEGACY_NEEDS_PROJMATRIX_INV = "projmatrix_inv" in _LEGACY_PARAMS
except Exception:
    LegacyRasterizationSettings = None
    LegacyRasterizer = None
    _LEGACY_NEEDS_PROJMATRIX_INV = False

_ZERO_METRIC_MAP_CACHE = {}


def _get_zero_metric_map(height: int, width: int, device: torch.device) -> torch.Tensor:
    key = (height, width, str(device))
    buf = _ZERO_METRIC_MAP_CACHE.get(key)
    if buf is None:
        buf = torch.zeros(height * width, dtype=torch.int32, device=device)
        if len(_ZERO_METRIC_MAP_CACHE) >= 8:
            _ZERO_METRIC_MAP_CACHE.clear()
        _ZERO_METRIC_MAP_CACHE[key] = buf
    return buf


def _scale_grad(t: torch.Tensor, w: float) -> torch.Tensor:
    if t is None or w >= 1.0 or not t.requires_grad:
        return t
    if w <= 0.0:
        return t.detach()
    return t.detach() + w * (t - t.detach())


def render(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    override_color=None,
    use_cache: bool = False,
    use_noise: bool = False,
    noise_scale: float = 1.0,
    track_pgso_grad: bool = False,
    ref_image=None,
    latent=None,
    other_scene_img=None,
    mult: float = None,
    get_flag: bool = None,
    metric_map: torch.Tensor = None,
    gt_image: torch.Tensor = None,
    bg_grad: bool = True,
    return_depth_var: bool = False,
    return_depth: bool = False,
    geo_grad_scale: float = 1.0,
):
    """Render the scene with FastGS rasterizer, VSNF SH modulation, and PGSO opacity."""
    use_fastgs = bool(getattr(pc, "use_fastgs", True)) and FASTGS_RASTERIZER_AVAILABLE
    if not use_fastgs and LegacyRasterizer is None:
        raise RuntimeError(
            "Neither diff_gaussian_rasterization_fastgs nor diff_gaussian_rasterization is installed."
        )

    contra_loss = None
    dc = None
    shs = None
    colors_precomp = None
    eff_bg = bg_color
    medium_params = None

    if override_color is not None:
        colors_precomp = override_color
    else:
        z_used = None
        split_fastgs = use_fastgs and not pipe.convert_SHs_python
        if use_cache:
            if split_fastgs:
                dc, shs = pc.get_cached_dc_shs()
            else:
                modulated_shs = pc.get_cached_shs()
            if getattr(pc, "use_learned_bg", False):
                medium_params = pc.get_cached_medium()
                eff_bg = medium_params[0] if medium_params is not None else pc.get_cached_bg(bg_color)
        elif latent is not None:
            z_used = latent
            if split_fastgs:
                dc, shs = pc.compute_modulated_dc_shs_from_latent(latent)
            else:
                modulated_shs = pc.compute_modulated_sh_from_latent(latent)
        elif ref_image is not None:
            z_used = pc.encode_image(ref_image)
            if split_fastgs:
                dc, shs = pc.compute_modulated_dc_shs_from_latent(z_used)
            else:
                modulated_shs = pc.compute_modulated_sh_from_latent(z_used)
        elif not pc.eval_mode:
            sh_out, contra_loss, z_used = pc.forward_vsnf_train(
                viewpoint_camera,
                other_scene_img=other_scene_img,
                gt_image=gt_image,
                return_split=split_fastgs,
            )
            if split_fastgs:
                dc, shs = sh_out
            else:
                modulated_shs = sh_out
        else:
            # Evaluation without explicit reference uses cached training-derived appearance
            if split_fastgs:
                dc, shs = pc.get_cached_dc_shs()
            else:
                modulated_shs = pc.get_cached_shs()
            if getattr(pc, "use_learned_bg", False):
                medium_params = pc.get_cached_medium()
                eff_bg = medium_params[0] if medium_params is not None else pc.get_cached_bg(bg_color)

        if z_used is not None and getattr(pc, "use_learned_bg", False):
            medium_params = pc.compute_medium_from_latent(z_used)
            if medium_params is not None:
                eff_bg = medium_params[0]

        # Apply distance-aware Beer-Lambert attenuation & backscatter along camera-to-Gaussian range
        if medium_params is not None:
            bg_sh, beta_d, beta_b = medium_params
            depth_scale = getattr(pc, "scene_depth_scale", 0.0) or max(float(pc.spatial_lr_scale), 1.0)
            if split_fastgs:
                dc, shs = apply_beer_lambert_medium(
                    dc, shs, pc.get_xyz, viewpoint_camera.camera_center, depth_scale, bg_sh, beta_d, beta_b
                )
            else:
                dc_m, shs_m = apply_beer_lambert_medium(
                    modulated_shs[:, :1, :],
                    modulated_shs[:, 1:, :],
                    pc.get_xyz,
                    viewpoint_camera.camera_center,
                    depth_scale,
                    bg_sh,
                    beta_d,
                    beta_b,
                )
                modulated_shs = torch.cat([dc_m, shs_m], dim=1)

        if pipe.convert_SHs_python:
            shs_view = modulated_shs.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(modulated_shs.shape[0], 1)
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-8)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        elif not split_fastgs:
            shs = modulated_shs

    # FastGS writes signed 2D gradients to [:, :2] and absolute 2D gradients to [:, 2:]
    means2d_dim = 4 if use_fastgs else 3
    screenspace_points = (
        torch.zeros(
            (pc.get_xyz.shape[0], means2d_dim),
            dtype=pc.get_xyz.dtype,
            requires_grad=True,
            device=pc.get_xyz.device,
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    img_h = int(viewpoint_camera.image_height)
    img_w = int(viewpoint_camera.image_width)

    means3D_raw = pc.get_xyz
    means3D = _scale_grad(means3D_raw, geo_grad_scale)
    means2D = screenspace_points
    opacity = pc.get_opacity_effective(
        stochastic=use_noise, noise_scale=noise_scale, track_grad=track_pgso_grad
    )

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = _scale_grad(pc.get_covariance(scaling_modifier), geo_grad_scale)
    else:
        scales = _scale_grad(pc.get_scaling, geo_grad_scale)
        rotations = _scale_grad(pc.get_rotation, geo_grad_scale)

    accum_metric_counts = None
    depth = None
    depth_var = None
    alpha_out = None

    bg_is_directional = eff_bg.dim() == 2
    if bg_is_directional:
        bg_map, bg_mean = eval_directional_bg(eff_bg, viewpoint_camera)
        raster_bg = bg_mean.detach()
    else:
        bg_map = None
        bg_mean = eff_bg
        raster_bg = eff_bg.detach()

    if use_fastgs:
        eff_mult = float(pc.fastgs_mult if mult is None else mult)
        if metric_map is None:
            metric_map = _get_zero_metric_map(img_h, img_w, means3D.device)
        raster_settings = FastGSRasterizationSettings(
            image_height=img_h,
            image_width=img_w,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=raster_bg,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            mult=eff_mult,
            prefiltered=False,
            debug=pipe.debug,
            get_flag=get_flag,
            metric_map=metric_map,
        )
        rasterizer = FastGSRasterizer(raster_settings=raster_settings)
        rendered_image, radii, accum_metric_counts = rasterizer(
            means3D=means3D,
            means2D=means2D,
            dc=dc,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )
        # Single-pass auxiliary render of [z_norm, z_norm^2, 1.0] (sh_degree=0, bg=0) provides:
        #   1) exact transmittance T_end = 1 - alpha for directional far-water dome compositing,
        #   2) expected depth D = aux[0] / alpha,
        #   3) differentiable ray depth variance aux[1] - aux[0]^2 / alpha to suppress mid-water floaters.
        need_bg_pass = (not get_flag) and (
            bg_is_directional or (bg_grad and eff_bg.requires_grad and torch.is_grad_enabled())
        )
        need_dvar = (not get_flag) and return_depth_var and torch.is_grad_enabled()
        need_depth = (not get_flag) and return_depth
        if need_bg_pass or need_dvar or need_depth:
            depth_scale = getattr(pc, "scene_depth_scale", 0.0) or max(float(pc.spatial_lr_scale), 1.0)
            z_max = 3.0 * depth_scale
            w2v = viewpoint_camera.world_view_transform
            aux_settings = raster_settings._replace(
                bg=torch.zeros(3, device=means3D.device, dtype=means3D.dtype),
                sh_degree=0,
                get_flag=False,
            )
            if need_dvar:
                z_cam = (means3D_raw * w2v[:3, 2].view(1, 3)).sum(dim=-1, keepdim=True) + w2v[3, 2]
                z_norm = (z_cam / z_max).clamp(0.0, 1.0)
                c_aux = torch.cat([z_norm, z_norm.pow(2), torch.ones_like(z_norm)], dim=-1)
                aux_img, _, _ = FastGSRasterizer(raster_settings=aux_settings)(
                    means3D=means3D_raw,
                    means2D=means2D.detach(),
                    dc=None,
                    shs=None,
                    colors_precomp=c_aux,
                    opacities=opacity,
                    scales=scales.detach() if scales is not None else None,
                    rotations=rotations.detach() if rotations is not None else None,
                    cov3D_precomp=cov3D_precomp.detach() if cov3D_precomp is not None else None,
                )
                alpha_aux = aux_img[2:3].clamp(0.0, 1.0)
                alpha_out = alpha_aux
                depth = aux_img[0:1] / alpha_aux.clamp_min(1e-4)
                depth_var = torch.clamp(
                    aux_img[1:2] - aux_img[0:1].pow(2) / alpha_aux.clamp_min(1e-4), min=0.0
                )
                transmittance = (1.0 - alpha_aux.detach()).clamp(0.0, 1.0)
            else:
                with torch.no_grad():
                    z_cam = (means3D.detach() * w2v[:3, 2].view(1, 3)).sum(dim=-1, keepdim=True) + w2v[3, 2]
                    z_norm = (
                        (z_cam / z_max).clamp_min(0.0)
                        if return_depth
                        else (z_cam / z_max).clamp(0.0, 1.0)
                    )
                    c_aux = torch.cat([z_norm, z_norm.pow(2), torch.ones_like(z_norm)], dim=-1)
                    aux_img, _, _ = FastGSRasterizer(raster_settings=aux_settings)(
                        means3D=means3D.detach(),
                        means2D=means2D.detach(),
                        dc=None,
                        shs=None,
                        colors_precomp=c_aux,
                        opacities=opacity.detach(),
                        scales=scales.detach() if scales is not None else None,
                        rotations=rotations.detach() if rotations is not None else None,
                        cov3D_precomp=cov3D_precomp.detach() if cov3D_precomp is not None else None,
                    )
                    alpha_aux = aux_img[2:3].clamp(0.0, 1.0)
                    alpha_out = alpha_aux
                    depth = aux_img[0:1] / alpha_aux.clamp_min(1e-4)
                    transmittance = (1.0 - alpha_aux).clamp(0.0, 1.0)
            if need_bg_pass:
                target_bg = bg_map if bg_is_directional else eff_bg.view(3, 1, 1)
                rendered_image = rendered_image + transmittance * (target_bg - raster_bg.view(3, 1, 1))
    else:
        settings_kwargs = dict(
            image_height=img_h,
            image_width=img_w,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=raster_bg,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=pipe.debug,
        )
        if _LEGACY_NEEDS_PROJMATRIX_INV:
            settings_kwargs["projmatrix_inv"] = torch.inverse(
                viewpoint_camera.full_proj_transform
            )
        raster_settings = LegacyRasterizationSettings(**settings_kwargs)
        rasterizer = LegacyRasterizer(raster_settings=raster_settings)
        raster_out = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )
        if len(raster_out) == 2:
            rendered_image, radii = raster_out
        else:
            rendered_image = raster_out[0]
            radii = raster_out[-1]
            depth = raster_out[-2] if len(raster_out) >= 4 else None

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "contra_loss": contra_loss,
        "accum_metric_counts": accum_metric_counts,
        "depth": depth,
        "depth_var": depth_var,
        "alpha": alpha_out,
    }
