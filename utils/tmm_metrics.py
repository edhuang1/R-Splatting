"""Unified 3-Pillar and Secondary Evaluation Metrics for TMM Paper Revision.

Implements all frozen metric protocols from PROJECT.md / SCOPE.md:
  - Pillar 1: Beer-Lambert Local Structure Fidelity (S_loc)
  - Pillar 2: 3D Rigid Depth Reprojection Consistency (R-PSNR, R-LPIPS, eps_geo)
  - Pillar 3a: COLMAP SfM Sparse Depth (AbsRel, delta_1, med_scale_ratio)
  - Pillar 3b: SeaThru-NeRF ColorChecker CIEDE2000 (delta_e00_gray, delta_e00_all)
  - Pillar 3c: Depth Anything V2 Table V (AbsRel, SI-Log, delta1, delta2, delta3)
  - Secondary: Full-image degraded-view PSNR, SSIM (kornia win=11), LPIPS (alex)
"""

from collections import OrderedDict
import json
import math
import os
from typing import Dict, List, Optional, Tuple

from kornia.metrics import ssim as kornia_ssim
import lpips
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from scene.colmap_loader import (
    qvec2rotmat,
    read_extrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_binary,
    read_intrinsics_text,
    read_next_bytes,
)
from scene.dataset_readers import readColmapSceneInfo
from utils.graphics_utils import focal2fov, fov2focal, getWorld2View2

FROZEN_CONFIG = {
    "s_loc": {
        "window_size": 11,
        "sigma_w": 1.5,
        "c3": 1e-12,
        "tau": 0.015,
        "luma_weights": [0.299, 0.587, 0.114],
        "zncc_mode": "per_channel_rgb_mean",
        "mask_mode": "gt_luma_std_gt_tau",
        "s_loc_padding": "replicate",
    },
    "pillar2": {
        "intrinsics": "K_eff_centered",
        "pixel_center_offset": 0.5,
        "align_corners": False,
        "pairing_rule": "nearest_center_min_5pct_sfm_overlap_fallback_argmax",
        "min_overlap": 0.05,
        "tau_occ": 0.05,
        "min_depth": 1e-3,
        "lpips_net": "alex",
        "lpips_spatial": True,
    },
    "pillar3a_sfm": {
        "z_sfm_min": 0.1,
        "z_pred_min": 1e-3,
        "delta1_thresh": 1.25,
        "scale_align_trigger": 0.05,
    },
    "pillar3b_colorchecker": {
        "roi_path": "data_utils/colorchecker_rois.json",
        "chart_type": "DGK_18patch_3x6",
        "exposure_norm": "scalar_luminance_unoccluded_row0",
        "illuminant": "D65",
    },
    "pillar3c_dav2": {
        "crop_mode": "central_50pct",
        "da_disp_min": 0.05,
        "d_gs_min": 1e-3,
        "alpha_min": 0.5,
        "pred_clip_min": 1e-4,
        "alignment": "affine_lsq_inv_depth_to_disp",
    },
    "secondary": {
        "psnr_peak": 1.0,
        "ssim_window": 11,
        "lpips_net": "alex",
    },
}

DEFAULT_ROIS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_utils",
    "colorchecker_rois.json",
)


# ---------------------------------------------------------------------------
# Gaussian Window & Pillar 1: Beer-Lambert Local Structure Fidelity (S_loc)
# ---------------------------------------------------------------------------

def _gaussian_window_2d(
    window_size: int = 11,
    sigma: float = 1.5,
    channels: int = 1,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size // 2)
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d).unsqueeze(0).unsqueeze(0)
    return g2d.expand(channels, 1, window_size, window_size).contiguous()


def _to_bchw(img) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        is_int = np.issubdtype(img.dtype, np.integer)
        arr = img.astype(np.float32)
        if is_int or (arr.size > 0 and arr.max() > 1.0):
            arr = arr / 255.0
        t = torch.from_numpy(arr)
        if t.ndim == 3 and t.shape[-1] in (1, 3, 4):
            t = t[..., :3].permute(2, 0, 1)
        elif t.ndim == 2:
            t = t.unsqueeze(0)
        t = t.unsqueeze(0)
        return t
    is_int = not img.is_floating_point()
    t = img.float()
    if is_int or (t.numel() > 0 and float(t.max().item()) > 1.0):
        t = t / 255.0
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[1] > 3:
        t = t[:, :3]
    return t


@torch.no_grad()
def compute_s_loc(
    pred,
    gt,
    window_size: int = 11,
    sigma_w: float = 1.5,
    c3: float = 1e-12,
    tau: float = 0.015,
) -> dict:
    """Compute Beer-Lambert Local Structure Fidelity S_loc(pred, gt).

    Uses an 11x11 Gaussian window (sigma=1.5), true affine-invariant ZNCC
    stabilizer c3=1e-12, Rec.601 luminance foreground texture mask
    sigma_{Y,W} > tau (0.015), and per-channel RGB ZNCC averaged over Omega_tex.
    """
    pred_t = _to_bchw(pred).clamp(0.0, 1.0).to(dtype=torch.float64)
    gt_t = _to_bchw(gt).to(device=pred_t.device, dtype=torch.float64).clamp(0.0, 1.0)
    pad = window_size // 2

    w1 = _gaussian_window_2d(window_size, sigma_w, 1, pred_t.device, pred_t.dtype)
    w3 = _gaussian_window_2d(window_size, sigma_w, 3, pred_t.device, pred_t.dtype)

    # Rec.601 luminance Y on GT (replicate-padded to avoid border variance artifacts)
    y_gt = 0.299 * gt_t[:, 0:1] + 0.587 * gt_t[:, 1:2] + 0.114 * gt_t[:, 2:3]
    y_gt_pad = F.pad(y_gt, (pad, pad, pad, pad), mode="replicate")
    mu_y = F.conv2d(y_gt_pad, w1, padding=0)
    var_y = torch.clamp_min(F.conv2d(y_gt_pad * y_gt_pad, w1, padding=0) - mu_y * mu_y, 0.0)
    sigma_y = torch.sqrt(var_y)
    omega_tex = sigma_y > tau
    valid_frac = float(omega_tex.float().mean().item())

    # Per-channel Cauchy-Schwarz affine-invariant RGB ZNCC
    pred_pad = F.pad(pred_t, (pad, pad, pad, pad), mode="replicate")
    gt_pad = F.pad(gt_t, (pad, pad, pad, pad), mode="replicate")
    mu_p = F.conv2d(pred_pad, w3, padding=0, groups=3)
    mu_g = F.conv2d(gt_pad, w3, padding=0, groups=3)
    var_p = torch.clamp_min(F.conv2d(pred_pad * pred_pad, w3, padding=0, groups=3) - mu_p * mu_p, 0.0)
    var_g = torch.clamp_min(F.conv2d(gt_pad * gt_pad, w3, padding=0, groups=3) - mu_g * mu_g, 0.0)
    cov = F.conv2d(pred_pad * gt_pad, w3, padding=0, groups=3) - mu_p * mu_g

    zncc_c = (cov + c3) / torch.sqrt((var_p + c3) * (var_g + c3))
    zncc_map = zncc_c.mean(dim=1, keepdim=True)

    if omega_tex.any():
        s_loc = float(zncc_map[omega_tex].mean().item())
    else:
        s_loc = float(zncc_map.mean().item())

    return {
        "s_loc": s_loc,
        "valid_frac": valid_frac,
        "num_valid_pixels": int(omega_tex.sum().item()),
    }


# ---------------------------------------------------------------------------
# COLMAP Scene & Camera Geometry Helpers
# ---------------------------------------------------------------------------

def _resolve_sparse_dir(scene_path: str) -> str:
    sparse_root = os.path.join(scene_path, "sparse")
    if os.path.isfile(os.path.join(sparse_root, "images.bin")) or os.path.isfile(
        os.path.join(sparse_root, "images.txt")
    ):
        return sparse_root
    sparse_0 = os.path.join(sparse_root, "0")
    if os.path.isfile(os.path.join(sparse_0, "images.bin")) or os.path.isfile(
        os.path.join(sparse_0, "images.txt")
    ):
        return sparse_0
    raise FileNotFoundError(f"Could not find COLMAP sparse/ or sparse/0/ in {scene_path}")


def read_points3d_id_xyz(sparse_dir: str) -> Dict[int, np.ndarray]:
    """Read COLMAP points3D preserving exact point3D_id -> xyz mapping."""
    bin_path = os.path.join(sparse_dir, "points3D.bin")
    if os.path.isfile(bin_path):
        pts = {}
        with open(bin_path, "rb") as fid:
            num_points = read_next_bytes(fid, 8, "Q")[0]
            for _ in range(num_points):
                props = read_next_bytes(fid, 43, "QdddBBBd")
                pid = int(props[0])
                pts[pid] = np.array(props[1:4], dtype=np.float64)
                track_len = read_next_bytes(fid, 8, "Q")[0]
                fid.seek(8 * track_len, 1)
        return pts

    txt_path = os.path.join(sparse_dir, "points3D.txt")
    if os.path.isfile(txt_path):
        pts = {}
        with open(txt_path, "r", encoding="utf-8") as fid:
            for line in fid:
                line = line.strip()
                if not line or line[0] == "#":
                    continue
                elems = line.split()
                pid = int(elems[0])
                pts[pid] = np.array(
                    [float(elems[1]), float(elems[2]), float(elems[3])], dtype=np.float64
                )
        return pts
    raise FileNotFoundError(f"Missing points3D.bin / points3D.txt in {sparse_dir}")


def compute_effective_intrinsics(
    fov_x: float,
    fov_y: float,
    width: int,
    height: int,
) -> Dict[str, float]:
    """Effective centered PINHOLE intrinsics matching FastGSRasterizer."""
    return {
        "fx": float(fov2focal(fov_x, width)),
        "fy": float(fov2focal(fov_y, height)),
        "cx": float(width) / 2.0,
        "cy": float(height) / 2.0,
        "width": int(width),
        "height": int(height),
    }


def load_colmap_test_context(scene_path: str) -> dict:
    """Load held-out test cameras, extrinsics, intrinsics, and sparse 3D points."""
    scene_info = readColmapSceneInfo(scene_path, "images", eval=True, max_enhanced=0)
    sparse_dir = _resolve_sparse_dir(scene_path)
    if os.path.isfile(os.path.join(sparse_dir, "images.bin")):
        cam_extrinsics = read_extrinsics_binary(os.path.join(sparse_dir, "images.bin"))
        cam_intrinsics = read_intrinsics_binary(os.path.join(sparse_dir, "sparse" if False else "cameras.bin"))
    else:
        cam_extrinsics = read_extrinsics_text(os.path.join(sparse_dir, "images.txt"))
        cam_intrinsics = read_intrinsics_text(os.path.join(sparse_dir, "cameras.txt"))

    extr_by_uid = {int(v.id): v for v in cam_extrinsics.values()}
    extr_by_basename = {os.path.basename(v.name): v for v in cam_extrinsics.values()}
    points3d = read_points3d_id_xyz(sparse_dir)

    test_views = []
    for idx, cam in enumerate(scene_info.test_cameras):
        bname = os.path.basename(cam.image_path)
        extr = extr_by_uid.get(int(cam.uid)) or extr_by_basename.get(bname)
        w2c = getWorld2View2(cam.R, cam.T).astype(np.float64)
        c2w = np.linalg.inv(w2c)
        k_eff = compute_effective_intrinsics(cam.FovX, cam.FovY, cam.width, cam.height)
        test_views.append(
            {
                "index": idx,
                "uid": int(cam.uid),
                "image_name": cam.image_name,
                "filename": bname,
                "image_path": cam.image_path,
                "width": int(cam.width),
                "height": int(cam.height),
                "FoVx": float(cam.FovX),
                "FoVy": float(cam.FovY),
                "K_eff": k_eff,
                "W2C": w2c,
                "C2W": c2w,
                "cam_center": c2w[:3, 3].copy(),
                "extr": extr,
            }
        )

    return {
        "scene_path": scene_path,
        "sparse_dir": sparse_dir,
        "test_views": test_views,
        "points3d": points3d,
        "cam_intrinsics": cam_intrinsics,
        "num_train": len(scene_info.train_cameras_ori),
        "num_test": len(test_views),
    }


# ---------------------------------------------------------------------------
# Pillar 2: Test-View Pairing & 3D Rigid Depth Reprojection Consistency
# ---------------------------------------------------------------------------

def _frustum_overlap_fraction(
    view_i: dict,
    view_j: dict,
    points3d: Dict[int, np.ndarray],
    z_min: float = 0.1,
) -> float:
    extr_i = view_i.get("extr")
    if extr_i is None or not points3d:
        return 0.0
    pids = extr_i.point3D_ids[extr_i.point3D_ids >= 0]
    if len(pids) == 0:
        return 0.0
    pts = [points3d[int(pid)] for pid in pids if int(pid) in points3d]
    if not pts:
        return 0.0
    xyz = np.asarray(pts, dtype=np.float64)  # [M, 3]
    w2c_j = view_j["W2C"]
    p_j = (w2c_j[:3, :3] @ xyz.T + w2c_j[:3, 3:4]).T
    z_j = p_j[:, 2]
    k_j = view_j["K_eff"]
    valid_z = z_j > z_min
    if not np.any(valid_z):
        return 0.0
    u_j = k_j["fx"] * (p_j[:, 0] / np.where(valid_z, z_j, 1.0)) + k_j["cx"]
    v_j = k_j["fy"] * (p_j[:, 1] / np.where(valid_z, z_j, 1.0)) + k_j["cy"]
    in_frustum = valid_z & (u_j >= 0.0) & (u_j < k_j["width"]) & (v_j >= 0.0) & (v_j < k_j["height"])
    return float(np.mean(in_frustum))


def select_pillar2_pairs(
    test_views: List[dict],
    points3d: Dict[int, np.ndarray],
    min_overlap: float = 0.05,
) -> List[dict]:
    """Deterministic held-out test-view pairing from COLMAP sparse/ only.

    For each test view i, picks nearest camera center j != i with >= min_overlap
    (5%) COLMAP 3D-point frustum overlap; fallback to argmax overlap if none qualifies.
    """
    n = len(test_views)
    if n < 2:
        return []
    pairs = []
    for i in range(n):
        vi = test_views[i]
        candidates = []
        for j in range(n):
            if j == i:
                continue
            vj = test_views[j]
            dist = float(np.linalg.norm(vi["cam_center"] - vj["cam_center"]))
            ov = _frustum_overlap_fraction(vi, vj, points3d)
            candidates.append((j, dist, ov))
        qualified = [c for c in candidates if c[2] >= min_overlap]
        if qualified:
            best_j, best_dist, best_ov = min(qualified, key=lambda c: (c[1], -c[2], c[0]))
            fallback = False
        else:
            best_j, best_dist, best_ov = max(candidates, key=lambda c: (c[2], -c[1], -c[0]))
            fallback = True
        pairs.append(
            {
                "i": i,
                "j": best_j,
                "dist": best_dist,
                "overlap": best_ov,
                "fallback_argmax": fallback,
            }
        )
    return pairs


@torch.no_grad()
def compute_pillar2_pair(
    img_i,
    depth_i,
    k_i: dict,
    w2c_i: np.ndarray,
    img_j,
    depth_j,
    k_j: dict,
    w2c_j: np.ndarray,
    tau_occ: float = 0.05,
    min_depth: float = 1e-3,
    lpips_spatial_fn=None,
) -> dict:
    """Warp view j -> view i using D_i and compute R-PSNR, R-LPIPS, and eps_geo."""
    i_t = _to_bchw(img_i).clamp(0.0, 1.0)
    device = i_t.device
    if lpips_spatial_fn is not None:
        lp_param = next(lpips_spatial_fn.parameters(), None)
        if lp_param is not None:
            device = lp_param.device
            i_t = i_t.to(device=device, dtype=torch.float32)
    j_t = _to_bchw(img_j).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

    d_i_np = np.asarray(depth_i, dtype=np.float32)
    d_j_np = np.asarray(depth_j, dtype=np.float32)
    d_i_t = torch.from_numpy(d_i_np).to(device=device).view(1, 1, d_i_np.shape[-2], d_i_np.shape[-1])
    d_j_t = torch.from_numpy(d_j_np).to(device=device).view(1, 1, d_j_np.shape[-2], d_j_np.shape[-1])

    h_i, w_i = i_t.shape[-2], i_t.shape[-1]
    h_j, w_j = j_t.shape[-2], j_t.shape[-1]

    # Pixel centers (+0.5)
    u_i = torch.arange(w_i, device=device, dtype=torch.float32) + 0.5
    v_i = torch.arange(h_i, device=device, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(v_i, u_i, indexing="ij")  # [H_i, W_i]

    d_i_hw = d_i_t[0, 0]
    x_cam_i = (uu - float(k_i["cx"])) / float(k_i["fx"]) * d_i_hw
    y_cam_i = (vv - float(k_i["cy"])) / float(k_i["fy"]) * d_i_hw
    z_cam_i = d_i_hw

    # T_{j<-i} = W2C_j @ inv(W2C_i)
    t_ji = torch.from_numpy((w2c_j @ np.linalg.inv(w2c_i)).astype(np.float32)).to(device=device)
    r_ji = t_ji[:3, :3]
    tr_ji = t_ji[:3, 3]

    p_i_flat = torch.stack([x_cam_i, y_cam_i, z_cam_i], dim=0).reshape(3, -1)
    p_j_flat = r_ji @ p_i_flat + tr_ji.view(3, 1)
    x_j = p_j_flat[0].view(h_i, w_i)
    y_j = p_j_flat[1].view(h_i, w_i)
    z_proj = p_j_flat[2].view(h_i, w_i)

    z_safe = torch.where(z_proj > min_depth, z_proj, torch.ones_like(z_proj))
    u_j = float(k_j["fx"]) * (x_j / z_safe) + float(k_j["cx"])
    v_j = float(k_j["fy"]) * (y_j / z_safe) + float(k_j["cy"])

    in_frustum = (
        (z_proj > min_depth)
        & (u_j >= 0.5)
        & (u_j <= float(w_j) - 0.5)
        & (v_j >= 0.5)
        & (v_j <= float(h_j) - 0.5)
    )

    # align_corners=False normalized coords for +0.5 pixel centers
    gx = 2.0 * u_j / float(w_j) - 1.0
    gy = 2.0 * v_j / float(h_j) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, H_i, W_i, 2]

    img_j_warp = F.grid_sample(
        j_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    d_j_samp = F.grid_sample(
        d_j_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[0, 0]

    eps_geo = torch.abs(z_proj - d_j_samp) / z_safe
    in_geom = in_frustum & (d_i_hw > min_depth) & (d_j_samp > min_depth)
    valid = in_geom & (eps_geo < tau_occ)

    valid_4d = valid.view(1, 1, h_i, w_i)
    valid_frac = float(valid.float().mean().item())
    num_valid = int(valid.sum().item())

    if num_valid == 0:
        return {
            "r_psnr": float("nan"),
            "cr_psnr": float("nan"),
            "r_lpips": float("nan"),
            "eps_geo": float("nan"),
            "eps_geo_all": float(eps_geo[in_geom].mean().item()) if in_geom.any() else float("nan"),
            "valid_frac": 0.0,
            "num_valid": 0,
        }

    mse_map = (i_t - img_j_warp).pow(2).mean(dim=1, keepdim=True)
    mse_val = float(mse_map[valid_4d].mean().item())
    r_psnr = float(-10.0 * math.log10(max(mse_val, 1e-10)))
    vals_i = i_t.expand(1, 3, h_i, w_i)[valid_4d.expand(1, 3, h_i, w_i)]
    stride_i = max(1, vals_i.numel() // 65536)
    sub_i = vals_i[::stride_i]
    dyn_i = float((torch.quantile(sub_i, 0.99) - torch.quantile(sub_i, 0.01)).clamp_min(1e-3).item())
    cr_psnr = float(10.0 * math.log10((dyn_i * dyn_i) / max(mse_val, 1e-10)))
    eps_geo_valid = float(eps_geo[valid].mean().item())
    eps_geo_all = float(eps_geo[in_geom].mean().item()) if in_geom.any() else eps_geo_valid

    r_lpips = float("nan")
    if lpips_spatial_fn is not None:
        img_j_for_lpips = torch.where(valid_4d.expand_as(i_t), img_j_warp, i_t)
        lp_map = lpips_spatial_fn(i_t, img_j_for_lpips, normalize=True)
        if lp_map.shape[-2:] != (h_i, w_i):
            lp_map = F.interpolate(lp_map, size=(h_i, w_i), mode="bilinear", align_corners=False)
        r_lpips = float(lp_map[valid_4d].mean().item())

    return {
        "r_psnr": r_psnr,
        "cr_psnr": cr_psnr,
        "r_lpips": r_lpips,
        "eps_geo": eps_geo_valid,
        "eps_geo_all": eps_geo_all,
        "valid_frac": valid_frac,
        "num_valid": num_valid,
    }


# ---------------------------------------------------------------------------
# Pillar 3a: COLMAP SfM Sparse Depth Accuracy
# ---------------------------------------------------------------------------

def compute_pillar3a_sfm_view(
    depth_pred: np.ndarray,
    view_meta: dict,
    points3d: Dict[int, np.ndarray],
    z_sfm_min: float = 0.1,
    z_pred_min: float = 1e-3,
    delta1_thresh: float = 1.25,
) -> dict:
    """Evaluate expected depth map against observed COLMAP sparse 3D points."""
    extr = view_meta.get("extr")
    if extr is None or not points3d:
        return {
            "abs_rel": float("nan"),
            "delta_1": float("nan"),
            "med_scale_ratio": float("nan"),
            "abs_rel_aligned": float("nan"),
            "delta_1_aligned": float("nan"),
            "num_points": 0,
        }

    pids = extr.point3D_ids[extr.point3D_ids >= 0]
    pts = [points3d[int(pid)] for pid in pids if int(pid) in points3d]
    if not pts:
        return {
            "abs_rel": float("nan"),
            "delta_1": float("nan"),
            "med_scale_ratio": float("nan"),
            "abs_rel_aligned": float("nan"),
            "delta_1_aligned": float("nan"),
            "num_points": 0,
        }

    xyz = np.asarray(pts, dtype=np.float64)
    w2c = view_meta["W2C"]
    p_cam = (w2c[:3, :3] @ xyz.T + w2c[:3, 3:4]).T
    z_sfm = p_cam[:, 2]

    h, w = depth_pred.shape[-2], depth_pred.shape[-1]
    k = view_meta["K_eff"]
    # Rescale K_eff if rendered depth resolution differs from view_meta resolution
    scale_x = float(w) / float(k["width"])
    scale_y = float(h) / float(k["height"])
    fx = k["fx"] * scale_x
    fy = k["fy"] * scale_y
    cx = float(w) / 2.0
    cy = float(h) / 2.0

    valid_z = z_sfm > z_sfm_min
    z_safe = np.where(valid_z, z_sfm, 1.0)
    u = fx * (p_cam[:, 0] / z_safe) + cx
    v = fy * (p_cam[:, 1] / z_safe) + cy

    in_bounds = valid_z & (u >= 0.0) & (u < float(w - 1)) & (v >= 0.0) & (v < float(h - 1))
    if not np.any(in_bounds):
        return {
            "abs_rel": float("nan"),
            "delta_1": float("nan"),
            "med_scale_ratio": float("nan"),
            "abs_rel_aligned": float("nan"),
            "delta_1_aligned": float("nan"),
            "num_points": 0,
        }

    u_v = u[in_bounds]
    v_v = v[in_bounds]
    z_sfm_v = z_sfm[in_bounds]

    # Bilinear interpolation in +0.5 pixel-center convention via grid_sample
    d_t = torch.from_numpy(depth_pred.astype(np.float32)).view(1, 1, h, w)
    gx = torch.from_numpy((2.0 * u_v / float(w) - 1.0).astype(np.float32))
    gy = torch.from_numpy((2.0 * v_v / float(h) - 1.0).astype(np.float32))
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
    z_pred_v = (
        F.grid_sample(d_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        .view(-1)
        .numpy()
        .astype(np.float64)
    )

    keep = z_pred_v > z_pred_min
    if not np.any(keep):
        return {
            "abs_rel": float("nan"),
            "delta_1": float("nan"),
            "med_scale_ratio": float("nan"),
            "abs_rel_aligned": float("nan"),
            "delta_1_aligned": float("nan"),
            "num_points": 0,
        }

    z_p = z_pred_v[keep]
    z_s = z_sfm_v[keep]
    abs_rel = float(np.mean(np.abs(z_p - z_s) / z_s))
    delta_1 = float(np.mean(np.maximum(z_p / z_s, z_s / z_p) < delta1_thresh))
    med_ratio = float(np.median(z_s / z_p))

    z_p_aligned = z_p * med_ratio
    abs_rel_aligned = float(np.mean(np.abs(z_p_aligned - z_s) / z_s))
    delta_1_aligned = float(
        np.mean(np.maximum(z_p_aligned / z_s, z_s / z_p_aligned) < delta1_thresh)
    )

    return {
        "abs_rel": abs_rel,
        "delta_1": delta_1,
        "med_scale_ratio": med_ratio,
        "abs_rel_aligned": abs_rel_aligned,
        "delta_1_aligned": delta_1_aligned,
        "num_points": int(z_p.size),
    }


# ---------------------------------------------------------------------------
# Pillar 3b: SeaThru-NeRF ColorChecker CIEDE2000 + Overlay Generator
# ---------------------------------------------------------------------------

def compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute 3x3 projective homography mapping src_pts (4x2) -> dst_pts (4x2)."""
    a = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros((8,), dtype=np.float64)
    for i in range(4):
        u, v = src_pts[i]
        x, y = dst_pts[i]
        a[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v]
        b[2 * i] = x
        a[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v]
        b[2 * i + 1] = y
    h_vec = np.linalg.solve(a, b)
    return np.array(
        [[h_vec[0], h_vec[1], h_vec[2]], [h_vec[3], h_vec[4], h_vec[5]], [h_vec[6], h_vec[7], 1.0]],
        dtype=np.float64,
    )


def apply_homography(h_mat: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Map [..., 2] points through 3x3 homography."""
    orig_shape = uv.shape[:-1]
    pts = uv.reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([pts, ones], axis=1) @ h_mat.T
    xy = hom[:, :2] / np.where(np.abs(hom[:, 2:3]) > 1e-12, hom[:, 2:3], 1e-12)
    return xy.reshape(*orig_shape, 2)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_rgb_to_xyz_d65(rgb_lin: np.ndarray) -> np.ndarray:
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    return np.asarray(rgb_lin, dtype=np.float64) @ m.T


def xyz_d65_to_lab(xyz: np.ndarray) -> np.ndarray:
    wp = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    t = np.clip(np.asarray(xyz, dtype=np.float64) / wp, 0.0, None)
    delta = 6.0 / 29.0
    delta3 = delta ** 3
    f = np.where(t > delta3, np.cbrt(t), t / (3.0 * delta * delta) + 4.0 / 29.0)
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def lstar_to_relative_y(l_star: np.ndarray) -> np.ndarray:
    l_arr = np.asarray(l_star, dtype=np.float64)
    fy = (l_arr + 16.0) / 116.0
    delta = 6.0 / 29.0
    return np.where(l_arr > 8.0, fy ** 3, 3.0 * (delta ** 2) * (fy - 4.0 / 29.0))


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized Sharma et al. (2005) CIEDE2000 color difference."""
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0 ** 7)))

    a1_p = (1.0 + g) * a1
    a2_p = (1.0 + g) * a2
    c1_p = np.hypot(a1_p, b1)
    c2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0

    dl_p = l2 - l1
    dc_p = c2_p - c1_p

    c_prod = c1_p * c2_p
    dh_raw = h2_p - h1_p
    dh_p = np.where(
        c_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    d_big_h_p = 2.0 * np.sqrt(c_prod) * np.sin(np.radians(0.5 * dh_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1_p + c2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        c_prod == 0.0,
        h_sum,
        np.where(
            np.abs(dh_raw) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p ** 7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0 ** 7))

    l_term = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_term) / np.sqrt(20.0 + l_term)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    dl_term = dl_p / s_l
    dc_term = dc_p / s_c
    dh_term = d_big_h_p / s_h
    return np.sqrt(
        np.clip(
            dl_term ** 2 + dc_term ** 2 + dh_term ** 2 + r_t * dc_term * dh_term,
            0.0,
            None,
        )
    )


def _patch_uv_bounds(row: int, col: int, row_heights: List[float], cols: int, inner_frac: float):
    y0 = sum(row_heights[:row])
    y1 = y0 + row_heights[row]
    x0 = float(col) / float(cols)
    x1 = float(col + 1) / float(cols)
    margin_x = 0.5 * (1.0 - inner_frac) * (x1 - x0)
    margin_y = 0.5 * (1.0 - inner_frac) * (y1 - y0)
    return (x0, x1, y0, y1), (x0 + margin_x, x1 - margin_x, y0 + margin_y, y1 - margin_y)


def _sample_patch_median_srgb(
    img_rgb: np.ndarray,
    h_mat: np.ndarray,
    inner_bounds: Tuple[float, float, float, float],
    grid_n: int = 11,
) -> np.ndarray:
    """Sample median sRGB [0,1] inside inner 50% of a patch via bilinear grid."""
    ix0, ix1, iy0, iy1 = inner_bounds
    us = np.linspace(ix0, ix1, grid_n)
    vs = np.linspace(iy0, iy1, grid_n)
    uu, vv = np.meshgrid(us, vs)
    uv = np.stack([uu, vv], axis=-1)
    xy = apply_homography(h_mat, uv).reshape(-1, 2)

    h, w = img_rgb.shape[:2]
    t = torch.from_numpy(img_rgb.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    gx = torch.from_numpy((2.0 * xy[:, 0] / float(w) - 1.0).astype(np.float32))
    gy = torch.from_numpy((2.0 * xy[:, 1] / float(h) - 1.0).astype(np.float32))
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
    sampled = (
        F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        .squeeze(0)
        .squeeze(1)
        .T.numpy()
    )
    return np.median(sampled, axis=0).astype(np.float64)


def compute_colorchecker_view(
    img_rgb: np.ndarray,
    view_roi: dict,
    rois_meta: dict,
) -> dict:
    """Compute DGK 18-patch ColorChecker CIEDE2000 for one view."""
    rows = int(rois_meta["rows"])
    cols = int(rois_meta["cols"])
    row_heights = [float(x) for x in rois_meta["row_heights"]]
    inner_frac = float(rois_meta.get("inner_fraction", 0.50))
    ref_lab = np.asarray(rois_meta["reference_d65_lab"], dtype=np.float64)  # [3, 6, 3]

    src_quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    dst_quad = np.asarray(view_roi["corners"], dtype=np.float64)
    h_mat = compute_homography(src_quad, dst_quad)

    occ = {(int(r), int(c)) for r, c in view_roi.get("occluded_patches", [])}

    is_int = np.issubdtype(img_rgb.dtype, np.integer)
    img_f = img_rgb.astype(np.float32)
    if is_int or (img_f.size > 0 and img_f.max() > 1.0):
        img_f = img_f / 255.0

    patch_srgb = np.zeros((rows, cols, 3), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            _, inner_b = _patch_uv_bounds(r, c, row_heights, cols, inner_frac)
            patch_srgb[r, c] = _sample_patch_median_srgb(img_f, h_mat, inner_b)

    patch_lin = srgb_to_linear(patch_srgb)
    # Scalar luminance exposure gain from unoccluded Row 0 gray patches (preserves R/G/B cast)
    gray_cols = [c for c in range(cols) if (0, c) not in occ]
    if gray_cols:
        y_pred_gray = (
            0.2126729 * patch_lin[0, gray_cols, 0]
            + 0.7151522 * patch_lin[0, gray_cols, 1]
            + 0.0721750 * patch_lin[0, gray_cols, 2]
        )
        y_ref_gray = lstar_to_relative_y(ref_lab[0, gray_cols, 0])
        gain_s = float(np.mean(y_ref_gray) / max(float(np.mean(y_pred_gray)), 1e-8))
    else:
        gain_s = 1.0

    patch_lin_scaled = np.clip(patch_lin * gain_s, 0.0, None)
    patch_xyz = linear_rgb_to_xyz_d65(patch_lin_scaled)
    patch_lab = xyz_d65_to_lab(patch_xyz)

    # delta_e00_gray against ideal neutral (L*_ref, 0, 0)
    de_gray_list = []
    for c in gray_cols:
        ideal_neutral = np.array([ref_lab[0, c, 0], 0.0, 0.0], dtype=np.float64)
        de_gray_list.append(float(ciede2000(patch_lab[0, c], ideal_neutral)))

    # delta_e00_all against matched D65 Lab references for all unoccluded patches
    de_all_list = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in occ:
                continue
            de_all_list.append(float(ciede2000(patch_lab[r, c], ref_lab[r, c])))

    return {
        "delta_e00_gray": float(np.mean(de_gray_list)) if de_gray_list else float("nan"),
        "delta_e00_all": float(np.mean(de_all_list)) if de_all_list else float("nan"),
        "exposure_gain": gain_s,
        "num_unoccluded_gray": len(gray_cols),
        "num_unoccluded_all": len(de_all_list),
    }


def _draw_dashed_polygon(draw: ImageDraw.ImageDraw, pts: List[Tuple[float, float]], color, width: int = 2, dash: int = 6):
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-3:
            continue
        steps = max(1, int(dist / dash))
        for s in range(0, steps, 2):
            t0 = s / float(steps)
            t1 = min(1.0, (s + 1) / float(steps))
            p0 = (x0 + t0 * (x1 - x0), y0 + t0 * (y1 - y0))
            p1 = (x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0))
            draw.line([p0, p1], fill=color, width=width)


def generate_colorchecker_overlays(
    data_root: str,
    rois_path: str = DEFAULT_ROIS_PATH,
    out_dir: str = "output/tmm/results/colorchecker_overlays",
) -> List[str]:
    """Render full-view + zoomed ColorChecker patch overlay PNGs for visual verification."""
    with open(rois_path, "r", encoding="utf-8") as f:
        rois_meta = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    rows = int(rois_meta["rows"])
    cols = int(rois_meta["cols"])
    row_heights = [float(x) for x in rois_meta["row_heights"]]
    inner_frac = float(rois_meta.get("inner_fraction", 0.50))
    src_quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)

    saved_paths = []
    for scene_name, scene_cfg in rois_meta["scenes"].items():
        if not scene_cfg or not scene_cfg.get("views"):
            continue
        for fname, view_roi in scene_cfg["views"].items():
            img_path = os.path.join(data_root, scene_name, "images", fname)
            if not os.path.isfile(img_path):
                continue
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            w, h = rgb.size
            dst_quad = np.asarray(view_roi["corners"], dtype=np.float64)
            h_mat = compute_homography(src_quad, dst_quad)
            occ = {(int(r), int(c)) for r, c in view_roi.get("occluded_patches", [])}

            # Compute crop region around chart
            min_x = float(dst_quad[:, 0].min())
            max_x = float(dst_quad[:, 0].max())
            min_y = float(dst_quad[:, 1].min())
            max_y = float(dst_quad[:, 1].max())
            span = max(max_x - min_x, max_y - min_y, 24.0)
            pad = max(20.0, 0.45 * span)
            cx0 = max(0, int(math.floor(min_x - pad)))
            cy0 = max(0, int(math.floor(min_y - pad)))
            cx1 = min(w, int(math.ceil(max_x + pad)))
            cy1 = min(h, int(math.ceil(max_y + pad)))

            # Full view with chart outline
            full_vis = rgb.copy()
            draw_full = ImageDraw.Draw(full_vis)
            chart_poly = [(float(x), float(y)) for x, y in dst_quad]
            draw_full.polygon(chart_poly, outline=(255, 255, 0), width=4)
            draw_full.rectangle([cx0, cy0, cx1, cy1], outline=(0, 255, 255), width=3)

            # High-res zoom crop (upscaled to ~720 px wide)
            crop = rgb.crop((cx0, cy0, cx1, cy1))
            crop_w, crop_h = crop.size
            zoom_scale = max(4.0, 720.0 / float(max(crop_w, 1)))
            zoom_w = int(round(crop_w * zoom_scale))
            zoom_h = int(round(crop_h * zoom_scale))
            zoom_vis = crop.resize((zoom_w, zoom_h), resample=Image.NEAREST)
            draw_z = ImageDraw.Draw(zoom_vis)

            def to_zoom(pts_xy):
                return [((float(x) - cx0) * zoom_scale, (float(y) - cy0) * zoom_scale) for x, y in pts_xy]

            # Draw outer chart quad in yellow
            draw_z.polygon(to_zoom(dst_quad), outline=(255, 255, 0), width=2)

            for r in range(rows):
                for c in range(cols):
                    outer_b, inner_b = _patch_uv_bounds(r, c, row_heights, cols, inner_frac)
                    x0, x1, y0, y1 = outer_b
                    ix0, ix1, iy0, iy1 = inner_b
                    outer_uv = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
                    inner_uv = np.array([[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]], dtype=np.float64)
                    outer_xy = to_zoom(apply_homography(h_mat, outer_uv))
                    inner_xy = to_zoom(apply_homography(h_mat, inner_uv))
                    center_xy = to_zoom(apply_homography(h_mat, np.array([[0.5 * (x0 + x1), 0.5 * (y0 + y1)]])))[0]

                    is_occ = (r, c) in occ
                    if is_occ:
                        _draw_dashed_polygon(draw_z, outer_xy, (255, 60, 60), width=2, dash=5)
                        _draw_dashed_polygon(draw_z, inner_xy, (255, 60, 60), width=2, dash=4)
                        # Diagonal cross for occluded
                        draw_z.line([inner_xy[0], inner_xy[2]], fill=(255, 60, 60), width=2)
                        draw_z.line([inner_xy[1], inner_xy[3]], fill=(255, 60, 60), width=2)
                    else:
                        draw_z.polygon(outer_xy, outline=(0, 220, 180), width=1)
                        draw_z.polygon(inner_xy, outline=(0, 255, 0), width=2)
                    draw_z.text((center_xy[0] - 8, center_xy[1] - 5), f"{r},{c}", fill=(255, 255, 255))

            # Compose side-by-side canvas
            target_h = max(600, zoom_h)
            full_w_scaled = int(round(w * (target_h / float(h))))
            full_resized = full_vis.resize((full_w_scaled, target_h), resample=Image.BILINEAR)
            canvas = Image.new("RGB", (full_w_scaled + zoom_w + 16, target_h), (20, 20, 20))
            canvas.paste(full_resized, (0, 0))
            canvas.paste(zoom_vis, (full_w_scaled + 16, (target_h - zoom_h) // 2))

            stem = os.path.splitext(fname)[0]
            out_path = os.path.join(out_dir, f"{scene_name}_{stem}_overlay.png")
            canvas.save(out_path)
            saved_paths.append(out_path)

    return saved_paths


# ---------------------------------------------------------------------------
# Pillar 3c: Depth Anything V2 Table V Alignment & Metrics
# ---------------------------------------------------------------------------

def compute_pillar3c_dav2_view(
    depth_gs: np.ndarray,
    dav2_disp_uint16: np.ndarray,
    alpha: Optional[np.ndarray] = None,
    da_disp_min: float = 0.05,
    d_gs_min: float = 1e-3,
    alpha_min: float = 0.5,
    pred_clip_min: float = 1e-4,
) -> dict:
    """Align inverse GS depth (1/d_gs) to DA-V2 disparity on central 50% crop."""
    h, w = depth_gs.shape[-2], depth_gs.shape[-1]
    if dav2_disp_uint16.shape[:2] != (h, w):
        pil_d = Image.fromarray(dav2_disp_uint16).resize((w, h), resample=Image.BILINEAR)
        da_disp = np.asarray(pil_d, dtype=np.float64) / 65535.0
    else:
        da_disp = dav2_disp_uint16.astype(np.float64) / 65535.0

    d_gs = np.asarray(depth_gs, dtype=np.float64)
    sl_h = slice(h // 4, 3 * h // 4)
    sl_w = slice(w // 4, 3 * w // 4)

    d_crop = d_gs[sl_h, sl_w]
    da_crop = da_disp[sl_h, sl_w]
    valid = (d_crop > d_gs_min) & (da_crop > da_disp_min)
    if alpha is not None:
        a_crop = np.asarray(alpha, dtype=np.float64)[sl_h, sl_w]
        valid = valid & (a_crop > alpha_min)

    num_valid = int(valid.sum())
    if num_valid < 10:
        return {
            "abs_rel": float("nan"),
            "si_log": float("nan"),
            "delta1": float("nan"),
            "delta2": float("nan"),
            "delta3": float("nan"),
            "scale_a": float("nan"),
            "shift_b": float("nan"),
            "num_valid": num_valid,
        }

    inv_d = 1.0 / d_crop[valid]
    y = da_crop[valid]

    inv_mean = np.mean(inv_d)
    y_mean = np.mean(y)
    var_x = np.mean((inv_d - inv_mean) ** 2)
    if var_x > 1e-12:
        a = float(np.mean((inv_d - inv_mean) * (y - y_mean)) / var_x)
        b = float(y_mean - a * inv_mean)
    else:
        a = 1.0
        b = 0.0

    pred = np.clip(a * inv_d + b, pred_clip_min, None)
    abs_rel = float(np.mean(np.abs(pred - y) / y))
    d_log = np.log(pred) - np.log(y)
    si_log = float(np.sqrt(max(float(np.mean(d_log ** 2) - (np.mean(d_log)) ** 2), 0.0)))

    ratio = np.maximum(pred / y, y / pred)
    delta1 = float(np.mean(ratio < 1.25))
    delta2 = float(np.mean(ratio < (1.25 ** 2)))
    delta3 = float(np.mean(ratio < (1.25 ** 3)))

    return {
        "abs_rel": abs_rel,
        "si_log": si_log,
        "delta1": delta1,
        "delta2": delta2,
        "delta3": delta3,
        "scale_a": a,
        "shift_b": b,
        "num_valid": num_valid,
    }


# ---------------------------------------------------------------------------
# Secondary Metrics & Scene / Suite Aggregator
# ---------------------------------------------------------------------------

def compute_uciqe(img_rgb: np.ndarray) -> float:
    """Yang & Sowmya (IEEE TIP 2015) Underwater Color Image Quality Evaluation in CIE Lab (D65)."""
    arr = np.asarray(img_rgb)
    rgb = arr.astype(np.float64) / 255.0 if np.issubdtype(arr.dtype, np.integer) or (arr.size > 0 and arr.max() > 1.0) else arr.astype(np.float64)
    lab = xyz_d65_to_lab(linear_rgb_to_xyz_d65(srgb_to_linear(np.clip(rgb[..., :3], 0.0, 1.0))))
    l_norm = lab[..., 0] / 100.0
    a_norm = lab[..., 1] / 100.0
    b_norm = lab[..., 2] / 100.0
    chroma = np.hypot(a_norm, b_norm)
    sigma_c = float(np.std(chroma))
    con_l = float(np.percentile(l_norm, 99) - np.percentile(l_norm, 1))
    mu_s = float(np.mean(chroma / np.sqrt(chroma * chroma + l_norm * l_norm + 1e-12)))
    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s


@torch.no_grad()
def compute_secondary_view(pred_t: torch.Tensor, gt_t: torch.Tensor, lpips_fn) -> dict:
    mse = float(torch.mean((pred_t - gt_t) ** 2).item())
    psnr_val = float(-10.0 * math.log10(max(mse, 1e-10)))
    ssim_val = float(kornia_ssim(pred_t, gt_t, 11).mean().item())
    lpips_val = float(lpips_fn(pred_t, gt_t, normalize=True).item())
    return {"psnr": psnr_val, "ssim": ssim_val, "lpips": lpips_val}


def _safe_mean(vals: List[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v)) and not math.isinf(float(v))]
    if not clean:
        return None
    return float(np.mean(clean))


def _load_rgb_tensor(path: str, device: torch.device) -> Tuple[torch.Tensor, np.ndarray]:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    return t, arr


def _resolve_view_file(directory: str, idx: int, filename: str, stem: str, exts: Tuple[str, ...]) -> Optional[str]:
    if not directory or not os.path.isdir(directory):
        return None
    candidates = [
        f"{idx:05d}{ext}" for ext in exts
    ] + [
        f"{stem}{ext}" for ext in exts
    ] + [
        filename
    ]
    for cand in candidates:
        p = os.path.join(directory, cand)
        if os.path.isfile(p):
            return p
    return None


@torch.no_grad()
def evaluate_scene(
    scene_path: str,
    run_dir: str,
    scene_key: Optional[str] = None,
    rois_path: str = DEFAULT_ROIS_PATH,
    device: Optional[torch.device] = None,
    lpips_fn=None,
    lpips_spatial_fn=None,
) -> dict:
    """Evaluate all 3 pillars + secondary metrics on a standard run directory.

    Standard run_dir layout (INTERFACE CONTRACT 1):
      - renders/*.png (matching 00000.png or <test_stem>.png)
      - depths/*.npy (float32 [H, W] in COLMAP camera-frame units)
      - gt/*.png (optional; falls back to <scene_path>/images/<filename>)
      - run_meta.json (optional)
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    own_lpips = lpips_fn is None
    own_lpips_sp = lpips_spatial_fn is None
    if lpips_fn is None:
        lpips_fn = lpips.LPIPS(net="alex").to(device)
    if lpips_spatial_fn is None:
        lpips_spatial_fn = lpips.LPIPS(net="alex", spatial=True).to(device)

    ctx = load_colmap_test_context(scene_path)
    test_views = ctx["test_views"]
    points3d = ctx["points3d"]
    n_test = len(test_views)

    renders_dir = os.path.join(run_dir, "renders")
    depths_dir = os.path.join(run_dir, "depths")
    gt_dir = os.path.join(run_dir, "gt")
    dav2_dir = os.path.join(scene_path, "depth")

    rois_meta = None
    scene_roi_name = scene_key or os.path.basename(os.path.normpath(scene_path))
    if rois_path and os.path.isfile(rois_path):
        with open(rois_path, "r", encoding="utf-8") as f:
            rois_meta = json.load(f)

    # Resolve run_meta.json if present
    run_meta = None
    for meta_cand in (
        os.path.join(run_dir, "run_meta.json"),
        os.path.join(os.path.dirname(os.path.dirname(run_dir)), "run_meta.json"),
    ):
        if os.path.isfile(meta_cand):
            with open(meta_cand, "r", encoding="utf-8") as f:
                run_meta = json.load(f)
            break

    # Load per-view assets
    loaded_views = []
    for v in test_views:
        idx = v["index"]
        r_path = _resolve_view_file(renders_dir, idx, v["filename"], v["image_name"], (".png", ".jpg", ".jpeg"))
        if r_path is None:
            raise FileNotFoundError(f"Missing rendered image for view {idx} ({v['filename']}) in {renders_dir}")
        pred_t, pred_np = _load_rgb_tensor(r_path, device)

        gt_path = _resolve_view_file(gt_dir, idx, v["filename"], v["image_name"], (".png", ".jpg", ".jpeg"))
        if gt_path is None:
            gt_path = v["image_path"]
        gt_t, gt_np = _load_rgb_tensor(gt_path, device)

        d_path = _resolve_view_file(depths_dir, idx, v["filename"], v["image_name"], (".npy",))
        depth_np = np.load(d_path).astype(np.float32) if d_path is not None else None
        if depth_np is not None and depth_np.ndim == 3:
            depth_np = depth_np.squeeze()

        loaded_views.append(
            {
                "meta": v,
                "pred_t": pred_t,
                "pred_np": pred_np,
                "gt_t": gt_t,
                "gt_np": gt_np,
                "depth_np": depth_np,
            }
        )

    # Pillar 2 pairs (from sparse/ only)
    pairs = select_pillar2_pairs(test_views, points3d, min_overlap=FROZEN_CONFIG["pillar2"]["min_overlap"])

    per_view = OrderedDict()
    s_loc_list, s_loc_vfrac_list, s_loc_self_list, uciqe_list = [], [], [], []
    rpsnr_list, crpsnr_list, rlpips_list, eps_geo_list, eps_geo_all_list, p2_vfrac_list = [], [], [], [], [], []
    sfm_absrel_list, sfm_d1_list, sfm_ratio_list, sfm_absrel_al_list, sfm_d1_al_list = [], [], [], [], []
    cc_gray_list, cc_all_list = [], []
    da_absrel_list, da_silog_list, da_d1_list, da_d2_list, da_d3_list = [], [], [], [], []
    psnr_list, ssim_list, lpips_list = [], [], []

    # Check matching scene key in colorchecker_rois.json
    cc_scene_cfg = None
    if rois_meta is not None:
        scenes_dict = rois_meta.get("scenes", {})
        if scene_roi_name in scenes_dict:
            cc_scene_cfg = scenes_dict[scene_roi_name]
        else:
            bname = os.path.basename(os.path.normpath(scene_path))
            cc_scene_cfg = scenes_dict.get(bname)

    for idx in range(n_test):
        item = loaded_views[idx]
        v = item["meta"]
        fname = v["filename"]
        view_diag = {}

        # Pillar 1: S_loc
        p1 = compute_s_loc(
            item["pred_t"],
            item["gt_t"],
            window_size=FROZEN_CONFIG["s_loc"]["window_size"],
            sigma_w=FROZEN_CONFIG["s_loc"]["sigma_w"],
            c3=FROZEN_CONFIG["s_loc"]["c3"],
            tau=FROZEN_CONFIG["s_loc"]["tau"],
        )
        p1_self = compute_s_loc(
            item["gt_t"],
            item["gt_t"],
            window_size=FROZEN_CONFIG["s_loc"]["window_size"],
            sigma_w=FROZEN_CONFIG["s_loc"]["sigma_w"],
            c3=FROZEN_CONFIG["s_loc"]["c3"],
            tau=FROZEN_CONFIG["s_loc"]["tau"],
        )
        p1["s_loc_self_check"] = p1_self["s_loc"]
        uciqe_val = compute_uciqe(item["pred_np"])
        view_diag["s_loc"] = p1
        view_diag["uciqe"] = uciqe_val
        s_loc_list.append(p1["s_loc"])
        s_loc_vfrac_list.append(p1["valid_frac"])
        s_loc_self_list.append(p1_self["s_loc"])
        uciqe_list.append(uciqe_val)

        # Secondary: degraded-view PSNR, SSIM, LPIPS
        sec = compute_secondary_view(item["pred_t"], item["gt_t"], lpips_fn)
        view_diag["secondary"] = sec
        psnr_list.append(sec["psnr"])
        ssim_list.append(sec["ssim"])
        lpips_list.append(sec["lpips"])

        # Pillar 2: Rigid reprojection
        if pairs and item["depth_np"] is not None:
            pair_info = pairs[idx]
            j_idx = pair_info["j"]
            item_j = loaded_views[j_idx]
            if item_j["depth_np"] is not None:
                k_i = compute_effective_intrinsics(
                    v["FoVx"], v["FoVy"], item["pred_t"].shape[-1], item["pred_t"].shape[-2]
                )
                k_j = compute_effective_intrinsics(
                    item_j["meta"]["FoVx"],
                    item_j["meta"]["FoVy"],
                    item_j["pred_t"].shape[-1],
                    item_j["pred_t"].shape[-2],
                )
                p2 = compute_pillar2_pair(
                    item["pred_t"],
                    item["depth_np"],
                    k_i,
                    v["W2C"],
                    item_j["pred_t"],
                    item_j["depth_np"],
                    k_j,
                    item_j["meta"]["W2C"],
                    tau_occ=FROZEN_CONFIG["pillar2"]["tau_occ"],
                    min_depth=FROZEN_CONFIG["pillar2"]["min_depth"],
                    lpips_spatial_fn=lpips_spatial_fn,
                )
                p2["paired_view"] = item_j["meta"]["filename"]
                p2["pair_dist"] = pair_info["dist"]
                p2["pair_overlap"] = pair_info["overlap"]
                p2["fallback_argmax"] = pair_info["fallback_argmax"]
                view_diag["pillar2"] = p2
                rpsnr_list.append(p2["r_psnr"])
                crpsnr_list.append(p2["cr_psnr"])
                rlpips_list.append(p2["r_lpips"])
                eps_geo_list.append(p2["eps_geo"])
                eps_geo_all_list.append(p2["eps_geo_all"])
                p2_vfrac_list.append(p2["valid_frac"])

        # Pillar 3a: COLMAP SfM sparse
        if item["depth_np"] is not None:
            p3a = compute_pillar3a_sfm_view(
                item["depth_np"],
                v,
                points3d,
                z_sfm_min=FROZEN_CONFIG["pillar3a_sfm"]["z_sfm_min"],
                z_pred_min=FROZEN_CONFIG["pillar3a_sfm"]["z_pred_min"],
                delta1_thresh=FROZEN_CONFIG["pillar3a_sfm"]["delta1_thresh"],
            )
            view_diag["pillar3a_sfm"] = p3a
            sfm_absrel_list.append(p3a["abs_rel"])
            sfm_d1_list.append(p3a["delta_1"])
            sfm_ratio_list.append(p3a["med_scale_ratio"])
            sfm_absrel_al_list.append(p3a["abs_rel_aligned"])
            sfm_d1_al_list.append(p3a["delta_1_aligned"])

        # Pillar 3b: ColorChecker
        if cc_scene_cfg and fname in cc_scene_cfg.get("views", {}):
            cc_res = compute_colorchecker_view(
                item["pred_np"], cc_scene_cfg["views"][fname], rois_meta
            )
            view_diag["pillar3b_colorchecker"] = cc_res
            cc_gray_list.append(cc_res["delta_e00_gray"])
            cc_all_list.append(cc_res["delta_e00_all"])

        # Pillar 3c: Depth Anything V2 Table V
        if item["depth_np"] is not None and os.path.isdir(dav2_dir):
            da_path = os.path.join(dav2_dir, f"{v['image_name']}.png")
            if os.path.isfile(da_path):
                with Image.open(da_path) as da_im:
                    da_u16 = np.asarray(da_im)
                p3c = compute_pillar3c_dav2_view(
                    item["depth_np"],
                    da_u16,
                    da_disp_min=FROZEN_CONFIG["pillar3c_dav2"]["da_disp_min"],
                    d_gs_min=FROZEN_CONFIG["pillar3c_dav2"]["d_gs_min"],
                    pred_clip_min=FROZEN_CONFIG["pillar3c_dav2"]["pred_clip_min"],
                )
                view_diag["pillar3c_dav2"] = p3c
                da_absrel_list.append(p3c["abs_rel"])
                da_silog_list.append(p3c["si_log"])
                da_d1_list.append(p3c["delta1"])
                da_d2_list.append(p3c["delta2"])
                da_d3_list.append(p3c["delta3"])

        per_view[fname] = view_diag

    summary = {
        "s_loc": _safe_mean(s_loc_list),
        "s_loc_valid_frac": _safe_mean(s_loc_vfrac_list),
        "s_loc_self_check": _safe_mean(s_loc_self_list),
        "uciqe": _safe_mean(uciqe_list),
        "r_psnr": _safe_mean(rpsnr_list),
        "cr_psnr": _safe_mean(crpsnr_list),
        "r_lpips": _safe_mean(rlpips_list),
        "eps_geo": _safe_mean(eps_geo_list),
        "eps_geo_all": _safe_mean(eps_geo_all_list),
        "p2_valid_frac": _safe_mean(p2_vfrac_list),
        "sfm_abs_rel": _safe_mean(sfm_absrel_list),
        "sfm_delta_1": _safe_mean(sfm_d1_list),
        "sfm_med_scale_ratio": _safe_mean(sfm_ratio_list),
        "sfm_abs_rel_aligned": _safe_mean(sfm_absrel_al_list),
        "sfm_delta_1_aligned": _safe_mean(sfm_d1_al_list),
        "delta_e00_gray": _safe_mean(cc_gray_list),
        "delta_e00_all": _safe_mean(cc_all_list),
        "dav2_abs_rel": _safe_mean(da_absrel_list),
        "dav2_si_log": _safe_mean(da_silog_list),
        "dav2_delta1": _safe_mean(da_d1_list),
        "dav2_delta2": _safe_mean(da_d2_list),
        "dav2_delta3": _safe_mean(da_d3_list),
        "psnr": _safe_mean(psnr_list),
        "ssim": _safe_mean(ssim_list),
        "lpips": _safe_mean(lpips_list),
        "num_views": n_test,
    }
    if run_meta is not None:
        summary["run_meta"] = run_meta

    if own_lpips:
        del lpips_fn
    if own_lpips_sp:
        del lpips_spatial_fn

    return {
        "summary": summary,
        "per_view": per_view,
        "run_meta": run_meta,
    }


def aggregate_scene_summaries(per_scene: Dict[str, dict]) -> dict:
    """Compute cross-scene unweighted mean across all numeric summary keys."""
    if not per_scene:
        return {}
    keys = [
        "s_loc",
        "s_loc_valid_frac",
        "s_loc_self_check",
        "uciqe",
        "r_psnr",
        "cr_psnr",
        "r_lpips",
        "eps_geo",
        "eps_geo_all",
        "p2_valid_frac",
        "sfm_abs_rel",
        "sfm_delta_1",
        "sfm_med_scale_ratio",
        "sfm_abs_rel_aligned",
        "sfm_delta_1_aligned",
        "delta_e00_gray",
        "delta_e00_all",
        "dav2_abs_rel",
        "dav2_si_log",
        "dav2_delta1",
        "dav2_delta2",
        "dav2_delta3",
        "psnr",
        "ssim",
        "lpips",
    ]
    mean_dict = {}
    for k in keys:
        vals = [sc[k] for sc in per_scene.values() if sc.get(k) is not None]
        mean_dict[k] = float(np.mean(vals)) if vals else None

    # Aggregate efficiency metadata if present
    meta_vals = [sc["run_meta"] for sc in per_scene.values() if isinstance(sc.get("run_meta"), dict)]
    if meta_vals:
        for mk in ("train_gpu_hours", "fps", "d_sh", "preproc_hours"):
            m_list = [float(m[mk]) for m in meta_vals if m.get(mk) is not None]
            if m_list:
                mean_dict[mk] = float(np.mean(m_list))
    return mean_dict
