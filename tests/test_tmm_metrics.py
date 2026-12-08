"""Unit and integration tests for M1 TMM metrics, flags, depth export, and eval_tmm CLI."""

from argparse import ArgumentParser, Namespace
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import lpips
import numpy as np
from PIL import Image
import torch

from arguments import ModelParams
from gaussian_renderer import render
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud, fov2focal
from utils.tmm_metrics import (
    DEFAULT_ROIS_PATH,
    FROZEN_CONFIG,
    _to_bchw,
    ciede2000,
    compute_colorchecker_view,
    compute_effective_intrinsics,
    compute_pillar2_pair,
    compute_pillar3a_sfm_view,
    compute_pillar3c_dav2_view,
    compute_s_loc,
    compute_uciqe,
    linear_rgb_to_xyz_d65,
    load_colmap_test_context,
    select_pillar2_pairs,
    srgb_to_linear,
    xyz_d65_to_lab,
)

ALL_10_SCENES = [
    "data/Curasao",
    "data/Panama",
    "data/IUI3-RedSea",
    "data/JapaneseGradens",
    "data/BlueCoral3D/Scene1",
    "data/BlueCoral3D/Scene2",
    "data/BlueCoral3D/Scene3",
    "data/BlueCoral3D/Scene4",
    "data/BlueCoral3D/Scene5",
    "data/BlueCoral3D/Scene6",
]


def _lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Invert D65 Lab -> XYZ -> linear RGB -> sRGB for synthetic ColorChecker validation."""
    wp = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = lab[..., 1] / 500.0 + fy
    fz = fy - lab[..., 2] / 200.0
    delta = 6.0 / 29.0
    f_arr = np.stack([fx, fy, fz], axis=-1)
    xyz_n = np.where(f_arr > delta, f_arr ** 3, 3.0 * (delta ** 2) * (f_arr - 4.0 / 29.0))
    xyz = xyz_n * wp
    m_inv = np.linalg.inv(
        np.array(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ],
            dtype=np.float64,
        )
    )
    rgb_lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    return np.where(
        rgb_lin <= 0.0031308,
        12.92 * rgb_lin,
        1.055 * (np.power(rgb_lin, 1.0 / 2.4)) - 0.055,
    )


def test_pillar1_sloc():
    # Synthetic textured image
    yy, xx = np.meshgrid(np.linspace(0, 1, 128), np.linspace(0, 1, 128), indexing="ij")
    j_star = np.stack(
        [
            0.5 + 0.3 * np.sin(25.0 * xx) * np.cos(20.0 * yy),
            0.5 + 0.3 * np.cos(18.0 * xx + 15.0 * yy),
            0.5 + 0.25 * np.sin(30.0 * yy),
        ],
        axis=-1,
    ).astype(np.float32)

    res_id = compute_s_loc(j_star, j_star)
    assert abs(res_id["s_loc"] - 1.0) < 1e-6, f"Expected S_loc(gt, gt) == 1.0, got {res_id['s_loc']}"

    # Constant / zero-variance blurred prediction on textured GT must score ~0 (never 1.0), and darkened 0.45*J must stay affine-invariant
    res_flat = compute_s_loc(np.full_like(j_star, 0.35), j_star)
    assert abs(res_flat["s_loc"]) < 1e-3, f"Expected flat prediction S_loc ~ 0, got {res_flat['s_loc']}"
    res_dark = compute_s_loc(0.45 * j_star + 0.02, j_star)
    assert abs(res_dark["s_loc"] - 1.0) < 1e-5, f"Expected darkened affine S_loc == 1.0, got {res_dark['s_loc']}"
    assert compute_uciqe(j_star) > compute_uciqe(0.45 * j_star), "UCIQE must penalize contrast crushing"

    # Channel-distinct spatially smooth Beer-Lambert attenuation t_c and backscatter b_c
    t_c = np.stack(
        [0.30 + 0.15 * yy, 0.65 + 0.10 * xx, 0.85 - 0.10 * yy],
        axis=-1,
    ).astype(np.float32)
    b_c = np.stack(
        [0.05 + 0.03 * (1.0 - yy), 0.18 + 0.05 * (1.0 - yy), 0.30 + 0.08 * (1.0 - yy)],
        axis=-1,
    ).astype(np.float32)
    i_deg = np.clip(t_c * j_star + b_c, 0.0, 1.0)
    res_bl = compute_s_loc(j_star, i_deg)
    assert res_bl["s_loc"] > 0.995, f"Expected synthetic Beer-Lambert S_loc > 0.995, got {res_bl['s_loc']}"

    # Real underwater image Beer-Lambert invariance (> 0.998) & 10-scene Omega_tex
    with Image.open("data/Curasao/images/MTN_1304.jpg") as im:
        real_j = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    hr, wr = real_j.shape[:2]
    yr, xr = np.meshgrid(np.linspace(0, 1, hr), np.linspace(0, 1, wr), indexing="ij")
    tr = np.stack([0.30 + 0.15 * yr, 0.65 + 0.10 * xr, 0.85 - 0.10 * yr], axis=-1).astype(np.float32)
    br = np.stack([0.05 + 0.03 * (1 - yr), 0.18 + 0.05 * (1 - yr), 0.30 + 0.08 * (1 - yr)], axis=-1).astype(np.float32)
    real_i = np.clip(tr * real_j + br, 0.0, 1.0)
    res_real_bl = compute_s_loc(real_j, real_i)
    assert res_real_bl["s_loc"] > 0.998, f"Expected real-image Beer-Lambert S_loc > 0.998, got {res_real_bl['s_loc']}"

    # Non-empty Omega_tex on sample held-out images across all 10 scenes
    for sc in ALL_10_SCENES:
        ctx = load_colmap_test_context(sc)
        v0 = ctx["test_views"][0]
        with Image.open(v0["image_path"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        res_sc = compute_s_loc(arr, arr)
        assert abs(res_sc["s_loc"] - 1.0) < 1e-6
        assert 0.15 <= res_sc["valid_frac"] <= 0.98, (
            f"Unexpected Omega_tex valid_frac={res_sc['valid_frac']} on {sc}/{v0['filename']}"
        )


def test_pillar2_reprojection_and_pairing():
    # Synthetic rigid planar warp self-consistency
    h, w = 128, 160
    fovx, fovy = 1.0, 0.8
    k = compute_effective_intrinsics(fovx, fovy, w, h)
    z0 = 5.0

    # View i at origin, view j translated by +0.3 in x and rotated slightly
    w2c_i = np.eye(4, dtype=np.float64)
    theta = 0.05
    r_j = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=np.float64,
    )
    w2c_j = np.eye(4, dtype=np.float64)
    w2c_j[:3, :3] = r_j
    w2c_j[:3, 3] = np.array([-0.25, 0.05, 0.1], dtype=np.float64)

    # Define continuous world-plane texture at Z=z0 in cam i frame so both views sample identical world points
    def render_plane_view(w2c_v):
        c2w_v = np.linalg.inv(w2c_v)
        uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        dx = (uu - k["cx"]) / k["fx"]
        dy = (vv - k["cy"]) / k["fy"]
        dz = np.ones_like(dx)
        rays_cam = np.stack([dx, dy, dz], axis=-1)
        rays_world = rays_cam @ c2w_v[:3, :3].T
        cam_o = c2w_v[:3, 3]
        t_hit = (z0 - cam_o[2]) / rays_world[..., 2]
        p_world = cam_o[None, None, :] + t_hit[..., None] * rays_world
        xw, yw = p_world[..., 0], p_world[..., 1]
        rgb = np.stack(
            [
                0.5 + 0.35 * np.sin(2.5 * xw) * np.cos(2.5 * yw),
                0.5 + 0.35 * np.cos(2.0 * xw - 1.5 * yw),
                0.5 + 0.30 * np.sin(3.0 * yw + 1.0),
            ],
            axis=-1,
        ).astype(np.float32)
        p_cam = (w2c_v[:3, :3] @ p_world.reshape(-1, 3).T + w2c_v[:3, 3:4]).T
        depth = p_cam[:, 2].reshape(h, w).astype(np.float32)
        return np.clip(rgb, 0.0, 1.0), depth

    img_i, depth_i = render_plane_view(w2c_i)
    img_j, depth_j = render_plane_view(w2c_j)

    lpips_sp = lpips.LPIPS(net="alex", spatial=True)
    res_p2 = compute_pillar2_pair(
        img_i,
        depth_i,
        k,
        w2c_i,
        img_j,
        depth_j,
        k,
        w2c_j,
        tau_occ=FROZEN_CONFIG["pillar2"]["tau_occ"],
        lpips_spatial_fn=lpips_sp,
    )
    assert res_p2["r_psnr"] > 35.0, f"Expected R-PSNR > 35, got {res_p2['r_psnr']}"
    assert res_p2["eps_geo"] < 1e-4, f"Expected eps_geo < 1e-4, got {res_p2['eps_geo']}"
    assert res_p2["r_lpips"] < 0.02, f"Expected R-LPIPS < 0.02, got {res_p2['r_lpips']}"
    assert res_p2["valid_frac"] > 0.5, f"Expected valid_frac > 0.5, got {res_p2['valid_frac']}"

    # Pairing validity across all 10 scenes (including Scene5 & Scene6)
    for sc in ALL_10_SCENES:
        ctx = load_colmap_test_context(sc)
        pairs = select_pillar2_pairs(
            ctx["test_views"], ctx["points3d"], min_overlap=FROZEN_CONFIG["pillar2"]["min_overlap"]
        )
        assert len(pairs) == ctx["num_test"] and len(pairs) > 0, f"Invalid pairs on {sc}"
        for p in pairs:
            assert p["i"] != p["j"]
            assert p["overlap"] > 0.0, f"Zero overlap pair on {sc}: {p}"


def test_pillar3a_sfm_projection():
    for sc in ALL_10_SCENES:
        ctx = load_colmap_test_context(sc)
        for v in ctx["test_views"]:
            # Create synthetic depth map that matches projected SfM points at their nearest pixels
            h, w = v["height"], v["width"]
            extr = v["extr"]
            pids = extr.point3D_ids[extr.point3D_ids >= 0]
            pts = np.asarray([ctx["points3d"][int(pid)] for pid in pids if int(pid) in ctx["points3d"]])
            w2c = v["W2C"]
            p_cam = (w2c[:3, :3] @ pts.T + w2c[:3, 3:4]).T
            z_sfm = p_cam[:, 2]
            k = v["K_eff"]
            valid = z_sfm > 0.1
            u = k["fx"] * (p_cam[:, 0] / np.where(valid, z_sfm, 1.0)) + k["cx"]
            v_coord = k["fy"] * (p_cam[:, 1] / np.where(valid, z_sfm, 1.0)) + k["cy"]
            n_pos = int((z_sfm > 0.0).sum())
            in_b = valid & (u >= 0.0) & (u < w - 1) & (v_coord >= 0.0) & (v_coord < h - 1)
            n_in = int(in_b.sum())
            assert n_pos >= 97, f"Expected >= 97 positive-z SfM points on {sc}/{v['filename']}, got {n_pos}"
            assert n_in >= 90, f"Expected >= 90 in-bounds SfM points on {sc}/{v['filename']}, got {n_in}"

        # Exact self-check on test view 0 (especially Panama 1776x1182)
        v0 = ctx["test_views"][0]
        h0, w0 = v0["height"], v0["width"]
        const_depth = np.full((h0, w0), 10.0, dtype=np.float32)
        res = compute_pillar3a_sfm_view(const_depth, v0, ctx["points3d"])
        assert res["num_points"] >= 90
        assert math.isfinite(res["abs_rel"]) and math.isfinite(res["med_scale_ratio"])


def test_pillar3b_colorchecker():
    # Sharma 2005 CIEDE2000 reference pair #1
    de_ref = ciede2000(
        np.array([50.0, 2.6772, -79.7751]),
        np.array([50.0, 0.0, -82.7485]),
    )
    assert abs(de_ref - 2.0425) < 1e-3, f"Sharma 2005 CIEDE2000 mismatch: {de_ref}"

    with open(DEFAULT_ROIS_PATH, "r", encoding="utf-8") as f:
        rois_meta = json.load(f)

    assert rois_meta["scenes"]["JapaneseGradens"] is None

    # Synthesize an image with ideal neutral Row 0 (L*, 0, 0) and exact D65 Lab Rows 1-2
    h, w = 240, 360
    corners = [[60, 40], [300, 40], [300, 200], [60, 200]]
    row_h = rois_meta["row_heights"]
    ref_lab = np.asarray(rois_meta["reference_d65_lab"], dtype=np.float64)

    img_ideal = np.zeros((h, w, 3), dtype=np.float32)
    y_acc = 0.0
    for r in range(3):
        y0 = int(round(40 + y_acc * 160))
        y_acc += row_h[r]
        y1 = int(round(40 + y_acc * 160))
        for c in range(6):
            x0 = int(round(60 + (c / 6.0) * 240))
            x1 = int(round(60 + ((c + 1) / 6.0) * 240))
            lab_target = ref_lab[r, c].copy()
            if r == 0:
                lab_target[1] = 0.0
                lab_target[2] = 0.0
            srgb = _lab_to_srgb(lab_target).astype(np.float32)
            img_ideal[y0:y1, x0:x1] = srgb

    view_roi = {"corners": corners, "occluded_patches": []}
    res_ideal = compute_colorchecker_view(img_ideal, view_roi, rois_meta)
    assert res_ideal["delta_e00_gray"] < 1e-2, f"Expected ~0 delta_e00_gray, got {res_ideal['delta_e00_gray']}"
    assert res_ideal["delta_e00_all"] < 1.5, f"Expected small delta_e00_all, got {res_ideal['delta_e00_all']}"

    # Strong blue-green underwater color cast
    img_cast = np.clip(img_ideal * np.array([0.35, 0.85, 1.05], dtype=np.float32) + np.array([0.02, 0.12, 0.25], dtype=np.float32), 0.0, 1.0)
    res_cast = compute_colorchecker_view(img_cast, view_roi, rois_meta)
    assert res_cast["delta_e00_gray"] > 5.0, f"Expected delta_e00_gray > 5, got {res_cast['delta_e00_gray']}"
    assert res_cast["delta_e00_all"] > 5.0, f"Expected delta_e00_all > 5, got {res_cast['delta_e00_all']}"


def test_pillar3c_dav2():
    h, w = 120, 160
    yy, xx = np.meshgrid(np.linspace(0.2, 1.0, h), np.linspace(0.2, 1.0, w), indexing="ij")
    d_gs = (2.0 + 3.0 * yy + 1.5 * xx).astype(np.float32)
    # Exact affine disparity relationship: da_disp = a * (1 / d_gs) + b
    da_disp = np.clip(2.2 * (1.0 / d_gs) + 0.12, 0.0, 1.0)
    da_u16 = np.round(da_disp * 65535.0).astype(np.uint16)

    res = compute_pillar3c_dav2_view(d_gs, da_u16)
    assert res["abs_rel"] < 1e-4, f"Expected DA-V2 AbsRel < 1e-4, got {res['abs_rel']}"
    assert res["si_log"] < 1e-4, f"Expected DA-V2 SI-Log < 1e-4, got {res['si_log']}"
    assert abs(res["delta1"] - 1.0) < 1e-6
    assert abs(res["delta2"] - 1.0) < 1e-6
    assert abs(res["delta3"] - 1.0) < 1e-6


def test_disable_loo_routing_and_return_depth():
    # 1) CLI flag parsing
    p = ArgumentParser()
    mp = ModelParams(p)
    args_default = p.parse_args([])
    assert args_default.loo_routing is True
    args_disabled = p.parse_args(["--disable_loo_routing"])
    assert args_disabled.loo_routing is False

    # 2) GaussianModel use_loo_routing flag + forward_vsnf_train gating
    gm_def = GaussianModel(0, Namespace(device="cuda:0", use_vsnf=True, use_learned_bg=False))
    assert gm_def.use_loo_routing is True
    gm_off = GaussianModel(
        0, Namespace(device="cuda:0", use_vsnf=True, use_learned_bg=False, disable_loo_routing=True)
    )
    assert gm_off.use_loo_routing is False

    # 3) render(..., return_depth=True) with use_learned_bg=False and z_cam > 3 * scene_depth_scale
    pcd = BasicPointCloud(
        points=np.array([[0.0, 0.0, 5.0]] * 8, dtype=np.float32),
        colors=np.full((8, 3), 0.5, dtype=np.float32),
        normals=np.zeros((8, 3), dtype=np.float32),
    )
    gm_off.create_from_pcd(pcd, spatial_lr_scale=1.0)
    gm_off.scene_depth_scale = 1.0  # z_max = 3.0 < z_cam = 5.0
    with torch.no_grad():
        gm_off._opacity.fill_(3.0)  # high opacity
        gm_off._scaling.fill_(-1.5)
    gm_off.set_eval(True)
    gm_off.cache_appearance(z=torch.nn.functional.normalize(torch.ones(1, 32, device="cuda"), dim=-1))

    img_dummy = torch.zeros(3, 64, 64, device="cuda")
    cam = Camera(
        0,
        np.eye(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        1.0,
        1.0,
        img_dummy,
        None,
        "depth_test",
        0,
        data_device="cuda",
    )
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.zeros(3, device="cuda")
    with torch.no_grad():
        pkg = render(cam, gm_off, pipe, bg, use_cache=True, return_depth=True)
    assert pkg["depth"] is not None, "return_depth=True must populate pkg['depth'] even with use_learned_bg=False"
    center_depth = float(pkg["depth"][0, 32, 32].item()) * (3.0 * gm_off.scene_depth_scale)
    assert abs(center_depth - 5.0) < 0.25, f"Expected unclipped depth ~5.0 > 3.0, got {center_depth}"


def test_eval_tmm_cli_smoke():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    help_res = subprocess.run(
        [sys.executable, os.path.join(repo_root, "eval_tmm.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0, f"eval_tmm.py --help failed: {help_res.stderr}"

    # End-to-end smoke test on Curasao with synthetic renders & depths in a temp dir
    ctx = load_colmap_test_context(os.path.join(repo_root, "data/Curasao"))
    tmp_base = os.path.join(repo_root, ".pytest_tmp_eval_smoke")
    os.makedirs(os.path.join(tmp_base, "renders"), exist_ok=True)
    os.makedirs(os.path.join(tmp_base, "depths"), exist_ok=True)
    try:
        for v in ctx["test_views"]:
            idx = v["index"]
            with Image.open(v["image_path"]) as im:
                im.convert("RGB").save(os.path.join(tmp_base, "renders", f"{idx:05d}.png"))
            depth_arr = np.full((v["height"], v["width"]), 16.5, dtype=np.float32)
            np.save(os.path.join(tmp_base, "depths", f"{idx:05d}.npy"), depth_arr)
        with open(os.path.join(tmp_base, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "method": "smoke_gt",
                    "dataset": "seathru",
                    "scene": "Curasao",
                    "iterations": 1,
                    "train_gpu_hours": 0.01,
                    "fps": 100.0,
                },
                f,
            )

        out_json = os.path.join(tmp_base, "smoke_out.json")
        res = subprocess.run(
            [
                sys.executable,
                os.path.join(repo_root, "eval_tmm.py"),
                "--method",
                "smoke_gt",
                "--dataset",
                "seathru",
                "--scene_paths",
                "data/Curasao",
                "--run_dirs",
                tmp_base,
                "--output_json",
                out_json,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"eval_tmm.py failed:\n{res.stdout}\n{res.stderr}"
        with open(out_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for key in ("method", "dataset", "config", "per_scene", "mean", "per_view"):
            assert key in payload, f"Missing top-level JSON key: {key}"
        assert "curacao" in payload["per_scene"]
        assert abs(payload["per_scene"]["curacao"]["s_loc"] - 1.0) < 1e-5
        assert payload["per_scene"]["curacao"]["delta_e00_gray"] is not None
        assert payload["per_scene"]["curacao"]["dav2_delta1"] is not None
        assert payload["mean"]["fps"] == 100.0
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


def test_m1_iteration2_regressions():
    # 1) compute_s_loc on constant non-zero images (0.5 vs 0.2) must yield num_valid_pixels == 0
    assert FROZEN_CONFIG["s_loc"].get("s_loc_padding") == "replicate"
    res_const = compute_s_loc(
        torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32),
        torch.full((1, 3, 64, 64), 0.2, dtype=torch.float32),
    )
    assert res_const["num_valid_pixels"] == 0, (
        f"Expected num_valid_pixels == 0 on constant images, got {res_const}"
    )
    assert res_const["valid_frac"] == 0.0

    # 2) compute_pillar2_pair on rigid tilted plane with out-of-frustum borders + partial occluder
    #    must yield r_lpips < 0.01 (no border/occlusion bleed) and align numpy inputs with LPIPS device
    h, w = 128, 160
    fovx, fovy = 1.0, 0.8
    k = compute_effective_intrinsics(fovx, fovy, w, h)
    plane_n = np.array([0.3, -0.25, 1.0], dtype=np.float64)
    plane_d = 5.0

    w2c_i = np.eye(4, dtype=np.float64)
    theta = 0.10
    r_j = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=np.float64,
    )
    w2c_j = np.eye(4, dtype=np.float64)
    w2c_j[:3, :3] = r_j
    w2c_j[:3, 3] = np.array([-0.45, 0.15, 0.20], dtype=np.float64)

    def render_tilted_plane(w2c_v):
        c2w_v = np.linalg.inv(w2c_v)
        uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        dx = (uu - k["cx"]) / k["fx"]
        dy = (vv - k["cy"]) / k["fy"]
        dz = np.ones_like(dx)
        rays_cam = np.stack([dx, dy, dz], axis=-1)
        rays_world = rays_cam @ c2w_v[:3, :3].T
        cam_o = c2w_v[:3, 3]
        denom = rays_world @ plane_n
        t_hit = (plane_d - float(np.dot(plane_n, cam_o))) / denom
        p_world = cam_o[None, None, :] + t_hit[..., None] * rays_world
        xw, yw = p_world[..., 0], p_world[..., 1]
        rgb = np.stack(
            [
                0.5 + 0.35 * np.sin(2.5 * xw) * np.cos(2.5 * yw),
                0.5 + 0.35 * np.cos(2.0 * xw - 1.5 * yw),
                0.5 + 0.30 * np.sin(3.0 * yw + 1.0),
            ],
            axis=-1,
        ).astype(np.float32)
        p_cam = (w2c_v[:3, :3] @ p_world.reshape(-1, 3).T + w2c_v[:3, 3:4]).T
        depth = p_cam[:, 2].reshape(h, w).astype(np.float32)
        return np.clip(rgb, 0.0, 1.0), depth

    img_i, depth_i = render_tilted_plane(w2c_i)
    img_j, depth_j = render_tilted_plane(w2c_j)
    # Inject foreground occluder in view j (must be masked by tau_occ without bleeding into R-LPIPS)
    img_j[20:70, 30:85] = np.array([0.95, 0.05, 0.05], dtype=np.float32)
    depth_j[20:70, 30:85] = 1.5

    lpips_sp = lpips.LPIPS(net="alex", spatial=True)
    if torch.cuda.is_available():
        lpips_sp = lpips_sp.cuda()
    res_occ = compute_pillar2_pair(
        img_i,
        depth_i,
        k,
        w2c_i,
        img_j,
        depth_j,
        k,
        w2c_j,
        tau_occ=FROZEN_CONFIG["pillar2"]["tau_occ"],
        lpips_spatial_fn=lpips_sp,
    )
    assert 0.2 < res_occ["valid_frac"] < 0.90, f"Unexpected valid_frac={res_occ['valid_frac']}"
    assert res_occ["r_psnr"] > 35.0, f"Expected R-PSNR > 35, got {res_occ['r_psnr']}"
    assert res_occ["eps_geo"] < 1e-4, f"Expected eps_geo < 1e-4, got {res_occ['eps_geo']}"
    assert res_occ["eps_geo_all"] > 0.01, f"Occluder did not trigger eps_geo_all: {res_occ['eps_geo_all']}"
    assert res_occ["r_lpips"] < 0.01, f"Expected R-LPIPS < 0.01 (no border bleed), got {res_occ['r_lpips']}"

    # 3) Dark uint8 (max == 1) normalization matches float32 (1.0 / 255.0)
    rng = np.random.default_rng(42)
    dark_u8 = rng.integers(0, 2, size=(64, 64, 3), dtype=np.uint8)
    dark_u8[0, 0, 0] = 1
    dark_f32 = dark_u8.astype(np.float32) / 255.0
    assert torch.allclose(_to_bchw(dark_u8), _to_bchw(dark_f32), atol=1e-7)
    assert torch.allclose(_to_bchw(torch.from_numpy(dark_u8).permute(2, 0, 1)), _to_bchw(dark_f32), atol=1e-7)

    res_u8 = compute_s_loc(dark_u8, 1 - dark_u8)
    res_f32 = compute_s_loc(dark_f32, (1 - dark_u8).astype(np.float32) / 255.0)
    assert res_u8["num_valid_pixels"] == res_f32["num_valid_pixels"] == 0
    assert abs(res_u8["s_loc"] - res_f32["s_loc"]) < 1e-6

    with open(DEFAULT_ROIS_PATH, "r", encoding="utf-8") as f:
        rois_meta = json.load(f)
    cc_u8 = np.zeros((120, 180, 3), dtype=np.uint8)
    cc_u8[:, :90] = 1
    cc_f32 = cc_u8.astype(np.float32) / 255.0
    roi_dark = {"corners": [[20, 20], [160, 20], [160, 100], [20, 100]], "occluded_patches": []}
    cc_res_u8 = compute_colorchecker_view(cc_u8, roi_dark, rois_meta)
    cc_res_f32 = compute_colorchecker_view(cc_f32, roi_dark, rois_meta)
    assert abs(cc_res_u8["delta_e00_gray"] - cc_res_f32["delta_e00_gray"]) < 1e-6
    assert abs(cc_res_u8["exposure_gain"] - cc_res_f32["exposure_gain"]) < 1e-6


if __name__ == "__main__":
    test_pillar1_sloc()
    print("[PASS] Pillar 1 S_loc identity, Beer-Lambert invariance, and 10-scene Omega_tex")
    test_pillar2_reprojection_and_pairing()
    print("[PASS] Pillar 2 rigid warp self-consistency and 10-scene pairing")
    test_pillar3a_sfm_projection()
    print("[PASS] Pillar 3a COLMAP SfM projection (including Panama 1776x1182)")
    test_pillar3b_colorchecker()
    print("[PASS] Pillar 3b ColorChecker CIEDE2000 sanity")
    test_pillar3c_dav2()
    print("[PASS] Pillar 3c DA-V2 disparity alignment sanity")
    test_disable_loo_routing_and_return_depth()
    print("[PASS] --disable_loo_routing & render(..., return_depth=True)")
    test_eval_tmm_cli_smoke()
    print("[PASS] eval_tmm.py CLI end-to-end smoke test")
    test_m1_iteration2_regressions()
    print("[PASS] M1 Iteration 2 regressions (S_loc replicate pad, R-LPIPS mask, dark uint8, device align)")
    print("ALL TMM METRIC TESTS PASSED!")
