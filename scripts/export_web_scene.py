#!/usr/bin/env python3
"""Export trained R-Splatting checkpoints into compact high-density WebGL2 scenes (v2 CPS + Morton).

Features:
  - 3D Morton Z-order spatial sorting for high deflate compression & GPU texture cache locality
  - Flash4DGS-style Compact Prefix Storage (CPS): adaptive per-Gaussian SH degree (0..3) in uint8
    with per-row-channel float32 scales; each splat keeps only the bands whose worst-case RGB effect
    (opacity x VSNF scale x SH basis bound) exceeds --sh-tolerance 8-bit levels
  - Affine uint8 VSNF cached modulation tables (v_i^m, b_i^m) across all M+1 / reference mediums
  - Multi-view occlusion-aware CUDA GaussianRasterizer importance scoring when --max-gaussians > 0
    (with pure-PyTorch multi-camera frustum solid-angle fallback when CUDA rasterizer is absent)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from net_modules.color_features_net import AppearanceModulatorMLP
from net_modules.feature_maps_sample import sample_appearance_features
from net_modules.tinyae import AppearanceAutoEncoder

try:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    _RAST_PARAMS = set(inspect.signature(GaussianRasterizationSettings.__new__).parameters.keys())
    HAS_CUDA_RASTERIZER = True
except Exception:
    GaussianRasterizationSettings = None
    GaussianRasterizer = None
    _RAST_PARAMS = set()
    HAS_CUDA_RASTERIZER = False

UI_NAMES = {
    "bem_ucolor": "BEM-UColor",
    "hybsens": "HybSens",
    "polykernel": "PolyKernel",
    "puie": "PUIE",
    "puie_mc": "PUIE-MC",
    "puie_mp": "PUIE-MP",
    "semi_uir": "Semi-UIR",
    "semiuir": "Semi-UIR",
    "usuir": "USUIR",
    "cwr": "CWR",
}

PRESET_SCENES = [
    {
        "id": "curacao",
        "group": "SeaThru-NeRF",
        "title": "Curaçao",
        "model_path": "outputs/sota_seathru/Curasao",
        "source_path": "data/Curasao",
        "iteration": 15000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v2.png",
    },
    {
        "id": "panama",
        "group": "SeaThru-NeRF",
        "title": "Panama",
        "model_path": "outputs/sota_seathru/Panama",
        "source_path": "data/Panama",
        "iteration": 15000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v3.png",
    },
    {
        "id": "iui3_redsea",
        "group": "SeaThru-NeRF",
        "title": "IUI3 Red Sea",
        "model_path": "outputs/sota_seathru/IUI3-RedSea",
        "source_path": "data/IUI3-RedSea",
        "iteration": 15000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v4.png",
    },
    {
        "id": "japanese_gardens",
        "group": "SeaThru-NeRF",
        "title": "Japanese Gardens",
        "model_path": "outputs/sota_seathru/JapaneseGradens",
        "source_path": "data/JapaneseGradens",
        "iteration": 15000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v5.png",
    },
    {
        "id": "bluecoral_s1",
        "group": "BlueCoral3D 360°",
        "title": "BlueCoral3D · Scene 1",
        "model_path": "outputs/sota_bluecoral3d/Scene1",
        "source_path": "data/BlueCoral3D/Scene1",
        "iteration": 30000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v2.png",
    },
    {
        "id": "bluecoral_s2",
        "group": "BlueCoral3D 360°",
        "title": "BlueCoral3D · Scene 2",
        "model_path": "outputs/sota_bluecoral3d/Scene2",
        "source_path": "data/BlueCoral3D/Scene2",
        "iteration": 30000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v3.png",
    },
    {
        "id": "bluecoral_s3",
        "group": "BlueCoral3D 360°",
        "title": "BlueCoral3D · Scene 3",
        "model_path": "outputs/sota_bluecoral3d/Scene3",
        "source_path": "data/BlueCoral3D/Scene3",
        "iteration": 30000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v4.png",
    },
    {
        "id": "bluecoral_s4",
        "group": "BlueCoral3D 360°",
        "title": "BlueCoral3D · Scene 4",
        "model_path": "outputs/sota_bluecoral3d/Scene4",
        "source_path": "data/BlueCoral3D/Scene4",
        "iteration": 30000,
        "ref_image": "output/tmm/figures/panels/fig8/ref_v5.png",
    },
]


def morton_sort_indices(xyz_np: np.ndarray) -> np.ndarray:
    """Sort 3D points along a 30-bit Morton Z-order curve for deflate & GPU cache locality."""
    lo = np.percentile(xyz_np, 0.5, axis=0)
    hi = np.percentile(xyz_np, 99.5, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    q = np.clip(((xyz_np - lo) / span * 1023.0), 0, 1023).astype(np.uint64)

    def part1by2(n: np.ndarray) -> np.ndarray:
        n = n & 0x3FF
        n = (n | (n << 16)) & 0x30000FF
        n = (n | (n << 8)) & 0x300F00F
        n = (n | (n << 4)) & 0x30C30C3
        n = (n | (n << 2)) & 0x9249249
        return n

    code = part1by2(q[:, 0]) | (part1by2(q[:, 1]) << 1) | (part1by2(q[:, 2]) << 2)
    return np.argsort(code, kind="mergesort")


def read_cfg_ints(model_path: Path) -> Dict[str, int]:
    """Integer training arguments from the `cfg_args` Namespace dump (empty when absent)."""
    cfg = model_path / "cfg_args"
    if not cfg.is_file():
        return {}
    text = cfg.read_text(encoding="utf-8", errors="ignore")
    return {key: int(val) for key, val in re.findall(r"(\w+)=(-?\d+)(?=[,)])", text)}


def training_size(width: int, height: int, resolution: int) -> Tuple[int, int]:
    """Training image size, mirroring utils/camera_utils._compute_resolution (resolution_scale = 1)."""
    if resolution in (1, 2, 4, 8):
        return round(width / resolution), round(height / resolution)
    down = (width / 1600.0 if width > 1600 else 1.0) if resolution == -1 else width / float(resolution)
    return int(width / down), int(height / down)


SH_BAND_ROWS = ((0, 3), (3, 8), (8, 15))
# sum_{l > L} (2l + 1) / (4 pi) for L = 0, 1, 2: squared max over directions of the dropped real-SH bands
SH_TAIL_BASIS = np.array([15.0, 12.0, 7.0], dtype=np.float32) / (4.0 * math.pi)


def cps_sh_levels(sh: np.ndarray, alpha: np.ndarray, v_abs: np.ndarray, max_degree: int, tolerance: float) -> np.ndarray:
    """Smallest per-splat SH degree whose truncation moves a splat's RGB by at most `tolerance` 8-bit levels.

    By the real-SH addition theorem and Cauchy-Schwarz, dropping bands l > L changes splat i's color in
    any view direction by at most  alpha_i * |v_i| * sqrt(sum_{l>L} (2l+1) / 4pi) * ||k_{i, l>L}||_2  per
    channel (alpha: PGSO expected opacity, v: largest VSNF scale over all exported modes, Beer-Lambert
    T_d <= 1), so bands that can never reach the tolerance are cut.
    """
    energy = np.stack([np.square(sh[:, a:b, :]).sum(axis=1) for a, b in SH_BAND_ROWS], axis=1)  # [N, 3, 3]
    tails = np.cumsum(energy[:, ::-1], axis=1)[:, ::-1]  # [N, L, 3]: energy of bands above L = 0, 1, 2
    worst = np.sqrt(tails * SH_TAIL_BASIS[None, :, None]) * v_abs[:, None, :]
    err = 255.0 * alpha[:, None] * worst.max(axis=2)  # [N, L] in 8-bit RGB levels
    levels = np.select([err[:, 0] <= tolerance, err[:, 1] <= tolerance, err[:, 2] <= tolerance], [0, 1, 2], default=3)
    return np.minimum(levels, max_degree).astype(np.uint8)


def near_field_fade_flags(
    xyz: np.ndarray, scale: np.ndarray, rot: np.ndarray, eyes: np.ndarray, k: float = 2.2, min_aspect: float = 0.1
) -> np.ndarray:
    """uint8 flags for splats the viewer may fade while the eye is inside them (EWA degenerates there).

    Only well-conditioned (volumetric) splats qualify, and never one whose k-sigma ellipsoid holds a rig
    camera center, so every ground-truth train / test view renders exactly as the reference rasterizer.
    """
    flags = (scale.min(axis=1) >= min_aspect * scale.max(axis=1)).astype(np.uint8)
    cand = np.nonzero(flags)[0]
    w, x, y, z = rot[cand].T  # normalized (w, x, y, z); rows of R^T for the 3DGS build_rotation matrix R
    rt = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=-1),
        np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=-1),
        np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=1)
    pos, inv_s, reach2 = xyz[cand], 1.0 / scale[cand], (k * scale[cand].max(axis=1)) ** 2
    for eye in eyes:
        d = eye[None, :] - pos
        hit = np.nonzero(np.einsum("ni,ni->n", d, d) < reach2)[0]
        if hit.size:
            local = np.einsum("nij,nj->ni", rt[hit], d[hit]) * inv_s[hit]  # S^-1 R^T d: Mahalanobis frame
            flags[cand[hit[np.einsum("ni,ni->n", local, local) < k * k]]] = 0
    return flags


def find_latest_ply(model_path: Path, iteration: Optional[int] = None) -> Path:
    ckpt_root = model_path / "ckpts_point_cloud"
    if iteration is not None and iteration > 0:
        cand = ckpt_root / f"iteration_{iteration}" / "point_cloud.ply"
        if cand.is_file():
            return cand
    iters = []
    if ckpt_root.is_dir():
        for child in ckpt_root.iterdir():
            if child.is_dir() and child.name.startswith("iteration_"):
                try:
                    it = int(child.name.split("_", 1)[1])
                    if (child / "point_cloud.ply").is_file():
                        iters.append((it, child / "point_cloud.ply"))
                except ValueError:
                    pass
    if not iters:
        raise FileNotFoundError(f"No point_cloud.ply found under {ckpt_root}")
    iters.sort(key=lambda x: x[0])
    return iters[-1][1]


def load_test_split_stems(source_path: Optional[Path]) -> Optional[set]:
    if source_path is None or not source_path.is_dir():
        return None
    tsv_path = source_path / "train_test_split.tsv"
    if tsv_path.is_file():
        stems = set()
        with open(tsv_path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split("\t")
            try:
                fn_idx = header.index("filename")
                sp_idx = header.index("split")
            except ValueError:
                fn_idx, sp_idx = 0, 2
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) > max(fn_idx, sp_idx) and parts[sp_idx].lower() == "test":
                    stems.add(Path(parts[fn_idx]).stem)
        if stems:
            return stems
    txt_path = source_path / "test_list.txt"
    if txt_path.is_file():
        with open(txt_path, "r", encoding="utf-8") as f:
            stems = {Path(line.strip()).stem for line in f if line.strip()}
        if stems:
            return stems
    return None


def load_image_tensor(path: Path, size: int = 256) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


@torch.no_grad()
def encode_folder_mean_latent(
    ae: AppearanceAutoEncoder,
    folder: Path,
    train_stems: Optional[set],
    device: torch.device,
    max_views: int = 32,
    size: int = 256,
) -> Optional[torch.Tensor]:
    if not folder.is_dir():
        return None
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if train_stems:
        filtered = [p for p in files if p.stem in train_stems]
        if filtered:
            files = filtered
    if not files:
        return None
    if len(files) > max_views:
        idx = np.linspace(0, len(files) - 1, max_views, dtype=int)
        files = [files[i] for i in idx]
    latents = [ae.encode(load_image_tensor(p, size).to(device)) for p in files]
    return F.normalize(torch.cat(latents, dim=0).mean(dim=0, keepdim=True), dim=-1)


@torch.no_grad()
def evaluate_vsnf_mode(
    ae: AppearanceAutoEncoder,
    mlp: AppearanceModulatorMLP,
    xyz: torch.Tensor,
    embedding: torch.Tensor,
    uv_coord: torch.Tensor,
    z: torch.Tensor,
    chunk_size: int = 250000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fmap = ae.decode(z)
    n = xyz.shape[0]
    v_chunks, b_chunks = [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        ell = sample_appearance_features(fmap, uv_coord[start:end])
        scale, dc_bias = mlp(xyz[start:end], embedding[start:end], ell, z)
        v_chunks.append(scale.squeeze(1).cpu().numpy())
        b_chunks.append(dc_bias.squeeze(1).cpu().numpy())
    v_arr = np.concatenate(v_chunks, axis=0)
    b_arr = np.concatenate(b_chunks, axis=0)
    bg_sh, beta_d, beta_b = mlp.predict_medium_params(z)
    return (
        v_arr,
        b_arr,
        bg_sh.cpu().numpy().astype(np.float32),
        beta_d.cpu().numpy().astype(np.float32),
        beta_b.cpu().numpy().astype(np.float32),
    )


def score_gaussians_multiview(
    xyz_np: np.ndarray,
    scale_np: np.ndarray,
    rot_np: np.ndarray,
    alpha_np: np.ndarray,
    cameras: List[Dict],
    device: torch.device,
) -> np.ndarray:
    """Compute uniform 360-orbit occlusion-aware screen-space contribution score per Gaussian."""
    n = xyz_np.shape[0]
    train_cams = [c for c in cameras if not c.get("test", False)] or cameras
    if not train_cams:
        sx, sy, sz = scale_np[:, 0], scale_np[:, 1], scale_np[:, 2]
        return alpha_np * np.power(np.maximum(sx * sy + sy * sz + sz * sx, 1e-12), 0.25)

    if HAS_CUDA_RASTERIZER and device.type == "cuda":
        xyz_t = torch.from_numpy(xyz_np).to(device)
        scales_t = torch.from_numpy(scale_np).to(device)
        rots_t = F.normalize(torch.from_numpy(rot_np).to(device), dim=-1)
        alpha_t = torch.from_numpy(alpha_np).to(device).unsqueeze(-1)
        max_sub = torch.zeros(n, dtype=torch.float32, device=device)
        sum_sub = torch.zeros(n, dtype=torch.float32, device=device)

        for c in train_cams:
            w = max(64, int(c["width"]) // 2)
            h = max(64, int(c["height"]) // 2)
            fx = float(c["fx"]) / 2.0
            fy = float(c["fy"]) / 2.0
            tanfovx = w / (2.0 * fx)
            tanfovy = h / (2.0 * fy)
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, :3] = np.array(c["rotation"], dtype=np.float32)
            c2w[:3, 3] = np.array(c["position"], dtype=np.float32)
            w2c = np.linalg.inv(c2w)
            wv = torch.tensor(w2c.T, dtype=torch.float32, device=device)
            znear, zfar = 0.2, 100.0
            P = np.zeros((4, 4), dtype=np.float32)
            P[0, 0] = 1.0 / tanfovx
            P[1, 1] = 1.0 / tanfovy
            P[2, 2] = zfar / (zfar - znear)
            P[2, 3] = -(zfar * znear) / (zfar - znear)
            P[3, 2] = 1.0
            proj = wv @ torch.tensor(P.T, dtype=torch.float32, device=device)
            campos = torch.tensor(c["position"], dtype=torch.float32, device=device)

            kw = dict(
                image_height=h, image_width=w, tanfovx=tanfovx, tanfovy=tanfovy,
                bg=torch.zeros(3, device=device), scale_modifier=1.0,
                viewmatrix=wv, projmatrix=proj, sh_degree=0, campos=campos,
                prefiltered=False, debug=False,
            )
            if "projmatrix_inv" in _RAST_PARAMS:
                kw["projmatrix_inv"] = torch.inverse(proj)
            if "antialiasing" in _RAST_PARAMS:
                kw["antialiasing"] = False

            u = torch.ones((n, 1), dtype=torch.float32, device=device, requires_grad=True)
            img = GaussianRasterizer(raster_settings=GaussianRasterizationSettings(**kw))(
                means3D=xyz_t, means2D=torch.zeros((n, 3), device=device), shs=None,
                colors_precomp=u.expand(n, 3).contiguous(),
                opacities=alpha_t, scales=scales_t, rotations=rots_t, cov3D_precomp=None,
            )[0]
            (img.sum() / 3.0).backward()
            g = u.grad.squeeze(-1).detach()
            g_sub = torch.clamp(g, 0.0, 64.0).sqrt()
            max_sub = torch.maximum(max_sub, g_sub)
            sum_sub += g_sub

        return (max_sub + 0.04 * sum_sub).cpu().numpy()

    # Pure-PyTorch fallback: capped multi-view frustum projected pixel area (dividing by z^2!)
    with torch.no_grad():
        xyz_t = torch.from_numpy(xyz_np).to(device)
        s_t = torch.from_numpy(scale_np).to(device)
        area3d = (s_t[:, 0] * s_t[:, 1] + s_t[:, 1] * s_t[:, 2] + s_t[:, 2] * s_t[:, 0]).clamp_min(1e-12)
        alpha_t = torch.from_numpy(alpha_np).to(device)
        max_sub = torch.zeros(n, dtype=torch.float32, device=device)
        sum_sub = torch.zeros(n, dtype=torch.float32, device=device)
        for c in train_cams[:: max(1, len(train_cams) // 64)]:
            eye = torch.tensor(c["position"], dtype=torch.float32, device=device)
            R = torch.tensor(c["rotation"], dtype=torch.float32, device=device)
            p = (xyz_t - eye) @ R
            in_view = (
                (p[:, 2] > 0.2)
                & (p[:, 0].abs() < p[:, 2] * (c["width"] * 0.65 / c["fx"]))
                & (p[:, 1].abs() < p[:, 2] * (c["height"] * 0.65 / c["fy"]))
            )
            px_area = alpha_t * area3d * ((float(c["fx"]) / p[:, 2].clamp_min(0.2)) ** 2)
            g_sub = torch.where(in_view, torch.clamp(px_area, 0.0, 64.0).sqrt(), torch.zeros_like(px_area))
            max_sub = torch.maximum(max_sub, g_sub)
            sum_sub += g_sub
        return (max_sub + 0.04 * sum_sub).cpu().numpy()


def quantize_affine_u8(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [N, 3] float32 array to uint8 [N, 3] with robust 0.02..99.98 percentile bounds."""
    lo = np.percentile(arr, 0.02, axis=0).astype(np.float32)
    hi = np.percentile(arr, 99.98, axis=0).astype(np.float32)
    span = np.maximum(hi - lo, 1e-5).astype(np.float32)
    norm = np.clip((arr - lo[None, :]) / span[None, :], 0.0, 1.0)
    q = np.round(norm * 255.0).astype(np.uint8)
    return q, lo, span


def export_checkpoint(
    model_path: Path,
    source_path: Optional[Path],
    output_npz: Path,
    iteration: Optional[int] = None,
    max_gaussians: int = 0,
    min_opacity: float = 0.015,
    sh_degree: int = 3,
    sh_tolerance: float = 1.0,
    ref_image: Optional[Path] = None,
    scene_id: Optional[str] = None,
    title: Optional[str] = None,
    group: Optional[str] = None,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict:
    device = torch.device(device_str)
    ply_path = find_latest_ply(model_path, iteration)
    state_path = ply_path.parent / "rsplat_state.pth"
    run_meta_path = model_path / "run_meta.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.is_file() else {}
    cfg = read_cfg_ints(model_path)

    test_stems = load_test_split_stems(source_path)
    cameras_out = []
    cam_json_path = model_path / "cameras.json"
    if cam_json_path.is_file():
        raw_cams = json.loads(cam_json_path.read_text(encoding="utf-8"))
        for idx, entry in enumerate(raw_cams):
            img_name = str(entry.get("img_name", f"view_{idx:03d}"))
            stem = Path(img_name).stem
            is_test = (stem in test_stems) if test_stems is not None else (idx % 8 == 0)
            # cameras.json holds source-image intrinsics; export the training-resolution pinhole the model saw
            w0, h0 = int(entry["width"]), int(entry["height"])
            w, h = training_size(w0, h0, cfg.get("resolution", 1))
            cameras_out.append(
                {
                    "id": int(entry.get("id", idx)),
                    "img_name": img_name,
                    "width": w,
                    "height": h,
                    "position": [round(float(x), 5) for x in entry["position"]],
                    "rotation": [[round(float(x), 6) for x in row] for row in entry["rotation"]],
                    "fx": round(float(entry["fx"]) * w / w0, 3),
                    "fy": round(float(entry["fy"]) * h / h0, 3),
                    "test": bool(is_test),
                }
            )

    ply = PlyData.read(str(ply_path)).elements[0]
    n_raw = len(ply["x"])
    xyz_np = np.stack([ply["x"], ply["y"], ply["z"]], axis=-1).astype(np.float32)
    dc_np = np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], axis=-1).astype(np.float32)

    f_rest_names = sorted(
        [p.name for p in ply.properties if p.name.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    sh_rows_full = len(f_rest_names) // 3
    if sh_rows_full > 0:
        rest_flat = np.stack([ply[name] for name in f_rest_names], axis=-1).astype(np.float32)
        sh_np = rest_flat.reshape(n_raw, 3, sh_rows_full).transpose(0, 2, 1).copy()
    else:
        sh_np = np.zeros((n_raw, 0, 3), dtype=np.float32)

    scales_log = np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=-1).astype(np.float32)
    scale_np = np.exp(np.clip(scales_log, -20.0, 10.0)).astype(np.float32)
    rot_np = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=-1).astype(np.float32)
    rot_np = rot_np / np.maximum(np.linalg.norm(rot_np, axis=-1, keepdims=True), 1e-8)

    mu_t = torch.from_numpy(np.asarray(ply["opacity"], dtype=np.float32))
    state = torch.load(str(state_path), map_location="cpu") if state_path.is_file() else {}
    sigma_max = float(state.get("pgso_sigma_max", 2.0))
    pgso_beta = float(state.get("pgso_beta", 1.0))
    use_pgso = bool(state.get("use_pgso", True))
    use_gate = bool(state.get("pgso_use_gate", True))
    use_bound = bool(state.get("pgso_use_bound", True))
    # load_ckpt_ply + render(): depth_scale = scene_depth_scale or max(spatial_lr_scale, 1)
    spatial = float(state.get("spatial_lr_scale", 1.0))
    s_depth = float(state.get("scene_depth_scale", spatial or 1.0)) or max(spatial, 1.0)

    prop_names = {p.name for p in ply.properties}
    if use_pgso and "opacity_eta" in prop_names:
        # get_opacity_effective (eval): use_bound only picks the sigma parameterization; the probit-style
        # sqrt(1 + pi sigma^2 / 8) expectation denominator always applies
        eta_t = torch.from_numpy(np.asarray(ply["opacity_eta"], dtype=np.float32))
        sigma_t = sigma_max * torch.sigmoid(eta_t) if use_bound else F.softplus(eta_t)
        omega_t = torch.exp(-pgso_beta * sigma_t.square()) if use_gate else torch.ones_like(sigma_t)
        alpha_t = omega_t * torch.sigmoid(mu_t / torch.sqrt(1.0 + (math.pi / 8.0) * sigma_t.square()))
    else:
        alpha_t = torch.sigmoid(mu_t)
        omega_t = torch.ones_like(alpha_t)

    alpha_np = alpha_t.numpy().astype(np.float32)
    omega_np = omega_t.numpy().astype(np.float32)

    keep_idx = np.nonzero(alpha_np >= min_opacity)[0]
    if max_gaussians > 0 and keep_idx.shape[0] > max_gaussians:
        scores_all = score_gaussians_multiview(xyz_np, scale_np, rot_np, alpha_np, cameras_out, device)
        scores_sub = scores_all[keep_idx]
        top_local = np.argpartition(scores_sub, -max_gaussians)[-max_gaussians:]
        keep_idx = keep_idx[top_local]

    # Sort kept Gaussians along a 3D Morton Z-order curve for deflate & GPU texture cache locality
    morton_local = morton_sort_indices(xyz_np[keep_idx])
    keep_idx = keep_idx[morton_local]
    n_keep = int(keep_idx.shape[0])

    xyz_k = xyz_np[keep_idx]
    scale_k = np.clip(scale_np[keep_idx], 1e-5, 60000.0).astype(np.float16)
    rot_sub = rot_np[keep_idx]
    rot_sign = np.where(rot_sub[:, 0:1] < 0.0, -1.0, 1.0).astype(np.float32)
    rot_q = np.clip(np.round(rot_sub * rot_sign * 127.0), -127, 127).astype(np.int8)
    alpha_u8 = np.clip(np.round(alpha_np[keep_idx] * 255.0), 0, 255).astype(np.uint8)
    omega_u8 = np.clip(np.round(omega_np[keep_idx] * 255.0), 0, 255).astype(np.uint8)
    dc_k = np.clip(dc_np[keep_idx], -32.0, 32.0).astype(np.float16)
    rig_eyes = np.asarray([c["position"] for c in cameras_out], dtype=np.float32).reshape(-1, 3)
    fade_u8 = near_field_fade_flags(xyz_k, scale_np[keep_idx], rot_sub, rig_eyes)

    # View-dependent SH rows up to sh_degree (0..3); per-splat CPS degrees are chosen once VSNF scales are known
    target_deg = max(0, min(int(sh_degree), 3))
    avail_rows = min(sh_np.shape[1], (target_deg + 1) ** 2 - 1)
    sh_sub = np.zeros((n_keep, 15, 3), dtype=np.float32)
    if avail_rows > 0:
        sh_sub[:, :avail_rows, :] = sh_np[keep_idx, :avail_rows, :]

    # Evaluate cached VSNF appearance modes
    modes_meta: List[Dict] = []
    v_u8_list, v_min_list, v_span_list = [], [], []
    b_u8_list, b_min_list, b_span_list = [], [], []
    mode_bg_list, mode_bd_list, mode_bb_list = [], [], []
    v_abs: Optional[np.ndarray] = None  # largest |v_i^m| over exported modes, bounds the SH rescaling

    if "appearance_ae" in state and "modulator_mlp" in state:
        # Network sizes as in GaussianModel.__init__: the state dict fixes latent / embedding dims, cfg_args the rest
        latent_dim = int(state["modulator_mlp"]["global_branch.0.weight"].shape[1])
        feature_dim = cfg.get("feature_dim", 32)
        input_size = cfg.get("encoder_input_size", 256)
        ae = AppearanceAutoEncoder(
            latent_dim=latent_dim, feature_dim=feature_dim, input_size=input_size, map_size=16
        ).to(device)
        ae.load_state_dict(state["appearance_ae"])
        ae.eval()

        mlp = AppearanceModulatorMLP(
            latent_dim=latent_dim,
            feature_dim=feature_dim,
            embed_dim=int(state["embedding"].shape[1]),
            sh_degree=3,
            pos_multires=cfg.get("pos_multires", 6),
            hidden_dim=cfg.get("mlp_hidden_dim", 64),
            num_layers=2,
        ).to(device)
        mlp.load_state_dict(state["modulator_mlp"], strict=False)
        mlp.eval()

        xyz_t = torch.from_numpy(xyz_k).to(device)
        keep_t = torch.from_numpy(keep_idx)
        emb_t = state["embedding"][keep_t].to(device)
        uv_t = state["uv_coord"][keep_t].to(device)

        train_stems = None
        if source_path is not None and (source_path / "images").is_dir() and test_stems:
            all_stems = {
                p.stem
                for p in (source_path / "images").iterdir()
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            }
            train_stems = all_stems - test_stems

        enh_folders: List[Path] = []
        if source_path is not None and (source_path / "enhance").is_dir():
            enh_folders = sorted(p for p in (source_path / "enhance").iterdir() if p.is_dir())

        best_m = int(run_meta.get("restored_appearance_id", len(enh_folders)))
        candidate_specs: List[Tuple[str, str, str, Optional[torch.Tensor]]] = []

        if 1 <= best_m <= len(enh_folders):
            best_folder = enh_folders[best_m - 1]
            z_best = encode_folder_mean_latent(ae, best_folder, train_stems, device, size=input_size)
            nice = UI_NAMES.get(best_folder.name.lower(), best_folder.name)
            candidate_specs.append(("restored", f"Restored (Auto m* · {nice})", "restored", z_best))

        if source_path is not None and (source_path / "images").is_dir():
            z_raw = encode_folder_mean_latent(ae, source_path / "images", train_stems, device, size=input_size)
            candidate_specs.append(("raw", "Raw Underwater (m = 0)", "raw", z_raw))

        alt_added = 0
        for idx_1based, folder in enumerate(enh_folders, start=1):
            if idx_1based == best_m:
                continue
            z_alt = encode_folder_mean_latent(ae, folder, train_stems, device, size=input_size)
            if z_alt is not None:
                nice = UI_NAMES.get(folder.name.lower(), folder.name)
                candidate_specs.append((f"uir_{folder.name.lower()}", f"UIR Prior · {nice}", "uir", z_alt))
                alt_added += 1
                if alt_added >= 2:
                    break

        if ref_image is not None and ref_image.is_file():
            img_ref = load_image_tensor(ref_image, input_size).to(device)
            z_ref = ae.encode(img_ref)
            candidate_specs.append(("optical_ref", "Zero-Shot Optical Ref", "reference", z_ref))

        for key, label, kind, z in candidate_specs:
            if z is None:
                continue
            v_arr, b_arr, bg_sh, beta_d, beta_b = evaluate_vsnf_mode(ae, mlp, xyz_t, emb_t, uv_t, z)
            v_abs = np.abs(v_arr) if v_abs is None else np.maximum(v_abs, np.abs(v_arr))
            vq, vlo, vsp = quantize_affine_u8(v_arr)
            bq, blo, bsp = quantize_affine_u8(b_arr)
            dome_dc = 1.0 / (1.0 + np.exp(-bg_sh[0]))
            modes_meta.append(
                {
                    "id": key,
                    "label": label,
                    "kind": kind,
                    "domeRgb": [round(float(c), 4) for c in dome_dc],
                    "betaD": [round(float(c), 4) for c in beta_d],
                    "betaB": [round(float(c), 4) for c in beta_b],
                }
            )
            v_u8_list.append(vq); v_min_list.append(vlo); v_span_list.append(vsp)
            b_u8_list.append(bq); b_min_list.append(blo); b_span_list.append(bsp)
            mode_bg_list.append(bg_sh); mode_bd_list.append(beta_d); mode_bb_list.append(beta_b)

    if not modes_meta:
        modes_meta.append(
            {
                "id": "default", "label": "Default Radiance", "kind": "restored",
                "domeRgb": [0.06, 0.14, 0.19], "betaD": [0.0, 0.0, 0.0], "betaB": [0.0, 0.0, 0.0],
            }
        )
        v_u8_list.append(np.zeros((n_keep, 3), dtype=np.uint8))
        v_min_list.append(np.ones(3, dtype=np.float32))
        v_span_list.append(np.zeros(3, dtype=np.float32))
        b_u8_list.append(np.zeros((n_keep, 3), dtype=np.uint8))
        b_min_list.append(np.zeros(3, dtype=np.float32))
        b_span_list.append(np.zeros(3, dtype=np.float32))
        bg_def = np.zeros((9, 3), dtype=np.float32)
        bg_def[0] = [-2.7, -1.8, -1.4]
        mode_bg_list.append(bg_def)
        mode_bd_list.append(np.zeros(3, dtype=np.float32))
        mode_bb_list.append(np.zeros(3, dtype=np.float32))
    if v_abs is None:  # identity modulation without VSNF
        v_abs = np.ones((n_keep, 3), dtype=np.float32)

    # Adaptive Compact Prefix Storage: per-splat SH degree from the opacity-weighted truncation bound
    sh_levels = cps_sh_levels(sh_sub, alpha_np[keep_idx], v_abs, target_deg, sh_tolerance)
    row_counts = np.array([0, 3, 8, 15], dtype=np.int32)[sh_levels]
    kept_rows = np.arange(15)[None, :] < row_counts[:, None]  # [N, 15] prefix mask
    # Quantization scales from the rows actually stored, so dropped low-energy rows don't shrink them
    sh_scale = np.full((15, 3), 1e-4, dtype=np.float32)
    for r in range(15):
        stored = np.abs(sh_sub[kept_rows[:, r], r, :])
        if stored.shape[0]:
            sh_scale[r] = np.maximum(np.percentile(stored, 99.95, axis=0), 1e-4)
    sh_u8 = np.clip(np.round(sh_sub / sh_scale[None] * 127.0) + 128.0, 1, 255).astype(np.uint8)[kept_rows]
    level_share = np.bincount(sh_levels, minlength=4) / max(1, n_keep)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_npz),
        format_version=np.array([2], dtype=np.int32),
        xyz=xyz_k,
        scale=scale_k,
        rot_q=rot_q,
        alpha_u8=alpha_u8,
        omega_u8=omega_u8,
        fade_u8=fade_u8,
        dc=dc_k,
        sh_levels=sh_levels,
        sh_u8=sh_u8,
        sh_scale=sh_scale,
        s_depth=np.array([s_depth], dtype=np.float32),
        mode_v_u8=np.stack(v_u8_list, axis=0),
        mode_v_min=np.stack(v_min_list, axis=0),
        mode_v_span=np.stack(v_span_list, axis=0),
        mode_b_u8=np.stack(b_u8_list, axis=0),
        mode_b_min=np.stack(b_min_list, axis=0),
        mode_b_span=np.stack(b_span_list, axis=0),
        mode_bg_sh=np.stack(mode_bg_list, axis=0),
        mode_beta_d=np.stack(mode_bd_list, axis=0),
        mode_beta_b=np.stack(mode_bb_list, axis=0),
    )

    npz_bytes = output_npz.stat().st_size
    avg_rows = float(sh_u8.shape[0]) / max(1, n_keep)
    meta_payload = {
        "formatVersion": 2,
        "id": scene_id or output_npz.stem,
        "title": title or (scene_id or output_npz.stem),
        "group": group or run_meta.get("dataset", "Custom"),
        "rawCount": int(n_raw),
        "exportedCount": int(n_keep),
        "shDegree": int(target_deg),
        "avgShRows": round(avg_rows, 2),
        "shTolerance": float(sh_tolerance),
        "shLevelShare": [round(float(x), 4) for x in level_share],
        "sDepth": round(float(s_depth), 4),
        "cachedFps": round(float(run_meta.get("fps", 0.0)), 1),
        "iterations": int(run_meta.get("iterations", iteration or 0)),
        "bytes": int(npz_bytes),
        "modes": modes_meta,
        "cameras": cameras_out,
    }
    meta_out_path = output_npz.with_name(f"{output_npz.stem}_meta.json")
    meta_out_path.write_text(json.dumps(meta_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"[OK] {meta_payload['id']:18s} | {n_keep:9,d} / {n_raw:9,d} splats | "
        f"CPS avg {avg_rows:4.2f} rows (deg 0/1/2/3: {' / '.join(f'{100 * x:.0f}%' for x in level_share)}) | "
        f"{len(modes_meta)} VSNF | {npz_bytes / (1024 * 1024):5.2f} MB -> {output_npz}"
    )
    return meta_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export R-Splatting checkpoints for the WebGL2 3D Studio (v2 CPS).")
    parser.add_argument("--model-path", type=Path, help="Trained checkpoint directory.")
    parser.add_argument("--source-path", type=Path, default=None, help="Dataset source directory.")
    parser.add_argument("--output", type=Path, default=None, help="Output .npz path.")
    parser.add_argument("--iteration", type=int, default=None, help="Checkpoint iteration.")
    parser.add_argument("--max-gaussians", type=int, default=0, help="Max Gaussians to keep (0 = keep all).")
    parser.add_argument("--min-opacity", type=float, default=0.015, help="Minimum effective PGSO test opacity.")
    parser.add_argument("--sh-degree", type=int, default=3, help="Maximum adaptive CPS SH degree (0..3).")
    parser.add_argument(
        "--sh-tolerance", type=float, default=1.0,
        help="Drop SH bands whose worst-case opacity-weighted RGB effect is at most this many 8-bit levels.",
    )
    parser.add_argument("--ref-image", type=Path, default=None, help="Optional zero-shot reference image.")
    parser.add_argument("--preset-all", action="store_true", help="Batch-export all 8 benchmark scenes.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "website" / "viewer" / "scenes", help="Output folder.")
    args = parser.parse_args()

    if args.preset_all:
        manifest = []
        cap = args.max_gaussians if args.max_gaussians > 0 else 850000
        for spec in PRESET_SCENES:
            m_path = REPO_ROOT / spec["model_path"]
            s_path = REPO_ROOT / spec["source_path"]
            r_path = REPO_ROOT / spec["ref_image"] if spec.get("ref_image") else None
            out_npz = args.out_dir / f"{spec['id']}.npz"
            info = export_checkpoint(
                model_path=m_path,
                source_path=s_path,
                output_npz=out_npz,
                iteration=spec["iteration"],
                max_gaussians=cap,
                min_opacity=args.min_opacity,
                sh_degree=args.sh_degree,
                sh_tolerance=args.sh_tolerance,
                ref_image=r_path,
                scene_id=spec["id"],
                title=spec["title"],
                group=spec["group"],
            )
            manifest.append(
                {
                    "id": info["id"],
                    "title": info["title"],
                    "group": info["group"],
                    "url": f"scenes/{info['id']}.npz",
                    "metaUrl": f"scenes/{info['id']}_meta.json",
                    "exportedCount": info["exportedCount"],
                    "rawCount": info["rawCount"],
                    "modesCount": len(info["modes"]),
                    "cachedFps": info["cachedFps"],
                    "bytes": info["bytes"],
                }
            )
        manifest_path = args.out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        total_mb = sum(x["bytes"] for x in manifest) / (1024 * 1024)
        print(f"\n[DONE] Exported {len(manifest)} scenes ({total_mb:.2f} MB total) -> {manifest_path}")
        return

    if not args.model_path or not args.output:
        parser.error("Provide --model-path and --output, or use --preset-all.")

    export_checkpoint(
        model_path=args.model_path,
        source_path=args.source_path,
        output_npz=args.output,
        iteration=args.iteration,
        max_gaussians=args.max_gaussians,
        min_opacity=args.min_opacity,
        sh_degree=args.sh_degree,
        sh_tolerance=args.sh_tolerance,
        ref_image=args.ref_image,
    )


if __name__ == "__main__":
    main()
