#!/usr/bin/env python3
"""Export trained R-Splatting checkpoints into compact multi-appearance WebGL2 scenes (.npz + _meta.json).

Usage (single checkpoint):
    python scripts/export_web_scene.py \
        --model-path outputs/sota_seathru/Curasao \
        --source-path data/Curasao \
        --output viewer/scenes/curacao.npz

Usage (batch export of all 8 SeaThru-NeRF & BlueCoral3D benchmark scenes for web hosting):
    python scripts/export_web_scene.py --preset-all --out-dir website/viewer/scenes --max-gaussians 150000 --sh-degree 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
    max_views: int = 24,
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
    latents = []
    for p in files:
        img = load_image_tensor(p).to(device)
        latents.append(ae.encode(img))
    z = F.normalize(torch.cat(latents, dim=0).mean(dim=0, keepdim=True), dim=-1)
    return z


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


def export_checkpoint(
    model_path: Path,
    source_path: Optional[Path],
    output_npz: Path,
    iteration: Optional[int] = None,
    max_gaussians: int = 0,
    min_opacity: float = 0.015,
    sh_degree: int = 3,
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
        # Inria / R-Splatting PLY layout stores channel-major [N, 3, 15] -> transpose to [N, 15, 3]
        sh_np = rest_flat.reshape(n_raw, 3, sh_rows_full).transpose(0, 2, 1).copy()
    else:
        sh_np = np.zeros((n_raw, 0, 3), dtype=np.float32)

    scales_log = np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=-1).astype(np.float32)
    scale_np = np.exp(np.clip(scales_log, -20.0, 10.0)).astype(np.float32)
    rot_np = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=-1).astype(np.float32)
    rot_norm = np.linalg.norm(rot_np, axis=-1, keepdims=True)
    rot_np = rot_np / np.maximum(rot_norm, 1e-8)

    mu_t = torch.from_numpy(np.asarray(ply["opacity"], dtype=np.float32))
    state = torch.load(str(state_path), map_location="cpu") if state_path.is_file() else {}
    sigma_max = float(state.get("pgso_sigma_max", 2.0))
    pgso_beta = float(state.get("pgso_beta", 1.0))
    use_gate = bool(state.get("pgso_use_gate", True))
    use_bound = bool(state.get("pgso_use_bound", True))
    s_depth = float(state.get("scene_depth_scale", state.get("spatial_lr_scale", 1.0)) or 1.0)

    prop_names = {p.name for p in ply.properties}
    if "opacity_eta" in prop_names:
        eta_t = torch.from_numpy(np.asarray(ply["opacity_eta"], dtype=np.float32))
        sigma_t = sigma_max * torch.sigmoid(eta_t)
        omega_t = torch.exp(-pgso_beta * sigma_t * sigma_t) if use_gate else torch.ones_like(sigma_t)
        denom_t = torch.sqrt(1.0 + (math.pi / 8.0) * sigma_t * sigma_t) if use_bound else torch.ones_like(sigma_t)
        base_alpha_t = torch.sigmoid(mu_t / denom_t)
        alpha_t = omega_t * base_alpha_t
    else:
        base_alpha_t = torch.sigmoid(mu_t)
        omega_t = torch.ones_like(base_alpha_t)
        alpha_t = base_alpha_t

    alpha_np = alpha_t.numpy().astype(np.float32)
    omega_np = omega_t.numpy().astype(np.float32)
    base_alpha_np = base_alpha_t.numpy().astype(np.float32)

    keep_mask = alpha_np >= min_opacity
    keep_idx = np.nonzero(keep_mask)[0]
    if max_gaussians > 0 and keep_idx.shape[0] > max_gaussians:
        sx, sy, sz = scale_np[keep_idx, 0], scale_np[keep_idx, 1], scale_np[keep_idx, 2]
        area = np.maximum(sx * sy + sy * sz + sz * sx, 1e-12)
        importance = base_alpha_np[keep_idx] * np.power(area, 0.35)
        top_local = np.argpartition(importance, -max_gaussians)[-max_gaussians:]
        keep_idx = np.sort(keep_idx[top_local])

    n_keep = int(keep_idx.shape[0])
    target_deg = max(0, min(int(sh_degree), 3))
    keep_sh_rows = min(sh_np.shape[1], (target_deg + 1) ** 2 - 1)

    xyz_k = xyz_np[keep_idx]
    scale_k = np.clip(scale_np[keep_idx], 1e-5, 60000.0).astype(np.float16)
    rot_k = rot_np[keep_idx].astype(np.float16)
    alpha_k = np.clip(alpha_np[keep_idx], 0.0, 1.0).astype(np.float16)
    omega_k = np.clip(omega_np[keep_idx], 0.0, 1.0).astype(np.float16)
    dc_k = np.clip(dc_np[keep_idx], -32.0, 32.0).astype(np.float16)
    sh_k = np.clip(sh_np[keep_idx, :keep_sh_rows, :], -32.0, 32.0).astype(np.float16)

    # Evaluate cached VSNF appearance modes
    modes_meta: List[Dict] = []
    mode_v_list: List[np.ndarray] = []
    mode_b_list: List[np.ndarray] = []
    mode_bg_list: List[np.ndarray] = []
    mode_bd_list: List[np.ndarray] = []
    mode_bb_list: List[np.ndarray] = []

    test_stems = load_test_split_stems(source_path)

    if "appearance_ae" in state and "modulator_mlp" in state:
        latent_dim = int(state["embedding"].shape[1])
        ae = AppearanceAutoEncoder(latent_dim=latent_dim, feature_dim=32, input_size=256, map_size=16).to(device)
        ae.load_state_dict(state["appearance_ae"])
        ae.eval()

        mlp = AppearanceModulatorMLP(
            latent_dim=latent_dim,
            feature_dim=32,
            embed_dim=int(state["embedding"].shape[1]),
            sh_degree=3,
            pos_multires=6,
            hidden_dim=64,
            num_layers=2,
        ).to(device)
        mlp.load_state_dict(state["modulator_mlp"], strict=False)
        mlp.eval()

        xyz_t = torch.from_numpy(xyz_k).to(device)
        emb_t = state["embedding"][keep_idx].to(device)
        uv_t = state["uv_coord"][keep_idx].to(device)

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

        # 1. Optimal Restored Mode (m*)
        if 1 <= best_m <= len(enh_folders):
            best_folder = enh_folders[best_m - 1]
            z_best = encode_folder_mean_latent(ae, best_folder, train_stems, device)
            nice = UI_NAMES.get(best_folder.name.lower(), best_folder.name)
            candidate_specs.append(("restored", f"Restored (Auto m* · {nice})", "restored", z_best))

        # 2. Raw Degraded Underwater Mode (m=0)
        if source_path is not None and (source_path / "images").is_dir():
            z_raw = encode_folder_mean_latent(ae, source_path / "images", train_stems, device)
            candidate_specs.append(("raw", "Raw Underwater (m = 0)", "raw", z_raw))

        # 3 & 4. Up to two diverse alternative UIR priors from enhance/
        alt_added = 0
        for idx_1based, folder in enumerate(enh_folders, start=1):
            if idx_1based == best_m:
                continue
            z_alt = encode_folder_mean_latent(ae, folder, train_stems, device)
            if z_alt is not None:
                nice = UI_NAMES.get(folder.name.lower(), folder.name)
                candidate_specs.append((f"uir_{folder.name.lower()}", f"UIR Prior · {nice}", "uir", z_alt))
                alt_added += 1
                if alt_added >= 2:
                    break

        # 5. Optional Zero-Shot External Optical Reference
        if ref_image is not None and ref_image.is_file():
            img_ref = load_image_tensor(ref_image).to(device)
            z_ref = ae.encode(img_ref)
            candidate_specs.append(("optical_ref", "Zero-Shot Optical Ref", "reference", z_ref))

        for key, label, kind, z in candidate_specs:
            if z is None:
                continue
            v_arr, b_arr, bg_sh, beta_d, beta_b = evaluate_vsnf_mode(
                ae, mlp, xyz_t, emb_t, uv_t, z
            )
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
            mode_v_list.append(np.clip(v_arr, -16.0, 16.0).astype(np.float16))
            mode_b_list.append(np.clip(b_arr, -16.0, 16.0).astype(np.float16))
            mode_bg_list.append(bg_sh)
            mode_bd_list.append(beta_d)
            mode_bb_list.append(beta_b)

    if not modes_meta:
        modes_meta.append(
            {
                "id": "default",
                "label": "Default Radiance",
                "kind": "restored",
                "domeRgb": [0.06, 0.14, 0.19],
                "betaD": [0.0, 0.0, 0.0],
                "betaB": [0.0, 0.0, 0.0],
            }
        )
        mode_v_list.append(np.ones((n_keep, 3), dtype=np.float16))
        mode_b_list.append(np.zeros((n_keep, 3), dtype=np.float16))
        bg_def = np.zeros((9, 3), dtype=np.float32)
        bg_def[0] = [-2.7, -1.8, -1.4]
        mode_bg_list.append(bg_def)
        mode_bd_list.append(np.zeros(3, dtype=np.float32))
        mode_bb_list.append(np.zeros(3, dtype=np.float32))

    # Export COLMAP cameras with explicit held-out test view flags
    cameras_out = []
    cam_json_path = model_path / "cameras.json"
    if cam_json_path.is_file():
        raw_cams = json.loads(cam_json_path.read_text(encoding="utf-8"))
        for idx, entry in enumerate(raw_cams):
            img_name = str(entry.get("img_name", f"view_{idx:03d}"))
            stem = Path(img_name).stem
            is_test = (stem in test_stems) if test_stems is not None else (idx % 8 == 0)
            cameras_out.append(
                {
                    "id": int(entry.get("id", idx)),
                    "img_name": img_name,
                    "width": int(entry["width"]),
                    "height": int(entry["height"]),
                    "position": [round(float(x), 5) for x in entry["position"]],
                    "rotation": [[round(float(x), 6) for x in row] for row in entry["rotation"]],
                    "fx": round(float(entry["fx"]), 3),
                    "fy": round(float(entry["fy"]), 3),
                    "test": bool(is_test),
                }
            )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_npz),
        xyz=xyz_k,
        scale=scale_k,
        rot=rot_k,
        alpha=alpha_k,
        omega=omega_k,
        dc=dc_k,
        sh=sh_k,
        s_depth=np.array([s_depth], dtype=np.float32),
        mode_v=np.stack(mode_v_list, axis=0),
        mode_b=np.stack(mode_b_list, axis=0),
        mode_bg_sh=np.stack(mode_bg_list, axis=0),
        mode_beta_d=np.stack(mode_bd_list, axis=0),
        mode_beta_b=np.stack(mode_bb_list, axis=0),
    )

    npz_bytes = output_npz.stat().st_size
    meta_payload = {
        "id": scene_id or output_npz.stem,
        "title": title or (scene_id or output_npz.stem),
        "group": group or run_meta.get("dataset", "Custom"),
        "rawCount": int(n_raw),
        "exportedCount": int(n_keep),
        "shDegree": int(target_deg),
        "shRows": int(keep_sh_rows),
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
        f"[OK] {meta_payload['id']:18s} | {n_keep:7,d} / {n_raw:7,d} splats | "
        f"{len(modes_meta)} VSNF modes | {len(cameras_out):3d} cams | "
        f"{npz_bytes / (1024 * 1024):5.2f} MB -> {output_npz}"
    )
    return meta_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export R-Splatting checkpoints for the WebGL2 3D Studio.")
    parser.add_argument("--model-path", type=Path, help="Trained checkpoint directory (containing ckpts_point_cloud/).")
    parser.add_argument("--source-path", type=Path, default=None, help="Dataset source directory (with images/ and enhance/).")
    parser.add_argument("--output", type=Path, default=None, help="Output .npz path for single-scene export.")
    parser.add_argument("--iteration", type=int, default=None, help="Checkpoint iteration (defaults to latest).")
    parser.add_argument("--max-gaussians", type=int, default=0, help="Max Gaussians to keep (0 = keep all above min-opacity).")
    parser.add_argument("--min-opacity", type=float, default=0.015, help="Minimum effective PGSO test opacity.")
    parser.add_argument("--sh-degree", type=int, default=3, help="Maximum SH degree to export (0..3).")
    parser.add_argument("--ref-image", type=Path, default=None, help="Optional zero-shot reference image to encode.")
    parser.add_argument("--preset-all", action="store_true", help="Batch-export all 8 SeaThru-NeRF & BlueCoral3D scenes.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "website" / "viewer" / "scenes", help="Output folder for --preset-all.")
    args = parser.parse_args()

    if args.preset_all:
        manifest = []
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
                max_gaussians=args.max_gaussians if args.max_gaussians > 0 else 150000,
                min_opacity=args.min_opacity,
                sh_degree=args.sh_degree,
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
        ref_image=args.ref_image,
    )


if __name__ == "__main__":
    main()
