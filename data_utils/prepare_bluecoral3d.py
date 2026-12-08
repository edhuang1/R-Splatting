"""Unified BlueCoral3D dataset preprocessing & organization pipeline.

Builds clean, 3DGS/R-Splatting-ready directories under data/BlueCoral3D/Scene1..Scene6
without modifying any original data/114xx, data/KWAJ_CORSAIR_1024, or data/DeepSea backups.

Key fixes over legacy scripts:
1. Standardized Scene1..Scene6 mapping matching the BlueCoral3D paper.
2. Sharpness-aware binned frame selection across each full video (eliminating 50fps
   tiny-baseline redundancy and motion-blurred frames).
3. Per-frame OPENCV COLMAP calibration (--ImageReader.single_camera 0) to absorb
   camera EIS / dynamic crop-warp + final global bundle adjustment.
4. Exact GPU/CPU bicubic undistortion to a uniform multiple-of-16 centered PINHOLE
   canvas with zero black borders (preserving ~2.3x sharpness vs COLMAP bilinear and
   preventing UIR crop/resize misalignment).
5. Strict 1:1 consistency across images/, sparse/, sparse/0/, points3D.ply, enhance/,
   and train_test_split.tsv.
"""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import read_write_model as rw

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    from scipy.ndimage import map_coordinates

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


SCENE_SPECS = {
    "Scene1": {
        "type": "video",
        "source": "data/11435/Original11435.mp4",
        "legacy_dir": "data/11435",
        "description": "Coral mound with rainbow-striped watch (19s, 50fps)",
        "extract_fps": 25.0,
        "target_frames": 220,
        "out_size": (1888, 1056),
        "test_interval": 35,
    },
    "Scene2": {
        "type": "video",
        "source": "data/11404/Original11404.mp4",
        "legacy_dir": "data/11404",
        "description": "Large plate/table corals with diagonal sun rays (21s, 50fps)",
        "extract_fps": 25.0,
        "target_frames": 240,
        "out_size": (1888, 1056),
        "test_interval": 35,
    },
    "Scene3": {
        "type": "video",
        "source": "data/11432/Original11432.mp4",
        "legacy_dir": "data/11432",
        "description": "Coral bommie surrounded by turquoise sand (163s, 50fps)",
        "extract_fps": 5.0,
        "target_frames": 260,
        "out_size": (1888, 1056),
        "test_interval": 40,
    },
    "Scene4": {
        "type": "video",
        "source": "data/11409/Original11409.mp4",
        "legacy_dir": "data/11409",
        "description": "Olive dome corals, multi-pass orbit (59s, 50fps)",
        "extract_fps": 12.0,
        "target_frames": 240,
        "out_size": (1888, 1056),
        "test_interval": 35,
    },
    "Scene5": {
        "type": "existing_colmap",
        "source": "data/KWAJ_CORSAIR_1024",
        "images_subdir": "original",
        "legacy_dir": "data/KWAJ_CORSAIR_1024",
        "description": "Sparse-view WWII Corsair wreck on sand (99 views, 1040x685)",
        "test_interval": 8,
        "undistort_enhance": [],
    },
    "Scene6": {
        "type": "existing_colmap",
        "source": "data/DeepSea",
        "images_subdir": "input",
        "legacy_dir": "data/DeepSea",
        "description": "Sparse-view dark hull & purple propeller close-up (78 views, 1317x738)",
        "test_interval": 8,
        "undistort_enhance": ["enhance1", "enhance2"],
    },
}


def default_ffmpeg() -> str:
    local = REPO_ROOT / "external" / "ffmpeg" / "bin" / "ffmpeg.exe"
    return str(local) if local.exists() else "ffmpeg"


def default_colmap() -> str:
    local = REPO_ROOT / "external" / "COLMAP-3.8-windows-cuda" / "colmap.bat"
    return str(local) if local.exists() else "colmap"


def laplacian_variance(img_path: Path) -> float:
    with Image.open(img_path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = 4.0 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def select_sharp_frames(
    candidate_paths: list, target_frames: int, min_rel_sharpness: float = 0.35
) -> list:
    """Partition chronologically ordered candidates into target_frames bins, keeping sharpest per bin."""
    if not candidate_paths:
        raise ValueError("No candidate frames found.")
    scores = np.array([laplacian_variance(p) for p in candidate_paths], dtype=np.float64)
    med_score = float(np.median(scores))
    n = len(candidate_paths)
    n_bins = min(target_frames, n)
    edges = np.linspace(0, n, n_bins + 1, dtype=int)

    selected = []
    for i in range(n_bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            continue
        best_local = lo + int(np.argmax(scores[lo:hi]))
        if scores[best_local] >= med_score * min_rel_sharpness:
            selected.append((candidate_paths[best_local], float(scores[best_local])))
    return selected


def distort_normalized_opencv(xn: np.ndarray, yn: np.ndarray, k1: float, k2: float, p1: float, p2: float):
    r2 = xn * xn + yn * yn
    rad = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return xd, yd


def undistort_points_opencv(xys: np.ndarray, dist_cam: rw.Camera, iters: int = 10) -> np.ndarray:
    """Invert OPENCV distortion (pixel coords -> normalized pinhole rays) via fixed-point iteration."""
    fx, fy, cx, cy, k1, k2, p1, p2 = [float(v) for v in dist_cam.params]
    xd = (xys[:, 0] - cx) / fx
    yd = (xys[:, 1] - cy) / fy
    xn = xd.copy()
    yn = yd.copy()
    for _ in range(iters):
        r2 = xn * xn + yn * yn
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        dx_t = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        dy_t = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        xn = (xd - dx_t) / np.where(np.abs(rad) > 1e-8, rad, 1.0)
        yn = (yd - dy_t) / np.where(np.abs(rad) > 1e-8, rad, 1.0)
    return np.column_stack([xn, yn])


def find_valid_pinhole_camera(dist_cam: rw.Camera, out_w: int, out_h: int, margin: float = 1.0) -> rw.Camera:
    """Build centered PINHOLE camera (out_w, out_h) with minimal scale >= 1.0 so zero pixels fall outside source."""
    W_d, H_d = float(dist_cam.width), float(dist_cam.height)
    fx_d, fy_d, cx_d, cy_d, k1, k2, p1, p2 = [float(v) for v in dist_cam.params]
    cx_u, cy_u = out_w * 0.5, out_h * 0.5

    # Sample all 4 edges densely (every 4px)
    xs_edge = np.linspace(0.5, out_w - 0.5, max(64, out_w // 4))
    ys_edge = np.linspace(0.5, out_h - 0.5, max(64, out_h // 4))
    bx = np.concatenate([xs_edge, xs_edge, np.full_like(ys_edge, 0.5), np.full_like(ys_edge, out_w - 0.5)])
    by = np.concatenate([np.full_like(xs_edge, 0.5), np.full_like(xs_edge, out_h - 0.5), ys_edge, ys_edge])

    def fits(scale: float) -> bool:
        xn = (bx - cx_u) / (fx_d * scale)
        yn = (by - cy_u) / (fy_d * scale)
        xd, yd = distort_normalized_opencv(xn, yn, k1, k2, p1, p2)
        ux = fx_d * xd + cx_d
        uy = fy_d * yd + cy_d
        return bool(
            ux.min() >= margin
            and ux.max() <= W_d - margin
            and uy.min() >= margin
            and uy.max() <= H_d - margin
        )

    if fits(1.0):
        s = 1.0
    else:
        lo, hi = 1.0, 1.05
        while not fits(hi) and hi < 2.5:
            hi *= 1.15
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if fits(mid):
                hi = mid
            else:
                lo = mid
        s = hi

    return rw.Camera(
        id=dist_cam.id,
        model="PINHOLE",
        width=int(out_w),
        height=int(out_h),
        params=np.array([fx_d * s, fy_d * s, cx_u, cy_u], dtype=np.float64),
    )


def undistort_image_bicubic(img_np: np.ndarray, dist_cam: rw.Camera, pin_cam: rw.Camera) -> np.ndarray:
    """Exact OPENCV -> PINHOLE bicubic undistortion matching COLMAP pixel centers (+0.5)."""
    W_d, H_d = dist_cam.width, dist_cam.height
    fx_d, fy_d, cx_d, cy_d, k1, k2, p1, p2 = [float(v) for v in dist_cam.params]
    W_u, H_u = pin_cam.width, pin_cam.height
    fx_u, fy_u, cx_u, cy_u = [float(v) for v in pin_cam.params]

    if _HAS_TORCH:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ys = (torch.arange(H_u, device=device, dtype=torch.float32) + 0.5 - cy_u) / fy_u
        xs = (torch.arange(W_u, device=device, dtype=torch.float32) + 0.5 - cx_u) / fx_u
        yn, xn = torch.meshgrid(ys, xs, indexing="ij")
        r2 = xn * xn + yn * yn
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        gx = 2.0 * (fx_d * xd + cx_d) / W_d - 1.0
        gy = 2.0 * (fy_d * yd + cy_d) / H_d - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        t_img = (
            torch.from_numpy(np.array(img_np, dtype=np.float32, copy=True))
            .to(device=device)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        out = F.grid_sample(t_img, grid, mode="bicubic", padding_mode="border", align_corners=False)
        return out.squeeze(0).permute(1, 2, 0).clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()

    if _HAS_SCIPY:
        ys = (np.arange(H_u, dtype=np.float32) + 0.5 - cy_u) / fy_u
        xs = (np.arange(W_u, dtype=np.float32) + 0.5 - cx_u) / fx_u
        xn, yn = np.meshgrid(xs, ys)
        xd, yd = distort_normalized_opencv(xn, yn, k1, k2, p1, p2)
        col_d = fx_d * xd + cx_d - 0.5
        row_d = fy_d * yd + cy_d - 0.5
        out = np.empty((H_u, W_u, 3), dtype=np.uint8)
        for c in range(3):
            warped = map_coordinates(img_np[:, :, c].astype(np.float32), [row_d, col_d], order=3, mode="nearest")
            out[:, :, c] = np.clip(np.rint(warped), 0, 255).astype(np.uint8)
        return out

    raise RuntimeError("Either PyTorch or SciPy is required for bicubic undistortion.")


def write_points3d_ply(points3d: dict, ply_path: Path):
    """Write standard ASCII-header binary-little-endian PLY matching scene/dataset_readers.py."""
    n = len(points3d)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with open(ply_path, "wb") as f:
        f.write(header)
        for pt in points3d.values():
            f.write(
                struct.pack(
                    "<6f3B",
                    float(pt.xyz[0]),
                    float(pt.xyz[1]),
                    float(pt.xyz[2]),
                    0.0,
                    0.0,
                    0.0,
                    int(pt.rgb[0]),
                    int(pt.rgb[1]),
                    int(pt.rgb[2]),
                )
            )


def mirror_sparse_dir(sparse_dir: Path):
    """Ensure sparse/*.bin and sparse/0/*.bin both exist (R-Splatting + vanilla 3DGS compatible)."""
    sub0 = sparse_dir / "0"
    sub0.mkdir(parents=True, exist_ok=True)
    for fname in ("cameras.bin", "images.bin", "points3D.bin", "points3D.ply"):
        src = sparse_dir / fname
        if src.exists():
            shutil.copy2(src, sub0 / fname)


def extract_frame_number(filename: str) -> int:
    digits = "".join(ch for ch in os.path.splitext(filename)[0] if ch.isdigit())
    return int(digits) if digits else -1


def write_tsv_split(image_names: list, output_tsv: Path, test_interval: int, dataset_name: str = "bluecoral3d"):
    """Write chronological train_test_split.tsv with strictly interior evenly spaced test views."""
    ordered = sorted(image_names, key=extract_frame_number)
    offset = test_interval // 2 if len(ordered) > test_interval else 0
    lines = ["filename\tid\tsplit\tdataset"]
    n_train, n_test = 0, 0
    for idx, fname in enumerate(ordered):
        is_test = (idx % test_interval == offset) and (len(ordered) <= 10 or (0 < idx < len(ordered) - 1))
        split = "test" if is_test else "train"
        if is_test:
            n_test += 1
        else:
            n_train += 1
        lines.append(f"{fname}\t{extract_frame_number(fname)}\t{split}\t{dataset_name}")
    output_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_train, n_test


def pick_largest_sparse_model(sparse_root: Path) -> Path:
    best_dir, best_n = None, -1
    for sub in sorted(sparse_root.iterdir()):
        if sub.is_dir() and (sub / "images.bin").exists():
            imgs = rw.read_images_binary(str(sub / "images.bin"))
            if len(imgs) > best_n:
                best_n = len(imgs)
                best_dir = sub
    if best_dir is None:
        raise RuntimeError(f"No valid COLMAP sparse model found under {sparse_root}")
    return best_dir


def run_cmd(cmd: list, label: str):
    t0 = time.time()
    print(f"  -> [{label}] running...", flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-30:])
        raise RuntimeError(f"[{label}] failed (rc={proc.returncode}, {dt:.1f}s):\n{tail}")
    print(f"  -> [{label}] done in {dt:.1f}s", flush=True)


def compute_model_stats(sparse_dir: Path) -> dict:
    cams = rw.read_cameras_binary(str(sparse_dir / "cameras.bin"))
    imgs = rw.read_images_binary(str(sparse_dir / "images.bin"))
    pts = rw.read_points3D_binary(str(sparse_dir / "points3D.bin"))
    errs = np.array([float(p.error) for p in pts.values()], dtype=np.float64)
    tracks = np.array([len(p.image_ids) for p in pts.values()], dtype=np.int32)
    sizes = sorted({(c.width, c.height) for c in cams.values()})
    return {
        "n_cams": len(cams),
        "n_imgs": len(imgs),
        "n_pts": len(pts),
        "sizes": sizes,
        "reproj_mean": float(errs.mean()) if len(errs) else -1.0,
        "reproj_med": float(np.median(errs)) if len(errs) else -1.0,
        "reproj_gt2_pct": float((errs > 2.0).mean() * 100.0) if len(errs) else -1.0,
        "track_mean": float(tracks.mean()) if len(tracks) else -1.0,
    }


def process_video_scene(
    scene_name: str,
    spec: dict,
    out_root: Path,
    ffmpeg_bin: str,
    colmap_bin: str,
    single_camera: int = 0,
    max_features: int = 4096,
    target_frames_override: int = None,
    jpeg_quality: int = 96,
    skip_existing: bool = False,
) -> dict:
    out_dir = out_root / scene_name
    if skip_existing and (out_dir / "sparse" / "cameras.bin").exists() and (out_dir / "train_test_split.tsv").exists():
        print(f"[{scene_name}] Skipping (already prepared at {out_dir})", flush=True)
        return compute_model_stats(out_dir / "sparse")

    src_video = REPO_ROOT / spec["source"]
    if not src_video.exists():
        raise FileNotFoundError(f"Missing video source for {scene_name}: {src_video}")

    print("=" * 75, flush=True)
    print(f"[{scene_name}] {spec['description']}", flush=True)
    print(f"  source: {src_video}", flush=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    dist_dir = out_dir / "distorted"
    raw_cand_dir = dist_dir / "_raw_candidates"
    input_dir = dist_dir / "input"
    dist_sparse_root = dist_dir / "sparse"
    images_dir = out_dir / "images"
    sparse_dir = out_dir / "sparse"
    enhance_dir = out_dir / "enhance"
    for d in (raw_cand_dir, input_dir, dist_sparse_root, images_dir, sparse_dir, enhance_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract candidate frames from full video & select sharpest per chronological bin
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_video),
            "-vf",
            f"fps={spec['extract_fps']}",
            "-qscale:v",
            "1",
            "-qmin",
            "1",
            str(raw_cand_dir / "%05d.jpg"),
        ],
        f"{scene_name}:ffmpeg-extract",
    )
    candidates = sorted(raw_cand_dir.glob("*.jpg"))
    target_n = target_frames_override if target_frames_override else spec["target_frames"]
    selected = select_sharp_frames(candidates, target_frames=target_n)
    print(
        f"  -> Selected {len(selected)}/{len(candidates)} sharpest frames "
        f"(med lapVar={np.median([s for _, s in selected]):.1f})",
        flush=True,
    )
    for idx, (src_fp, _) in enumerate(selected, start=1):
        shutil.move(str(src_fp), str(input_dir / f"{idx:04d}.jpg"))
    shutil.rmtree(raw_cand_dir, ignore_errors=True)

    # 2. COLMAP SfM with per-frame OPENCV (absorbs EIS/warp) + final tight global BA
    db_path = dist_dir / "database.db"
    run_cmd(
        [
            colmap_bin,
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(input_dir),
            "--ImageReader.single_camera",
            str(single_camera),
            "--ImageReader.camera_model",
            "OPENCV",
            "--SiftExtraction.use_gpu",
            "1",
            "--SiftExtraction.max_num_features",
            str(max_features),
        ],
        f"{scene_name}:colmap-sift",
    )
    run_cmd(
        [
            colmap_bin,
            "exhaustive_matcher",
            "--database_path",
            str(db_path),
            "--SiftMatching.use_gpu",
            "1",
        ],
        f"{scene_name}:colmap-match",
    )
    run_cmd(
        [
            colmap_bin,
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(input_dir),
            "--output_path",
            str(dist_sparse_root),
            "--Mapper.ba_global_images_ratio",
            "1.25",
            "--Mapper.ba_global_points_ratio",
            "1.25",
            "--Mapper.ba_global_max_num_iterations",
            "25",
            "--Mapper.ba_global_max_refinements",
            "2",
            "--Mapper.ba_global_function_tolerance",
            "0.0001",
            "--Mapper.filter_max_reproj_error",
            "3.0",
        ],
        f"{scene_name}:colmap-mapper",
    )

    best_model = pick_largest_sparse_model(dist_sparse_root)
    ba_model = dist_sparse_root / "0_ba"
    ba_model.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            colmap_bin,
            "bundle_adjuster",
            "--input_path",
            str(best_model),
            "--output_path",
            str(ba_model),
            "--BundleAdjustment.max_num_iterations",
            "100",
            "--BundleAdjustment.function_tolerance",
            "0.000001",
        ],
        f"{scene_name}:colmap-final-ba",
    )

    # 3. Exact bicubic undistortion onto uniform multiple-of-16 centered PINHOLE canvas
    dist_cams = rw.read_cameras_binary(str(ba_model / "cameras.bin"))
    dist_imgs = rw.read_images_binary(str(ba_model / "images.bin"))
    dist_pts = rw.read_points3D_binary(str(ba_model / "points3D.bin"))

    out_w, out_h = spec["out_size"]
    pin_cams = {
        cid: find_valid_pinhole_camera(cam, out_w=out_w, out_h=out_h)
        for cid, cam in dist_cams.items()
    }
    scales = [pin_cams[cid].params[0] / dist_cams[cid].params[0] for cid in dist_cams]
    print(
        f"  -> Bicubic undistorting {len(dist_imgs)} registered views to {out_w}x{out_h} "
        f"(scale range [{min(scales):.3f}, {max(scales):.3f}])...",
        flush=True,
    )

    t0 = time.time()
    pin_imgs = {}
    lap_vars = []
    for img_id, im in dist_imgs.items():
        dcam = dist_cams[im.camera_id]
        pcam = pin_cams[im.camera_id]
        raw_np = np.asarray(Image.open(input_dir / im.name).convert("RGB"))
        und_np = undistort_image_bicubic(raw_np, dcam, pcam)
        out_fp = images_dir / im.name
        Image.fromarray(und_np).save(out_fp, "JPEG", quality=jpeg_quality, subsampling=0)
        if len(lap_vars) < 20:
            lap_vars.append(laplacian_variance(out_fp))

        # Transform 2D keypoints identically into undistorted PINHOLE pixel coordinates
        if len(im.xys) > 0:
            xyn = undistort_points_opencv(im.xys, dcam)
            fx_u, fy_u, cx_u, cy_u = pcam.params
            und_xys = np.column_stack([fx_u * xyn[:, 0] + cx_u, fy_u * xyn[:, 1] + cy_u])
        else:
            und_xys = im.xys
        pin_imgs[img_id] = rw.Image(
            id=im.id,
            qvec=im.qvec,
            tvec=im.tvec,
            camera_id=im.camera_id,
            name=im.name,
            xys=und_xys,
            point3D_ids=im.point3D_ids,
        )
    print(
        f"  -> Undistorted {len(pin_imgs)} images in {time.time() - t0:.1f}s "
        f"(sample med lapVar={np.median(lap_vars):.1f})",
        flush=True,
    )

    # 4. Write sparse/ (+ sparse/0/ mirror), points3D.ply, and verified train_test_split.tsv
    rw.write_cameras_binary(pin_cams, str(sparse_dir / "cameras.bin"))
    rw.write_images_binary(pin_imgs, str(sparse_dir / "images.bin"))
    rw.write_points3D_binary(dist_pts, str(sparse_dir / "points3D.bin"))
    write_points3d_ply(dist_pts, sparse_dir / "points3D.ply")
    mirror_sparse_dir(sparse_dir)

    reg_names = [im.name for im in pin_imgs.values()]
    n_tr, n_te = write_tsv_split(
        reg_names, out_dir / "train_test_split.tsv", test_interval=spec["test_interval"]
    )
    stats = compute_model_stats(sparse_dir)
    stats.update({"n_train": n_tr, "n_test": n_te, "n_input": len(selected), "n_enhance": 0})
    print(
        f"  [DONE {scene_name}] reg={stats['n_imgs']}/{len(selected)} train={n_tr} test={n_te} "
        f"pts={stats['n_pts']:,} reproj={stats['reproj_mean']:.3f}px (med={stats['reproj_med']:.3f}px, "
        f">2px={stats['reproj_gt2_pct']:.1f}%) track={stats['track_mean']:.2f}",
        flush=True,
    )
    return stats


def process_existing_colmap_scene(
    scene_name: str,
    spec: dict,
    out_root: Path,
    jpeg_quality: int = 96,
    skip_existing: bool = False,
) -> dict:
    """Cleanly organize existing high-accuracy sparse scenes (Scene5 KWAJ_1024 & Scene6 DeepSea)."""
    out_dir = out_root / scene_name
    if skip_existing and (out_dir / "sparse" / "cameras.bin").exists() and (out_dir / "train_test_split.tsv").exists():
        print(f"[{scene_name}] Skipping (already prepared at {out_dir})", flush=True)
        return compute_model_stats(out_dir / "sparse")

    src_dir = REPO_ROOT / spec["source"]
    src_sparse = src_dir / "sparse"
    src_imgs_dir = src_dir / spec["images_subdir"]
    if not src_sparse.is_dir() or not src_imgs_dir.is_dir():
        raise FileNotFoundError(f"Missing source sparse/images for {scene_name} under {src_dir}")

    print("=" * 75, flush=True)
    print(f"[{scene_name}] {spec['description']}", flush=True)
    print(f"  source: {src_dir}", flush=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    images_dir = out_dir / "images"
    sparse_dir = out_dir / "sparse"
    enhance_dir = out_dir / "enhance"
    for d in (images_dir, sparse_dir, enhance_dir):
        d.mkdir(parents=True, exist_ok=True)

    cams = rw.read_cameras_binary(str(src_sparse / "cameras.bin"))
    imgs = rw.read_images_binary(str(src_sparse / "images.bin"))
    pts = rw.read_points3D_binary(str(src_sparse / "points3D.bin"))

    # Copy only registered views and verify exact size match with cameras.bin
    copied = 0
    for im in imgs.values():
        src_fp = src_imgs_dir / im.name
        if not src_fp.exists():
            raise FileNotFoundError(f"Registered image missing on disk: {src_fp}")
        with Image.open(src_fp) as pil:
            w, h = pil.size
        c = cams[im.camera_id]
        if (w, h) != (c.width, c.height):
            raise ValueError(f"{scene_name}/{im.name} size {(w,h)} != camera {(c.width,c.height)}")
        shutil.copy2(src_fp, images_dir / im.name)
        copied += 1

    rw.write_cameras_binary(cams, str(sparse_dir / "cameras.bin"))
    rw.write_images_binary(imgs, str(sparse_dir / "images.bin"))
    rw.write_points3D_binary(pts, str(sparse_dir / "points3D.bin"))
    write_points3d_ply(pts, sparse_dir / "points3D.ply")
    mirror_sparse_dir(sparse_dir)

    # Undistort any distorted enhance folders (e.g. DeepSea enhance1/enhance2 1280x720 -> 1317x738)
    n_enh_dirs = 0
    dist_cam_bin = src_dir / "distorted" / "sparse" / "0" / "cameras.bin"
    if spec.get("undistort_enhance") and dist_cam_bin.exists():
        dist_cams = rw.read_cameras_binary(str(dist_cam_bin))
        for enh_name in spec["undistort_enhance"]:
            src_enh = src_dir / enh_name
            if not src_enh.is_dir():
                continue
            dst_enh = enhance_dir / enh_name
            dst_enh.mkdir(parents=True, exist_ok=True)
            for im in imgs.values():
                cand = src_enh / im.name
                if not cand.exists():
                    raise FileNotFoundError(f"Missing enhance frame {cand}")
                raw_np = np.asarray(Image.open(cand).convert("RGB"))
                dcam = dist_cams[im.camera_id]
                pcam = cams[im.camera_id]
                if (raw_np.shape[1], raw_np.shape[0]) == (pcam.width, pcam.height):
                    shutil.copy2(cand, dst_enh / im.name)
                else:
                    und_np = undistort_image_bicubic(raw_np, dcam, pcam)
                    Image.fromarray(und_np).save(dst_enh / im.name, "JPEG", quality=jpeg_quality, subsampling=0)
            n_enh_dirs += 1
            print(f"  -> Undistorted & aligned enhance/{enh_name} ({copied} frames)", flush=True)

    reg_names = [im.name for im in imgs.values()]
    n_tr, n_te = write_tsv_split(
        reg_names, out_dir / "train_test_split.tsv", test_interval=spec["test_interval"]
    )
    stats = compute_model_stats(sparse_dir)
    stats.update({"n_train": n_tr, "n_test": n_te, "n_input": copied, "n_enhance": n_enh_dirs})
    print(
        f"  [DONE {scene_name}] reg={stats['n_imgs']} train={n_tr} test={n_te} "
        f"pts={stats['n_pts']:,} reproj={stats['reproj_mean']:.3f}px (med={stats['reproj_med']:.3f}px) "
        f"enhance_dirs={n_enh_dirs}",
        flush=True,
    )
    return stats


def write_dataset_readme(out_root: Path, all_stats: dict):
    lines = [
        "# BlueCoral3D (Cleaned & Standardized)",
        "",
        "Generated by `data_utils/prepare_bluecoral3d.py`. Original legacy folders under `data/` are preserved untouched.",
        "",
        "| Scene | Legacy Source | Resolution | Views (Train/Test) | COLMAP Cams | 3D Points | Mean / Med Reproj Error | >2px % | Enhance Dirs |",
        "|---|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for sname in ("Scene1", "Scene2", "Scene3", "Scene4", "Scene5", "Scene6"):
        spec = SCENE_SPECS[sname]
        st = all_stats.get(sname)
        if not st:
            continue
        sz = f"{st['sizes'][0][0]}x{st['sizes'][0][1]}" if st.get("sizes") else "-"
        lines.append(
            f"| **{sname}** | `{spec['legacy_dir']}` | `{sz}` | "
            f"{st['n_imgs']} ({st.get('n_train', '-')}/{st.get('n_test', '-')}) | "
            f"{st['n_cams']} | {st['n_pts']:,} | "
            f"{st['reproj_mean']:.3f}px / {st['reproj_med']:.3f}px | "
            f"{st['reproj_gt2_pct']:.1f}% | {st.get('n_enhance', 0)} |"
        )
    lines += [
        "",
        "## Notes",
        "- Scenes 1–4 use sharpness-binned frames across each full `Original*.mp4`, per-frame `OPENCV` COLMAP + final global BA, and GPU/CPU bicubic undistortion onto a uniform multiple-of-16 centered `PINHOLE` canvas (`1888x1056`, zero black borders).",
        "- Run offline UIR restoration models directly on `data/BlueCoral3D/Scene*/images/` and save each method's output into `data/BlueCoral3D/Scene*/enhance/<method>/`.",
        "- Both `sparse/*.bin` (R-Splatting) and `sparse/0/*.bin` (vanilla 3DGS / baselines) are populated.",
        "",
        "## Example Training Command",
        "```bash",
        "python train.py --source_path data/BlueCoral3D/Scene1 --scene_name BlueCoral3D_Scene1 \\",
        "  --model_path outputs/BlueCoral3D/Scene1 --resolution 1 --iterations 30000 --image_buffer_size 10 --eval",
        "```",
    ]
    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser("Prepare standardized BlueCoral3D dataset (Scene1..Scene6)")
    parser.add_argument("--output_root", type=str, default=str(REPO_ROOT / "data" / "BlueCoral3D"))
    parser.add_argument("--scenes", nargs="+", default=list(SCENE_SPECS.keys()), choices=list(SCENE_SPECS.keys()))
    parser.add_argument("--single_camera", type=int, default=0, choices=[0, 1], help="0=per-frame OPENCV (default), 1=shared OPENCV")
    parser.add_argument("--max_features", type=int, default=4096)
    parser.add_argument("--target_frames", type=int, default=None, help="Override target frame count for video scenes")
    parser.add_argument("--jpeg_quality", type=int, default=96)
    parser.add_argument("--ffmpeg", type=str, default=default_ffmpeg())
    parser.add_argument("--colmap", type=str, default=default_colmap())
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    all_stats = {}

    t_start = time.time()
    for sname in args.scenes:
        spec = SCENE_SPECS[sname]
        if spec["type"] == "video":
            st = process_video_scene(
                scene_name=sname,
                spec=spec,
                out_root=out_root,
                ffmpeg_bin=args.ffmpeg,
                colmap_bin=args.colmap,
                single_camera=args.single_camera,
                max_features=args.max_features,
                target_frames_override=args.target_frames,
                jpeg_quality=args.jpeg_quality,
                skip_existing=args.skip_existing,
            )
        else:
            st = process_existing_colmap_scene(
                scene_name=sname,
                spec=spec,
                out_root=out_root,
                jpeg_quality=args.jpeg_quality,
                skip_existing=args.skip_existing,
            )
        all_stats[sname] = st

    # Populate README with stats for all prepared scenes on disk
    for sname in SCENE_SPECS:
        sp = out_root / sname / "sparse"
        if sname not in all_stats and (sp / "cameras.bin").exists():
            st = compute_model_stats(sp)
            tsv = out_root / sname / "train_test_split.tsv"
            if tsv.exists():
                rows = tsv.read_text(encoding="utf-8").splitlines()[1:]
                st["n_train"] = sum(1 for r in rows if "\ttrain\t" in r)
                st["n_test"] = sum(1 for r in rows if "\ttest\t" in r)
            enh = out_root / sname / "enhance"
            st["n_enhance"] = len([d for d in enh.iterdir() if d.is_dir()]) if enh.is_dir() else 0
            all_stats[sname] = st

    write_dataset_readme(out_root, all_stats)
    print("=" * 75, flush=True)
    print(f"All requested scenes finished in {(time.time() - t_start)/60.0:.1f} min -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
