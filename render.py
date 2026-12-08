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

from argparse import ArgumentParser
import copy
import os
import time

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import GaussianModel, Scene
from scene.cameras import Camera
from utils.general_utils import generate_multi_views, safe_state, save_image
from utils.loss_utils import fast_ssim, l1_loss
from utils.tmm_metrics import compute_s_loc, compute_uciqe


@torch.no_grad()
def select_best_restored_appearance(scene: Scene, max_views: int = 8) -> int:
    """Select the restored UIR mode m in {1..M} with highest training-set restoration score (zero test leakage)."""
    if scene.num_appearances <= 1:
        return 0
    orig_by_uid = {c.view_uid: c for c in scene.getTrainCamerasByAppearance(0)}
    best_m, best_q = 1, -1e9
    for m in range(1, scene.num_appearances):
        cams_m = scene.getTrainCamerasByAppearance(m)
        if not cams_m:
            continue
        step = max(1, len(cams_m) // max_views)
        qs = []
        for c in cams_m[::step][:max_views]:
            im_t = c.original_image[:3]
            im_np = im_t.permute(1, 2, 0).cpu().numpy()
            u_val = compute_uciqe(im_np)
            raw_c = orig_by_uid.get(c.view_uid)
            s_val = compute_s_loc(im_t, raw_c.original_image[:3])["s_loc"] if raw_c is not None else 0.8
            ch_mean = im_np.mean(axis=(0, 1))
            wb_dev = float(np.std(ch_mean) / (np.mean(ch_mean) + 1e-6))
            qs.append(s_val * u_val - 0.15 * wb_dev)
        q_m = float(np.mean(qs)) if qs else -1e9
        if q_m > best_q:
            best_q, best_m = q_m, m
    return best_m


def load_reference_image(refimg_path: str) -> torch.Tensor:
    if not os.path.isfile(refimg_path):
        raise FileNotFoundError(f"Reference image not found: {refimg_path}")
    with Image.open(refimg_path) as img:
        return transforms.ToTensor()(img.convert("RGB"))


@torch.no_grad()
def compute_appearance_latent_from_train(
    scene: Scene, gaussians: GaussianModel, appearance_id: int = 0, max_views: int = 32
) -> torch.Tensor:
    """Average encoder latents over training images of one medium appearance."""
    cams = scene.getTrainCamerasByAppearance(appearance_id)
    if not cams:
        cams = scene.getTrainCameras()
    step = max(1, len(cams) // max_views)
    selected = cams[::step][:max_views]
    ref_images = [cam.original_image for cam in selected]
    gaussians.cache_appearance(ref_images=ref_images)
    return gaussians._cached_latent


@torch.no_grad()
def cache_training_appearance(
    scene: Scene, gaussians: GaussianModel, appearance_id: int = 0, max_views: int = 32
):
    """Evaluate VSNF once from training views of appearance_id (-1 = best training restored mode) and cache modulated SH."""
    if not gaussians.use_vsnf:
        gaussians.cache_appearance()
        return
    eff_id = select_best_restored_appearance(scene) if appearance_id < 0 else appearance_id
    compute_appearance_latent_from_train(scene, gaussians, appearance_id=eff_id, max_views=max_views)


def _iter_model_parameters(gaussians: GaussianModel):
    for attr in (
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_opacity",
        "_opacity_eta",
        "_scaling",
        "_rotation",
        "_embedding",
        "_uv_coord",
    ):
        t = getattr(gaussians, attr, None)
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            yield t
    for mod in (gaussians.appearance_ae, gaussians.appearance_gen, gaussians.modulator_mlp):
        if mod is not None:
            yield from mod.parameters()


def fit_appearance_latent(
    viewpoint_camera,
    gaussians: GaussianModel,
    pipeline,
    background: torch.Tensor,
    num_steps: int = 50,
    lr: float = 0.01,
    lambda_dssim: float = 0.2,
    prior_weight: float = 0.05,
    anchor_latent: torch.Tensor = None,
    half: str = "left",
):
    """Test-time appearance latent fitting (NeRF-W / WildGaussians / GS-W protocol).

    Freezes all 3D Gaussians and VSNF network weights and optimizes only the
    hyperspherical appearance latent z_test in S^{d_z-1} on the left half of
    the test view (strictly excluding the right half used for metric evaluation),
    with a light geodesic manifold prior to prevent off-manifold drift.
    """
    if not gaussians.use_vsnf:
        return None

    gt_full = viewpoint_camera.original_image.to(gaussians.device).clamp(0.0, 1.0)
    w_half = gt_full.shape[-1] // 2
    gt_fit = gt_full[:, :, :w_half] if half == "left" else gt_full

    with torch.no_grad():
        z_enc = gaussians.encode_image(gt_fit).detach().clone()
        z_anchor = anchor_latent.detach().clone() if anchor_latent is not None else z_enc

    if num_steps <= 0:
        return z_enc

    # Temporarily freeze every scene/network parameter so training .grad buffers stay untouched
    params = list(_iter_model_parameters(gaussians))
    saved_req_grad = [p.requires_grad for p in params]
    prev_eval = gaussians.eval_mode
    try:
        for p in params:
            p.requires_grad_(False)
        gaussians.set_eval(True)

        with torch.enable_grad():
            z_raw = z_enc.clone().requires_grad_(True)
            opt_z = torch.optim.Adam([z_raw], lr=lr)
            for _ in range(int(num_steps)):
                opt_z.zero_grad(set_to_none=True)
                z = F.normalize(z_raw, dim=-1, eps=1e-8)
                pred = render(viewpoint_camera, gaussians, pipeline, background, latent=z)["render"]
                pred_fit = pred[:, :, :w_half] if half == "left" else pred
                loss = (1.0 - lambda_dssim) * l1_loss(pred_fit, gt_fit) + lambda_dssim * (
                    1.0 - fast_ssim(pred_fit, gt_fit)
                )
                if prior_weight > 0.0:
                    loss = loss + prior_weight * (1.0 - (z * z_anchor).sum())
                loss.backward()
                opt_z.step()
            return F.normalize(z_raw.detach(), dim=-1, eps=1e-8)
    finally:
        for p, rg in zip(params, saved_req_grad):
            p.requires_grad_(rg)
        gaussians.set_eval(prev_eval)


@torch.no_grad()
def test_rendering_speed(views, gaussians, pipeline, background, use_cache: bool = True, num_views: int = 20):
    if not views:
        return 0.0
    test_views = [views[i % len(views)] for i in range(num_views)]

    # Preserve caller's cached appearance so speed benchmarking never clobbers downstream renders
    saved_cache = (
        gaussians._cached_shs,
        getattr(gaussians, "_cached_dc", None),
        getattr(gaussians, "_cached_shs_rest", None),
        getattr(gaussians, "_cached_bg", None),
        getattr(gaussians, "_cached_medium", None),
        gaussians._cached_latent,
    )
    try:
        # Warm-up
        _ = render(test_views[0], gaussians, pipeline, background, use_cache=use_cache)["render"]
        torch.cuda.synchronize()

        start_time = time.perf_counter()
        if use_cache:
            # Include the one-time NF evaluation cost amortized across the sequence (Fig. 4)
            gaussians.cache_appearance(ref_images=test_views[0].original_image)
            for view in test_views:
                _ = render(view, gaussians, pipeline, background, use_cache=True)["render"]
        else:
            for view in test_views:
                _ = render(
                    view,
                    gaussians,
                    pipeline,
                    background,
                    use_cache=False,
                    ref_image=view.original_image,
                )["render"]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
    finally:
        (
            gaussians._cached_shs,
            gaussians._cached_dc,
            gaussians._cached_shs_rest,
            gaussians._cached_bg,
            gaussians._cached_medium,
            gaussians._cached_latent,
        ) = saved_cache
    avg_s = elapsed / len(test_views)
    mode = "cached" if use_cache else "per-view NF"
    print(f"Rendering speed ({mode}, {len(test_views)} views): {avg_s * 1000:.2f} ms/view ({1.0 / max(avg_s, 1e-9):.1f} FPS)")
    return avg_s


@torch.no_grad()
def render_set(
    model_path,
    name,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
    subdir_suffix: str = "",
    fit_test_appearance: bool = False,
    tto_steps: int = 50,
    tto_lr: float = 0.01,
    anchor_latent: torch.Tensor = None,
    save_depth: bool = False,
):
    folder_name = f"ours_{iteration}{subdir_suffix}"
    render_path = os.path.join(model_path, name, folder_name, "renders")
    gts_path = os.path.join(model_path, name, folder_name, "gt")
    depths_path = os.path.join(model_path, name, folder_name, "depths")
    os.makedirs(render_path, exist_ok=True)
    os.makedirs(gts_path, exist_ok=True)
    if save_depth:
        os.makedirs(depths_path, exist_ok=True)
    depth_scale = getattr(gaussians, "scene_depth_scale", 0.0) or max(
        float(gaussians.spatial_lr_scale), 1.0
    )

    for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}{subdir_suffix}")):
        if fit_test_appearance and gaussians.use_vsnf:
            z_view = fit_appearance_latent(
                view,
                gaussians,
                pipeline,
                background,
                num_steps=tto_steps,
                lr=tto_lr,
                anchor_latent=anchor_latent,
                half="left",
            )
            out_pkg = render(
                view, gaussians, pipeline, background, latent=z_view, return_depth=save_depth
            )
        else:
            out_pkg = render(
                view, gaussians, pipeline, background, use_cache=True, return_depth=save_depth
            )
        rendering = torch.clamp(out_pkg["render"], 0.0, 1.0)
        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{idx:05d}.png"))
        if save_depth and out_pkg.get("depth") is not None:
            depth_np = (
                (out_pkg["depth"].squeeze(0) * (3.0 * depth_scale))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            np.save(os.path.join(depths_path, f"{idx:05d}.npy"), depth_np)
        gt = view.original_image[:3, :, :]
        torchvision.utils.save_image(gt, os.path.join(gts_path, f"{idx:05d}.png"))


@torch.no_grad()
def render_epi_from_first_train_view(
    scene,
    gaussians,
    pipeline,
    background,
    output_folder="epi",
    num_views=60,
    shift_range=0.5,
    direction="x",
):
    """Render horizontally translated views and stack their middle row into an EPI."""
    os.makedirs(output_folder, exist_ok=True)
    base_cam = scene.getTrainCamerasByAppearance(0)[0]
    shift_axis = {"x": 0, "y": 1, "z": 2}[direction]
    shifts = torch.linspace(-shift_range, shift_range, steps=num_views)

    epi_rows = []
    for i, shift in enumerate(shifts):
        T_new = base_cam.T.copy()
        T_new[shift_axis] += shift.item()
        cam = Camera(
            colmap_id=10000 + i,
            R=base_cam.R,
            T=T_new,
            FoVx=base_cam.FoVx,
            FoVy=base_cam.FoVy,
            image=base_cam.original_image,
            gt_alpha_mask=None,
            image_name=f"epi_{i:04d}",
            uid=i,
            trans=base_cam.trans,
            scale=base_cam.scale,
            data_device=str(base_cam.data_device),
            intrinsic_matrix=base_cam.intrinsic_matrix,
        )
        rendering = torch.clamp(
            render(cam, gaussians, pipeline, background, use_cache=True)["render"], 0.0, 1.0
        )
        row = rendering.shape[1] // 2
        epi_rows.append(rendering[:, row, :].permute(1, 0).cpu().numpy())

    epi_img = np.stack(epi_rows, axis=0)
    plt.figure(figsize=(12, 5))
    plt.imshow(epi_img)
    plt.axis("off")
    plt.tight_layout()
    epi_img_path = os.path.join(output_folder, "epi_middle_row.png")
    plt.savefig(epi_img_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"[EPI] Saved middle-row EPI image to: {epi_img_path}")


@torch.no_grad()
def render_multiview_video(model_path, train_views, gaussians, pipeline, background, length_view: int = 50):
    if len(train_views) < 2:
        print("Not enough training views for multi-view video.")
        return
    step = max(1, len(train_views) // 4)
    key_views = train_views[::step][:4]
    ref_view = copy.deepcopy(key_views[0])
    generated_views = generate_multi_views(key_views, ref_view, length=length_view)

    render_path = os.path.join(model_path, "demos", "multiview_video")
    os.makedirs(render_path, exist_ok=True)
    video_path = os.path.join(render_path, "multiview.mp4")

    writer = imageio.get_writer(video_path, mode="I", fps=30, codec="libx264", quality=10.0)
    for idx, view in enumerate(tqdm(generated_views, desc="Rendering video")):
        rendering = torch.clamp(
            render(view, gaussians, pipeline, background, use_cache=True)["render"], 0.0, 1.0
        )
        img_np = save_image(rendering, os.path.join(render_path, f"{idx:05d}.png"))
        writer.append_data(img_np)
    writer.close()
    print(f"[Video] Saved multi-view video to: {video_path}")


@torch.no_grad()
def render_sets(args, dataset: ModelParams, iteration: int, pipeline: PipelineParams):
    gaussians = GaussianModel(dataset.sh_degree, args)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=iteration,
        shuffle=False,
        reading_dir=dataset.images,
        enhanced_dir=dataset.enhanced_dir,
        max_enhanced=dataset.max_enhanced,
    )

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=gaussians.device)
    gaussians.set_eval(True)

    # Select appearance modulator ONCE and cache it for multi-view / train / novel-appearance renders
    explicit_appearance = bool(args.refimg_path or args.sample_appearance or args.use_ran_var)
    if args.refimg_path:
        ref_img = load_reference_image(args.refimg_path)
        gaussians.cache_appearance(ref_images=ref_img)
    elif args.sample_appearance or args.use_ran_var:
        seed = args.seed if args.seed else int(time.time())
        print(f"Sampling medium appearance from generator (seed={seed})")
        gaussians.cache_appearance(sample_noise_seed=seed)
    else:
        cache_training_appearance(scene, gaussians, appearance_id=args.appearance_id)

    if args.compute_sh_diversity and gaussians.use_vsnf:
        latents = [
            compute_appearance_latent_from_train(scene, gaussians, appearance_id=m)
            for m in range(scene.num_appearances)
        ]
        d_sh = gaussians.compute_sh_diversity(latents)
        print(f"SH Diversity D_SH (M={scene.num_appearances - 1}): {d_sh:.4f}")
        # Restore requested appearance in cache
        if not explicit_appearance:
            cache_training_appearance(scene, gaussians, appearance_id=args.appearance_id)

    if args.test_speed:
        ori_train = scene.getTrainCamerasByAppearance(0) or scene.getTrainCameras()
        test_rendering_speed(ori_train, gaussians, pipeline, background, use_cache=True)
        if gaussians.use_vsnf:
            test_rendering_speed(ori_train, gaussians, pipeline, background, use_cache=False)

    if not args.skip_test and scene.getTestCameras():
        fit_test = (not explicit_appearance) and bool(args.test_fit) and (args.appearance_id == 0)
        render_set(
            dataset.model_path,
            "test",
            scene.loaded_iter,
            scene.getTestCameras(),
            gaussians,
            pipeline,
            background,
            fit_test_appearance=fit_test,
            tto_steps=args.tto_steps,
            tto_lr=args.tto_lr,
            anchor_latent=gaussians._cached_latent,
            save_depth=args.save_depth,
        )

    if not args.skip_train:
        train_cams = scene.getTrainCamerasByAppearance(args.appearance_id) or scene.getTrainCameras()
        render_set(
            dataset.model_path,
            "train",
            scene.loaded_iter,
            train_cams,
            gaussians,
            pipeline,
            background,
            save_depth=args.save_depth,
        )

    if args.render_all_appearances and scene.getTestCameras():
        for m in range(scene.num_appearances):
            cache_training_appearance(scene, gaussians, appearance_id=m)
            render_set(
                dataset.model_path,
                "test",
                scene.loaded_iter,
                scene.getTestCameras(),
                gaussians,
                pipeline,
                background,
                subdir_suffix=f"_app{m}",
                save_depth=args.save_depth,
            )

    if args.render_epi:
        render_epi_from_first_train_view(
            scene,
            gaussians,
            pipeline,
            background,
            output_folder=os.path.join(dataset.model_path, "epi"),
            num_views=60,
            shift_range=0.5,
        )

    if args.render_multiview_video:
        render_multiview_video(
            dataset.model_path,
            scene.getTrainCamerasByAppearance(0),
            gaussians,
            pipeline,
            background,
        )

    gaussians.clear_cache()
    gaussians.set_eval(False)


if __name__ == "__main__":
    parser = ArgumentParser(description="R-Splatting rendering script")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", default=0, type=int, help="Random seed (0 = current timestamp)")
    parser.add_argument("--appearance_id", default=0, type=int, help="Training appearance index (0 = original)")
    parser.add_argument("--refimg_path", type=str, default="", help="Reference image path for appearance code")
    parser.add_argument("--sample_appearance", action="store_true", help="Sample appearance from generator")
    parser.add_argument("--use_ran_var", action="store_true", help="Alias for --sample_appearance")
    parser.add_argument("--render_all_appearances", action="store_true", help="Render test views for all M+1 appearances")
    parser.add_argument("--compute_sh_diversity", action="store_true", help="Compute SH diversity D_SH across M+1 appearances")
    parser.add_argument("--test_speed", action="store_true", help="Benchmark cached vs uncached rendering speed")
    parser.add_argument("--render_epi", action="store_true", help="Render linear camera translation EPI")
    parser.add_argument("--render_multiview_video", action="store_true", default=False)
    parser.add_argument(
        "--test_fit",
        action="store_true",
        default=False,
        help="Optional: fit test-view latent on left half (default uses cached training-set average appearance)",
    )
    parser.add_argument("--tto_steps", default=50, type=int, help="Steps for left-half test-time latent fitting")
    parser.add_argument("--tto_lr", default=0.01, type=float, help="Learning rate for test-time latent fitting")
    parser.add_argument("--save_depth", action="store_true", help="Save float32 expected depth maps (.npy)")

    args = get_combined_args(parser)
    print("Rendering " + args.model_path)
    safe_state(args.quiet)
    render_sets(args, model.extract(args), args.iteration, pipeline.extract(args))
