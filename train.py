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

from argparse import ArgumentParser, Namespace
import logging
import os
import pickle
from random import choice, randint, random
import sys
import time
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import FASTGS_RASTERIZER_AVAILABLE, network_gui, render
from metrics import evaluate as evaluate_metrics
from render import (
    cache_training_appearance,
    fit_appearance_latent,
    render_set,
    test_rendering_speed,
)
from scene import GaussianModel, Scene
from utils.fast_utils import (
    compute_gaussian_score_fastgs,
    resolve_fastgs_schedule,
    sampling_cameras,
)
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import fast_ssim, l1_loss

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def _list_image_files(folder: str):
    if not folder or not os.path.isdir(folder):
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in exts
    ]


def _load_image_tensor(path: str, size: int = 256) -> torch.Tensor:
    with Image.open(path) as img:
        img_rgb = img.convert("RGB").resize((size, size))
        return transforms.ToTensor()(img_rgb)


def training(dataset, opt, pipe, testing_iterations, saving_iterations, debug_from, args):
    saving_iterations = sorted(set(list(saving_iterations) + [opt.iterations]))
    os.makedirs(dataset.model_path, exist_ok=True)
    log_dir = os.path.join(dataset.model_path, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(
        log_dir,
        f"({time.strftime('%Y-%m-%d_%H-%M-%S')})_Iteration({opt.iterations})_({args.scene_name}).log",
    )
    logging.basicConfig(
        filename=log_file_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.info(f"Experiment Configuration: {args}")

    with open(os.path.join(args.model_path, "cfg_arg.pkl"), "wb") as f:
        pickle.dump(args, f)

    schedule = resolve_fastgs_schedule(opt)
    use_fastgs = bool(dataset.use_fastgs) and FASTGS_RASTERIZER_AVAILABLE
    final_prune_set = set(schedule["final_prune_iters"]) if use_fastgs else set()
    logging.info(
        f"Resolved schedule (fastgs={use_fastgs}, mult={dataset.mult}, scale={schedule['scale']:.3f}): "
        f"densify=[{opt.densify_from_iter}, {opt.densify_until_iter}) every {opt.densification_interval}, "
        f"sh_up={opt.sh_up_interval}, pgso_warmup={opt.pgso_warmup_iter}, "
        f"pos_lr_max={opt.position_lr_max_steps}, final_prunes={list(schedule['final_prune_iters'])}, "
        f"opt_phases=({schedule['opt_phase1_end']}/{schedule['opt_phase2_end']}, "
        f"strides={schedule['opt_sh_stride_1']}/{schedule['opt_stride_2']}/{schedule['opt_stride_3']})"
    )
    print(
        f"[Schedule] fastgs={use_fastgs} mult={dataset.mult} iters={opt.iterations} "
        f"densify=[{opt.densify_from_iter},{opt.densify_until_iter})/{opt.densification_interval} "
        f"final_prunes={list(schedule['final_prune_iters'])}"
    )

    tb_writer = prepare_output_and_logger(args)
    wandb_run = None
    if args.use_wandb:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.scene_name, config=vars(args))

    gaussians = GaussianModel(dataset.sh_degree, args)
    scene = Scene(
        dataset,
        gaussians,
        shuffle=True,
        reading_dir=dataset.images,
        enhanced_dir=dataset.enhanced_dir,
        max_enhanced=dataset.max_enhanced,
    )
    gaussians.init_latent_queue(scene.num_appearances)
    gaussians.training_setup(opt)

    other_scene_files = _list_image_files(dataset.other_scene_dir)
    if other_scene_files:
        logging.info(f"Loaded {len(other_scene_files)} external-scene images for contrastive negatives.")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=gaussians.device)

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    orig_cams = scene.getTrainCamerasByAppearance(0)
    enh_cams = [c for c in scene.getTrainCameras() if getattr(c, "appearance_id", 0) > 0]
    orig_stack = None
    enh_stack = None
    use_balanced_sampling = bool(orig_cams and enh_cams and opt.orig_sample_prob > 0.0)
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0
    first_iter = 1
    progress_bar = tqdm(range(0, opt.iterations), desc="Training progress")
    len_epoch = max(1, len(scene.getTrainCameras()))
    record_loss = []
    epoch_loss = 0.0

    logging.info("Start training...")

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                (
                    custom_cam,
                    do_training,
                    pipe.convert_SHs_python,
                    pipe.compute_cov3D_python,
                    keep_alive,
                    scaling_modifier,
                ) = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(
                        custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifier, use_cache=True
                    )["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, 0.0, 1.0) * 255)
                        .byte()
                        .permute(1, 2, 0)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if iteration % opt.sh_up_interval == 0:
            gaussians.oneupSHdegree()

        if use_balanced_sampling:
            if random() < opt.orig_sample_prob:
                if not orig_stack:
                    orig_stack = orig_cams.copy()
                viewpoint_cam = orig_stack.pop(randint(0, len(orig_stack) - 1))
            else:
                if not enh_stack:
                    enh_stack = enh_cams.copy()
                viewpoint_cam = enh_stack.pop(randint(0, len(enh_stack) - 1))
        else:
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3,), device=gaussians.device) if opt.random_background else background
        other_img = (
            _load_image_tensor(choice(other_scene_files), size=dataset.encoder_input_size)
            if other_scene_files
            else None
        )

        # PGSO: short warm-up, active stochastic phase, then expectation-preserving noise annealing over final 15%
        pgso_active = gaussians.use_pgso and (iteration > opt.pgso_warmup_iter)
        anneal_start = int(0.85 * opt.iterations)
        if not pgso_active:
            noise_scale = 0.0
        elif iteration <= anneal_start:
            noise_scale = 1.0
        else:
            noise_scale = max(0.0, (opt.iterations - iteration) / max(1, opt.iterations - anneal_start))

        gt_image = viewpoint_cam.original_image.to(gaussians.device, non_blocking=True)
        dvar_active = (opt.lambda_dvar > 0.0) and (iteration > opt.pgso_warmup_iter) and (iteration % 2 == 0)
        enh_geo_scale = float(getattr(opt, "enh_geo_grad_scale", 1.0))
        geo_grad_scale = (
            enh_geo_scale
            if (iteration > opt.pgso_warmup_iter and getattr(viewpoint_cam, "appearance_id", 0) > 0)
            else 1.0
        )
        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            bg,
            use_noise=pgso_active and (noise_scale > 0.0),
            noise_scale=noise_scale,
            track_pgso_grad=gaussians.use_pgso,
            other_scene_img=other_img,
            gt_image=gt_image,
            bg_grad=(iteration <= 1000) or (iteration % 4 == 0),
            return_depth_var=dvar_active,
            geo_grad_scale=geo_grad_scale,
        )
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]
        contra_loss = render_pkg["contra_loss"]
        depth_var = render_pkg["depth_var"]

        Ll1 = l1_loss(image, gt_image)
        rec_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - fast_ssim(image, gt_image))

        cal_loss = (
            gaussians.compute_pgso_calibration_loss(visibility_filter)
            if pgso_active
            else rec_loss.new_zeros(())
        )
        total_loss = rec_loss + cal_loss
        if depth_var is not None and opt.lambda_dvar > 0.0:
            total_loss = total_loss + opt.lambda_dvar * depth_var.mean()
        if contra_loss is not None:
            total_loss = total_loss + opt.lambda_contra * contra_loss

        psnr_val = psnr(image, gt_image).mean().double()
        total_loss.backward()

        # Update per-Gaussian footprint-normalized post-sigmoid opacity-gradient conflict EMA
        gaussians.update_pgso_conflict_stats(visibility_filter, radii=radii)

        iter_end.record()
        epoch_loss += rec_loss.item()
        if iteration % len_epoch == 0:
            avg_epoch_loss = epoch_loss / len_epoch
            sigma_m = gaussians.get_opacity_sigma().mean().item() if gaussians.use_pgso else 0.0
            omega_m = gaussians.get_reliability_gate().mean().item() if gaussians.use_pgso else 1.0
            logging.info(
                f"Iter {iteration}/{opt.iterations}, RecLoss: {avg_epoch_loss:.5f}, "
                f"Points: {gaussians.get_xyz.shape[0]}, mean_sigma: {sigma_m:.3f}, mean_omega: {omega_m:.3f}"
            )
            record_loss.append(avg_epoch_loss)
            epoch_loss = 0.0

        with torch.no_grad():
            ema_loss_for_log = 0.4 * rec_loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_val.item() + 0.6 * ema_psnr_for_log
            total_point = gaussians.get_xyz.shape[0]

            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "Loss": f"{ema_loss_for_log:.5f}",
                        "PSNR": f"{ema_psnr_for_log:.2f}",
                        "Pts": f"{total_point}",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if wandb_run is not None and iteration % 100 == 0:
                log_dict = {
                    "loss/rec": rec_loss.item(),
                    "loss/cal": cal_loss.item(),
                    "loss/total": total_loss.item(),
                    "train/psnr": psnr_val.item(),
                    "scene/points": total_point,
                    "pgso/mean_sigma": gaussians.get_opacity_sigma().mean().item(),
                    "pgso/mean_omega": gaussians.get_reliability_gate().mean().item(),
                }
                if contra_loss is not None:
                    log_dict["loss/contra"] = contra_loss.item()
                wandb_run.log(log_dict, step=iteration)

            # Log and evaluate
            training_report(
                tb_writer,
                iteration,
                Ll1,
                rec_loss,
                cal_loss,
                contra_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                pipe,
                background,
            )

            if iteration in saving_iterations:
                logging.info(f"[ITER {iteration}] Saving Gaussians")
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # Densification & pruning
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    if use_fastgs:
                        if use_balanced_sampling:
                            score_orig_p = float(getattr(opt, "fastgs_orig_score_prob", opt.orig_sample_prob))
                            n_orig_s = max(1, int(round(opt.fastgs_num_score_views * score_orig_p)))
                            camlist = sampling_cameras(orig_cams, num_cams=n_orig_s) + sampling_cameras(
                                enh_cams, num_cams=max(0, opt.fastgs_num_score_views - n_orig_s)
                            )
                        else:
                            camlist = sampling_cameras(
                                scene.getTrainCameras(), num_cams=opt.fastgs_num_score_views
                            )
                        importance_score, pruning_score = compute_gaussian_score_fastgs(
                            camlist, gaussians, pipe, bg, opt, DENSIFY=True
                        )
                        gaussians.densify_and_prune_fastgs(
                            max_screen_size=size_threshold,
                            min_opacity=opt.opacity_threshold,
                            extent=scene.cameras_extent,
                            args=opt,
                            importance_score=importance_score,
                            pruning_score=pruning_score,
                        )
                        if iteration > opt.opacity_reset_interval and scene.train_near_frustums:
                            gaussians.prune_near_camera_floaters(scene.train_near_frustums)
                    else:
                        gaussians.densify_and_prune(
                            opt.densify_grad_threshold,
                            opt.opacity_threshold,
                            scene.cameras_extent,
                            size_threshold,
                        )

                if opt.use_por and (
                    iteration % opt.opacity_reset_interval == 0
                    or (dataset.white_background and iteration == opt.densify_from_iter)
                ):
                    gaussians.reset_opacity()

            # FastGS post-densification multi-view consistent pruning (VCP) on scaled schedule
            if iteration in final_prune_set:
                if use_balanced_sampling:
                    score_orig_p = float(getattr(opt, "fastgs_orig_score_prob", opt.orig_sample_prob))
                    n_orig_s = max(1, int(round(opt.fastgs_num_score_views * score_orig_p)))
                    camlist = sampling_cameras(orig_cams, num_cams=n_orig_s) + sampling_cameras(
                        enh_cams, num_cams=max(0, opt.fastgs_num_score_views - n_orig_s)
                    )
                else:
                    camlist = sampling_cameras(
                        scene.getTrainCameras(), num_cams=opt.fastgs_num_score_views
                    )
                _, pruning_score = compute_gaussian_score_fastgs(
                    camlist, gaussians, pipe, bg, opt, DENSIFY=False
                )
                gaussians.final_prune_fastgs(
                    min_opacity=opt.fastgs_final_prune_min_opacity,
                    pruning_score=pruning_score,
                )
                if scene.train_near_frustums:
                    gaussians.prune_near_camera_floaters(scene.train_near_frustums)

            # Optimizer step (FastGS scaled strided schedule when enabled)
            if iteration <= opt.iterations:
                gaussians.optimizer_step(iteration, schedule if use_fastgs else None)

    # Save training loss curve
    if record_loss:
        fig = plt.figure()
        plt.plot(record_loss)
        plt.xlabel("Epochs")
        plt.ylabel("Reconstruction Loss")
        plt.title("Training Loss Curve")
        curve_dir = os.path.join(scene.model_path, "train", f"ours_{opt.iterations}")
        os.makedirs(curve_dir, exist_ok=True)
        fig.savefig(os.path.join(curve_dir, "training_loss.png"))
        plt.close(fig)

    # Post-training render and evaluation (left-half appearance fitting, right-half metrics)
    with torch.no_grad():
        if not args.skip_render_after_train:
            gaussians.set_eval(True)
            torch.cuda.empty_cache()

            cache_training_appearance(scene, gaussians, appearance_id=0)
            if scene.getTestCameras():
                logging.info(
                    f"Rendering testing set [{len(scene.getTestCameras())}] (training-set average appearance)..."
                )
                render_set(
                    dataset.model_path,
                    "test",
                    opt.iterations,
                    scene.getTestCameras(),
                    gaussians,
                    pipe,
                    background,
                    fit_test_appearance=False,
                )

            ori_train_cams = scene.getTrainCamerasByAppearance(0)
            if ori_train_cams:
                logging.info(f"Rendering original training set [{len(ori_train_cams)}]...")
                render_set(
                    dataset.model_path,
                    "train",
                    opt.iterations,
                    ori_train_cams,
                    gaussians,
                    pipe,
                    background,
                )

                speed_s = test_rendering_speed(ori_train_cams, gaussians, pipe, background, use_cache=True)
                logging.info(f"Cached rendering speed: {speed_s * 1000:.2f} ms/view ({1.0 / max(speed_s, 1e-9):.1f} FPS)")

            if not args.skip_metrics_after_train and scene.getTestCameras():
                logging.info("Evaluating full-image metrics on testing set...")
                evaluate_metrics([dataset.model_path], use_logs=True, eval_half="full")

            gaussians.clear_cache()
            gaussians.set_eval(False)

    if wandb_run is not None:
        wandb_run.finish()


def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv("OAR_JOB_ID") or str(uuid.uuid4())[:10]
        args.model_path = os.path.join("./output/", unique_str)

    print(f"Output folder: {args.model_path}")
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    if TENSORBOARD_FOUND:
        return SummaryWriter(args.model_path)
    print("Tensorboard not available: not logging progress")
    return None


def training_report(
    tb_writer,
    iteration,
    Ll1,
    rec_loss,
    cal_loss,
    contra_loss,
    elapsed,
    testing_iterations,
    scene: Scene,
    pipe,
    background,
):
    if tb_writer:
        tb_writer.add_scalar("train_loss/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar("train_loss/rec_loss", rec_loss.item(), iteration)
        tb_writer.add_scalar("train_loss/cal_loss", cal_loss.item(), iteration)
        if contra_loss is not None:
            tb_writer.add_scalar("train_loss/contra_loss", contra_loss.item(), iteration)
        tb_writer.add_scalar("iter_time", elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        scene.gaussians.set_eval(True)
        # Extract modulator strictly from original degraded training views (zero test leakage)
        cache_training_appearance(scene, scene.gaussians, appearance_id=0)

        ori_train = scene.getTrainCamerasByAppearance(0)
        sample_train = (
            [ori_train[idx % len(ori_train)] for idx in range(0, min(len(ori_train), 20))]
            if ori_train
            else []
        )
        validation_configs = (
            {"name": "test", "cameras": scene.getTestCameras()},
            {"name": "train", "cameras": sample_train},
        )

        for config in validation_configs:
            cams = config["cameras"]
            if cams:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(cams):
                    image = torch.clamp(
                        render(viewpoint, scene.gaussians, pipe, background, use_cache=True)["render"],
                        0.0,
                        1.0,
                    )
                    gt_image = torch.clamp(viewpoint.original_image.to(scene.gaussians.device), 0.0, 1.0)
                    if tb_writer and idx < 5:
                        tb_writer.add_images(
                            f"{config['name']}_view_{viewpoint.image_name}/render",
                            image[None],
                            global_step=iteration,
                        )
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(
                                f"{config['name']}_view_{viewpoint.image_name}/ground_truth",
                                gt_image[None],
                                global_step=iteration,
                            )
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(cams)
                l1_test /= len(cams)
                print(
                    f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.5f} PSNR {psnr_test:.2f}"
                )
                logging.info(
                    f"[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.5f} PSNR {psnr_test:.2f}"
                )
                if tb_writer:
                    tb_writer.add_scalar(f"{config['name']}/l1_loss", l1_test, iteration)
                    tb_writer.add_scalar(f"{config['name']}/psnr", psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar("total_points", scene.gaussians.get_xyz.shape[0], iteration)

        scene.gaussians.clear_cache()
        scene.gaussians.set_eval(False)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="R-Splatting training script")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 15000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[15000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip_render_after_train", action="store_true", default=False)
    parser.add_argument("--skip_metrics_after_train", action="store_true", default=False)
    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default="rsplatting")
    parser.add_argument("--data_perturb", nargs="+", type=str, default=[])

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.debug_from,
        args,
    )
    print("\nTraining complete.")
