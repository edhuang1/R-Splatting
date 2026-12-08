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
import json
import logging
import os
from pathlib import Path

from kornia.metrics import ssim as kornia_ssim
import lpips
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm

from utils.image_utils import psnr


def readImages(renders_dir: Path, gt_dir: Path):
    renders = []
    gts = []
    image_names = []
    for fname in sorted(os.listdir(renders_dir)):
        with Image.open(renders_dir / fname) as render_img, Image.open(gt_dir / fname) as gt_img:
            renders.append(tf.to_tensor(render_img.convert("RGB")).unsqueeze(0)[:, :3, :, :].cuda())
            gts.append(tf.to_tensor(gt_img.convert("RGB")).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names


def ssim_metric(image_pred, image_gt):
    return kornia_ssim(image_pred, image_gt, 11).mean().item()


@torch.no_grad()
def evaluate(model_paths, use_logs=False, eval_half: str = "full"):
    """Evaluate PSNR, SSIM, and LPIPS on rendered test images.

    eval_half='full' (default) evaluates full-image metrics against the original
    degraded test images (paired with training-set average appearance). Pass
    eval_half='right' when using --test_fit left-half appearance fitting.
    """
    lpips_alex = lpips.LPIPS(net="alex").to("cuda:0")
    full_dict = {}
    per_view_dict = {}
    print(f"\nEvaluation region: {eval_half}")
    if use_logs:
        logging.info(f"Evaluation region: {eval_half}")

    for scene_dir in model_paths:
        print("Scene:", scene_dir)
        if use_logs:
            logging.info(f"Scene: {scene_dir}")
        full_dict[scene_dir] = {}
        per_view_dict[scene_dir] = {}

        test_dir = Path(scene_dir) / "test"
        if not test_dir.exists():
            print(f"Skipping {scene_dir}: missing test directory {test_dir}")
            continue

        for method in sorted(os.listdir(test_dir)):
            method_dir = test_dir / method
            gt_dir = method_dir / "gt"
            renders_dir = method_dir / "renders"
            if not (gt_dir.is_dir() and renders_dir.is_dir()):
                continue

            print("Method:", method)
            if use_logs:
                logging.info(f"Method: {method}")
            full_dict[scene_dir][method] = {}
            per_view_dict[scene_dir][method] = {}

            renders, gts, image_names = readImages(renders_dir, gt_dir)
            ssims, psnrs, lpipss = [], [], []

            for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
                pred = renders[idx]
                gt = gts[idx]
                if eval_half == "right":
                    w_half = gt.shape[-1] // 2
                    pred = pred[:, :, :, w_half:]
                    gt = gt[:, :, :, w_half:]
                ssims.append(ssim_metric(pred, gt))
                psnrs.append(psnr(pred, gt).item())
                lpipss.append(lpips_alex(pred, gt, normalize=True).item())

            mean_ssim = float(torch.tensor(ssims).mean().item())
            mean_psnr = float(torch.tensor(psnrs).mean().item())
            mean_lpips = float(torch.tensor(lpipss).mean().item())

            print(f"  SSIM : {mean_ssim:>12.7f}")
            print(f"  PSNR : {mean_psnr:>12.7f}")
            print(f"  LPIPS: {mean_lpips:>12.7f}\n")
            if use_logs:
                logging.info(f"SSIM: {mean_ssim:.6f}  PSNR: {mean_psnr:.4f}  LPIPS: {mean_lpips:.6f}")

            full_dict[scene_dir][method] = {
                "SSIM": mean_ssim,
                "PSNR": mean_psnr,
                "LPIPS": mean_lpips,
            }
            per_view_dict[scene_dir][method] = {
                "SSIM": dict(zip(image_names, ssims)),
                "PSNR": dict(zip(image_names, psnrs)),
                "LPIPS": dict(zip(image_names, lpipss)),
            }

        with open(os.path.join(scene_dir, "results.json"), "w") as fp:
            json.dump(full_dict[scene_dir], fp, indent=2)
        with open(os.path.join(scene_dir, "per_view.json"), "w") as fp:
            json.dump(per_view_dict[scene_dir], fp, indent=2)

    return full_dict


if __name__ == "__main__":
    torch.cuda.set_device(torch.device("cuda:0"))
    parser = ArgumentParser(description="R-Splatting evaluation metrics")
    parser.add_argument("--model_paths", "-m", required=True, nargs="+", type=str, default=[])
    parser.add_argument(
        "--eval_half",
        type=str,
        default="full",
        choices=["full", "right"],
        help="Evaluate on full image (default, training-set average appearance) or right half (with --test_fit)",
    )
    args = parser.parse_args()
    evaluate(args.model_paths, eval_half=args.eval_half)
