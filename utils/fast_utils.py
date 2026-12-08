"""FastGS multi-view consistency scoring and step-scaled training schedules (arXiv:2511.04283)."""

from collections import defaultdict
import random
import torch

from utils.loss_utils import fast_ssim, l1_loss

FASTGS_REF_ITERS = 30_000


def _scaled_step(base_30k: int, scale: float) -> int:
    return max(1, int(round(base_30k * scale)))


def resolve_fastgs_schedule(opt) -> dict:
    """Resolve FastGS step-based hyperparameters scaled proportionally to opt.iterations.

    Any parameter left at < 0 is scaled from FastGS's 30k reference by
    s = opt.iterations / 30_000 (so 30k reproduces FastGS exactly and 15k runs
    the exact 0.5x compressed schedule). Explicit >= 0 CLI overrides are kept.
    """
    iterations = max(1, int(opt.iterations))
    s = iterations / float(FASTGS_REF_ITERS)

    if int(opt.position_lr_max_steps) < 0:
        opt.position_lr_max_steps = iterations
    if int(opt.densify_from_iter) < 0:
        opt.densify_from_iter = _scaled_step(500, s)
    if int(opt.densify_until_iter) < 0:
        opt.densify_until_iter = _scaled_step(15_000, s)
    if int(opt.densification_interval) < 0:
        opt.densification_interval = _scaled_step(100, s)
    if int(opt.opacity_reset_interval) < 0:
        opt.opacity_reset_interval = _scaled_step(3_000, s)
    if int(opt.sh_up_interval) < 0:
        opt.sh_up_interval = _scaled_step(1_000, s)
    if int(opt.pgso_warmup_iter) < 0:
        opt.pgso_warmup_iter = _scaled_step(1_000, s)

    # Post-densification multi-view consistent pruning (VCP): every 3k in (15k, 30k) scaled by s
    prune_unit = _scaled_step(3_000, s)
    prune_start = max(_scaled_step(15_000, s), int(opt.densify_until_iter))
    first_prune = ((prune_start // prune_unit) + 1) * prune_unit
    final_prune_iters = tuple(range(first_prune, iterations, prune_unit))

    # FastGS strided optimizer schedule: boundaries and strides scaled proportionally to preserve
    # the same total number of Adam updates as FastGS's 30k schedule
    schedule = {
        "scale": s,
        "iterations": iterations,
        "final_prune_iters": final_prune_iters,
        "opt_phase1_end": _scaled_step(15_000, s),
        "opt_phase2_end": _scaled_step(20_000, s),
        "opt_sh_stride_1": _scaled_step(16, s),
        "opt_stride_2": _scaled_step(32, s),
        "opt_stride_3": _scaled_step(64, s),
    }
    return schedule


def sampling_cameras(viewpoint_stack, num_cams: int = 10):
    """Sample up to num_cams cameras without mutating viewpoint_stack."""
    if not viewpoint_stack:
        return []
    k = min(int(num_cams), len(viewpoint_stack))
    return random.sample(list(viewpoint_stack), k)


def get_loss_map(reconstructed_image: torch.Tensor, original_image: torch.Tensor) -> torch.Tensor:
    """Min-max normalized per-pixel L1 error map in [0, 1]."""
    err = torch.mean(torch.abs(reconstructed_image - original_image), dim=0).detach()
    lo, hi = err.min(), err.max()
    return (err - lo) / (hi - lo).clamp_min(1e-12)


def compute_photometric_loss(viewpoint_cam, image: torch.Tensor, lambda_dssim: float = 0.2) -> torch.Tensor:
    gt_image = viewpoint_cam.original_image.to(image.device)
    l1 = l1_loss(image, gt_image)
    ssim_val = fast_ssim(image, gt_image)
    return (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - ssim_val)


@torch.no_grad()
def compute_gaussian_score_fastgs(
    camlist, gaussians, pipe, bg, args, DENSIFY: bool = False
):
    """Compute FastGS multi-view consistency importance & pruning scores.

    Groups sampled cameras by appearance_id so VSNF modulated SH are evaluated
    once per appearance instead of twice per camera.
    """
    from gaussian_renderer import render

    if not camlist:
        n_pts = gaussians.get_xyz.shape[0]
        zeros = torch.zeros((n_pts,), device=gaussians.device)
        return (zeros if DENSIFY else None), zeros

    by_app = defaultdict(list)
    for cam in camlist:
        by_app[getattr(cam, "appearance_id", 0)].append(cam)

    prev_eval = gaussians.eval_mode
    prev_sh = gaussians._cached_shs
    prev_dc = getattr(gaussians, "_cached_dc", None)
    prev_shs_rest = getattr(gaussians, "_cached_shs_rest", None)
    prev_bg = getattr(gaussians, "_cached_bg", None)
    prev_med = getattr(gaussians, "_cached_medium", None)
    prev_latent = gaussians._cached_latent
    gaussians.set_eval(True)

    full_counts = None
    full_score = None
    lambda_dssim = float(getattr(args, "lambda_dssim", 0.2))
    loss_thresh = float(getattr(args, "loss_thresh", 0.08))

    try:
        for cams_m in by_app.values():
            if gaussians.use_vsnf:
                gaussians.cache_appearance(ref_images=[c.original_image for c in cams_m])
            else:
                gaussians.cache_appearance()

            for cam in cams_m:
                img = render(cam, gaussians, pipe, bg, use_cache=True)["render"]
                photometric = compute_photometric_loss(cam, img, lambda_dssim=lambda_dssim)
                gt = cam.original_image.to(img.device)
                metric_map = (get_loss_map(img, gt) > loss_thresh).int()

                counts = render(
                    cam,
                    gaussians,
                    pipe,
                    bg,
                    use_cache=True,
                    get_flag=True,
                    metric_map=metric_map,
                )["accum_metric_counts"]

                if DENSIFY:
                    full_counts = counts.clone() if full_counts is None else full_counts + counts
                weighted = photometric * counts.float()
                full_score = weighted.clone() if full_score is None else full_score + weighted
    finally:
        gaussians._cached_shs = prev_sh
        gaussians._cached_dc = prev_dc
        gaussians._cached_shs_rest = prev_shs_rest
        gaussians._cached_bg = prev_bg
        gaussians._cached_medium = prev_med
        gaussians._cached_latent = prev_latent
        gaussians.set_eval(prev_eval)

    lo, hi = full_score.min(), full_score.max()
    pruning_score = (full_score - lo) / (hi - lo).clamp_min(1e-12)
    importance_score = (
        torch.div(full_counts, len(camlist), rounding_mode="floor") if DENSIFY else None
    )
    return importance_score, pruning_score
