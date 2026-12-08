"""Unit tests verifying VSNF, PGSO, contrastive queues, generator, LRU cache, and checkpoints."""

from argparse import Namespace
import math
import os
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from net_modules.color_features_net import AppearanceModulatorMLP, apply_sh_modulation
from net_modules.feature_maps_sample import sample_appearance_features
from net_modules.latent_queue import MultiAppearanceQueue
from net_modules.tinyae import AppearanceAutoEncoder
from net_modules.tinygen import AppearanceGenerator
from scene.cameras import Camera, ImageBuffer
from scene.gaussian_model import GaussianModel
from utils.fast_utils import resolve_fastgs_schedule
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import fast_ssim, generator_sinkhorn_ot_loss, multi_positive_infonce


def _make_args(**overrides):
    defaults = dict(
        device="cuda:0",
        use_vsnf=True,
        latent_dim=32,
        feature_dim=32,
        embed_dim=32,
        pos_multires=6,
        mlp_hidden_dim=128,
        encoder_input_size=128,
        queue_size=50,
        contra_temp=0.07,
        gen_batch_size=16,
        use_pgso=True,
        pgso_sigma_max=2.0,
        pgso_beta=1.0,
        pgso_lambda_c=0.05,
        pgso_ema_decay=0.95,
        pgso_conflict_gamma=2.0,
        pgso_eps_g=1e-8,
        pgso_use_gate=True,
        pgso_use_target=True,
        pgso_use_bound=True,
        percent_dense=0.01,
        position_lr_init=1.6e-4,
        position_lr_final=1.6e-7,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=1000,
        feature_lr=0.0025,
        opacity_lr=0.05,
        opacity_eta_lr=0.01,
        scaling_lr=0.005,
        rotation_lr=0.001,
        embed_lr=0.0025,
        uv_coord_lr=5e-3,
        appearance_ae_lr=1e-3,
        appearance_gen_lr=1e-3,
        modulator_mlp_lr=1e-3,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def test_pgso_gradients_and_expectation():
    torch.manual_seed(0)
    sigma_max, beta = 2.0, 1.0
    mu = torch.randn(64, 1, device="cuda", requires_grad=True)
    eta = torch.randn(64, 1, device="cuda", requires_grad=True)
    eps = torch.randn(64, 1, device="cuda")

    sigma = sigma_max * torch.sigmoid(eta)
    omega = torch.exp(-beta * sigma.pow(2))
    u = mu + sigma * eps
    alpha = omega * torch.sigmoid(u)
    alpha.sum().backward()

    with torch.no_grad():
        s_u = torch.sigmoid(u)
        s_prime_u = s_u * (1.0 - s_u)
        expected_dmu = omega * s_prime_u
        dsigma_deta = sigma_max * torch.sigmoid(eta) * (1.0 - torch.sigmoid(eta))
        expected_deta = (omega * s_prime_u * eps - 2.0 * beta * sigma * omega * s_u) * dsigma_deta

        assert torch.allclose(mu.grad, expected_dmu, atol=1e-5), "PGSO d_alpha/d_mu mismatch"
        assert torch.allclose(eta.grad, expected_deta, atol=1e-5), "PGSO d_alpha/d_eta mismatch"

        # Verify expected opacity upper bound and Monte Carlo agreement
        alpha_test = omega * torch.sigmoid(mu / torch.sqrt(1.0 + (math.pi / 8.0) * sigma.pow(2)))
        assert (alpha_test >= 0.0).all() and (alpha_test <= omega + 1e-6).all()

        mc_eps = torch.randn(64, 4000, device="cuda")
        mc_est = (omega * torch.sigmoid(mu + sigma * mc_eps)).mean(dim=1, keepdim=True)
        assert (alpha_test - mc_est).abs().mean().item() < 0.015, "Expected opacity MC mismatch"


def test_pgso_conflict_target_regimes():
    args = _make_args()
    gm = GaussianModel(3, args)
    pts = np.random.randn(40, 3).astype(np.float32)
    cols = np.random.rand(40, 3).astype(np.float32)
    gm.create_from_pcd(BasicPointCloud(pts, cols, np.zeros_like(pts)), spatial_lr_scale=1.0)
    gm.training_setup(args)
    vis = torch.ones(40, dtype=torch.bool, device="cuda")

    # Make the conflicting floaters (30..39) saturated (mu = +6, S'(mu) ~ 0.002)
    with torch.no_grad():
        gm._opacity[30:] = 6.0

    # First observation must NOT produce false conflict (count < 2)
    alpha = gm.get_opacity_effective(stochastic=False, track_grad=True)
    (alpha * 1e-3).sum().backward()
    gm.update_pgso_conflict_stats(vis)
    assert gm.pgso_target_sigma.max().item() == 0.0
    gm.optimizer.zero_grad(set_to_none=True)

    # 0..14: coherent gradient; 15..29: large converged background (r=10, area=100, proportional grad);
    # 30..39: saturated high-conflict floaters (r=1)
    radii = torch.ones(40, dtype=torch.int32, device="cuda")
    radii[15:30] = 10
    for step in range(40):
        alpha = gm.get_opacity_effective(stochastic=False, track_grad=True)
        weights = torch.zeros(40, 1, device="cuda")
        weights[:15] = 1e-3
        # Large background Gaussian has 100x total pixel gradient due to area=100, same small per-pixel noise
        weights[15:30] = 2e-5 * 100.0 * (1.0 if step % 2 == 0 else -1.0)
        weights[30:] = 2e-3 * (1.0 if step % 2 == 0 else -1.0)
        (alpha * weights).sum().backward()
        gm.update_pgso_conflict_stats(vis, radii=radii)
        gm.optimizer.zero_grad(set_to_none=True)

    t_coherent = gm.pgso_target_sigma[:15].mean().item()
    t_converged = gm.pgso_target_sigma[15:30].mean().item()
    t_conflict = gm.pgso_target_sigma[30:].mean().item()
    assert t_coherent == 0.0, f"Coherent structure should have exact 0 target, got {t_coherent}"
    assert t_converged == 0.0, f"Converged surface should have exact 0 target, got {t_converged}"
    assert t_conflict > 1.5, f"Saturated high-conflict floater target too small: {t_conflict}"

    # Verify expectation-preserving annealing at s=0.5 matches deterministic s=0
    with torch.no_grad():
        gm._opacity_eta.fill_(0.0)  # sigma = 1.0
        a_det = gm.get_opacity_effective(stochastic=False)
        samples = torch.stack(
            [gm.get_opacity_effective(stochastic=True, noise_scale=0.5) for _ in range(1000)],
            dim=0,
        ).mean(dim=0)
        assert (a_det - samples).abs().mean().item() < 0.01, "Annealed expectation mismatch"


def test_vsnf_invariance_identity_cache_and_checkpoint():
    torch.manual_seed(42)
    args = _make_args()
    gm = GaussianModel(3, args)
    pts = np.random.randn(64, 3).astype(np.float32)
    cols = np.random.rand(64, 3).astype(np.float32)
    gm.create_from_pcd(BasicPointCloud(pts, cols, np.zeros_like(pts)), spatial_lr_scale=1.0)
    gm.training_setup(args)
    gm.set_eval(True)

    # 1) Spatial shift/flip invariance vs color sensitivity of AppearanceEncoder
    img = torch.rand(1, 3, 128, 128, device="cuda") * 0.5 + 0.25
    img_flip = torch.flip(img, dims=[-1])
    img_color_shift = torch.clamp(img * torch.tensor([1.4, 0.7, 0.6], device="cuda").view(1, 3, 1, 1), 0, 1)
    with torch.no_grad():
        z1 = gm.encode_image(img)
        z_flip = gm.encode_image(img_flip)
        z_color = gm.encode_image(img_color_shift)
        cos_flip = (z1 * z_flip).sum().item()
        cos_color = (z1 * z_color).sum().item()
        assert cos_flip > 0.9999, f"Encoder should be flip-invariant, got cos={cos_flip}"
        assert cos_color < 0.99, f"Encoder should distinguish color shift, got cos={cos_color}"

        # 2) Near-identity initialization at step 0: modulated SH ~ base SH
        sh_mod = gm.compute_modulated_sh_from_latent(z1)
        assert (sh_mod - gm.get_features).abs().max().item() < 0.05, "Initial VSNF should be near identity"

        # 3) Caching exact match
        gm.cache_appearance(ref_images=[img[0]])
        assert torch.allclose(gm.get_cached_shs(), sh_mod, atol=1e-6)

        # 4) Densify/split/prune inheritance
        gm.pgso_target_sigma[:10] = 1.5
        grads = torch.zeros(64, 1, device="cuda")
        grads[:4] = 1.0
        gm.densify_and_clone(grads, 0.5, scene_extent=100.0)
        assert gm.get_xyz.shape[0] > 64
        assert gm.pgso_target_sigma.shape[0] == gm.get_xyz.shape[0]
        assert gm._embedding.shape[0] == gm.get_xyz.shape[0]
        assert gm._uv_coord.shape[0] == gm.get_xyz.shape[0]

        # 5) Checkpoint save/load round-trip
        with tempfile.TemporaryDirectory() as tmpdir:
            ply_path = os.path.join(tmpdir, "point_cloud.ply")
            gm.save_ckpt_ply(ply_path)
            gm2 = GaussianModel(3, args)
            gm2.load_ckpt_ply(ply_path)
            gm2.set_eval(True)
            sh_loaded = gm2.compute_modulated_sh_from_latent(gm2.encode_image(img))
            assert torch.allclose(sh_loaded, gm.compute_modulated_sh_from_latent(z1), atol=1e-5)
            assert torch.allclose(gm2._opacity_eta, gm._opacity_eta, atol=1e-5)
            assert torch.allclose(gm2.pgso_target_sigma, gm.pgso_target_sigma, atol=1e-5)

        # 6) SH Diversity
        assert gm.compute_sh_diversity([z1]) == 0.0
        gm.modulator_mlp.global_branch[-1].weight.data.normal_(0, 0.1)
        d_sh = gm.compute_sh_diversity([z1, z_color])
        assert d_sh > 0.0, f"Expected positive SH diversity, got {d_sh}"


def test_contrastive_queue_and_generator_mode_coverage():
    torch.manual_seed(7)
    num_app, dim = 5, 32
    queue = MultiAppearanceQueue(num_app, dim, queue_size=50, device="cuda")
    # 5 well-separated synthetic appearance prototypes
    protos = F.normalize(torch.randn(num_app, dim, device="cuda"), dim=-1)
    for m in range(num_app):
        for v in range(10):
            z = F.normalize(protos[m] + 0.05 * torch.randn(dim, device="cuda"), dim=-1)
            queue.enqueue(m, z, view_uid=v)

    # Same-view exclusion check
    pos_excl = queue.get_positives(0, exclude_view_uid=3)
    assert pos_excl.shape[0] == 9

    # InfoNCE (SupCon) should be lower for matched prototype than mismatched prototype,
    # and must heavily penalize intra-appearance sub-cluster fragmentation
    l_match = multi_positive_infonce(protos[0], queue.get_positives(0), queue.get_negatives(0), 0.07)
    l_wrong = multi_positive_infonce(protos[1], queue.get_positives(0), queue.get_negatives(0), 0.07)
    assert l_match.item() < l_wrong.item()

    split_pos = torch.cat([protos[0:1].repeat(5, 1), (-protos[0:1]).repeat(5, 1)], dim=0)
    l_split = multi_positive_infonce(protos[0], split_pos, queue.get_negatives(0), 0.07)
    assert l_split.item() > 5.0, f"SupCon must penalize sub-cluster split, got {l_split.item()}"

    # Generator mode coverage check: force 100% collapse to mode 0, then verify Sinkhorn-OT recovers all 5 modes
    gen = AppearanceGenerator(noise_dim=dim, latent_dim=dim).cuda()
    opt = torch.optim.Adam(gen.parameters(), lr=3e-3)
    for _ in range(150):
        collapse_loss = (1.0 - (gen.sample(32, "cuda") @ protos[0])).mean()
        opt.zero_grad()
        collapse_loss.backward()
        opt.step()

    for _ in range(400):
        targets = queue.sample_one_per_appearance()
        loss = generator_sinkhorn_ot_loss(gen.sample(32, "cuda"), targets, eps=0.05, n_iters=5)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        samples = gen.sample(512, "cuda", seed=123)
        sims = samples @ protos.t()  # [512, 5]
        counts = torch.bincount(sims.argmax(dim=1), minlength=num_app).tolist()
        mean_max_sim = sims.max(dim=1).values.mean().item()
        print(f"  Sinkhorn-OT Generator mode counts: {counts}, mean_max_sim={mean_max_sim:.4f}")
        assert all(c >= 50 for c in counts), f"Generator imbalanced/collapsed: counts={counts}"
        assert mean_max_sim > 0.90, f"Generator fidelity too low: {mean_max_sim:.3f}"


def test_lru_image_buffer():
    buf = ImageBuffer(maxsize=10)
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = []
        for i in range(15):
            p = os.path.join(tmpdir, f"img_{i}.png")
            Image.fromarray(np.full((16, 16, 3), i * 10, dtype=np.uint8)).save(p)
            paths.append(p)
        for p in paths:
            t = buf.get(p, (16, 16), torch.device("cpu"))
            assert t.shape == (3, 16, 16)
        assert len(buf._cache) == 10


def test_fastgs_schedule_densify_and_rasterizer():
    # 1) Exact FastGS 30k reference schedule
    opt30 = Namespace(
        iterations=30_000,
        position_lr_max_steps=-1,
        densify_from_iter=-1,
        densify_until_iter=-1,
        densification_interval=-1,
        opacity_reset_interval=-1,
        sh_up_interval=-1,
        pgso_warmup_iter=-1,
    )
    sched30 = resolve_fastgs_schedule(opt30)
    assert opt30.densify_from_iter == 500
    assert opt30.densify_until_iter == 15_000
    assert opt30.densification_interval == 100
    assert opt30.opacity_reset_interval == 3_000
    assert opt30.sh_up_interval == 1_000
    assert sched30["final_prune_iters"] == (18_000, 21_000, 24_000, 27_000)
    assert (sched30["opt_sh_stride_1"], sched30["opt_stride_2"], sched30["opt_stride_3"]) == (16, 32, 64)

    # 2) Exact 0.5x scaled schedule at 15k iterations + explicit override preservation
    opt15 = Namespace(
        iterations=15_000,
        position_lr_max_steps=-1,
        densify_from_iter=-1,
        densify_until_iter=-1,
        densification_interval=250,
        opacity_reset_interval=-1,
        sh_up_interval=-1,
        pgso_warmup_iter=-1,
    )
    sched15 = resolve_fastgs_schedule(opt15)
    assert opt15.position_lr_max_steps == 15_000
    assert opt15.densify_from_iter == 250
    assert opt15.densify_until_iter == 7_500
    assert opt15.densification_interval == 250  # explicit override preserved
    assert opt15.opacity_reset_interval == 1_500
    assert opt15.sh_up_interval == 500
    assert opt15.pgso_warmup_iter == 500
    assert sched15["final_prune_iters"] == (9_000, 10_500, 12_000, 13_500)
    assert (sched15["opt_sh_stride_1"], sched15["opt_stride_2"], sched15["opt_stride_3"]) == (8, 16, 32)

    # 3) FastGS rasterizer forward/backward + VCD/VCP densify + final prune + fused_ssim
    from gaussian_renderer import FASTGS_RASTERIZER_AVAILABLE, render

    assert FASTGS_RASTERIZER_AVAILABLE, "diff_gaussian_rasterization_fastgs must be installed"
    torch.manual_seed(0)
    args = _make_args(
        use_fastgs=True,
        mult=0.5,
        lowfeature_lr=0.0025,
        highfeature_lr=0.005,
        opacity_lr=0.025,
        percent_dense=0.001,
        dense=0.001,
        grad_thresh=0.0002,
        grad_abs_thresh=0.0012,
        loss_thresh=0.1,
    )
    gm = GaussianModel(3, args)
    pts = (np.random.randn(64, 3) * 0.3).astype(np.float32)
    pts[:, 2] += 3.0
    cols = np.random.rand(64, 3).astype(np.float32)
    gm.create_from_pcd(BasicPointCloud(pts, cols, np.zeros_like(pts)), spatial_lr_scale=1.0)
    gm.training_setup(args)
    gm.init_latent_queue(2)

    img_gt = torch.rand(3, 64, 64, device="cuda")
    cam = Camera(
        colmap_id=0,
        R=np.eye(3, dtype=np.float32),
        T=np.zeros(3, dtype=np.float32),
        FoVx=1.0,
        FoVy=1.0,
        image=img_gt,
        gt_alpha_mask=None,
        image_name="test",
        uid=0,
        data_device="cuda",
    )
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.zeros(3, device="cuda")

    pkg = render(cam, gm, pipe, bg, use_noise=True, track_pgso_grad=True, return_depth_var=True)
    assert pkg["render"].shape == (3, 64, 64)
    assert pkg["viewspace_points"].shape == (64, 4)
    assert pkg["depth_var"] is not None and pkg["depth_var"].shape == (1, 64, 64)
    loss = (1.0 - fast_ssim(pkg["render"], img_gt)) + pkg["contra_loss"] + 0.05 * pkg["depth_var"].mean()
    loss.backward()
    assert pkg["viewspace_points"].grad is not None
    # Verify exact analytical gradient reached DC bg, directional SH dome, AND Beer-Lambert range betas
    bg_bias_grad = gm.modulator_mlp.bg_branch[-1].bias.grad
    assert bg_bias_grad is not None and bg_bias_grad.shape == (33,)
    assert bg_bias_grad[:3].abs().sum().item() > 0.0, "DC background gradient missing"
    assert bg_bias_grad[3:27].abs().sum().item() > 0.0, "Directional SH background gradient missing"
    assert bg_bias_grad[27:30].abs().sum().item() > 0.0, "Beer-Lambert beta_d gradient missing"
    assert bg_bias_grad[30:33].abs().sum().item() > 0.0, "Beer-Lambert beta_b gradient missing"

    # Verify exact Beer-Lambert transport physics limits (beta=0 -> identity, large d -> B_inf)
    from net_modules.color_features_net import SH_C0, apply_beer_lambert_medium

    dc_t = torch.randn(8, 1, 3, device="cuda") * 0.2
    shs_t = torch.randn(8, 15, 3, device="cuda") * 0.05
    xyz_t = torch.tensor([[0.0, 0.0, 2.0]] * 8, device="cuda")
    cam_c = torch.zeros(3, device="cuda")
    bg_sh_t = torch.zeros(9, 3, device="cuda")
    dc_id, shs_id = apply_beer_lambert_medium(
        dc_t, shs_t, xyz_t, cam_c, 1.0, bg_sh_t, torch.zeros(3, device="cuda"), torch.zeros(3, device="cuda")
    )
    assert torch.allclose(dc_id, dc_t, atol=1e-5) and torch.allclose(shs_id, shs_t, atol=1e-5)
    dc_inf, shs_inf = apply_beer_lambert_medium(
        dc_t, shs_t, xyz_t * 5.0, cam_c, 1.0, bg_sh_t, torch.full((3,), 10.0, device="cuda"), torch.full((3,), 10.0, device="cuda")
    )
    rgb_inf = dc_inf * SH_C0 + 0.5
    assert torch.allclose(rgb_inf, torch.full_like(rgb_inf, 0.5), atol=1e-4)
    assert shs_inf.abs().max().item() < 1e-4
    gm.add_densification_stats(pkg["viewspace_points"], pkg["visibility_filter"])
    gm.update_pgso_conflict_stats(pkg["visibility_filter"], radii=pkg["radii"])
    gm.optimizer_step(1, sched15)

    # Metric-map scoring pass + VCD/VCP densify + final prune
    with torch.no_grad():
        metric_map = torch.ones(64 * 64, dtype=torch.int32, device="cuda")
        score_pkg = render(cam, gm, pipe, bg, use_cache=True, get_flag=True, metric_map=metric_map)
        counts = score_pkg["accum_metric_counts"]
        assert counts.shape[0] == gm.get_xyz.shape[0]
        imp = torch.full((gm.get_xyz.shape[0],), 10.0, device="cuda")
        prn = torch.linspace(0.0, 0.5, gm.get_xyz.shape[0], device="cuda")
        gm.xyz_gradient_accum[:4] = 1.0
        gm.xyz_gradient_accum_abs[4:8] = 1.0
        gm.denom[:] = 1.0
        gm.densify_and_prune_fastgs(None, 0.005, 1.0, args, imp, prn)
        gm.final_prune_fastgs(0.05, torch.zeros(gm.get_xyz.shape[0], device="cuda"))
        assert gm.get_xyz.shape[0] > 0

    # 4) Left-half test-time appearance fitting: zero scene grad pollution & right-half independence
    from render import fit_appearance_latent

    gm.zero_grad_all()
    xyz_before = gm._xyz.detach().clone()
    mlp_before = gm.modulator_mlp.global_branch[-1].weight.detach().clone()
    # Put a sentinel grad on _xyz to confirm fit_appearance_latent never mutates training grads
    gm._xyz.grad = torch.full_like(gm._xyz, 123.0)

    img_a = img_gt.clone()
    img_b = img_gt.clone()
    img_b[:, :, 32:] = 1.0 - img_b[:, :, 32:]  # completely different right half
    cam_a = Camera(0, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), 1.0, 1.0, img_a, None, "a", 0, data_device="cuda")
    cam_b = Camera(1, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), 1.0, 1.0, img_b, None, "b", 1, data_device="cuda")

    with torch.no_grad():
        z_a = fit_appearance_latent(cam_a, gm, pipe, bg, num_steps=15, lr=0.02, half="left")
        z_b = fit_appearance_latent(cam_b, gm, pipe, bg, num_steps=15, lr=0.02, half="left")
        assert abs(z_a.norm().item() - 1.0) < 1e-5, "Fitted latent must lie on unit sphere"
        assert torch.allclose(z_a, z_b, atol=1e-5), "Left-half fit must be strictly independent of right half"
        assert torch.equal(gm._xyz.detach(), xyz_before), "Scene geometry must stay frozen"
        assert torch.equal(gm.modulator_mlp.global_branch[-1].weight.detach(), mlp_before), "MLP weights must stay frozen"
        assert gm._xyz.requires_grad and torch.all(gm._xyz.grad == 123.0), "Existing training .grad must stay untouched"


    # 5) test_rendering_speed must never clobber caller's cached appearance
    from render import test_rendering_speed

    with torch.no_grad():
        gm.cache_appearance(ref_images=img_a)
        saved_z = gm._cached_latent.clone()
        test_rendering_speed([cam_b], gm, pipe, bg, use_cache=True, num_views=2)
        assert torch.allclose(gm._cached_latent, saved_z, atol=1e-6), "test_rendering_speed clobbered cache!"

    # 6) geo_grad_scale attenuates 3D geometry gradients while preserving full appearance/SH gradients
    gm.set_eval(False)
    gm.zero_grad_all()
    out_full = render(cam_a, gm, pipe, bg, use_noise=False, latent=saved_z, geo_grad_scale=1.0)["render"]
    (1.0 - fast_ssim(out_full, img_a)).backward()
    g_xyz_full = gm._xyz.grad.detach().clone()
    g_dc_full = gm._features_dc.grad.detach().clone()

    gm.zero_grad_all()
    out_att = render(cam_a, gm, pipe, bg, use_noise=False, latent=saved_z, geo_grad_scale=0.2)["render"]
    assert torch.equal(out_att, out_full), "geo_grad_scale must be bit-for-bit identical in forward"
    (1.0 - fast_ssim(out_att, img_a)).backward()
    assert torch.allclose(gm._xyz.grad, 0.2 * g_xyz_full, atol=1e-6), "geo_grad_scale failed to scale _xyz.grad"
    assert torch.allclose(gm._features_dc.grad, g_dc_full, atol=1e-6), "geo_grad_scale should keep _features_dc.grad at 1x"


if __name__ == "__main__":
    test_pgso_gradients_and_expectation()
    print("[PASS] PGSO analytical gradients & expectation")
    test_pgso_conflict_target_regimes()
    print("[PASS] PGSO conflict target regimes")
    test_vsnf_invariance_identity_cache_and_checkpoint()
    print("[PASS] VSNF invariance, identity init, cache, densify, checkpoint, SH diversity")
    test_contrastive_queue_and_generator_mode_coverage()
    print("[PASS] MultiAppearanceQueue SupCon & Generator mode coverage")
    test_lru_image_buffer()
    print("[PASS] 10-image LRU ImageBuffer")
    test_fastgs_schedule_densify_and_rasterizer()
    print("[PASS] FastGS scaled schedule, rasterizer, VCD/VCP, and fused_ssim")
    print("ALL UNIT TESTS PASSED!")
