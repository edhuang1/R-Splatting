# R-Splatting: From Restoration to Reconstruction

Official implementation of **R-Splatting (Restoration Splatting)** — unifying Underwater Image Restoration (UIR) and 3D Gaussian Splatting via:

1. **View-Shared Neural Field (VSNF)**: encodes images into compact view-invariant hyperspherical appearance codes $\mathbf{z}_n^m \in \mathbb{S}^{d_z-1}$ via multi-scale spatial statistics pooling (preserving color cast, brightness, and haze), decodes a compact $16\times 16$ appearance feature map $F = \mathcal{D}(\mathbf{z}_n^m)$, samples per-Gaussian features with bounded coordinates $\tanh(u_i, v_i)$, and predicts view-shared affine SH modulators $(\mathbf{v}_i^m, \mathbf{b}_i^m)$ that are cached once per medium appearance for real-time multi-view rendering.
2. **View-Invariant Contrastive Latents & Medium Appearance Generator**: trains $\mathcal{E}$ with per-appearance dynamic FIFO queues (`size=50`, $\tau=0.07$) under a supervised multi-positive contrastive loss (SupCon, excluding same-view pairs) that prevents intra-appearance sub-cluster fragmentation, alongside a lightweight mapping-MLP generator $G(\boldsymbol{\epsilon}) \to \hat{\mathbf{z}} \in \mathbb{S}^{d_z-1}$ trained with balanced Sinkhorn-OT to prevent mode collapse.
3. **Calibrated Per-Gaussian Stochastic Opacity (PGSO)**: maps unconstrained $\eta_i$ to bounded uncertainty $\sigma_i = \sigma_{\max}\mathcal{S}(\eta_i)$ and reliability gate $\omega_i = \exp(-\beta\sigma_i^2)$, calibrated with footprint-normalized post-sigmoid opacity-gradient conflict statistics, an excess-conflict dead-zone, and final-15% expectation-preserving noise annealing (replacing periodic opacity resetting).
4. **FastGS Backbone**: uses the FastGS Compact-Box rasterizer (`diff_gaussian_rasterization_fastgs`, `mult=0.5`), `fused_ssim`, multi-view consistent densification/pruning (VCD/VCP), and FastGS's strided optimizer schedule with automatic proportional step scaling (`iterations / 30_000`) for arbitrary training budgets.

## Installation

```bash
pip install submodules/diff-gaussian-rasterization_fastgs \
            submodules/fused-ssim \
            submodules/simple-knn
```

## Dataset Layout

Download **BlueCoral3D** (including =6$ UIR enhance/ sets) and the **SeaThru-NeRF** =4$ UIR enhance/ sets & evaluation splits from Hugging Face: https://huggingface.co/datasets/laputazz/R-Splatting-Datasets (for SeaThru-NeRF raw images/ and sparse/, download from the [official SeaThru-NeRF release](https://sea-thru-nerf.github.io/) and merge enhance/).

```text
data/<scene>/
├── images/               # Original degraded views (appearance_id = 0)
├── enhance/              # M offline UIR-restored folders (appearance_id = 1..M)
│   ├── <uir_1>/
│   ├── <uir_2>/
│   └── ...
├── sparse/               # COLMAP sparse reconstruction
└── train_test_split.tsv  # Optional train/test split (falls back to LLFF holdout if absent)
```

## Training

```bash
# SeaThru-NeRF (15k iterations; FastGS schedule auto-scales by 15k/30k)
python train.py \
  --source_path data/Curasao \
  --scene_name Curasao \
  --model_path outputs/Curasao/rsplat \
  --resolution 1 \
  --iterations 15000 \
  --eval

# BlueCoral3D (30k iterations, bounded 10-image LRU buffer)
python train.py \
  --source_path data/Scene1 \
  --scene_name Scene1 \
  --model_path outputs/Scene1/rsplat \
  --resolution 1 \
  --iterations 30000 \
  --image_buffer_size 10 \
  --eval
```

Key ablation flags:
- `--disable_use_vsnf` — disable VSNF
- `--disable_use_pgso` — disable PGSO
- `--use_por` — enable Periodic Opacity Resetting (disabled by default)
- `--disable_pgso_use_gate` / `--disable_pgso_use_target` / `--disable_pgso_use_bound` — PGSO component ablations
- `--max_enhanced 0` — train on original images only ($M=0$)
- `--other_scene_dir <dir>` — optional external underwater images for $\tilde{\mathbf{z}}$ negatives in $\mathcal{L}^{\text{contra}}$

## Rendering & Evaluation

Quantitative test-view evaluation extracts medium appearance modulators strictly from original degraded **training views** (zero test leakage) and evaluates VSNF once per medium appearance for full-image PSNR / SSIM / LPIPS (optional left-half test-time latent fitting is available via `--test_fit` paired with `metrics.py --eval_half right`):

```bash
# Render test views (training-set average appearance) + all M+1 appearances + SH diversity + FPS
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --render_all_appearances \
  --compute_sh_diversity \
  --test_speed

# Sample a novel medium appearance from the generator
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --sample_appearance --seed 42

# Compute full-image PSNR / SSIM / LPIPS
python metrics.py --model_paths outputs/Curasao/rsplat
```

## Verification Tests

```bash
PYTHONPATH=. python tests/test_rsplatting.py
```
