# R-Splatting: From Restoration to Reconstruction

Official implementation of **R-Splatting (Restoration Splatting): Rethinking 3D Gaussian Splatting for Underwater Scenes** — unifying multi-model Underwater Image Restoration (UIR) and 3D Gaussian Splatting via:

1. **View-Shared Neural Field (VSNF)**: encodes views into L2-normalized hyperspherical appearance codes $\mathbf{z}_n^m \in \mathbb{S}^{d_z-1}$ via multi-scale spatial mean–std pooling, decodes a compact $16\times 16$ feature map $F = \mathcal{D}(\mathbf{z}^m)$, and predicts per-Gaussian Beer–Lambert SH modulators $(\mathbf{v}_i^m, \mathbf{b}_i^m)$ alongside a directional far-water veiling dome $B_\infty(\mathbf{d}, \mathbf{z}^m)$ and range-transport coefficients $(\boldsymbol{\beta}_d, \boldsymbol{\beta}_b)$ — cached once per appearance for real-time multi-view rendering.
2. **View-Invariant Contrastive Latents, LOO Prototype Routing & Sinkhorn-OT Generator**: trains $\mathcal{E}$ with per-appearance dynamic FIFO queues (`size=50`, $\tau=0.07$) under multi-positive supervised contrastive alignment and cross-view leave-one-out (LOO) prototype routing, paired with a balanced Sinkhorn-OT mapping generator $G(\boldsymbol{\epsilon}) \to \hat{\mathbf{z}} \in \mathbb{S}^{d_z-1}$ to synthesize novel 3D underwater appearances without mode collapse.
3. **Per-Gaussian Stochastic Opacity (PGSO) & Geometric Regularization**: models point-level reliability via bounded logit-space uncertainty $\sigma_i = \sigma_{\max}\mathcal{S}(\eta_i)$ and gate $\omega_i = \exp(-\gamma_\omega\sigma_i^2)$ calibrated from cross-view opacity-gradient conflict with final-15% expectation-preserving annealing, paired with raw-anchored geometry optimization and single-pass ray depth-variance regularization $\mathcal{L}_{\mathrm{dv}}$.
4. **FastGS Backbone**: builds on the FastGS Compact-Box rasterizer (`diff_gaussian_rasterization_fastgs`, `mult=0.6`), `fused_ssim`, raw-weighted multi-view densification/pruning, and synchronized strided Adam schedules scaled by `iterations / 30_000`.

## Installation

```bash
conda env create -f environment.yml
conda activate rsplatting

pip install submodules/diff-gaussian-rasterization_fastgs \
            submodules/fused-ssim \
            submodules/simple-knn
```

## Dataset Layout

Download **BlueCoral3D** (6 dynamic-illumination underwater scenes with $M=6$ UIR `enhance/` sets) and the **SeaThru-NeRF** $M=4$ UIR `enhance/` sets & evaluation splits from Hugging Face:
- **Datasets**: https://huggingface.co/datasets/laputazz/R-Splatting-Datasets

(For SeaThru-NeRF raw `images/` and `sparse/`, download from the [official SeaThru-NeRF release](https://sea-thru-nerf.github.io/) and merge `enhance/` and the split files.)

```text
data/<scene>/
├── images/               # Original degraded views (appearance_id = 0)
├── enhance/              # M offline UIR-restored folders (appearance_id = 1..M)
│   ├── <uir_1>/
│   ├── <uir_2>/
│   └── ...
├── sparse/               # COLMAP sparse reconstruction
└── train_test_split.tsv  # Train/test split (falls back to LLFF holdout if absent)
```

## Training

```bash
# SeaThru-NeRF (15k iterations; schedule auto-scales by 15k/30k)
python train.py \
  --source_path data/Curasao \
  --scene_name Curasao \
  --model_path outputs/Curasao/rsplat \
  --resolution 1 \
  --iterations 15000 \
  --eval

# BlueCoral3D (30k iterations, bounded 10-image LRU buffer)
python train.py \
  --source_path data/BlueCoral3D/Scene1 \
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
- `--lambda_dvar 0.0` — disable ray depth-variance regularization $\mathcal{L}_{\mathrm{dv}}$
- `--max_enhanced 0` — train on original degraded views only ($M=0$)

## Rendering & Evaluation

At inference, all model parameters remain frozen and appearance latents are computed strictly from training views (zero test-time optimization):

```bash
# Render held-out test views, all M+1 cached appearances, SH diversity, and FPS
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --render_all_appearances \
  --compute_sh_diversity \
  --test_speed

# Sample novel 3D medium appearances from the Sinkhorn-OT generator
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --sample_appearance --seed 42

# Three-pillar primary evaluation (S_loc, UCIQE, 3D depth reprojection, SfM sparse depth, ColorChecker)
python eval_tmm.py \
  --scene_paths data/Curasao \
  --run_dirs outputs/Curasao/rsplat \
  --iteration 15000 \
  --output_json outputs/Curasao/eval.json

# Secondary degraded-view pixel metrics (PSNR / SSIM / LPIPS)
python metrics.py --model_paths outputs/Curasao/rsplat
```

## Verification Tests

```bash
PYTHONPATH=. python tests/test_rsplatting.py
```
