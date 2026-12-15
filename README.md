<h1 align="center">From Restoration to Reconstruction:<br>Rethinking 3D Gaussian Splatting for Underwater Scenes</h1>

<p align="center">
  <a href="https://edhuang1.github.io/">Guoxi Huang</a><sup>1,2,*</sup>,&nbsp;
  Haoran Wang<sup>2</sup>,&nbsp;
  Ge Gao<sup>2</sup>,&nbsp;
  Zipeng Qi<sup>3</sup>,&nbsp;
  Wenjun Lu<sup>4</sup>,&nbsp;
  David R. Bull<sup>2</sup>,&nbsp;
  Nantheera Anantrasirichai<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>Aston University &nbsp;·&nbsp;
  <sup>2</sup>University of Bristol &nbsp;·&nbsp;
  <sup>3</sup>XYZ Embodied AI &nbsp;·&nbsp;
  <sup>4</sup>The University of Sydney
</p>

<p align="center">
  <a href="https://github.com/edhuang1/R-Splatting"><img src="https://img.shields.io/badge/Code-PyTorch%20%2F%20CUDA-007ec6" alt="PyTorch / CUDA"></a>
  <a href="https://huggingface.co/datasets/laputazz/R-Splatting-Datasets"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-BlueCoral3D%20%26%20Splits-e8792e" alt="BlueCoral3D & SeaThru-NeRF Splits"></a>
  <img src="https://img.shields.io/badge/Rendering-218%20FPS%20(RTX%204090)-5aa02c" alt="218 FPS Real-Time Rendering">
  <img src="https://img.shields.io/badge/Training-0.21%20GPU%20h-6f42c1" alt="0.21 GPU h Training">
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="R-Splatting Teaser" width="100%">
</p>

*(a) Preprocessing underwater views with a single UIR model introduces cross-view inconsistencies and mid-water floating artifacts in 3DGS, whereas **R-Splatting** reconstructs crisp, consistent 3D geometry by fusing multiple restored appearances over one raw-anchored scene representation. (b) Caching modulated SH and radiative-transfer parameters once per appearance renders diverse restored styles alongside the raw medium in real time (218 FPS).*

---

## Highlights

- **Multi-UIR 3D Fusion without Pretrained Backbones (`VSNF`, 0.31M params)** — Couples per-Gaussian Beer–Lambert spherical-harmonic modulation with a directional far-water veiling dome $B_\infty(\mathbf{d}, \mathbf{z}^m)$ and analytic range transport $(\boldsymbol{\beta}_d, \boldsymbol{\beta}_b)$. Modulated SH coefficients are cached **once per appearance**, reducing per-view rendering to `2.94 ms` steady-state (`218 FPS` across SeaThru-NeRF on an RTX 4090).
- **View-Invariant Contrastive Latents & Balanced Sinkhorn-OT Generation** — Multi-scale spatial mean–std pooling, cross-view leave-one-out (LOO) prototype routing, and an entropic Sinkhorn optimal-transport generator learn view-invariant medium clusters from only $M{+}1 = 5\text{--}7$ discrete scene modes and support zero-shot reference appearance transfer.
- **Per-Gaussian Stochastic Opacity (`PGSO`) & Raw-Anchored Geometry** — Replaces periodic global opacity resets and 2D transient masks with conflict-calibrated 3D logit-space opacity reliability $\omega_i = \exp(-\gamma_\omega\sigma_i^2)$ and single-pass ray depth-variance regularization $\mathcal{L}_{\mathrm{dv}}$ (`< 0.1 ms`) to suppress caustic-induced floaters.
- **Zero-Leakage Three-Pillar Benchmark & `BlueCoral3D` Dataset** — Introduces a six-scene dynamic-caustic underwater dataset (**BlueCoral3D**) and a clean-GT-free evaluation suite jointly measuring restoration fidelity ($S_{\mathrm{loc}}$, UCIQE), 3D rigid depth reprojection consistency ($\epsilon_{\mathrm{geo}}$), and COLMAP SfM sparse-depth accuracy (`AbsRel`, $\delta_1$) alongside physical ColorChecker $\Delta E_{00}$.

---

## Method Overview

<p align="center">
  <img src="assets/framework.png" alt="R-Splatting Architecture" width="100%">
</p>

Offline UIR models generate $M$ restored sets combined with raw underwater views ($M{+}1$ sets). During training, encoder $\mathcal{E}$ maps views into per-appearance FIFO queues trained with multi-positive contrastive alignment, leave-one-out prototype routing, and a balanced Sinkhorn-OT generator $G$. For any fixed appearance $\mathbf{z}^m$, VSNF evaluates **once** to cache modulated intrinsic SH $\widehat{sh}_i^m$ and 33-D medium parameters $(B_\infty, \boldsymbol{\beta}_d, \boldsymbol{\beta}_b)$ for analytic Beer–Lambert transport, rendered over shared 3D Gaussians with PGSO reliability and an auxiliary depth-moment pass supplying transmittance $T_{\mathrm{end}}$ and depth variance $\mathcal{L}_{\mathrm{dv}}$.

---

## Visual & Quantitative Results

### Zero-Shot 3D Medium Appearance Synthesis & Physical Dehazing

<p align="center">
  <img src="assets/diverse_appearances.jpg" alt="Diverse 3D Medium Appearance Renderings on BlueCoral3D" width="100%">
</p>

*Zero-shot reference-guided 3D medium synthesis across wide-baseline views on BlueCoral3D (Scene 1): coral geometry continues seamlessly across diagonal bands while far-field turbidity, pelagic depth falloff, and solar downwelling vary coherently in 3D.*

<p align="center">
  <img src="assets/medium_decomposition.jpg" alt="Physical 3D Medium Decomposition and Dehazing" width="100%">
</p>

*Physical 3D radiative-transfer decomposition on heavily veiled views of SeaThru-NeRF (Japanese Gardens) and BlueCoral3D (Scene 2), separating raw rendering $I^0$ into dehazed intrinsic radiance $J^0$, 3D transmission $T_d$, volumetric backscatter veil $B$, and multi-UIR restored radiance $J^{m^*}$.*

### Benchmark Summary (Zero-Leakage Full-Image Protocol)

| Benchmark | Method | $S_{\mathrm{loc}}\uparrow$ | $\mathrm{UCIQE}\uparrow$ | SfM $\mathrm{AbsRel}\downarrow$ | $\epsilon_{\mathrm{geo}}\downarrow$ | $\Delta E_{00}\downarrow$ / $\delta_1\uparrow$ | Train (GPU h)$\downarrow$ | FPS$\uparrow$ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **SeaThru-NeRF** *(4-scene mean)* | SeaThru-NeRF | 0.419 | 0.256 | 0.213 | 0.0115 | 11.99 | 0.41 | <1 |
| | UW-GS | 0.674 | 0.294 | 0.033 | 0.0133 | 11.66 | 0.50 | 30 |
| | WaterSplatting | 0.669 | 0.250 | 0.023 | 0.0127 | 12.79 | 0.58 | 143 |
| | SeaSplat | 0.667 | **0.353** | **0.006** | **0.0044** | 12.88 | 2.02 | 137 |
| | RUSplatting | **0.675** | 0.319 | 0.037 | 0.0129 | 11.18 | 0.37 | 42 |
| | **R-Splatting (Ours)** | 0.670 | 0.351 | 0.012 | 0.0126 | **10.33** | **0.21** | **218** |
| **BlueCoral3D** *(Scenes 1–4 mean)* | SeaThru-NeRF | 0.167 | 0.367 | 0.063 | **0.0132** | 0.920 | — | — |
| | UW-GS | 0.542 | 0.382 | 0.037 | 0.0189 | 0.965 | — | — |
| | WaterSplatting | 0.465 | 0.271 | 0.029 | 0.0161 | 0.984 | — | — |
| | SeaSplat | 0.526 | 0.370 | **0.022** | 0.0188 | **0.995** | — | — |
| | RUSplatting | 0.528 | 0.390 | 0.054 | 0.0186 | 0.941 | — | — |
| | **R-Splatting (Ours)** | **0.555** | **0.404** | 0.029 | 0.0181 | 0.985 | — | — |

*(For SeaThru-NeRF, column 7 reports Macbeth ColorChecker $\Delta E_{00}\downarrow$; for BlueCoral3D, column 7 reports COLMAP SfM inlier accuracy $\delta_1\uparrow$.)*

---

## Installation

```bash
git clone https://github.com/edhuang1/R-Splatting.git
cd R-Splatting

conda env create -f environment.yml
conda activate rsplatting

pip install submodules/diff-gaussian-rasterization_fastgs \
            submodules/fused-ssim \
            submodules/simple-knn
```

---

## Datasets (`BlueCoral3D` & `SeaThru-NeRF`)

Download **BlueCoral3D** (6 dynamic-illumination underwater scenes with $M=6$ UIR `enhance/` sets) and the **SeaThru-NeRF** $M=4$ UIR `enhance/` sets & evaluation splits from Hugging Face:

- **Dataset Repository**: [huggingface.co/datasets/laputazz/R-Splatting-Datasets](https://huggingface.co/datasets/laputazz/R-Splatting-Datasets)

*(For SeaThru-NeRF raw `images/` and `sparse/`, download from the [official SeaThru-NeRF release](https://sea-thru-nerf.github.io/) and merge `enhance/` and the split files.)*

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

---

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

<details>
<summary><b>Ablation Flags</b></summary>

- `--disable_use_vsnf` — disable VSNF
- `--disable_use_pgso` — disable PGSO
- `--use_por` — enable Periodic Opacity Resetting (disabled by default)
- `--disable_pgso_use_gate` / `--disable_pgso_use_target` / `--disable_pgso_use_bound` — PGSO internal ablations
- `--lambda_dvar 0.0` — disable ray depth-variance regularization $\mathcal{L}_{\mathrm{dv}}$
- `--max_enhanced 0` — train on original degraded views only ($M=0$)

</details>

---

## Rendering & Three-Pillar Evaluation

At inference, all model parameters remain frozen and appearance latents are computed strictly from training views (zero test-time optimization):

```bash
# 1. Render held-out test views, all M+1 cached appearances, SH diversity, and steady-state FPS
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --render_all_appearances \
  --compute_sh_diversity \
  --test_speed

# 2. Sample novel 3D medium appearances from the Sinkhorn-OT generator
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --sample_appearance --seed 42

# 3. Three-pillar primary evaluation (S_loc, UCIQE, 3D depth reprojection, SfM depth, ColorChecker)
python eval_tmm.py \
  --scene_paths data/Curasao \
  --run_dirs outputs/Curasao/rsplat \
  --iteration 15000 \
  --output_json outputs/Curasao/eval.json

# 4. Secondary degraded-view pixel metrics (PSNR / SSIM / LPIPS)
python metrics.py --model_paths outputs/Curasao/rsplat
```

### Verification Tests

```bash
PYTHONPATH=. python tests/test_rsplatting.py
```

---

## Citation

If you find **R-Splatting** or **BlueCoral3D** useful for your research, please consider citing our paper:

```bibtex
@article{huang2026rsplatting,
  title   = {From Restoration to Reconstruction: Rethinking 3D Gaussian Splatting for Underwater Scenes},
  author  = {Huang, Guoxi and Wang, Haoran and Gao, Ge and Qi, Zipeng and Lu, Wenjun and Bull, David R. and Anantrasirichai, Nantheera},
  year    = {2026}
}
```

## Acknowledgements

R-Splatting builds upon [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [FastGS](https://github.com/fastgs/FastGS). We thank the authors of [SeaThru-NeRF](https://sea-thru-nerf.github.io/) and the baseline methods for making their datasets and implementations publicly available.
