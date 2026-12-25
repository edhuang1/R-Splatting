<h1 align="center">From Restoration to Reconstruction:<br>Rethinking 3D Gaussian Splatting for Underwater Scenes</h1>

<p align="center">
  <a href="https://edhuang1.github.io/">Guoxi Huang</a><sup>1,2,*</sup>,&nbsp;
  Haoran Wang<sup>1</sup>,&nbsp;
  Ge Gao<sup>1</sup>,&nbsp;
  Zipeng Qi<sup>3</sup>,&nbsp;
  Wenjun Lu<sup>4</sup>,&nbsp;
  David R. Bull<sup>1</sup>,&nbsp;
  Nantheera Anantrasirichai<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>University of Bristol &nbsp;·&nbsp;
  <sup>2</sup>Aston University &nbsp;·&nbsp;
  <sup>3</sup>XYZ Embodied AI &nbsp;·&nbsp;
  <sup>4</sup>The University of Sydney
</p>

<p align="center">
  <a href="https://edhuang1.github.io/R-Splatting/"><img src="https://img.shields.io/badge/Project-Page-0e5a8a?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://edhuang1.github.io/R-Splatting/viewer/"><img src="https://img.shields.io/badge/Interactive%203D%20Studio-WebGL2-0f766e?logo=webgl&logoColor=white" alt="Interactive 3D WebGL2 Studio"></a>
  <a href="https://arxiv.org/abs/2509.17789"><img src="https://img.shields.io/badge/arXiv-2509.17789-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2509.17789"></a>
  <a href="https://huggingface.co/datasets/laputazz/R-Splatting-Datasets"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-BlueCoral3D%20%26%20Splits-e8792e" alt="BlueCoral3D & SeaThru-NeRF Splits"></a>
  <a href="https://huggingface.co/laputazz/R-Splatting"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-3D%20Checkpoints-f59e0b" alt="3D Checkpoints on Hugging Face"></a>
  <img src="https://img.shields.io/badge/Rendering-218%20FPS%20(RTX%204090)-5aa02c" alt="218 FPS Real-Time Rendering">
  <img src="https://img.shields.io/badge/Training-0.21%20GPU%20h-6f42c1" alt="0.21 GPU h Training">
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="R-Splatting Teaser" width="100%">
</p>

*(a) Preprocessing underwater views with a single 2D UIR model introduces cross-view inconsistencies and mid-water floating artifacts in 3DGS, whereas **R-Splatting** reconstructs crisp, floater-free 3D geometry by reconciling raw captures and multiple restored appearances over one raw-anchored scene. (b) Caching modulated spherical harmonics and Beer–Lambert medium parameters once per appearance renders diverse restored, raw, and reference-guided water conditions in real time (`218 FPS`).*

---

## Key Highlights

- **Multi-UIR 3D Fusion without Pretrained Backbones (`VSNF`)** — Factors intrinsic spherical-harmonic color adaptation and 3D Beer–Lambert transport (with a directional far-water veiling dome $B_\infty(\mathbf{d}, \mathbf{z}^m)$ and range coefficients $\boldsymbol{\beta}_d, \boldsymbol{\beta}_b$) onto a view-invariant hyperspherical appearance space $\mathbb{S}^{d_z-1}$. Evaluating VSNF **once per medium state** caches all modulated parameters, reducing per-view latency on Curaçao ($1795 \times 1189$) to `2.94 ms` steady-state (`218 FPS` across SeaThru-NeRF on an RTX 4090) and supporting zero-shot 3D appearance transfer from external optical references.
- **Per-Gaussian Stochastic Opacity (`PGSO`) & Raw-Anchored Geometry** — Calibrates bounded logit-space opacity reliability $\omega_i = \exp(-\gamma_\omega\sigma_i^2)$ from cross-view opacity-gradient sign conflict alongside raw-view geometric anchoring and single-pass ray depth-variance regularization $\mathcal{L}_{\mathrm{dv}}$ (`< 0.1 ms`), eliminating caustic- and enhancer-induced floaters without periodic global opacity resets that erode fine coral structures.
- **Physics-Calibrated `TRAC` Evaluation & `BlueCoral3D` Benchmark** — Introduces **Track-Referenced Assessment of Contrast (TRAC)** to evaluate rendered surface intensity ratios along multi-view 3D tracks against calibrated underwater light-transport fits and 17 photographic controls, paired with **BlueCoral3D**, a six-scene dataset capturing $360^\circ$ caustic coral orbits and close-up color-cast trajectories.

---

## Method Overview

<p align="center">
  <img src="assets/framework.png" alt="R-Splatting Architecture" width="100%">
</p>

Offline UIR models generate $M$ restored sets combined with raw underwater views ($M{+}1$ sets). Encoder $\mathcal{E}$ omits instance normalization and pools multi-scale spatial mean–std statistics onto $\mathbb{S}^{d_z-1}$, aligning same-appearance views via multi-positive contrastive supervision while an auxiliary sampler $G$ supports reference-free medium sampling. For any target appearance $\mathbf{z}^m$, VSNF evaluates **once** to cache modulated intrinsic SH $\widehat{sh}_i^m$ and 33-D medium parameters $(B_\infty, \boldsymbol{\beta}_d, \boldsymbol{\beta}_b)$ for analytic Beer–Lambert splatting over shared 3D Gaussians with PGSO reliability and an auxiliary depth-moment pass supplying transmittance $T_{\mathrm{end}}$ and depth variance $\mathcal{L}_{\mathrm{dv}}$.

---

## Visual & Quantitative Results

### Qualitative RGB & 3D Depth Comparisons

<p align="center">
  <img src="assets/qualitative_rgb.jpg" alt="Qualitative Comparisons on SeaThru-NeRF and BlueCoral3D" width="100%">
</p>

<p align="center">
  <img src="assets/qualitative_depth.jpg" alt="Qualitative 3D Depth Comparison" width="100%">
</p>

### Zero-Shot 3D Medium Appearance Synthesis & Physical Decomposition

<p align="center">
  <img src="assets/diverse_appearances.jpg" alt="Diverse 3D Medium Appearance Renderings on BlueCoral3D" width="100%">
</p>

*Zero-shot reference-guided 3D medium synthesis across wide-baseline views on BlueCoral3D (Scene 1): coral structures align seamlessly across diagonal band boundaries while far-field turbidity, pelagic depth falloff, and solar downwelling vary coherently in 3D.*

<p align="center">
  <img src="assets/medium_decomposition.jpg" alt="Physical 3D Medium Decomposition and Dehazing" width="100%">
</p>

*Physical 3D radiative-transfer decomposition on SeaThru-NeRF (Japanese Gardens) and BlueCoral3D (Scene 2), separating raw rendering $I^0$ into dehazed intrinsic radiance $J^0$, direct 3D transmission $T_d$, volumetric backscatter veil $B$, and multi-UIR restored radiance $J^{m^*}$.*

### Benchmark Summary (Full-Image Protocol without Test-Time Fitting)

| Benchmark | Method | Overall $\mathrm{TRAC}\uparrow$ | Mean $\mathrm{UCIQE}\uparrow$ | Mean SfM $\mathrm{AbsRel}\downarrow$ | $\epsilon_{\mathrm{geo}}\downarrow$ | Gray $\Delta E_{00}\downarrow$ / $\delta_1\uparrow$ | Train (GPU h)$\downarrow$ | FPS$\uparrow$ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **SeaThru-NeRF** *(4 scenes)* | 3DGS | 41.63 | 0.289 | 0.023 | 0.0158 | 12.22 | **0.19** | **265** |
| | UIR + 3DGS | 39.30 | 0.291 | 0.034 | 0.0180 | 12.16 | 0.20 | 238 |
| | SeaThru-NeRF | 37.63 | 0.256 | 0.213 | 0.0115 | 11.99 | 0.41 | <1 |
| | SeaSplat | 44.12 | **0.353** | **0.007** | **0.0044** | 12.88 | 2.02 | 137 |
| | UW-GS | 45.86 | 0.294 | 0.033 | 0.0133 | 11.66 | 0.50 | 30 |
| | WaterSplatting | 42.85 | 0.250 | 0.023 | 0.0127 | 12.79 | 0.58 | 143 |
| | **R-Splatting (Ours)** | **46.66** | 0.351 | 0.012 | 0.0126 | **10.33** | 0.21 | 218 |
| **BlueCoral3D** *(Scenes 1–4, $360^\circ$)* | 3DGS | 38.46 | 0.393 | 0.045 | 0.0208 | 0.971 | — | — |
| | UIR + 3DGS | 38.12 | 0.376 | 0.043 | 0.0203 | 0.968 | — | — |
| | SeaThru-NeRF | 12.12 | 0.367 | 0.063 | **0.0132** | 0.920 | — | — |
| | SeaSplat | 36.34 | 0.370 | **0.022** | 0.0188 | **0.995** | — | — |
| | UW-GS | 37.49 | 0.382 | 0.037 | 0.0189 | 0.965 | — | — |
| | WaterSplatting | 25.56 | 0.271 | 0.029 | 0.0161 | 0.984 | — | — |
| | RUSplatting | 37.75 | 0.390 | 0.054 | 0.0186 | 0.941 | — | — |
| | **R-Splatting (Ours)** | **39.12** | **0.404** | 0.029 | 0.0181 | 0.985 | — | — |

*(Column 7 reports submerged DGK color-chart neutral CIEDE2000 `Gray` $\Delta E_{00}\downarrow$ on SeaThru-NeRF and COLMAP SfM inlier ratio $\delta_1\uparrow$ on BlueCoral3D.)*

---

## Interactive WebGL2 3D Studio (`viewer/`)

`viewer/` is a **zero-dependency, zero-build-step** WebGL2 3D Gaussian Splatting studio (no `npm install` or bundler required):

1. **Try Online (Instant, Zero Install)**: Open **[edhuang1.github.io/R-Splatting/viewer](https://edhuang1.github.io/R-Splatting/viewer/)** in any WebGL2 browser to orbit across 8 preloaded **SeaThru-NeRF** and **BlueCoral3D 360°** checkpoints hosted on **[Hugging Face (`laputazz/R-Splatting`)](https://huggingface.co/laputazz/R-Splatting)**.
2. **Run Locally**: Any static HTTP server runs `viewer/` directly (benchmark scenes stream automatically from Hugging Face; offline, a procedural coral reef loads instead):
   ```bash
   python -m http.server 8792
   # Open http://127.0.0.1:8792/viewer/
   ```
   Click **Open** (or drag-and-drop onto the viewport) to inspect any local `point_cloud.ply` (including PGSO `opacity_eta`), exported `.npz` + `*_meta.json`, `.splat`, `cameras.json`, or a checkpoint folder.
3. **Export Your Own Trained R-Splatting Checkpoint (with All Cached VSNF Mediums)**:
   ```bash
   python scripts/export_web_scene.py \
     --model-path outputs/Curasao/rsplat \
     --source-path data/Curasao \
     --output viewer/scenes/my_curacao.npz
   # Drag viewer/scenes/my_curacao.npz + my_curacao_meta.json into the viewer (or click Open)
   ```

Key Studio Controls:
- **Live Cached VSNF Medium Switching (`M` key)**: Toggle instantaneously between **Auto-Selected Restored ($m^*$)**, **Raw Underwater ($m=0$)**, **Alternative UIR Priors**, and **Zero-Shot External Optical References**, or slide a continuous `0% → 100%` restoration blend & 3D Beer–Lambert $\gamma_d, \gamma_b$ multipliers.
- **3D Split-Screen Compare Wipe (`V` key)** & **7 Render Modes (`1`–`7` keys)**: Compare `Raw Underwater` vs `Restored` side-by-side while orbiting in 3D, or inspect `Full`, `Intrinsic`, `Transmittance`, `Backscatter`, `PGSO ω`, `Ellipsoids`, and `Depth` (`Alt+click` any Gaussian to inspect its 2σ 3D ellipsoid and per-band SH/VSNF stats).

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

## Rendering & Evaluation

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

# 2. Sample novel 3D medium appearances from the auxiliary latent sampler G
python render.py \
  --model_path outputs/Curasao/rsplat \
  --iteration 15000 \
  --skip_train \
  --sample_appearance --seed 42

# 3. Evaluate color-chart error, multi-view depth consistency, and SfM depth accuracy
python eval_tmm.py \
  --scene_paths data/Curasao \
  --run_dirs outputs/Curasao/rsplat \
  --iteration 15000 \
  --output_json outputs/Curasao/eval.json

# 4. Raw-medium novel-view pixel fidelity (PSNR / SSIM / LPIPS)
python metrics.py --model_paths outputs/Curasao/rsplat
```

### Verification Tests

```bash
PYTHONPATH=. python tests/test_rsplatting.py
```

---

## Citation

If you find **R-Splatting**, **TRAC**, or **BlueCoral3D** useful for your research, please consider citing our paper:

```bibtex
@article{huang2025rsplatting,
  title   = {From Restoration to Reconstruction: Rethinking {3D} {Gaussian} Splatting for Underwater Scenes},
  author  = {Huang, Guoxi and Wang, Haoran and Gao, Ge and Qi, Zipeng and Lu, Wenjun and Bull, David R. and Anantrasirichai, Nantheera},
  journal = {arXiv preprint arXiv:2509.17789},
  year    = {2025}
}
```

## Acknowledgements

This work was supported by the UKRI MyWorld Strength in Places Program (SIPF00006/1) and the EPSRC ECR International Collaboration Grants (EP/Y002490/1). R-Splatting builds upon [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [FastGS](https://github.com/fastgs/FastGS). We thank the authors of [SeaThru-NeRF](https://sea-thru-nerf.github.io/) and the baseline methods for making their datasets and implementations publicly available.
