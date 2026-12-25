# R-Splatting · 3D Underwater Radiance Studio

Zero-dependency, zero-build-step WebGL2 interactive 3D Gaussian Splatting viewer for **R-Splatting** (*From Restoration to Reconstruction: Rethinking 3D Gaussian Splatting for Underwater Scenes*). No `npm install` or bundler is required.

## Highlights

- **Real-Time Cached VSNF Multi-Medium Switching (`M` key / Left Dock)**: Switch instantaneously between **Auto-Selected Restored ($m^*$)**, **Raw Degraded Underwater ($m=0$)**, **Alternative UIR Priors** (`Semi-UIR`, `HybSens`, `PolyKernel`, `CWR`, `BEM-UColor`, `PUIE`), and **Zero-Shot External Optical References** with zero buffer re-uploads.
- **Continuous 3D Medium & Beer–Lambert Controls (Right Dock)**: Continuously blend `0% Raw → 100% Restored`, dial direct attenuation $\gamma_d \boldsymbol{\beta}_d^m$ and backscatter $\gamma_b \boldsymbol{\beta}_b^m$, and inspect the degree-2 SH directional far-water veiling dome $B_\infty(\mathbf{d}, \mathbf{z}^m)$.
- **Split-Screen 3D Compare Wipe (`V` key)**: Drag a live split-screen divider across the orbiting 3D scene to compare `Raw Underwater` vs `R-Splatting Restored` (or `Full` vs `Intrinsic` / `PGSO ω`).
- **7 Physical & Diagnostic Render Modes (`1`–`7` keys)**:
  1. `Full` — Complete radiative transfer equation (VSNF intrinsic SH + 3D Beer–Lambert + directional water dome)
  2. `Intrinsic` — Medium-free surface reflectance ($\gamma_d = \gamma_b = 0$)
  3. `Transmittance` — Wavelength-selective 3D range attenuation $\exp(-\tilde{d}_i \gamma_d \boldsymbol{\beta}_d^m)$
  4. `Backscatter` — Range-accumulated underwater scattering veil
  5. `PGSO ω` — Per-Gaussian Stochastic Opacity cross-view reliability gate $\omega_i = \exp(-\gamma_\omega \sigma_i^2)$
  6. `Ellipsoids` — 2σ EWA Gaussian footprint rings
  7. `Depth` — Camera-space log-depth map
- **Local File & Drag-and-Drop Support**: Drop any exported `rsplat .npz` (+ optional `*_meta.json`), R-Splatting / Inria `point_cloud.ply` (automatically parses `opacity_eta` PGSO reliability when present), `.splat`, `cameras.json`, or a whole checkpoint folder.

## Quick Start (Local)

Serve from the repository root with any static HTTP server (ES modules and Web Workers require `http://`, not `file://`):

```bash
python -m http.server 8792
# Open http://127.0.0.1:8792/viewer/
```

- Benchmark scenes stream automatically over HTTPS from **[huggingface.co/laputazz/R-Splatting](https://huggingface.co/laputazz/R-Splatting)**. To load a local manifest instead, open `http://127.0.0.1:8792/viewer/?manifest=scenes/manifest.json`.
- When completely offline, the viewer opens directly into a built-in procedural 3D coral reef preview and remains ready for local file drag-and-drop.

## Exporting Your Own Trained R-Splatting Checkpoint

To package a trained checkpoint with all cached VSNF medium appearances, adaptive CPS SH (`RGB8`), and COLMAP train/test camera poses:

```bash
python scripts/export_web_scene.py \
  --model-path outputs/Curasao/rsplat \
  --source-path data/Curasao \
  --output viewer/scenes/my_curacao.npz
```

Then either click **Open** (selecting `my_curacao.npz` and `my_curacao_meta.json`, or drag both onto the viewport).
