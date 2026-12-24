# R-Splatting · 3D Underwater Radiance Studio

Zero-dependency, zero-build-step WebGL2 interactive 3D Gaussian Splatting viewer for **R-Splatting** (*From Restoration to Reconstruction: Rethinking 3D Gaussian Splatting for Underwater Scenes*).

## Highlights

- **Real-Time Cached VSNF Multi-Medium Switching (`M` key / Left Dock)**: Switch instantaneously between **Auto-Selected Restored ($m^*$)**, **Raw Degraded Underwater ($m=0$)**, **Alternative UIR Priors** (`Semi-UIR`, `HybSens`, `PolyKernel`, `CWR`, `BEM-UColor`, `PUIE`), and **Zero-Shot External Optical References** with zero buffer re-uploads.
- **Continuous 3D Medium & Beer–Lambert Controls (Right Dock)**: Continuously blend `0% Raw → 100% Restored`, dial direct attenuation $\gamma_d \boldsymbol{\beta}_d^m$ and backscatter $\gamma_b \boldsymbol{\beta}_b^m$, and inspect the degree-2 SH directional far-water veiling dome $B_\infty(\mathbf{d}, \mathbf{z}^m)$.
- **Split-Screen 3D Compare Wipe (`V` key)**: Drag a live split-screen divider across the orbiting 3D scene to compare `Raw Underwater` vs `R-Splatting Restored` (or `Full Render` vs `Medium-Free Intrinsic J^m` / `PGSO Reliability ω`).
- **7 Physical & Diagnostic Render Modes (`1`–`7` keys)**:
  1. `Full Render` — Complete radiative transfer equation (VSNF intrinsic SH + 3D Beer–Lambert + directional water dome)
  2. `Intrinsic J^m` — Medium-free surface reflectance ($\gamma_d = \gamma_b = 0$)
  3. `Transmission T_d` — Wavelength-selective 3D range attenuation $\exp(-\tilde{d}_i \gamma_d \boldsymbol{\beta}_d^m)$
  4. `Backscatter Veil` — Range-accumulated underwater scattering veil
  5. `PGSO ω` — Per-Gaussian Stochastic Opacity cross-view reliability gate $\omega_i = \exp(-\gamma_\omega \sigma_i^2)$
  6. `Ellipsoids` — 2σ EWA Gaussian footprint rings
  7. `3D Depth` — Camera-space log-depth map
- **Local File & Drag-and-Drop Support**: Drop any exported `rsplat .npz`, R-Splatting / Inria `point_cloud.ply` (automatically parses `opacity_eta` PGSO reliability when present), `.splat`, or `cameras.json`.

## Running Locally

Serve from the repository root (or `website/` folder if viewing exported benchmark scenes):

```bash
python -m http.server 8792
# Open http://127.0.0.1:8792/viewer/
```

## Exporting Your Own Trained R-Splatting Checkpoint

```bash
python scripts/export_web_scene.py \
    --model-path outputs/sota_seathru/Curasao \
    --source-path data/Curasao \
    --output viewer/scenes/curacao.npz
```
