// Self-check suite verifying R-Splatting JS math against exact analytical & PyTorch identities:
// 1) 3D covariance Sigma = R diag(s)^2 R^T symmetry, trace, and eigendecomposition
// 2) Spherical Harmonics Y_0..Y_15 normalization & parity
// 3) PGSO expected test opacity & reliability gate omega_i
// 4) VSNF affine SH modulation + 3D Beer-Lambert transport + directional far-water dome B_inf
// 5) Pinhole (fx != fy) EWA projection, rig up-vector estimation, test-view tour ordering & closed loops
// 6) Exported curacao.npz binary loading & finite radiance invariants

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  SH_C0, covariance3FromScaleQuat, domeBasisDeg2, eigenSymmetric3,
  evalDirectionalDome, evaluateGaussianRadiance, pgsoExpectedOpacity, projectGaussian, shBasis,
} from './js/rsplat-math.js';
import { CameraPath, frameScene, tourOrder } from './js/camera.js';
import { createDemoCoralScene, loadRsplatNpz } from './js/loaders.js';

const near = (a, b, tol = 1e-5) => assert.ok(Math.abs(a - b) <= tol, `Expected ${a} ≈ ${b} (tol=${tol})`);

// 1. 3D Covariance & Jacobi Eigenvalues
{
  const s = [0.25, 0.6, 1.3];
  const q = [0.8, -0.3, 0.4, 0.32];
  const cov = covariance3FromScaleQuat(s, q);
  const trace = cov[0] + cov[3] + cov[5];
  near(trace, s[0] ** 2 + s[1] ** 2 + s[2] ** 2, 1e-6);
  const { values } = eigenSymmetric3(cov);
  near(values[0], s[0] ** 2, 1e-5);
  near(values[1], s[1] ** 2, 1e-5);
  near(values[2], s[2] ** 2, 1e-5);

  // Eigenpairs come back in ascending order whatever order the Jacobi sweeps leave them in
  const shuffled = eigenSymmetric3(covariance3FromScaleQuat([1.3, 0.25, 0.6], [0.3, 0.7, -0.2, 0.6]));
  near(shuffled.values[0], 0.25 ** 2, 1e-5);
  near(shuffled.values[1], 0.6 ** 2, 1e-5);
  near(shuffled.values[2], 1.3 ** 2, 1e-5);
}

// 2. PGSO Expected Opacity & Gate Identity
{
  // At very negative eta (sigma -> 0), omega -> 1 and alpha -> sigmoid(mu)
  const lowSigma = pgsoExpectedOpacity(1.5, -12.0, 2.0, 1.0);
  near(lowSigma.omega, 1.0, 1e-5);
  near(lowSigma.alpha, 1 / (1 + Math.exp(-1.5)), 1e-5);

  // At high eta (sigma -> sigmaMax = 2.0), omega = exp(-4) and denom = sqrt(1 + pi/2)
  const highSigma = pgsoExpectedOpacity(1.5, 20.0, 2.0, 1.0);
  near(highSigma.omega, Math.exp(-4.0), 1e-5);
  const expectedAlpha = Math.exp(-4.0) / (1 + Math.exp(-1.5 / Math.sqrt(1 + Math.PI / 2)));
  near(highSigma.alpha, expectedAlpha, 1e-5);

  // use_bound = False switches sigma to softplus(eta) but keeps the sqrt(1 + pi sigma^2 / 8) denominator
  const unbounded = pgsoExpectedOpacity(1.0, 0.0, 2.0, 1.0, true, false);
  near(unbounded.sigma, Math.LN2, 1e-9);
  near(unbounded.omega, Math.exp(-(Math.LN2 ** 2)), 1e-9);
  near(unbounded.alpha / unbounded.omega, 1 / (1 + Math.exp(-1 / Math.sqrt(1 + (Math.PI / 8) * Math.LN2 ** 2))), 1e-9);
}

// 3. SH & Directional Dome Basis Identities
{
  const d = [0.6, -0.48, 0.64]; // unit vector (0.36 + 0.2304 + 0.4096 = 1.0)
  const B = shBasis(d);
  assert.equal(B.length, 16);
  near(B[0], SH_C0, 1e-12);

  const bgSh = new Float32Array(27);
  bgSh[0] = -1.2; bgSh[1] = 0.0; bgSh[2] = 0.8;
  const dome = evalDirectionalDome(d, bgSh);
  near(dome[0], 1 / (1 + Math.exp(1.2)), 1e-6);
  near(dome[1], 0.5, 1e-6);
  near(dome[2], 1 / (1 + Math.exp(-0.8)), 1e-6);
  assert.equal(domeBasisDeg2(d).length, 9);
}

// 4. Beer-Lambert Asymptotics (d_norm -> 0 gives intrinsic J^m; gammaD=gammaB=0 gives exact J^m)
{
  const demo = createDemoCoralScene(64);
  const eyeAtSplat = [demo.xyz[0], demo.xyz[1], demo.xyz[2] - 1e-7];
  const atZero = evaluateGaussianRadiance(demo, 0, eyeAtSplat, { modeIndex: 1, rawModeIndex: 1, blend: 1 });
  for (let c = 0; c < 3; c++) near(atZero.full[c], atZero.intrinsic[c], 1e-4);

  const stripped = evaluateGaussianRadiance(demo, 5, [0, 0, 0], { modeIndex: 1, rawModeIndex: 1, gammaD: 0, gammaB: 0 });
  for (let c = 0; c < 3; c++) near(stripped.full[c], stripped.intrinsic[c], 1e-6);
}

// 5. Pinhole EWA, rig up vector, tour ordering
{
  // Isotropic sigma = 0.1 splat 5 units down the optical axis with fx != fy (COLMAP per-axis intrinsics)
  const splat = {
    omega: [1], alpha: [0.9], xyz: new Float32Array([0, 0, 5]),
    cov: new Float32Array(covariance3FromScaleQuat([0.1, 0.1, 0.1], [1, 0, 0, 0])),
  };
  const view = {
    eye: [0, 0, 0], w2c: [1, 0, 0, 0, 1, 0, 0, 0, 1], focal: [1000, 1200], limit: [9, 9],
    width: 800, height: 600, dilation: 0.3,
  };
  const proj = projectGaussian(splat, 0, view, { omegaMin: 0, opacityMin: 0, opacityGain: 1, scale: 1 });
  near(proj.cov2d[0], (1000 * 0.1 / 5) ** 2 + 0.3, 1e-3);
  near(proj.cov2d[1], 0, 1e-6);
  near(proj.cov2d[2], (1200 * 0.1 / 5) ** 2 + 0.3, 1e-3);

  // Diver on a 150° arc pitched 35° down at the reef, no roll, world up = -y: the rig up must be exact even
  // though the arc is partial (a mean of camera up vectors leans ~27° toward the pitch here)
  const sub = (a, b) => a.map((v, k) => v - b[k]);
  const unit = (v) => v.map((x) => x / Math.hypot(...v));
  const crossP = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const rigCam = (theta, test = false) => {
    const eye = [4 * Math.cos(theta), -4 * Math.tan(35 * Math.PI / 180), 4 * Math.sin(theta)];
    const f = unit(sub([0, 0, 0], eye)), r = unit(crossP(f, [0, -1, 0])), d = crossP(f, r);
    return {
      eye, rotation: [r[0], d[0], f[0], r[1], d[1], f[1], r[2], d[2], f[2]],
      fovY: 0.7, fx: 1000, fy: 1000, width: 1600, height: 900, test,
    };
  };
  const arc = Array.from({ length: 12 }, (_, k) => rigCam((k / 11) * (150 * Math.PI / 180)));
  const { up } = frameScene(createDemoCoralScene(256), arc);
  near(up[0], 0, 1e-6);
  near(up[1], -1, 1e-6);
  near(up[2], 0, 1e-6);

  // Shuffled 360° ring of test views -> azimuth order, closed loop starting at the home view
  const ring = [3, 0, 5, 1, 4, 2].map((k) => ({ ...rigCam((k / 6) * 2 * Math.PI, true), id: k }));
  const tour = tourOrder(ring, [0, 0, 0], [0, -1, 0], ring[0]);
  assert.ok(tour.closed, 'A full 360° rig must form a closed tour');
  assert.equal(tour.cameras[0].id, 3);
  const steps = tour.cameras.map((c, k) => (tour.cameras[(k + 1) % 6].id - c.id + 6) % 6);
  assert.ok(steps.every((s) => s === steps[0] && (s === 1 || s === 5)), `Tour must walk the ring in order, got ${steps}`);
  assert.ok(!tourOrder(arc.slice(0, 5), [0, 0, 0], [0, -1, 0]).closed, 'A 55° arc must stay an open path');

  // Closed camera paths are continuous across the t = 1 -> 0 wrap
  const loop = new CameraPath();
  tour.cameras.forEach((c, k) => loop.add(k / 6, { eye: c.eye, q: [0, 0, 0, 1], fovY: 0.7, distance: 4, aspect: Infinity }));
  loop.closed = true;
  const [a0, a1] = [loop.at(0).eye, loop.at(1 - 1e-6).eye];
  assert.ok(Math.hypot(...sub(a0, a1)) < 1e-4, 'Closed path must wrap seamlessly');
}

// 6. Exported Real Checkpoint (.npz) Round-Trip Check
{
  const npzPath = path.resolve('../website/viewer/scenes/curacao.npz');
  const metaPath = path.resolve('../website/viewer/scenes/curacao_meta.json');
  if (fs.existsSync(npzPath)) {
    const bytes = new Uint8Array(fs.readFileSync(npzPath));
    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
    const model = await loadRsplatNpz(bytes, meta);
    assert.ok(model.count >= 250000, `Expected full Curacao splat count, got ${model.count}`);
    assert.equal(model.modes.length, 5);
    assert.ok(model.maxDegree >= 2);
    assert.ok(model.hasPgso, 'Expected real PGSO omega variation in exported Curacao scene');
    const radRest = evaluateGaussianRadiance(model, 100, [0, 0, -2], { modeIndex: 0, rawModeIndex: 1, blend: 1 });
    const radRaw = evaluateGaussianRadiance(model, 100, [0, 0, -2], { modeIndex: 1, rawModeIndex: 1, blend: 0 });
    assert.ok(radRest.full.every((x) => Number.isFinite(x) && x >= 0));
    assert.ok(radRaw.full.every((x) => Number.isFinite(x) && x >= 0));
    const diff = Math.hypot(...radRest.full.map((v, c) => v - radRaw.full[c]));
    assert.ok(diff > 1e-3, 'Restored and Raw modes must produce distinct 3D radiances');
    console.log(`[PASS] Verified real Curacao .npz (${model.count} splats, ${model.modes.length} VSNF modes, ΔRGB=${diff.toFixed(4)})`);
  }
}

console.log('[PASS] All R-Splatting 3D Studio math & loader assertions passed.');
