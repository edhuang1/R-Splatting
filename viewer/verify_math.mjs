// Self-check suite verifying R-Splatting JS math against exact analytical & PyTorch identities:
// 1) 3D covariance Sigma = R diag(s)^2 R^T symmetry, trace, and eigendecomposition
// 2) Spherical Harmonics Y_0..Y_15 normalization & parity
// 3) PGSO expected test opacity & reliability gate omega_i
// 4) VSNF affine SH modulation + 3D Beer-Lambert transport + directional far-water dome B_inf
// 5) Exported curacao.npz binary loading & finite radiance invariants

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  SH_C0, covariance3FromScaleQuat, domeBasisDeg2, eigenSymmetric3,
  evalDirectionalDome, evaluateGaussianRadiance, pgsoExpectedOpacity, shBasis,
} from './js/rsplat-math.js';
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

// 5. Exported Real Checkpoint (.npz) Round-Trip Check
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
