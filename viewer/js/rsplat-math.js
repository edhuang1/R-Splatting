// R-Splatting 3D math: 3D Gaussian covariance, Spherical Harmonics (deg 0..3) with Compact Prefix
// Storage (CPS), VSNF cached affine SH modulation (v_i^m, b_i^m), 3D Beer-Lambert range transport,
// degree-2 SH directional far-water veiling dome B_inf(d, z^m), and PGSO expected opacity.

export const SH_C0 = 0.28209479177387814;
export const SH_C1 = 0.4886025119029199;
export const SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396];
export const SH_C3 = [
  -0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
  -0.4570457994644658, 1.445305721320277, -0.5900435899266435,
];

// Match CUDA diff_gaussian_rasterization / FastGS near-plane culling (p_view.z <= 0.2f)
export const NEAR_Z = 0.2;
export const PIXEL_VARIANCE = 0.3;
export const FRUSTUM_SLACK = 1.3;
export const FOOTPRINT_SIGMA = 3.0;
export const RING_SIGMA = 2.0;
export const MAX_ALPHA = 0.99;
export const MIN_ALPHA = 1 / 255;

export const PREFIX_ROWS = [0, 3, 8, 15];
export const SH_BAND_NAMES = ['DC (ℓ=0)', 'ℓ = 1 (3)', 'ℓ = 2 (5)', 'ℓ = 3 (7)'];
export const SH_BAND_RANGES = [[0, 0], [0, 3], [3, 8], [8, 15]];

const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));

/** GaussianModel.get_opacity_effective (eval): use_bound only selects how sigma is parameterized. */
export function pgsoExpectedOpacity(mu, eta, sigmaMax = 2.0, gammaOmega = 1.0, useGate = true, useBound = true) {
  const sigma = useBound ? sigmaMax * sigmoid(eta) : softplus(eta);
  const omega = useGate ? Math.exp(-gammaOmega * sigma * sigma) : 1.0;
  const alpha = omega * sigmoid(mu / Math.sqrt(1 + (Math.PI / 8) * sigma * sigma));
  return { alpha, omega, sigma };
}

export function covariance3FromScaleQuat([sx, sy, sz], [qw, qx, qy, qz]) {
  const n = Math.hypot(qw, qx, qy, qz) || 1;
  const w = qw / n, x = qx / n, y = qy / n, z = qz / n;
  const r00 = (1 - 2 * (y * y + z * z)) * sx, r01 = 2 * (x * y - w * z) * sy, r02 = 2 * (x * z + w * y) * sz;
  const r10 = 2 * (x * y + w * z) * sx,       r11 = (1 - 2 * (x * x + z * z)) * sy, r12 = 2 * (y * z - w * x) * sz;
  const r20 = 2 * (x * z - w * y) * sx,       r21 = 2 * (y * z + w * x) * sy,       r22 = (1 - 2 * (x * x + y * y)) * sz;
  return [
    r00 * r00 + r01 * r01 + r02 * r02,
    r00 * r10 + r01 * r11 + r02 * r12,
    r00 * r20 + r01 * r21 + r02 * r22,
    r10 * r10 + r11 * r11 + r12 * r12,
    r10 * r20 + r11 * r21 + r12 * r22,
    r20 * r20 + r21 * r21 + r22 * r22,
  ];
}

export function shBasis([x, y, z]) {
  const xx = x * x, yy = y * y, zz = z * z;
  return [
    SH_C0,
    -SH_C1 * y, SH_C1 * z, -SH_C1 * x,
    SH_C2[0] * x * y, SH_C2[1] * y * z, SH_C2[2] * (2 * zz - xx - yy), SH_C2[3] * x * z, SH_C2[4] * (xx - yy),
    SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * x * y * z, SH_C3[2] * y * (4 * zz - xx - yy),
    SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy), SH_C3[4] * x * (4 * zz - xx - yy),
    SH_C3[5] * z * (xx - yy), SH_C3[6] * x * (xx - 3 * yy),
  ];
}

export function domeBasisDeg2([x, y, z]) {
  return [1, y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y];
}

export function evalDirectionalDome(dir, bgSh) {
  const phi = domeBasisDeg2(dir);
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let logit = 0;
    for (let k = 0; k < 9; k++) logit += phi[k] * bgSh[k * 3 + c];
    out[c] = sigmoid(logit);
  }
  return out;
}

/** Decodes VSNF (v_i^m, b_i^m) on-demand for Gaussian i in mode m. */
export function decodeGaussianVsnf(model, m, i) {
  const mode = model.modes[m] || model.modes[0];
  const mIdx = Math.min(m, model.modes.length - 1);
  const o = (mIdx * model.count + i) * 3;
  const v = [0, 1, 2].map((c) => (model.modeVU8[o + c] / 255) * mode.vSpan[c] + mode.vMin[c]);
  const b = [0, 1, 2].map((c) => (model.modeBU8[o + c] / 255) * mode.bSpan[c] + mode.bMin[c]);
  return { v, b };
}

/** Decodes non-DC CPS SH row r (0 <= r < activeRows) on-demand for Gaussian i. */
export function decodeGaussianShRow(model, i, r) {
  const o = (model.shRowPtr[i] + r) * 3;
  return [0, 1, 2].map((c) => ((model.shU8[o + c] - 128) / 127) * model.shScale[r * 3 + c]);
}

export function evaluateGaussianRadiance(model, i, eye, {
  modeIndex = 0, rawModeIndex = 0, blend = 1, shCap = 3, gammaD = 1, gammaB = 1,
} = {}) {
  const px = model.xyz[i * 3] - eye[0], py = model.xyz[i * 3 + 1] - eye[1], pz = model.xyz[i * 3 + 2] - eye[2];
  const dist = Math.hypot(px, py, pz);
  const inv = 1 / Math.max(dist, 1e-6);
  const dir = [px * inv, py * inv, pz * inv];
  const dNorm = Math.min(5.0, Math.max(0.0, dist / Math.max(model.sDepth || 1.0, 1e-4)));

  const mAIdx = Math.min(rawModeIndex, model.modes.length - 1);
  const mBIdx = Math.min(modeIndex, model.modes.length - 1);
  const mA = model.modes[mAIdx];
  const mB = model.modes[mBIdx];
  const modA = decodeGaussianVsnf(model, mAIdx, i);
  const modB = decodeGaussianVsnf(model, mBIdx, i);
  const s = mAIdx === mBIdx ? 1 : blend;
  const mix = (a, b) => a + (b - a) * s;

  const v = [0, 1, 2].map((c) => mix(modA.v[c], modB.v[c]));
  const b = [0, 1, 2].map((c) => mix(modA.b[c], modB.b[c]));
  const bgSh = Float32Array.from({ length: 27 }, (_, k) => mix(mA.bgSh[k], mB.bgSh[k]));
  const betaD = [0, 1, 2].map((c) => mix(mA.betaD[c], mB.betaD[c]) * gammaD);
  const betaB = [0, 1, 2].map((c) => mix(mA.betaB[c], mB.betaB[c]) * gammaB);

  const basis = shBasis(dir);
  const deg = Math.min(shCap, model.shLevels[i]);
  const activeRows = PREFIX_ROWS[deg];

  const rest = [0, 0, 0];
  for (let r = 0; r < activeRows; r++) {
    const row = decodeGaussianShRow(model, i, r);
    rest[0] += basis[r + 1] * row[0];
    rest[1] += basis[r + 1] * row[1];
    rest[2] += basis[r + 1] * row[2];
  }

  const jRaw = [0, 1, 2].map((c) => SH_C0 * (model.dc[i * 3 + c] * v[c] + b[c]) + rest[c] * v[c] + 0.5);
  const bInf = evalDirectionalDome(dir, bgSh);
  const tD = [0, 1, 2].map((c) => Math.exp(-dNorm * betaD[c]));
  const wB = [0, 1, 2].map((c) => 1 - Math.exp(-dNorm * betaB[c]));
  const intrinsic = jRaw.map((x) => Math.max(x, 0));
  const veil = [0, 1, 2].map((c) => bInf[c] * wB[c]);
  const full = [0, 1, 2].map((c) => Math.max(jRaw[c] * tD[c] + veil[c], 0));
  return { full, intrinsic, tD, veil, bInf, v, b, dNorm };
}

export function shBandNorms(model, i) {
  const dcNorm = Math.hypot(model.dc[i * 3], model.dc[i * 3 + 1], model.dc[i * 3 + 2]);
  const out = [dcNorm];
  const level = model.shLevels[i];
  for (let deg = 1; deg <= 3; deg++) {
    if (level < deg) {
      out.push(null);
      continue;
    }
    const [from, to] = SH_BAND_RANGES[deg];
    let sumSq = 0;
    for (let r = from; r < to; r++) {
      const row = decodeGaussianShRow(model, i, r);
      sumSq += row[0] ** 2 + row[1] ** 2 + row[2] ** 2;
    }
    out.push(Math.sqrt(sumSq));
  }
  return out;
}

export function eigenSymmetric3([a00, a01, a02, a11, a12, a22]) {
  const A = [[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const PAIRS = [[0, 1], [0, 2], [1, 2]];
  for (let step = 0; step < 15; step++) {
    const [p, q] = PAIRS.reduce((best, pair) => (Math.abs(A[pair[0]][pair[1]]) > Math.abs(A[best[0]][best[1]]) ? pair : best));
    if (Math.abs(A[p][q]) < 1e-12) break;
    const tau = (A[q][q] - A[p][p]) / (2 * A[p][q]);
    const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.hypot(1, tau));
    const c = 1 / Math.hypot(1, t), s = t * c;
    for (let k = 0; k < 3; k++) {
      if (k !== p && k !== q) [A[k][p], A[p][k], A[k][q], A[q][k]] = [c * A[k][p] - s * A[k][q], c * A[k][p] - s * A[k][q], s * A[k][p] + c * A[k][q], s * A[k][p] + c * A[k][q]];
      [V[k][p], V[k][q]] = [c * V[k][p] - s * V[k][q], s * V[k][p] + c * V[k][q]];
    }
    [A[p][p], A[q][q], A[p][q], A[q][p]] = [A[p][p] - t * A[p][q], A[q][q] + t * A[p][q], 0, 0];
  }
  const order = [0, 1, 2].sort((i, j) => A[i][i] - A[j][j]);
  return { values: order.map((i) => A[i][i]), vectors: order.map((i) => [V[0][i], V[1][i], V[2][i]]) };
}

/** CPU mirror of SPLAT_VERTEX: pinhole (fx, fy) EWA projection with the reference 1.3 tan(FoV) slope clamp. */
export function projectGaussian(model, i, view, display) {
  const { eye, w2c, focal: [fx, fy], width, height } = view;
  const [limX, limY] = view.limit || [FRUSTUM_SLACK * width / (2 * fx), FRUSTUM_SLACK * height / (2 * fy)];
  const dilation = view.dilation ?? PIXEL_VARIANCE;
  const omega = model.omega[i];
  if (omega < (display.omegaMin || 0)) return null;
  let opacity = model.alpha[i];
  if (opacity < display.opacityMin) return null;
  opacity = Math.min(opacity * display.opacityGain, 1);
  if (opacity < MIN_ALPHA) return null;

  const d = [model.xyz[i * 3] - eye[0], model.xyz[i * 3 + 1] - eye[1], model.xyz[i * 3 + 2] - eye[2]];
  const row = (r) => w2c.slice(r * 3, r * 3 + 3);
  const cam = [dot3(row(0), d), dot3(row(1), d), dot3(row(2), d)];
  if (cam[2] <= NEAR_Z) return null;

  const sx = Math.min(limX, Math.max(-limX, cam[0] / cam[2])), sy = Math.min(limY, Math.max(-limY, cam[1] / cam[2]));
  const k = display.scale / cam[2];
  const u = row(0).map((v, c) => fx * k * (v - sx * row(2)[c]));
  const v = row(1).map((v, c) => fy * k * (v - sy * row(2)[c]));
  const [c00, c01, c02, c11, c12, c22] = model.cov.subarray(i * 6, i * 6 + 6);
  const quad = (p, q) => p[0] * (c00 * q[0] + c01 * q[1] + c02 * q[2])
    + p[1] * (c01 * q[0] + c11 * q[1] + c12 * q[2]) + p[2] * (c02 * q[0] + c12 * q[1] + c22 * q[2]);
  return {
    x: width / 2 + fx * cam[0] / cam[2],
    y: height / 2 + fy * cam[1] / cam[2],
    depth: cam[2],
    opacity,
    cov2d: [quad(u, u) + dilation, quad(u, v), quad(v, v) + dilation],
  };
}

export function ellipsoidRings(model, i, steps = 32) {
  const { values, vectors } = eigenSymmetric3(model.cov.subarray(i * 6, i * 6 + 6));
  const radii = values.map((v) => RING_SIGMA * Math.sqrt(Math.max(v, 0)));
  const center = model.xyz.subarray(i * 3, i * 3 + 3);
  return [[0, 1], [0, 2], [1, 2]].map(([a, b]) => Array.from({ length: steps + 1 }, (_, k) => {
    const theta = 2 * Math.PI * k / steps, ca = Math.cos(theta) * radii[a], cb = Math.sin(theta) * radii[b];
    return [0, 1, 2].map((c) => center[c] + ca * vectors[a][c] + cb * vectors[b][c]);
  }));
}
