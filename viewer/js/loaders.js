// Loaders for R-Splatting WebGL2 scenes (v2 CPS + RGB8 & v1 float16 .npz), R-Splatting / Inria 3DGS
// .ply (including PGSO opacity_eta), .splat, cameras.json, and built-in procedural coral demo.

import { PREFIX_ROWS, SH_C0, covariance3FromScaleQuat, pgsoExpectedOpacity } from './rsplat-math.js';

const decoder = new TextDecoder();
const latin1 = new TextDecoder('latin1');

export async function fetchBytes(url, onProgress, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText} (${url})`);
  const total = Number(response.headers.get('content-length')) || 0;
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const chunks = [];
  let loaded = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(loaded, total);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, h) => {
  const sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 31, frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
});

export function decodeHalf(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = HALF_TABLE[u16[i]];
  return out;
}

const NPY_TYPES = {
  '|u1': [Uint8Array, 1], '|i1': [Int8Array, 1], '|b1': [Uint8Array, 1],
  '<u2': [Uint16Array, 2], '<i2': [Int16Array, 2], '<f2': [Uint16Array, 2, decodeHalf],
  '<u4': [Uint32Array, 4], '<i4': [Int32Array, 4], '<f4': [Float32Array, 4], '<f8': [Float64Array, 8],
};

export function parseNpy(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes[0] !== 0x93 || latin1.decode(bytes.subarray(1, 6)) !== 'NUMPY') throw new Error('Not a NumPy .npy array.');
  const major = bytes[6];
  const headerStart = major >= 2 ? 12 : 10;
  const headerLen = major >= 2 ? view.getUint32(8, true) : view.getUint16(8, true);
  const dataOffset = headerStart + headerLen;
  const header = latin1.decode(bytes.subarray(headerStart, dataOffset));
  const descr = header.match(/'descr':\s*'([^']+)'/)?.[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shapeText = header.match(/'shape':\s*\(([^)]*)\)/)?.[1] ?? '';
  const shape = shapeText.split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  const spec = NPY_TYPES[descr];
  if (!spec || fortran) throw new Error(`Unsupported .npy format (${descr}).`);
  const [Typed, width, convert] = spec;
  const count = shape.reduce((a, b) => a * b, 1);
  const absOffset = bytes.byteOffset + dataOffset;
  const raw = absOffset % width === 0
    ? new Typed(bytes.buffer, absOffset, count)
    : new Typed(bytes.buffer.slice(absOffset, absOffset + count * width));
  return { data: convert ? convert(raw) : raw, shape, descr };
}

async function inflateRaw(bytes) {
  if (typeof DecompressionStream === 'undefined') throw new Error('Compressed .npz requires DecompressionStream.');
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export async function readNpz(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let eocd = -1;
  for (let i = bytes.byteLength - 22; i >= Math.max(0, bytes.byteLength - 65557); i--) {
    if (view.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error('Not a valid .npz zip archive.');
  let count = view.getUint16(eocd + 10, true), cdOffset = view.getUint32(eocd + 16, true);
  if (count === 0xffff || cdOffset === 0xffffffff) {
    const loc = eocd - 20;
    const z64 = view.getUint32(loc, true) === 0x07064b50 ? Number(view.getBigUint64(loc + 8, true)) : -1;
    if (z64 < 0 || view.getUint32(z64, true) !== 0x06064b50) throw new Error('Corrupt ZIP64 directory.');
    count = Number(view.getBigUint64(z64 + 32, true));
    cdOffset = Number(view.getBigUint64(z64 + 48, true));
  }
  const pending = [];
  let cursor = cdOffset;
  for (let e = 0; e < count; e++) {
    if (view.getUint32(cursor, true) !== 0x02014b50) throw new Error('Corrupt .npz central directory.');
    const method = view.getUint16(cursor + 10, true);
    let compressed = view.getUint32(cursor + 20, true);
    const nameLen = view.getUint16(cursor + 28, true), extraLen = view.getUint16(cursor + 30, true);
    const commentLen = view.getUint16(cursor + 32, true);
    let local = view.getUint32(cursor + 42, true);
    const name = latin1.decode(bytes.subarray(cursor + 46, cursor + 46 + nameLen));
    let ex = cursor + 46 + nameLen, exEnd = ex + extraLen;
    while (ex + 4 <= exEnd) {
      const id = view.getUint16(ex, true), sz = view.getUint16(ex + 2, true);
      if (id === 1) {
        let p = ex + 4;
        if (view.getUint32(cursor + 24, true) === 0xffffffff) p += 8;
        if (compressed === 0xffffffff) { compressed = Number(view.getBigUint64(p, true)); p += 8; }
        if (local === 0xffffffff) local = Number(view.getBigUint64(p, true));
      }
      ex += 4 + sz;
    }
    cursor += 46 + nameLen + extraLen + commentLen;
    if (!name.endsWith('.npy')) continue;
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    const payload = bytes.subarray(start, start + compressed);
    if (method !== 0 && method !== 8) throw new Error(`Unsupported ZIP method ${method} in ${name}.`);
    // Inflate every member concurrently instead of awaiting each DecompressionStream in turn
    pending.push((method === 0 ? Promise.resolve(payload) : inflateRaw(payload))
      .then((npy) => [name.slice(0, -4), parseNpy(npy)]));
  }
  return Object.fromEntries(await Promise.all(pending));
}

function buildCovArray(count, scale, rot) {
  const cov = new Float32Array(count * 6);
  const s = [0, 0, 0], q = [0, 0, 0, 0];
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) s[k] = scale[i * 3 + k];
    for (let k = 0; k < 4; k++) q[k] = rot[i * 4 + k];
    cov.set(covariance3FromScaleQuat(s, q), i * 6);
  }
  return cov;
}

function buildRowPointers(shLevels) {
  const count = shLevels.length;
  const shRowPtr = new Uint32Array(count);
  let cursor = 0, maxDeg = 0;
  for (let i = 0; i < count; i++) {
    const lvl = shLevels[i];
    if (lvl > maxDeg) maxDeg = lvl;
    shRowPtr[i] = cursor;
    cursor += PREFIX_ROWS[lvl];
  }
  return { shRowPtr, totalShRows: cursor, maxDegree: maxDeg };
}

/** Quantizes dense float32 SH [count, shRows, 3] into unified CPS RGB8 buffers (for .ply / v1 fallback). */
function packFloatShToCps(count, shFloat, shRows) {
  const deg = Math.max(0, Math.floor(Math.sqrt(shRows + 1)) - 1);
  const shLevels = new Uint8Array(count).fill(deg);
  const activeRows = PREFIX_ROWS[deg];
  const shScale = new Float32Array(45).fill(1);
  if (activeRows === 0) {
    return { shLevels, shRowPtr: new Uint32Array(count), shU8: new Uint8Array(0), shScale, totalShRows: 0, maxDegree: 0 };
  }
  for (let r = 0; r < activeRows; r++) {
    for (let c = 0; c < 3; c++) {
      let mx = 1e-4;
      for (let i = 0; i < count; i += Math.max(1, Math.floor(count / 8192))) {
        const val = Math.abs(shFloat[(i * shRows + r) * 3 + c]);
        if (val > mx) mx = val;
      }
      shScale[r * 3 + c] = mx;
    }
  }
  const shU8 = new Uint8Array(count * activeRows * 3);
  const shRowPtr = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    shRowPtr[i] = i * activeRows;
    for (let r = 0; r < activeRows; r++) {
      const src = (i * shRows + r) * 3, dst = (i * activeRows + r) * 3;
      for (let c = 0; c < 3; c++) {
        const q = Math.round(Math.min(1, Math.max(-1, shFloat[src + c] / shScale[r * 3 + c])) * 127) + 128;
        shU8[dst + c] = Math.min(255, Math.max(1, q));
      }
    }
  }
  return { shLevels, shRowPtr, shU8, shScale, totalShRows: count * activeRows, maxDegree: deg };
}

function packIdentityVsnf(count, label = 'Default Radiance') {
  const modeVU8 = new Uint8Array(count * 3);
  const modeBU8 = new Uint8Array(count * 3);
  const bgSh = new Float32Array(27);
  bgSh[0] = -2.6; bgSh[1] = -1.7; bgSh[2] = -1.3;
  return {
    modeVU8,
    modeBU8,
    modes: [{
      id: 'default',
      label,
      kind: 'restored',
      domeRgb: [0.069, 0.154, 0.214],
      betaD: new Float32Array(3),
      betaB: new Float32Array(3),
      bgSh,
      vMin: new Float32Array([1, 1, 1]),
      vSpan: new Float32Array([0, 0, 0]),
      bMin: new Float32Array([0, 0, 0]),
      bSpan: new Float32Array([0, 0, 0]),
    }],
  };
}

/** Parses an R-Splatting exported .npz (supports both v2 CPS RGB8 and v1 float16). */
export async function loadRsplatNpz(bytes, meta = null) {
  const arrays = await readNpz(bytes);
  const isV2 = Boolean(arrays.sh_levels && arrays.mode_v_u8);

  if (isV2) {
    const count = arrays.xyz.shape[0];
    const xyz = arrays.xyz.data instanceof Float32Array ? arrays.xyz.data : Float32Array.from(arrays.xyz.data);
    const scale = arrays.scale.data instanceof Float32Array ? arrays.scale.data : Float32Array.from(arrays.scale.data);
    const cov = buildCovArray(count, scale, arrays.rot_q.data);

    const alphaU8 = arrays.alpha_u8.data;
    const omegaU8 = arrays.omega_u8 ? arrays.omega_u8.data : null;
    const alpha = new Float32Array(count);
    const omega = new Float32Array(count);
    const inv255 = 1 / 255;
    let hasPgso = false;
    for (let i = 0; i < count; i++) {
      alpha[i] = alphaU8[i] * inv255;
      const w = omegaU8 ? omegaU8[i] * inv255 : 1;
      omega[i] = w;
      if (w < 0.995) hasPgso = true;
    }

    const dc = arrays.dc.data instanceof Float32Array ? arrays.dc.data : Float32Array.from(arrays.dc.data);
    const shLevels = arrays.sh_levels.data instanceof Uint8Array ? arrays.sh_levels.data : Uint8Array.from(arrays.sh_levels.data);
    const shU8 = arrays.sh_u8.data instanceof Uint8Array ? arrays.sh_u8.data : Uint8Array.from(arrays.sh_u8.data);
    const shScale = Float32Array.from(arrays.sh_scale.data);
    const { shRowPtr, totalShRows, maxDegree } = buildRowPointers(shLevels);
    const sDepth = arrays.s_depth ? Number(arrays.s_depth.data[0]) || 1.0 : Number(meta?.sDepth) || 1.0;

    const mCount = arrays.mode_v_u8.shape[0];
    const modeVU8 = arrays.mode_v_u8.data instanceof Uint8Array ? arrays.mode_v_u8.data : Uint8Array.from(arrays.mode_v_u8.data);
    const modeBU8 = arrays.mode_b_u8.data instanceof Uint8Array ? arrays.mode_b_u8.data : Uint8Array.from(arrays.mode_b_u8.data);
    const vMinAll = arrays.mode_v_min.data, vSpanAll = arrays.mode_v_span.data;
    const bMinAll = arrays.mode_b_min.data, bSpanAll = arrays.mode_b_span.data;
    const bgAll = arrays.mode_bg_sh?.data, bdAll = arrays.mode_beta_d?.data, bbAll = arrays.mode_beta_b?.data;

    const modes = [];
    for (let m = 0; m < mCount; m++) {
      const mMeta = meta?.modes?.[m] || {};
      const bgSh = bgAll ? Float32Array.from(bgAll.subarray(m * 27, (m + 1) * 27)) : new Float32Array(27);
      const betaD = bdAll ? Float32Array.from(bdAll.subarray(m * 3, (m + 1) * 3)) : new Float32Array(3);
      const betaB = bbAll ? Float32Array.from(bbAll.subarray(m * 3, (m + 1) * 3)) : new Float32Array(3);
      const domeRgb = mMeta.domeRgb || [0, 1, 2].map((c) => 1 / (1 + Math.exp(-bgSh[c])));
      modes.push({
        id: mMeta.id || `mode_${m}`,
        label: mMeta.label || (m === 0 ? 'Restored (m*)' : m === 1 ? 'Raw Underwater (m=0)' : `Appearance ${m}`),
        kind: mMeta.kind || (m === 1 ? 'raw' : 'restored'),
        domeRgb,
        betaD,
        betaB,
        bgSh,
        vMin: Float32Array.from(vMinAll.subarray(m * 3, (m + 1) * 3)),
        vSpan: Float32Array.from(vSpanAll.subarray(m * 3, (m + 1) * 3)),
        bMin: Float32Array.from(bMinAll.subarray(m * 3, (m + 1) * 3)),
        bSpan: Float32Array.from(bSpanAll.subarray(m * 3, (m + 1) * 3)),
      });
    }

    return {
      count,
      rawCount: meta?.rawCount || count,
      xyz, cov, scale, alpha, omega, dc,
      // Exporter-certified near-field fade (no rig camera inside 2.2 sigma); absent in older exports = never fade
      nearFade: arrays.fade_u8?.data ?? null,
      shLevels, shRowPtr, shU8, shScale, totalShRows,
      maxDegree: Math.max(maxDegree, meta?.shDegree ?? maxDegree),
      sDepth,
      modeVU8, modeBU8, modes,
      hasPgso,
      bytes: bytes.byteLength,
      cachedFps: meta?.cachedFps || 0,
    };
  }

  // Legacy v1 .npz fallback
  const count = arrays.xyz.shape[0];
  const xyz = Float32Array.from(arrays.xyz.data);
  const scale = Float32Array.from(arrays.scale.data);
  const rot = Float32Array.from(arrays.rot.data);
  const alpha = Float32Array.from(arrays.alpha.data);
  const omega = arrays.omega ? Float32Array.from(arrays.omega.data) : new Float32Array(count).fill(1);
  const dc = Float32Array.from(arrays.dc.data);
  const shRows = arrays.sh ? arrays.sh.shape[1] : 0;
  const cps = packFloatShToCps(count, shRows ? arrays.sh.data : new Float32Array(0), shRows);
  const sDepth = arrays.s_depth ? Number(arrays.s_depth.data[0]) || 1.0 : 1.0;

  let vsnf;
  if (arrays.mode_v && arrays.mode_b) {
    const mCount = arrays.mode_v.shape[0];
    const modeVU8 = new Uint8Array(mCount * count * 3);
    const modeBU8 = new Uint8Array(mCount * count * 3);
    const modes = [];
    for (let m = 0; m < mCount; m++) {
      const vSlice = arrays.mode_v.data.subarray(m * count * 3, (m + 1) * count * 3);
      const bSlice = arrays.mode_b.data.subarray(m * count * 3, (m + 1) * count * 3);
      const vMin = new Float32Array([Infinity, Infinity, Infinity]);
      const vMax = new Float32Array([-Infinity, -Infinity, -Infinity]);
      const bMin = new Float32Array([Infinity, Infinity, Infinity]);
      const bMax = new Float32Array([-Infinity, -Infinity, -Infinity]);
      for (let i = 0; i < count; i++) {
        for (let c = 0; c < 3; c++) {
          const vv = vSlice[i * 3 + c], bb = bSlice[i * 3 + c];
          if (vv < vMin[c]) vMin[c] = vv;
          if (vv > vMax[c]) vMax[c] = vv;
          if (bb < bMin[c]) bMin[c] = bb;
          if (bb > bMax[c]) bMax[c] = bb;
        }
      }
      const vSpan = Float32Array.from([0, 1, 2], (c) => Math.max(vMax[c] - vMin[c], 1e-5));
      const bSpan = Float32Array.from([0, 1, 2], (c) => Math.max(bMax[c] - bMin[c], 1e-5));
      const base = m * count * 3;
      for (let i = 0; i < count * 3; i++) {
        const c = i % 3;
        modeVU8[base + i] = Math.round(Math.min(1, Math.max(0, (vSlice[i] - vMin[c]) / vSpan[c])) * 255);
        modeBU8[base + i] = Math.round(Math.min(1, Math.max(0, (bSlice[i] - bMin[c]) / bSpan[c])) * 255);
      }
      const mMeta = meta?.modes?.[m] || {};
      const bgSh = arrays.mode_bg_sh ? Float32Array.from(arrays.mode_bg_sh.data.subarray(m * 27, (m + 1) * 27)) : new Float32Array(27);
      const betaD = arrays.mode_beta_d ? Float32Array.from(arrays.mode_beta_d.data.subarray(m * 3, (m + 1) * 3)) : new Float32Array(3);
      const betaB = arrays.mode_beta_b ? Float32Array.from(arrays.mode_beta_b.data.subarray(m * 3, (m + 1) * 3)) : new Float32Array(3);
      modes.push({
        id: mMeta.id || `mode_${m}`, label: mMeta.label || `Mode ${m}`, kind: mMeta.kind || (m === 1 ? 'raw' : 'restored'),
        domeRgb: mMeta.domeRgb || [0, 1, 2].map((c) => 1 / (1 + Math.exp(-bgSh[c]))),
        betaD, betaB, bgSh, vMin, vSpan, bMin, bSpan,
      });
    }
    vsnf = { modeVU8, modeBU8, modes };
  } else {
    vsnf = packIdentityVsnf(count);
  }

  return {
    count, rawCount: meta?.rawCount || count,
    xyz, cov: buildCovArray(count, scale, rot), scale, alpha, omega, dc,
    ...cps, sDepth, ...vsnf,
    hasPgso: omega.some((w) => w < 0.995),
    bytes: bytes.byteLength, cachedFps: meta?.cachedFps || 0,
  };
}

const PLY_READERS = {
  char: [1, 'getInt8'], int8: [1, 'getInt8'], uchar: [1, 'getUint8'], uint8: [1, 'getUint8'],
  short: [2, 'getInt16'], int16: [2, 'getInt16'], ushort: [2, 'getUint16'], uint16: [2, 'getUint16'],
  int: [4, 'getInt32'], int32: [4, 'getInt32'], uint: [4, 'getUint32'], uint32: [4, 'getUint32'],
  float: [4, 'getFloat32'], float32: [4, 'getFloat32'], double: [8, 'getFloat64'], float64: [8, 'getFloat64'],
};

export function loadPly(bytes) {
  const probe = decoder.decode(bytes.subarray(0, Math.min(bytes.byteLength, 65536)));
  const match = /end_header\r?\n/.exec(probe);
  if (!match) throw new Error('PLY header not found.');
  const header = probe.slice(0, match.index);
  if (!/format\s+binary_little_endian\s+1\.0/.test(header)) throw new Error('Only binary_little_endian PLY is supported.');

  let count = 0, stride = 0, inVertex = false;
  const props = {};
  for (const raw of header.split(/\r?\n/)) {
    const parts = raw.trim().split(/\s+/);
    if (parts[0] === 'element') {
      inVertex = parts[1] === 'vertex';
      if (inVertex) count = Number(parts[2]);
    } else if (parts[0] === 'property' && inVertex) {
      const reader = PLY_READERS[parts[1]];
      if (!reader) throw new Error(`Unsupported PLY property type "${parts[1]}".`);
      props[parts[2]] = { offset: stride, method: reader[1] };
      stride += reader[0];
    }
  }
  const body = match.index + match[0].length;
  const view = new DataView(bytes.buffer, bytes.byteOffset + body, count * stride);
  const has = (k) => k in props;
  const get = (k, i) => view[props[k].method](i * stride + props[k].offset, true);

  let fRestCount = 0;
  while (has(`f_rest_${fRestCount}`)) fRestCount++;
  const restStride = Math.floor(fRestCount / 3); // f_rest is channel-major: f_rest_{c * stride + row}
  const shRows = Math.min(15, restStride);

  const xyz = new Float32Array(count * 3);
  const scale = new Float32Array(count * 3);
  const rot = new Float32Array(count * 4);
  const alpha = new Float32Array(count);
  const omega = new Float32Array(count);
  const dc = new Float32Array(count * 3);
  const shFloat = new Float32Array(count * shRows * 3);
  const hasPgso = has('opacity_eta');

  for (let i = 0; i < count; i++) {
    xyz[i * 3] = get('x', i); xyz[i * 3 + 1] = get('y', i); xyz[i * 3 + 2] = get('z', i);
    if (has('f_dc_0')) {
      dc[i * 3] = get('f_dc_0', i); dc[i * 3 + 1] = get('f_dc_1', i); dc[i * 3 + 2] = get('f_dc_2', i);
    } else if (has('red')) {
      dc[i * 3] = (get('red', i) / 255 - 0.5) / SH_C0;
      dc[i * 3 + 1] = (get('green', i) / 255 - 0.5) / SH_C0;
      dc[i * 3 + 2] = (get('blue', i) / 255 - 0.5) / SH_C0;
    }
    for (let r = 0; r < shRows; r++) {
      const o = (i * shRows + r) * 3;
      shFloat[o] = get(`f_rest_${r}`, i);
      shFloat[o + 1] = get(`f_rest_${restStride + r}`, i);
      shFloat[o + 2] = get(`f_rest_${2 * restStride + r}`, i);
    }
    if (has('scale_0')) {
      scale[i * 3] = Math.exp(get('scale_0', i));
      scale[i * 3 + 1] = Math.exp(get('scale_1', i));
      scale[i * 3 + 2] = Math.exp(get('scale_2', i));
    } else {
      scale[i * 3] = scale[i * 3 + 1] = scale[i * 3 + 2] = 0.015;
    }
    if (has('rot_0')) {
      rot[i * 4] = get('rot_0', i); rot[i * 4 + 1] = get('rot_1', i);
      rot[i * 4 + 2] = get('rot_2', i); rot[i * 4 + 3] = get('rot_3', i);
    } else {
      rot[i * 4] = 1;
    }
    if (hasPgso && has('opacity')) {
      const res = pgsoExpectedOpacity(get('opacity', i), get('opacity_eta', i));
      alpha[i] = res.alpha; omega[i] = res.omega;
    } else if (has('opacity')) {
      alpha[i] = 1 / (1 + Math.exp(-get('opacity', i))); omega[i] = 1;
    } else {
      alpha[i] = 0.9; omega[i] = 1;
    }
  }

  return {
    count, rawCount: count,
    xyz, cov: buildCovArray(count, scale, rot), scale, alpha, omega, dc,
    ...packFloatShToCps(count, shFloat, shRows),
    sDepth: 10.0,
    ...packIdentityVsnf(count, hasPgso ? 'R-Splatting PLY (Base SH)' : '3DGS PLY'),
    hasPgso, bytes: bytes.byteLength, cachedFps: 0,
  };
}

export function loadSplat(bytes) {
  if (bytes.byteLength % 32) throw new Error('Invalid .splat file size (must be multiple of 32 bytes).');
  const count = bytes.byteLength / 32;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const xyz = new Float32Array(count * 3);
  const scale = new Float32Array(count * 3);
  const rot = new Float32Array(count * 4);
  const alpha = new Float32Array(count);
  const omega = new Float32Array(count).fill(1);
  const dc = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    const base = i * 32;
    for (let c = 0; c < 3; c++) {
      xyz[i * 3 + c] = view.getFloat32(base + c * 4, true);
      scale[i * 3 + c] = view.getFloat32(base + 12 + c * 4, true);
      dc[i * 3 + c] = (bytes[base + 24 + c] / 255 - 0.5) / SH_C0;
    }
    alpha[i] = bytes[base + 27] / 255;
    for (let c = 0; c < 4; c++) rot[i * 4 + c] = (bytes[base + 28 + c] - 128) / 128;
  }

  return {
    count, rawCount: count,
    xyz, cov: buildCovArray(count, scale, rot), scale, alpha, omega, dc,
    ...packFloatShToCps(count, new Float32Array(0), 0),
    sDepth: 10.0,
    ...packIdentityVsnf(count, '.splat Radiance'),
    hasPgso: false, bytes: bytes.byteLength, cachedFps: 0,
  };
}

export function parseCamerasJson(text) {
  const entries = typeof text === 'string' ? JSON.parse(text) : text;
  if (!Array.isArray(entries)) throw new Error('cameras.json must be a JSON array.');
  return entries.map((entry, idx) => {
    // camera_to_JSON: fx = fov2focal(FoVx, W), fy = fov2focal(FoVy, H); COLMAP intrinsics often differ per axis
    const fy = Number(entry.fy), fx = Number(entry.fx ?? entry.fy);
    return {
      id: entry.id ?? idx,
      name: entry.img_name ?? `cam_${String(idx).padStart(3, '0')}`,
      eye: entry.position,
      rotation: entry.rotation.flat(),
      fx,
      fy,
      fovX: 2 * Math.atan(entry.width / (2 * fx)),
      fovY: 2 * Math.atan(entry.height / (2 * fy)),
      width: entry.width,
      height: entry.height,
      test: Boolean(entry.test),
    };
  });
}

export function createDemoCoralScene(count = 16000) {
  let seed = 0x51a7c0de;
  const rand = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 2 ** 32;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(Math.max(rand(), 1e-7))) * Math.cos(2 * Math.PI * rand());

  const xyz = new Float32Array(count * 3);
  const scale = new Float32Array(count * 3);
  const rot = new Float32Array(count * 4);
  const alpha = new Float32Array(count);
  const omega = new Float32Array(count);
  const dc = new Float32Array(count * 3);
  const shFloat = new Float32Array(count * 3 * 3);

  const coralPalettes = [
    [0.92, 0.39, 0.28], [0.95, 0.68, 0.24], [0.78, 0.32, 0.56],
    [0.34, 0.72, 0.58], [0.88, 0.82, 0.68],
  ];

  for (let i = 0; i < count; i++) {
    const isFloater = i >= count * 0.94;
    let x, y, z, rgb, sBase;
    if (isFloater) {
      x = (rand() - 0.5) * 4.5; y = -0.3 - rand() * 1.9; z = 1.5 + rand() * 4.5;
      rgb = [0.16, 0.44, 0.48]; sBase = 0.06 + rand() * 0.08;
      omega[i] = 0.22 + rand() * 0.38; alpha[i] = 0.28 * omega[i];
    } else if (i < count * 0.32) {
      const r = Math.sqrt(rand()) * 3.4, th = rand() * 2 * Math.PI;
      x = Math.cos(th) * r; z = 3.8 + Math.sin(th) * r;
      y = 0.55 + 0.14 * Math.sin(x * 1.7) * Math.cos(z * 1.5) + gauss() * 0.02;
      rgb = [0.76 + gauss() * 0.04, 0.71 + gauss() * 0.04, 0.58 + gauss() * 0.04];
      sBase = 0.055 + rand() * 0.035; omega[i] = 0.96 + rand() * 0.04; alpha[i] = 0.92;
    } else {
      const cluster = i % 5;
      const cx = [-1.15, 0.0, 1.2, -0.55, 0.75][cluster];
      const cz = [3.2, 3.6, 3.3, 4.5, 4.7][cluster];
      const pal = coralPalettes[cluster];
      const u = rand() * Math.PI * 2, v = Math.acos(1 - rand() * 0.92);
      const rad = (0.45 + 0.22 * Math.sin(5 * u) * Math.sin(3 * v)) * (0.7 + 0.35 * rand());
      x = cx + rad * Math.sin(v) * Math.cos(u);
      z = cz + rad * Math.sin(v) * Math.sin(u);
      y = 0.52 - Math.abs(rad * Math.cos(v)) * 1.15;
      rgb = pal.map((c) => Math.min(1, Math.max(0.05, c + gauss() * 0.06)));
      sBase = 0.024 + rand() * 0.022; omega[i] = 0.93 + rand() * 0.07; alpha[i] = 0.95;
    }
    xyz[i * 3] = x; xyz[i * 3 + 1] = y; xyz[i * 3 + 2] = z;
    scale[i * 3] = sBase * (0.8 + 0.5 * rand());
    scale[i * 3 + 1] = sBase * (0.8 + 0.5 * rand());
    scale[i * 3 + 2] = sBase * (0.8 + 0.5 * rand());
    rot[i * 4] = 1;
    for (let c = 0; c < 3; c++) {
      dc[i * 3 + c] = (rgb[c] - 0.5) / SH_C0;
      shFloat[(i * 3 + 1) * 3 + c] = 0.06 * rgb[c];
    }
  }

  const modeVU8 = new Uint8Array(2 * count * 3).fill(255);
  const modeBU8 = new Uint8Array(2 * count * 3);
  const bgRest = new Float32Array(27);
  bgRest[0] = -2.2; bgRest[1] = -0.95; bgRest[2] = -0.45; bgRest[4] = -0.35; bgRest[5] = -0.25;
  const bgRaw = new Float32Array(27);
  bgRaw[0] = -2.5; bgRaw[1] = -0.42; bgRaw[2] = -0.35; bgRaw[4] = -0.5; bgRaw[5] = -0.35;

  return {
    count, rawCount: count,
    xyz, cov: buildCovArray(count, scale, rot), scale, alpha, omega, dc,
    ...packFloatShToCps(count, shFloat, 3),
    sDepth: 5.0, hasPgso: true, bytes: count * 64, cachedFps: 218.0,
    modeVU8, modeBU8,
    modes: [
      {
        id: 'restored', label: 'Restored (Auto m* · Coral Clear)', kind: 'restored',
        domeRgb: [0.10, 0.28, 0.39],
        betaD: new Float32Array([0.08, 0.04, 0.03]), betaB: new Float32Array([0.05, 0.04, 0.04]),
        bgSh: bgRest,
        vMin: new Float32Array([1.04, 1.04, 1.04]), vSpan: new Float32Array([0, 0, 0]),
        bMin: new Float32Array([0, 0, 0]), bSpan: new Float32Array([0, 0, 0]),
      },
      {
        id: 'raw', label: 'Raw Underwater (m = 0)', kind: 'raw',
        domeRgb: [0.075, 0.39, 0.41],
        betaD: new Float32Array([0.85, 0.32, 0.24]), betaB: new Float32Array([0.48, 0.52, 0.46]),
        bgSh: bgRaw,
        vMin: new Float32Array([0.42, 0.86, 0.88]), vSpan: new Float32Array([0, 0, 0]),
        bMin: new Float32Array([-0.32, 0.06, 0.09]), bSpan: new Float32Array([0, 0, 0]),
      },
    ],
  };
}
