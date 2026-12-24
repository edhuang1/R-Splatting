// Loaders for R-Splatting WebGL2 scenes (.npz + _meta.json), R-Splatting / Inria 3DGS .ply
// (including PGSO opacity_eta when present), antimatter15 .splat, cameras.json, and a built-in
// procedural underwater coral reef demo so the studio always opens instantly even standalone.

import { SH_C0, covariance3FromScaleQuat, pgsoExpectedOpacity } from './rsplat-math.js';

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
  '|u1': [Uint8Array, 1], '|i1': [Int8Array, 1],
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
  const slice = bytes.buffer.slice(bytes.byteOffset + dataOffset, bytes.byteOffset + dataOffset + count * width);
  const raw = new Typed(slice);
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
  const arrays = {};
  let cursor = cdOffset;
  for (let e = 0; e < count; e++) {
    if (view.getUint32(cursor, true) !== 0x02014b50) throw new Error('Corrupt .npz central directory.');
    const method = view.getUint16(cursor + 10, true);
    let compressed = view.getUint32(cursor + 20, true);
    const nameLen = view.getUint16(cursor + 28, true), extraLen = view.getUint16(cursor + 30, true);
    const commentLen = view.getUint16(cursor + 32, true);
    let local = view.getUint32(cursor + 42, true);
    const name = decoder.decode(bytes.subarray(cursor + 46, cursor + 46 + nameLen));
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
    const npy = method === 0 ? payload : method === 8 ? await inflateRaw(payload) : null;
    if (!npy) throw new Error(`Unsupported ZIP method ${method} in ${name}.`);
    arrays[name.slice(0, -4)] = parseNpy(npy);
  }
  return arrays;
}

function buildCovArray(count, scale, rot) {
  const cov = new Float32Array(count * 6);
  for (let i = 0; i < count; i++) {
    const c = covariance3FromScaleQuat(
      [scale[i * 3], scale[i * 3 + 1], scale[i * 3 + 2]],
      [rot[i * 4], rot[i * 4 + 1], rot[i * 4 + 2], rot[i * 4 + 3]],
    );
    cov.set(c, i * 6);
  }
  return cov;
}

function defaultIdentityMode(count, label = 'Default Radiance') {
  const v = new Float32Array(count * 3).fill(1);
  const b = new Float32Array(count * 3);
  const bgSh = new Float32Array(27);
  bgSh[0] = -2.6; bgSh[1] = -1.7; bgSh[2] = -1.3;
  return {
    id: 'default',
    label,
    kind: 'restored',
    domeRgb: [0.069, 0.154, 0.214],
    betaD: new Float32Array(3),
    betaB: new Float32Array(3),
    bgSh,
    v,
    b,
  };
}

/** Parses an R-Splatting exported .npz + optional companion _meta.json. */
export async function loadRsplatNpz(bytes, meta = null) {
  const arrays = await readNpz(bytes);
  const required = ['xyz', 'scale', 'rot', 'alpha', 'dc'];
  const missing = required.filter((k) => !arrays[k]);
  if (missing.length) throw new Error(`R-Splatting .npz is missing: ${missing.join(', ')}.`);

  const count = arrays.xyz.shape[0];
  const xyz = Float32Array.from(arrays.xyz.data);
  const scale = Float32Array.from(arrays.scale.data);
  const rot = Float32Array.from(arrays.rot.data);
  const alpha = Float32Array.from(arrays.alpha.data);
  const omega = arrays.omega ? Float32Array.from(arrays.omega.data) : new Float32Array(count).fill(1);
  const dc = Float32Array.from(arrays.dc.data);
  const shRows = arrays.sh ? arrays.sh.shape[1] : 0;
  const sh = shRows ? Float32Array.from(arrays.sh.data) : new Float32Array(0);
  const maxDegree = Math.max(0, Math.floor(Math.sqrt(shRows + 1)) - 1);
  const sDepth = arrays.s_depth ? Number(arrays.s_depth.data[0]) || 1.0 : Number(meta?.sDepth) || 1.0;
  const cov = buildCovArray(count, scale, rot);

  const modes = [];
  if (arrays.mode_v && arrays.mode_b) {
    const mCount = arrays.mode_v.shape[0];
    const vAll = arrays.mode_v.data;
    const bAll = arrays.mode_b.data;
    const bgAll = arrays.mode_bg_sh?.data;
    const bdAll = arrays.mode_beta_d?.data;
    const bbAll = arrays.mode_beta_b?.data;
    for (let m = 0; m < mCount; m++) {
      const mMeta = meta?.modes?.[m] || {};
      const v = Float32Array.from(vAll.subarray(m * count * 3, (m + 1) * count * 3));
      const b = Float32Array.from(bAll.subarray(m * count * 3, (m + 1) * count * 3));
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
        v,
        b,
      });
    }
  } else {
    modes.push(defaultIdentityMode(count));
  }

  let hasPgso = false;
  for (let i = 0; i < count; i += Math.max(1, Math.floor(count / 2048))) {
    if (omega[i] < 0.995) { hasPgso = true; break; }
  }

  return {
    count,
    rawCount: meta?.rawCount || count,
    xyz,
    cov,
    scale,
    alpha,
    omega,
    dc,
    sh,
    shRows,
    maxDegree,
    sDepth,
    modes,
    hasPgso,
    bytes: bytes.byteLength,
    cachedFps: meta?.cachedFps || 0,
  };
}

const PLY_READERS = {
  char: [1, 'getInt8'], int8: [1, 'getInt8'], uchar: [1, 'getUint8'], uint8: [1, 'getUint8'],
  short: [2, 'getInt16'], int16: [2, 'getInt16'], ushort: [2, 'getUint16'], uint16: [2, 'getUint16'],
  int: [4, 'getInt32'], int32: [4, 'getInt32'], uint: [4, 'getUint32'], uint32: [4, 'getUint32'],
  float: [4, 'getFloat32'], float32: [4, 'getFloat32'], double: [8, 'getFloat64'], float64: [8, 'getFloat64'],
};

/** Parses R-Splatting (with PGSO opacity_eta) or standard Inria 3DGS binary_little_endian .ply. */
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
  const shRows = Math.min(15, Math.floor(fRestCount / 3));
  const maxDegree = Math.max(0, Math.floor(Math.sqrt(shRows + 1)) - 1);

  const xyz = new Float32Array(count * 3);
  const scale = new Float32Array(count * 3);
  const rot = new Float32Array(count * 4);
  const alpha = new Float32Array(count);
  const omega = new Float32Array(count);
  const dc = new Float32Array(count * 3);
  const sh = new Float32Array(count * shRows * 3);
  const hasPgso = has('opacity_eta');

  for (let i = 0; i < count; i++) {
    xyz[i * 3] = get('x', i);
    xyz[i * 3 + 1] = get('y', i);
    xyz[i * 3 + 2] = get('z', i);

    if (has('f_dc_0')) {
      dc[i * 3] = get('f_dc_0', i);
      dc[i * 3 + 1] = get('f_dc_1', i);
      dc[i * 3 + 2] = get('f_dc_2', i);
    } else if (has('red')) {
      dc[i * 3] = (get('red', i) / 255 - 0.5) / SH_C0;
      dc[i * 3 + 1] = (get('green', i) / 255 - 0.5) / SH_C0;
      dc[i * 3 + 2] = (get('blue', i) / 255 - 0.5) / SH_C0;
    }

    for (let r = 0; r < shRows; r++) {
      const o = (i * shRows + r) * 3;
      sh[o] = get(`f_rest_${r}`, i);
      sh[o + 1] = get(`f_rest_${shRows + r}`, i);
      sh[o + 2] = get(`f_rest_${2 * shRows + r}`, i);
    }

    if (has('scale_0')) {
      scale[i * 3] = Math.exp(get('scale_0', i));
      scale[i * 3 + 1] = Math.exp(get('scale_1', i));
      scale[i * 3 + 2] = Math.exp(get('scale_2', i));
    } else {
      scale[i * 3] = scale[i * 3 + 1] = scale[i * 3 + 2] = 0.015;
    }

    if (has('rot_0')) {
      rot[i * 4] = get('rot_0', i);
      rot[i * 4 + 1] = get('rot_1', i);
      rot[i * 4 + 2] = get('rot_2', i);
      rot[i * 4 + 3] = get('rot_3', i);
    } else {
      rot[i * 4] = 1;
    }

    if (hasPgso && has('opacity')) {
      const res = pgsoExpectedOpacity(get('opacity', i), get('opacity_eta', i));
      alpha[i] = res.alpha;
      omega[i] = res.omega;
    } else if (has('opacity')) {
      alpha[i] = 1 / (1 + Math.exp(-get('opacity', i)));
      omega[i] = 1;
    } else {
      alpha[i] = 0.9;
      omega[i] = 1;
    }
  }

  return {
    count,
    rawCount: count,
    xyz,
    cov: buildCovArray(count, scale, rot),
    scale,
    alpha,
    omega,
    dc,
    sh,
    shRows,
    maxDegree,
    sDepth: 10.0,
    modes: [defaultIdentityMode(count, hasPgso ? 'R-Splatting PLY (Base SH)' : '3DGS PLY')],
    hasPgso,
    bytes: bytes.byteLength,
    cachedFps: 0,
  };
}

/** Parses standard 32-byte/splat .splat files. */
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
    count,
    rawCount: count,
    xyz,
    cov: buildCovArray(count, scale, rot),
    scale,
    alpha,
    omega,
    dc,
    sh: new Float32Array(0),
    shRows: 0,
    maxDegree: 0,
    sDepth: 10.0,
    modes: [defaultIdentityMode(count, '.splat Radiance')],
    hasPgso: false,
    bytes: bytes.byteLength,
    cachedFps: 0,
  };
}

export function parseCamerasJson(text) {
  const entries = JSON.parse(text);
  if (!Array.isArray(entries)) throw new Error('cameras.json must be a JSON array.');
  return entries.map((entry, idx) => ({
    id: entry.id ?? idx,
    name: entry.img_name ?? `cam_${String(idx).padStart(3, '0')}`,
    eye: entry.position,
    rotation: entry.rotation.flat(),
    fovY: 2 * Math.atan(entry.height / (2 * entry.fy)),
    width: entry.width,
    height: entry.height,
    test: Boolean(entry.test),
  }));
}

/** Built-in procedural underwater coral reef demo (instant fallback when opened offline without ./scenes/). */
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
  const shRows = 3;
  const sh = new Float32Array(count * shRows * 3);

  const vRest = new Float32Array(count * 3);
  const bRest = new Float32Array(count * 3);
  const vRaw = new Float32Array(count * 3);
  const bRaw = new Float32Array(count * 3);

  const coralPalettes = [
    [0.92, 0.39, 0.28], [0.95, 0.68, 0.24], [0.78, 0.32, 0.56],
    [0.34, 0.72, 0.58], [0.88, 0.82, 0.68],
  ];

  for (let i = 0; i < count; i++) {
    const isFloater = i >= count * 0.94;
    let x, y, z, rgb, sBase;
    if (isFloater) {
      x = (rand() - 0.5) * 4.5;
      y = -0.3 - rand() * 1.9;
      z = 1.5 + rand() * 4.5;
      rgb = [0.16, 0.44, 0.48];
      sBase = 0.06 + rand() * 0.08;
      omega[i] = 0.22 + rand() * 0.38;
      alpha[i] = 0.28 * omega[i];
    } else if (i < count * 0.32) {
      // Sandy reef seabed
      const r = Math.sqrt(rand()) * 3.4, th = rand() * 2 * Math.PI;
      x = Math.cos(th) * r;
      z = 3.8 + Math.sin(th) * r;
      y = 0.55 + 0.14 * Math.sin(x * 1.7) * Math.cos(z * 1.5) + gauss() * 0.02;
      rgb = [0.76 + gauss() * 0.04, 0.71 + gauss() * 0.04, 0.58 + gauss() * 0.04];
      sBase = 0.055 + rand() * 0.035;
      omega[i] = 0.96 + rand() * 0.04;
      alpha[i] = 0.92;
    } else {
      // Branching & dome coral heads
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
      sBase = 0.024 + rand() * 0.022;
      omega[i] = 0.93 + rand() * 0.07;
      alpha[i] = 0.95;
    }

    xyz[i * 3] = x; xyz[i * 3 + 1] = y; xyz[i * 3 + 2] = z;
    scale[i * 3] = sBase * (0.8 + 0.5 * rand());
    scale[i * 3 + 1] = sBase * (0.8 + 0.5 * rand());
    scale[i * 3 + 2] = sBase * (0.8 + 0.5 * rand());
    rot[i * 4] = 1;

    for (let c = 0; c < 3; c++) {
      dc[i * 3 + c] = (rgb[c] - 0.5) / SH_C0;
      sh[(i * shRows + 1) * 3 + c] = 0.06 * rgb[c];
      vRest[i * 3 + c] = 1.04;
      bRest[i * 3 + c] = 0.0;
    }
    // Raw water suppresses red reflectance and adds green-cyan shift
    vRaw[i * 3] = 0.42; vRaw[i * 3 + 1] = 0.86; vRaw[i * 3 + 2] = 0.88;
    bRaw[i * 3] = -0.32; bRaw[i * 3 + 1] = 0.06; bRaw[i * 3 + 2] = 0.09;
  }

  const bgRest = new Float32Array(27);
  bgRest[0] = -2.2; bgRest[1] = -0.95; bgRest[2] = -0.45; bgRest[4] = -0.35; bgRest[5] = -0.25;
  const bgRaw = new Float32Array(27);
  bgRaw[0] = -2.5; bgRaw[1] = -0.42; bgRaw[2] = -0.35; bgRaw[4] = -0.5; bgRaw[5] = -0.35;

  return {
    count,
    rawCount: count,
    xyz,
    cov: buildCovArray(count, scale, rot),
    scale,
    alpha,
    omega,
    dc,
    sh,
    shRows,
    maxDegree: 1,
    sDepth: 5.0,
    hasPgso: true,
    bytes: count * 64,
    cachedFps: 218.0,
    modes: [
      {
        id: 'restored', label: 'Restored (Auto m* · Coral Clear)', kind: 'restored',
        domeRgb: [0.10, 0.28, 0.39],
        betaD: new Float32Array([0.08, 0.04, 0.03]),
        betaB: new Float32Array([0.05, 0.04, 0.04]),
        bgSh: bgRest, v: vRest, b: bRest,
      },
      {
        id: 'raw', label: 'Raw Underwater (m = 0)', kind: 'raw',
        domeRgb: [0.075, 0.39, 0.41],
        betaD: new Float32Array([0.85, 0.32, 0.24]),
        betaB: new Float32Array([0.48, 0.52, 0.46]),
        bgSh: bgRaw, v: vRaw, b: bRaw,
      },
    ],
  };
}
