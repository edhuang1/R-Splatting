// Off-thread PGSO reliability culling, conservative frustum culling and a 65536-bucket float32-bit
// back-to-front depth sort.

import { NEAR_Z } from './rsplat-math.js?v=3';

const BUCKETS = 65536;
const counts = new Uint32Array(BUCKETS);
const depthOf = new Float32Array(1), bitsOf = new Int32Array(depthOf.buffer);
let model, index, depth, depthBits, keys;

function setModel(next) {
  model = next;
  const n = model.omega.length;
  index = new Uint32Array(n);
  depth = new Float32Array(n);
  depthBits = new Int32Array(depth.buffer);
  keys = new Uint16Array(n);
}

function sort({ epoch, eye, right, down, forward, tanX, tanY, radiusScale = 1, omegaMin = 0, recycled }) {
  const started = performance.now();
  const { xyz, omega, radius } = model;
  const [ex, ey, ez] = eye, [rx, ry, rz] = right, [dx, dy, dz] = down, [fx, fy, fz] = forward;
  const cosX = 1 / Math.hypot(1, tanX), cosY = 1 / Math.hypot(1, tanY);
  let alive = 0, drawn = 0;
  for (let i = 0; i < omega.length; i++) {
    if (omega[i] < omegaMin) continue;
    alive++;
    const px = xyz[i * 3] - ex, py = xyz[i * 3 + 1] - ey, pz = xyz[i * 3 + 2] - ez;
    const z = px * fx + py * fy + pz * fz;
    if (z <= NEAR_Z) continue;
    // Skip splats whose 3-sigma bounding sphere lies wholly outside a (widened) side plane of the frustum
    const r = radius[i] * radiusScale;
    if ((Math.abs(px * rx + py * ry + pz * rz) - z * tanX) * cosX > r) continue;
    if ((Math.abs(px * dx + py * dy + pz * dz) - z * tanY) * cosY > r) continue;
    index[drawn] = i;
    depth[drawn++] = z;
  }

  let low = 0x7fffffff, high = 0;
  for (let k = 0; k < drawn; k++) {
    const bits = depthBits[k];
    if (bits < low) low = bits;
    if (bits > high) high = bits;
  }
  const toBucket = (BUCKETS - 1) / Math.max(1, high - low);
  counts.fill(0);
  for (let k = 0; k < drawn; k++) {
    keys[k] = (high - depthBits[k]) * toBucket;
    counts[keys[k]]++;
  }

  const depthAtRank = (rank) => {
    let bucket = 0;
    for (let seen = counts[0]; seen <= rank && bucket < BUCKETS - 1; seen += counts[++bucket]);
    bitsOf[0] = high - bucket / toBucket;
    return depthOf[0];
  };
  const far = drawn ? depthAtRank(drawn * 0.02) : 10, near = drawn ? depthAtRank(drawn * 0.98) : NEAR_Z;

  for (let bucket = 0, offset = 0; bucket < BUCKETS; bucket++) {
    const size = counts[bucket];
    counts[bucket] = offset;
    offset += size;
  }
  const order = recycled?.length >= drawn ? recycled : new Uint32Array(omega.length);
  for (let k = 0; k < drawn; k++) order[counts[keys[k]]++] = index[k];
  // epoch lets the main thread drop results computed for a scene that has since been replaced
  postMessage({ epoch, order, drawn, alive, near, far, ms: performance.now() - started }, [order.buffer]);
}

onmessage = ({ data }) => (data.model ? setModel(data.model) : sort(data));
