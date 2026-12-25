// Camera: orbit / pan / zoom / fly controller, eased flights, 3D keyframe path, automatic framing
// and canvas PNG / WebM capture.
//
// Poses use the COLMAP convention: the rotation's columns are right (+x), down (+y) and forward (+z).

import { FRUSTUM_SLACK, eigenSymmetric3 } from './rsplat-math.js';

const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (v) => {
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
};
const lerp = (a, b, s) => a + (b - a) * s;

const quatMultiply = ([ax, ay, az, aw], [bx, by, bz, bw]) => [
  aw * bx + ax * bw + ay * bz - az * by,
  aw * by - ax * bz + ay * bw + az * bx,
  aw * bz + ax * by - ay * bx + az * bw,
  aw * bw - ax * bx - ay * by - az * bz,
];

const quatAround = (axis, angle) => [...axis.map((v) => v * Math.sin(angle / 2)), Math.cos(angle / 2)];

function quatToMatrix([x, y, z, w]) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}

function matrixToQuat([m00, m01, m02, m10, m11, m12, m20, m21, m22]) {
  const q = m22 < 0
    ? (m00 > m11 ? [1 + m00 - m11 - m22, m01 + m10, m20 + m02, m21 - m12] : [m01 + m10, 1 - m00 + m11 - m22, m12 + m21, m02 - m20])
    : (m00 < -m11 ? [m20 + m02, m12 + m21, 1 - m00 - m11 + m22, m10 - m01] : [m21 - m12, m02 - m20, m10 - m01, 1 + m00 + m11 + m22]);
  return normalize(q);
}

function slerp(a, b, s) {
  let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = cos < 0 ? -1 : 1;
  cos = Math.min(1, cos * sign);
  const angle = Math.acos(cos);
  const [ka, kb] = angle < 1e-4 ? [1 - s, s] : [Math.sin((1 - s) * angle) / Math.sin(angle), Math.sin(s * angle) / Math.sin(angle)];
  return normalize(a.map((v, k) => ka * v + sign * kb * b[k]));
}

function lookRotation(forward, up) {
  const f = normalize(forward);
  const r = normalize(cross(f, up)), d = cross(f, r);
  return matrixToQuat([r[0], d[0], f[0], r[1], d[1], f[1], r[2], d[2], f[2]]);
}

const FLY_KEYS = {
  KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyQ: [0, 1, 0], KeyE: [0, -1, 0],
};
const ORBIT_SPEED = 0.0055;
const ZOOM_SPEED = 0.0011;
const SMOOTHING = 20;
const FLIGHT_MS = 750;
const POLE_LIMIT = 0.996;
const TAP_SLOP = 4;

export class CameraController {
  // aspect: captured frame W/H that a rig pose covers (Infinity = free camera); fxRatio: pinhole fx / fy
  pose = { eye: [0, 0, 0], q: [0, 0, 0, 1], fovY: 0.8, distance: 1, aspect: Infinity, fxRatio: 1 };
  up = [0, -1, 0];
  sceneRadius = 1;

  #pending = { yaw: 0, pitch: 0, panX: 0, panY: 0, zoom: 0 };
  #velocity = [0, 0, 0];
  #keys = new Set();
  #pointers = new Map();
  #flight = null;

  constructor(element, { wake, moved, tap, focus }) {
    this.element = element;
    this.wake = wake;
    this.moved = moved;
    element.addEventListener('contextmenu', (event) => event.preventDefault());
    element.addEventListener('pointerdown', (event) => {
      element.setPointerCapture(event.pointerId);
      const pan = event.button === 1 || event.button === 2 || event.shiftKey;
      this.#pointers.set(event.pointerId, { x: event.offsetX, y: event.offsetY, pan, travel: 0 });
      if (event.button === 1) event.preventDefault();
    });
    element.addEventListener('pointermove', (event) => this.#drag(event));
    element.addEventListener('pointerup', (event) => {
      const pointer = this.#pointers.get(event.pointerId);
      this.#pointers.delete(event.pointerId);
      if (pointer && pointer.travel <= TAP_SLOP && event.button === 0) tap?.(event.offsetX, event.offsetY, event);
    });
    element.addEventListener('pointercancel', (event) => this.#pointers.delete(event.pointerId));
    element.addEventListener('dblclick', (event) => focus?.(event.offsetX, event.offsetY));
    element.addEventListener('wheel', (event) => {
      event.preventDefault();
      this.#input({ zoom: event.deltaY * [1, 16, 400][event.deltaMode] * ZOOM_SPEED });
    }, { passive: false });
    window.addEventListener('blur', () => this.#keys.clear());
  }

  #drag(event) {
    const pointer = this.#pointers.get(event.pointerId);
    if (!pointer) return;
    const dx = event.offsetX - pointer.x, dy = event.offsetY - pointer.y;
    pointer.travel += Math.hypot(dx, dy);
    if (this.#pointers.size === 2) {
      const other = [...this.#pointers].find(([id]) => id !== event.pointerId)[1];
      const before = Math.hypot(pointer.x - other.x, pointer.y - other.y);
      const after = Math.hypot(event.offsetX - other.x, event.offsetY - other.y);
      this.#input({ panX: dx / 2, panY: dy / 2, zoom: Math.log(Math.max(before, 1) / Math.max(after, 1)) });
    } else if (pointer.travel > TAP_SLOP) {
      this.#input(pointer.pan ? { panX: dx, panY: dy } : { yaw: -dx * ORBIT_SPEED, pitch: -dy * ORBIT_SPEED });
    }
    pointer.x = event.offsetX;
    pointer.y = event.offsetY;
  }

  #input(deltas) {
    this.#flight = null;
    if (this.pose.aspect < Infinity) {
      const { clientWidth, clientHeight } = this.element;
      const { focal } = this.view(clientWidth, clientHeight);
      this.pose = { ...this.pose, fovY: 2 * Math.atan(clientHeight / (2 * focal[1])), aspect: Infinity };
    }
    for (const [name, delta] of Object.entries(deltas)) this.#pending[name] += delta;
    this.moved();
    this.wake();
  }

  key(event, down) {
    if (event.code === 'ShiftLeft' || event.code === 'ShiftRight') this.fast = down;
    if (!FLY_KEYS[event.code]) return false;
    if (down) {
      this.#keys.add(event.code);
      this.#input({});
    } else {
      this.#keys.delete(event.code);
    }
    return true;
  }

  get rotation() { return quatToMatrix(this.pose.q); }
  get forward() {
    const R = this.rotation;
    return [R[2], R[5], R[8]];
  }
  get pivot() { return add(this.pose.eye, this.forward, this.pose.distance); }

  view(width, height) {
    const R = this.rotation;
    const { fovY, aspect, fxRatio = 1 } = this.pose;
    const tanY = Math.tan(fovY / 2);
    // Rig poses scale the captured frame to cover the canvas; free poses keep the vertical FoV
    const fy = Math.max(height, width / aspect) / (2 * tanY), fx = fy * fxRatio;
    const rig = aspect < Infinity;
    return {
      eye: this.pose.eye,
      w2c: [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]],
      focal: [fx, fy],
      // EWA slope clamp of the reference rasterizer (1.3 tan of the captured FoV when snapped to a rig view)
      limit: [
        FRUSTUM_SLACK * Math.max(width / (2 * fx), rig ? (aspect * tanY) / fxRatio : 0),
        FRUSTUM_SLACK * Math.max(height / (2 * fy), rig ? tanY : 0),
      ],
      width,
      height,
    };
  }

  /** Yaws about `up` around `center` (turntable) or the current pivot, without cancelling user smoothing. */
  orbitBy(yawRad, center = null) {
    if (!center) return this.#orbit(yawRad, 0, 0);
    const turn = quatAround(this.up, yawRad), R = quatToMatrix(turn);
    const d = add(this.pose.eye, center, -1);
    this.pose.q = normalize(quatMultiply(turn, this.pose.q));
    this.pose.eye = add(center, [0, 3, 6].map((r) => R[r] * d[0] + R[r + 1] * d[1] + R[r + 2] * d[2]));
  }

  update(dt, now) {
    if (this.#flight) return this.#advanceFlight(now);
    const applied = 1 - Math.exp(-SMOOTHING * dt);
    const step = {};
    let remaining = 0;
    for (const name in this.#pending) {
      step[name] = this.#pending[name] * applied;
      this.#pending[name] -= step[name];
      remaining += Math.abs(this.#pending[name]) * (name.startsWith('pan') ? ORBIT_SPEED : 1);
    }
    if (remaining < 1e-5) for (const name in this.#pending) this.#pending[name] = 0;

    const R = this.rotation, column = (c) => [R[c], R[c + 3], R[c + 6]];
    if (step.panX || step.panY) {
      const worldPerPixel = 2 * Math.tan(this.pose.fovY / 2) * this.pose.distance / Math.max(1, this.element.clientHeight);
      const panX = -step.panX * worldPerPixel / (this.pose.fxRatio ?? 1);
      this.pose.eye = add(add(this.pose.eye, column(0), panX), column(1), -step.panY * worldPerPixel);
    }
    if (step.yaw || step.pitch || step.zoom) this.#orbit(step.yaw, step.pitch, step.zoom);

    const speed = this.sceneRadius * (this.fast ? 2.4 : 0.6);
    const target = [0, 0, 0];
    for (const code of this.#keys) {
      const [x, y, z] = FLY_KEYS[code];
      for (let r = 0; r < 3; r++) target[r] += speed * (R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * z);
    }
    this.#velocity = this.#velocity.map((v, r) => lerp(v, target[r], 1 - Math.exp(-10 * dt)));
    if (Math.hypot(...this.#velocity) < speed * 1e-3) this.#velocity = [0, 0, 0];
    this.pose.eye = add(this.pose.eye, this.#velocity, dt);
    return remaining >= 1e-5 || this.#keys.size > 0 || this.#velocity.some(Boolean);
  }

  #orbit(yaw, pitch, zoom) {
    const pivot = this.pivot;
    let q = quatMultiply(quatAround(this.up, yaw), this.pose.q);
    const pitched = quatMultiply(q, quatAround([1, 0, 0], pitch));
    const lean = (candidate) => {
      const R = quatToMatrix(candidate);
      return Math.abs(dot([R[2], R[5], R[8]], this.up));
    };
    if (lean(pitched) < POLE_LIMIT || lean(pitched) < lean(q)) q = pitched;
    this.pose.q = normalize(q);
    this.pose.distance = Math.max(this.pose.distance * Math.exp(zoom), this.sceneRadius * 1e-3);
    this.pose.eye = add(pivot, this.forward, -this.pose.distance);
  }

  #advanceFlight(now) {
    const { from, to, started, pivot } = this.#flight;
    // rAF timestamps can precede the performance.now() taken in the input handler that started the flight
    const s = Math.min(1, Math.max(0, (now - started) / FLIGHT_MS));
    const eased = s < 0.5 ? 4 * s ** 3 : 1 - (2 - 2 * s) ** 3 / 2;
    this.pose = {
      eye: from.eye.map((v, c) => lerp(v, to.eye[c], eased)),
      q: slerp(from.q, to.q, eased),
      fovY: lerp(from.fovY, to.fovY, eased),
      distance: lerp(from.distance, to.distance, eased),
      aspect: 1 / lerp(1 / from.aspect, 1 / to.aspect, eased),
      fxRatio: lerp(from.fxRatio ?? 1, to.fxRatio ?? 1, eased),
    };
    if (pivot) this.pose.eye = add(pivot, this.forward, -this.pose.distance);
    if (s < 1) return true;
    this.#flight.landed?.();
    this.#flight = null;
    return true;
  }

  snapTo(pose) {
    this.#flight = null;
    for (const name in this.#pending) this.#pending[name] = 0;
    this.pose = { ...this.pose, aspect: Infinity, ...pose };
    this.wake();
  }

  flyTo(pose, { pivot, landed } = {}) {
    this.snapTo(this.pose);
    this.#flight = { from: this.pose, to: { ...this.pose, aspect: Infinity, ...pose }, started: performance.now(), pivot, landed };
  }

  focusOn(point) {
    const distance = Math.max(dot(add(point, this.pose.eye, -1), this.forward), this.sceneRadius * 1e-3);
    this.flyTo({ eye: add(point, this.forward, -distance), distance });
  }

  viewFrom(axis) {
    const forward = axis.map((v) => -v);
    const R = this.rotation;
    const vertical = Math.abs(dot(forward, this.up)) > POLE_LIMIT;
    const heading = dot(forward, this.up) > 0 ? -1 : 1;
    const up = vertical ? [R[2], R[5], R[8]].map((v) => v * heading) : this.up;
    const degenerate = Math.hypot(...cross(forward, up)) < 1e-3;
    this.flyTo({ q: lookRotation(forward, degenerate ? [-R[1], -R[4], -R[7]] : up) }, { pivot: this.pivot });
  }
}

export function rigPose({ eye, rotation, fovY, fx, fy, width, height }, target) {
  const depth = dot(add(target, eye, -1), [rotation[2], rotation[5], rotation[8]]);
  return {
    eye,
    q: matrixToQuat(rotation),
    fovY,
    aspect: width / height || Infinity,
    fxRatio: fx > 0 && fy > 0 ? fx / fy : 1,
    distance: Math.max(depth, 0.1 * Math.hypot(...add(target, eye, -1))),
  };
}

export class CameraPath {
  keys = [];
  closed = false; // closed loops wrap from the last key back to the first at t = 1

  add(t, pose) {
    this.remove(t);
    this.keys.push({ ...pose, t });
    this.keys.sort((a, b) => a.t - b.t);
  }

  remove(t) {
    this.keys = this.keys.filter((key) => Math.abs(key.t - t) > 1e-6);
  }

  at(t) {
    const { keys, closed } = this;
    const n = keys.length;
    let k = 0;
    if (closed) {
      t -= Math.floor(t);
      k = n - 1;
      while (k > 0 && keys[k].t > t) k--;
      if (keys[k].t > t) k = n - 1; // before the first key: still on the wrap-around segment
    } else {
      if (t <= keys[0].t) return keys[0];
      if (t >= keys[n - 1].t) return keys[n - 1];
      k = keys.findIndex((key) => key.t > t) - 1;
    }
    const key = (j) => keys[closed ? (j + n) % n : Math.min(n - 1, Math.max(0, j))];
    const a = key(k), b = key(k + 1), p0 = key(k - 1), p3 = key(k + 2);
    const span = b.t > a.t ? b.t - a.t : b.t + 1 - a.t;
    const u = Math.min(1, Math.max(0, (t >= a.t ? t - a.t : t + 1 - a.t) / span));
    const catmullRom = (y0, y1, y2, y3) => 0.5 * (2 * y1 + (-y0 + y2) * u
      + (2 * y0 - 5 * y1 + 4 * y2 - y3) * u * u + (-y0 + 3 * y1 - 3 * y2 + y3) * u ** 3);
    return {
      eye: [0, 1, 2].map((c) => catmullRom(p0.eye[c], a.eye[c], b.eye[c], p3.eye[c])),
      q: slerp(a.q, b.q, u),
      fovY: lerp(a.fovY, b.fovY, u),
      distance: lerp(a.distance, b.distance, u),
      aspect: 1 / lerp(1 / a.aspect, 1 / b.aspect, u),
      fxRatio: lerp(a.fxRatio ?? 1, b.fxRatio ?? 1, u),
    };
  }

  curve(samples = 96) {
    return this.keys.length < 2 ? [] : Array.from({ length: samples + 1 }, (_, k) => this.at(k / samples).eye);
  }
}

/**
 * Orders rig cameras by azimuth about `up` through `center`, starting after the widest angular gap so the
 * tour sweeps once across the rig instead of zig-zagging in file order. Rigs that surround the subject
 * (widest gap < 135°, e.g. BlueCoral3D 360° dives) become closed loops starting at `home`.
 */
export function tourOrder(cameras, center, up, home = cameras[0]) {
  const a = normalize(cross(up, Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])), b = cross(up, a);
  const ring = cameras.map((cam) => {
    const d = add(cam.eye, center, -1);
    return { cam, phi: Math.atan2(dot(d, b), dot(d, a)) };
  }).sort((p, q) => p.phi - q.phi);
  let start = 0, widest = 0;
  ring.forEach((r, k) => {
    const gap = (k + 1 < ring.length ? ring[k + 1].phi : ring[0].phi + 2 * Math.PI) - r.phi;
    if (gap > widest) [widest, start] = [gap, (k + 1) % ring.length];
  });
  const closed = ring.length >= 3 && widest < 0.75 * Math.PI;
  if (closed) start = Math.max(0, ring.findIndex((r) => r.cam === home));
  return { cameras: [...ring.slice(start), ...ring.slice(0, start)].map((r) => r.cam), closed };
}

function solveSym3([a00, a01, a02, a11, a12, a22], [b0, b1, b2]) {
  const c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
  const c11 = a00 * a22 - a02 * a02, c12 = a01 * a02 - a00 * a12, c22 = a00 * a11 - a01 * a01;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-9) return null;
  return [
    (c00 * b0 + c01 * b1 + c02 * b2) / det,
    (c01 * b0 + c11 * b1 + c12 * b2) / det,
    (c02 * b0 + c12 * b1 + c22 * b2) / det,
  ];
}

export function frameScene(model, cameras, forcedUp = null) {
  const { count, xyz, alpha } = model;
  const step = Math.max(1, Math.floor(count / 4096));
  const xs = [], ys = [], zs = [];
  for (let i = 0; i < count; i += step) {
    if (alpha[i] < 0.05) continue;
    xs.push(xyz[i * 3]);
    ys.push(xyz[i * 3 + 1]);
    zs.push(xyz[i * 3 + 2]);
  }
  const quantile = (values, p) => {
    if (!values.length) return 0;
    const sorted = Float64Array.from(values).sort();
    return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
  };
  let center = [xs, ys, zs].map((v) => quantile(v, 0.5));

  // For multi-view / 360° rigs, triangulate the optical-axis focus center so orbit pivots on the foreground subject
  if (cameras.length >= 3) {
    const eps = 1e-2 * cameras.length;
    const A = [eps, 0, 0, eps, 0, eps];
    const rhs = center.map((c) => eps * c);
    for (const { eye, rotation: R } of cameras) {
      const [fx, fy, fz] = normalize([R[2], R[5], R[8]]);
      const p00 = 1 - fx * fx, p01 = -fx * fy, p02 = -fx * fz;
      const p11 = 1 - fy * fy, p12 = -fy * fz, p22 = 1 - fz * fz;
      A[0] += p00; A[1] += p01; A[2] += p02; A[3] += p11; A[4] += p12; A[5] += p22;
      rhs[0] += p00 * eye[0] + p01 * eye[1] + p02 * eye[2];
      rhs[1] += p01 * eye[0] + p11 * eye[1] + p12 * eye[2];
      rhs[2] += p02 * eye[0] + p12 * eye[1] + p22 * eye[2];
    }
    const solved = solveSym3(A, rhs);
    if (solved && solved.every(Number.isFinite)) {
      const refCam = cameras.find((c) => c.test) || cameras[0];
      const fwd = [refCam.rotation[2], refCam.rotation[5], refCam.rotation[8]];
      if (dot(add(solved, refCam.eye, -1), fwd) > 0.25) center = solved;
    }
  }

  const radii = [];
  let cov = [0, 0, 0, 0, 0, 0];
  for (let k = 0; k < xs.length; k++) {
    const [dx, dy, dz] = [xs[k] - center[0], ys[k] - center[1], zs[k] - center[2]];
    radii.push(Math.hypot(dx, dy, dz));
    cov = [cov[0] + dx * dx, cov[1] + dx * dy, cov[2] + dx * dz, cov[3] + dy * dy, cov[4] + dy * dz, cov[5] + dz * dz];
  }
  let radius = Math.max(quantile(radii, 0.85) || 1, 1e-2);
  if (cameras.length >= 3) {
    const camDists = cameras.map(({ eye }) => Math.hypot(eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]));
    const rigRadius = quantile(camDists, 0.5);
    if (rigRadius > 0.1) radius = Math.min(radius, rigRadius * 1.6);
  }

  let up = forcedUp || (cameras.length ? estimateUp(cameras) : null);
  if (!up) {
    const flattest = eigenSymmetric3(cov).vectors[0];
    const zAxis = [0, 1, 2].reduce((best, a) => (Math.abs(flattest[a]) > Math.abs(flattest[best]) ? a : best), 2);
    up = [0, 0, 0];
    up[zAxis] = 1;
  }

  const candidate = [1, 0, 0].some((v, c) => Math.abs(v - Math.abs(up[c])) > 0.1) ? [1, 0, 0] : [0, 1, 0];
  const axisA = normalize(cross(up, candidate)), axisB = cross(up, axisA);
  const heights = xs.map((_, k) => xs[k] * up[0] + ys[k] * up[1] + zs[k] * up[2]);
  const rawStep = radius / 8, decade = 10 ** Math.floor(Math.log10(rawStep));
  const spacing = [1, 2, 5, 10].find((m) => m * decade >= rawStep) * decade;
  const grid = { up, axisA, axisB, height: quantile(heights, 0.04) - radius * 0.04, spacing };

  let home;
  if (cameras.length) {
    const firstTest = cameras.find((c) => c.test) || cameras[0];
    home = rigPose(firstTest, center);
  } else {
    const fovY = 0.78, distance = radius * 2.1;
    const eye = add(add(add(center, axisA, distance * 0.76), axisB, -distance * 0.56), up, distance * 0.34);
    home = { eye, q: lookRotation(add(center, eye, -1), up), fovY, distance, aspect: Infinity, fxRatio: 1 };
  }
  return { center, radius, up, grid, home };
}

/**
 * World up for a camera rig. Divers pitch toward the reef but rarely roll, so up is the direction most
 * orthogonal to every camera's right axis (nerfstudio "vertical"). Averaging camera up vectors instead
 * leans toward the mean pitch on partial or tilted 360° trajectories. The mean up only fixes the sign, and
 * is used directly (made orthogonal to the shared right axis) for degenerate forward-facing rigs.
 */
function estimateUp(cameras) {
  const mean = [0, 0, 0], M = [0, 0, 0, 0, 0, 0];
  for (const { rotation: R } of cameras) {
    const rx = R[0], ry = R[3], rz = R[6];
    mean[0] -= R[1]; mean[1] -= R[4]; mean[2] -= R[7];
    M[0] += rx * rx; M[1] += rx * ry; M[2] += rx * rz; M[3] += ry * ry; M[4] += ry * rz; M[5] += rz * rz;
  }
  if (Math.hypot(...mean) < 1e-6) return null;
  const { values, vectors } = eigenSymmetric3(M);
  // Right axes span a plane (second singular value > 0.17 sqrt(n)) -> its normal; else project the mean up
  const up = values[1] > 0.0289 * cameras.length
    ? vectors[0]
    : add(mean, vectors[2], -dot(mean, vectors[2]));
  const n = normalize(up);
  return dot(n, mean) < 0 ? n.map((v) => -v) : n;
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement('a'), { href: url, download: filename }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function savePng(canvas, filename) {
  canvas.toBlob((blob) => blob && downloadBlob(blob, filename), 'image/png');
}

export function recordWebm(canvas, filename) {
  const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
  if (!mimeType) throw new Error('WebM MediaRecorder is not supported by this browser.');
  const stream = canvas.captureStream(60);
  const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 18_000_000 });
  const chunks = [];
  recorder.addEventListener('dataavailable', (e) => e.data.size && chunks.push(e.data));
  recorder.addEventListener('stop', () => {
    stream.getTracks().forEach((track) => track.stop());
    downloadBlob(new Blob(chunks, { type: mimeType }), filename);
  });
  recorder.start();
  return () => recorder.state === 'recording' && recorder.stop();
}
