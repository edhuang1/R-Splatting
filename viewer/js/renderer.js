// WebGL2 R-Splatting renderer (v2 CPS + RGB8): instanced EWA Gaussian splats with Compact Prefix
// Storage (CPS) SH, zero-copy RGB8 VSNF cached affine SH modulation, 3D Beer-Lambert transport,
// degree-2 SH directional far-water veiling dome, PGSO reliability diagnostics, and 2-sigma rings.

import {
  FOOTPRINT_SIGMA, MAX_ALPHA, MIN_ALPHA, NEAR_Z, PIXEL_VARIANCE, RING_SIGMA, SH_C0, SH_C1, SH_C2, SH_C3,
} from './rsplat-math.js';

export const RENDER_MODES = [
  { id: 'full', label: 'Full' },
  { id: 'intrinsic', label: 'Intrinsic' },
  { id: 'transmittance', label: 'Transmittance' },
  { id: 'backscatter', label: 'Backscatter' },
  { id: 'pgso', label: 'PGSO ω' },
  { id: 'rings', label: 'Ellipsoids' },
  { id: 'depth', label: 'Depth' },
];

const MODE_IDS = RENDER_MODES.map((m) => m.id);
const TEXTURE_WIDTH = 4096;
const GEOMETRY_TEXELS = 4;
const GEOMETRY_PER_ROW = TEXTURE_WIDTH / GEOMETRY_TEXELS;
const QUADS_PER_INSTANCE = 128;
const float = (x) => (Number.isInteger(x) ? `${x}.0` : String(x));

// Degree-2 SH far-water dome B_inf(d, z^m) of eval_directional_bg / apply_beer_lambert_medium (unnormalized basis)
const DOME_GLSL = `
uniform vec3 uBgSh[9];
vec3 evalDome(vec3 d) {
  vec3 logits = uBgSh[0] + d.y * uBgSh[1] + d.z * uBgSh[2] + d.x * uBgSh[3]
    + (d.x * d.y) * uBgSh[4] + (d.y * d.z) * uBgSh[5] + (3.0 * d.z * d.z - 1.0) * uBgSh[6]
    + (d.x * d.z) * uBgSh[7] + (d.x * d.x - d.y * d.y) * uBgSh[8];
  return 1.0 / (1.0 + exp(-logits));
}`;

// utils/sh_utils.eval_sh bands 1..3 as [constant, polynomial] in CPS row order, emitted as straight-line GLSL
const SH_TERMS = [
  [-SH_C1, 'y'], [SH_C1, 'z'], [-SH_C1, 'x'],
  [SH_C2[0], 'x * y'], [SH_C2[1], 'y * z'], [SH_C2[2], '(2.0 * zz - xx - yy)'], [SH_C2[3], 'x * z'], [SH_C2[4], '(xx - yy)'],
  [SH_C3[0], 'y * (3.0 * xx - yy)'], [SH_C3[1], 'x * y * z'], [SH_C3[2], 'y * (4.0 * zz - xx - yy)'],
  [SH_C3[3], 'z * (2.0 * zz - 3.0 * xx - 3.0 * yy)'], [SH_C3[4], 'x * (4.0 * zz - xx - yy)'],
  [SH_C3[5], 'z * (xx - yy)'], [SH_C3[6], 'x * (xx - 3.0 * yy)'],
];
const shBand = (from, to) => SH_TERMS.slice(from, to)
  .map(([k, poly], j) => `  sum += (${float(k)} * ${poly}) * shCoeff(base, ${from + j});`).join('\n');

const SPLAT_VERTEX = `#version 300 es
precision highp float;
precision highp int;

uniform highp usampler2D uOrder;
uniform highp usampler2D uGeometry;
uniform highp sampler2D uSh;
uniform highp sampler2D uVsnfV;
uniform highp sampler2D uVsnfB;

uniform mat3 uW2C;
uniform vec3 uEye;
uniform vec2 uViewport, uFocal, uLimit, uDepthRange;
uniform float uScale, uDilation, uOpacityGain, uOpacityMin, uOmegaMin, uSDepth, uBlend;
uniform vec3 uBetaD, uBetaB;
uniform vec3 uShScale[15]; // per row-channel CPS scale, pre-multiplied by 255 / 127
uniform vec3 uVMinA, uVSpanA, uBMinA, uBSpanA;
uniform vec3 uVMinB, uVSpanB, uBMinB, uBSpanB;
uniform int uDrawn, uCount, uShCap, uMode, uAppA, uAppB;

out vec2 vOffset;
flat out vec4 vColor;
flat out vec2 vSigma;

vec3 rampTurbo(float t) {
  t = clamp(t, 0.0, 1.0);
  const vec3 a = vec3(0.08, 0.14, 0.26);
  const vec3 b = vec3(0.11, 0.56, 0.59);
  const vec3 c = vec3(0.95, 0.78, 0.24);
  const vec3 d = vec3(0.86, 0.28, 0.18);
  if (t < 0.36) return mix(a, b, t / 0.36);
  if (t < 0.72) return mix(b, c, (t - 0.36) / 0.36);
  return mix(c, d, (t - 0.72) / 0.28);
}

vec3 rampReliability(float w) {
  w = clamp((w - 0.55) / 0.45, 0.0, 1.0);
  const vec3 low = vec3(0.91, 0.31, 0.19);
  const vec3 mid = vec3(0.95, 0.77, 0.26);
  const vec3 high = vec3(0.12, 0.62, 0.58);
  return w < 0.5 ? mix(low, mid, w * 2.0) : mix(mid, high, (w - 0.5) * 2.0);
}

${DOME_GLSL}

void fetchVsnf(int app, int id, vec3 vMin, vec3 vSpan, vec3 bMin, vec3 bSpan, out vec3 vMod, out vec3 bMod) {
  int idx = app * uCount + id;
  ivec2 uv = ivec2(idx & 4095, idx >> 12);
  vMod = texelFetch(uVsnfV, uv, 0).rgb * vSpan + vMin;
  bMod = texelFetch(uVsnfB, uv, 0).rgb * bSpan + bMin;
}

// Exporter stores q = round(127 k / s) + 128, so k = (q / 255 - 128 / 255) * (255 / 127) s
vec3 shCoeff(int base, int r) {
  int i = base + r;
  return (texelFetch(uSh, ivec2(i & 4095, i >> 12), 0).rgb - ${float(128 / 255)}) * uShScale[r];
}

// Band-by-band CPS prefix evaluation: constant indices only, and low-degree splats skip higher-band fetches
vec3 evalRestSh(int base, int degree, vec3 d) {
  vec3 sum = vec3(0.0);
  if (degree < 1) return sum;
  float x = d.x, y = d.y, z = d.z;
${shBand(0, 3)}
  if (degree < 2) return sum;
  float xx = x * x, yy = y * y, zz = z * z;
${shBand(3, 8)}
  if (degree < 3) return sum;
${shBand(8, 15)}
  return sum;
}

void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
  vColor = vec4(0.0);
  int slot = gl_InstanceID * ${QUADS_PER_INSTANCE} + gl_VertexID / 4;
  if (slot >= uDrawn) return;
  int id = int(texelFetch(uOrder, ivec2(slot & 4095, slot >> 12), 0).r);
  ivec2 at = ivec2((id & 1023) * ${GEOMETRY_TEXELS}, id >> 10);

  vec4 mean = uintBitsToFloat(texelFetch(uGeometry, at, 0));               // xyz, alpha
  vec4 covA = uintBitsToFloat(texelFetch(uGeometry, at + ivec2(1, 0), 0)); // c00, c01, c02, c11
  vec4 covB = uintBitsToFloat(texelFetch(uGeometry, at + ivec2(2, 0), 0)); // c12, c22, omega, nearFade

  float omega = covB.z;
  if (omega < uOmegaMin) return;
  float opacity = mean.w;
  if (opacity < uOpacityMin) return;
  opacity = min(opacity * uOpacityGain, 1.0);
  if (opacity < ${float(MIN_ALPHA)}) return;

  vec3 rel = mean.xyz - uEye;
  vec3 p = uW2C * rel;
  if (p.z <= ${float(NEAR_Z)}) return;
  mat3 cov = mat3(covA.xyz, covA.y, covA.w, covB.x, covA.z, covB.xy) * (uScale * uScale);

  // Near-field guard: inside a splat EWA's affine projection degenerates into a screen-filling blob (flying
  // through large background / water-column Gaussians). The exporter flags (covB.w) only well-conditioned
  // splats that hold no rig camera within 2.2 sigma, so fading them from 2 to 1 sigma never alters a
  // ground-truth view; the trace test skips the inverse unless the eye is within 2 sigma_max.
  if (covB.w > 0.5 && dot(rel, rel) < 4.0 * (cov[0][0] + cov[1][1] + cov[2][2])) {
    opacity *= smoothstep(1.0, 4.0, dot(rel, inverse(cov) * rel));
    if (opacity < ${float(MIN_ALPHA)}) return;
  }

  // EWA J W Sigma W^T J^T with per-axis pinhole focal (fx, fy) and the reference 1.3 tan(FoV) slope clamp
  vec2 slope = clamp(p.xy / p.z, -uLimit, uLimit);
  mat3 W = transpose(uW2C);
  vec3 u = (uFocal.x / p.z) * (W[0] - slope.x * W[2]);
  vec3 v = (uFocal.y / p.z) * (W[1] - slope.y * W[2]);
  vec3 covU = cov * u, covV = cov * v;
  float a = dot(u, covU) + uDilation;
  float b = dot(v, covU);
  float c = dot(v, covV) + uDilation;

  float half_ = 0.5 * (a - c), radius = length(vec2(half_, b));
  vec2 sigma = sqrt(vec2(0.5 * (a + c) + radius, max(0.5 * (a + c) - radius, uDilation)));
  vec2 axis = half_ >= 0.0 ? vec2(half_ + radius, b) : vec2(b, radius - half_);
  axis = radius > 0.0 ? normalize(axis) : vec2(1.0, 0.0);

  bool rings = uMode == ${MODE_IDS.indexOf('rings')};
  vec2 extent = rings ? ${float(RING_SIGMA)} + 1.5 / sigma : vec2(min(${float(FOOTPRINT_SIGMA)}, sqrt(2.0 * log(255.0 * opacity))));
  vec2 center = uFocal * p.xy / p.z;
  if (any(greaterThan(abs(center), 0.5 * uViewport + length(extent * sigma)))) return;
  // Every visible pixel lies within |center| + half-diagonal of the splat center, so trimming the quad there is
  // exact and keeps huge near-camera / background splats away from extreme clip-space coordinates
  extent = min(extent, (length(center) + length(0.5 * uViewport) + 2.0) / sigma);

  vOffset = extent * vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID & 2) - 1);
  vSigma = sigma;
  vec2 pixel = center + vOffset.x * sigma.x * axis + vOffset.y * sigma.y * vec2(-axis.y, axis.x);
  gl_Position = vec4(pixel / (0.5 * uViewport) * vec2(1.0, -1.0), 0.0, 1.0);

  // Flat varyings come from the provoking vertex, which the index buffer makes corner 3 for both triangles,
  // so only that corner fetches SH / VSNF and evaluates the medium
  if ((gl_VertexID & 3) != 3) return;
  uvec4 tail = texelFetch(uGeometry, at + ivec2(3, 0), 0);                 // dc.rgb, (shRowPtr<<2)|shLevel
  vec3 color;
  if (uMode == ${MODE_IDS.indexOf('pgso')}) {
    color = rampReliability(omega);
  } else if (uMode == ${MODE_IDS.indexOf('depth')}) {
    float t = log(max(uDepthRange.y, 1e-3) / max(p.z, 1e-3)) / max(log(max(uDepthRange.y, 1e-2) / max(uDepthRange.x, 1e-3)), 1e-4);
    color = rampTurbo(t);
  } else {
    float dist = max(length(rel), 1e-6);
    vec3 dir = rel / dist;
    float dNorm = clamp(dist / max(uSDepth, 1e-4), 0.0, 5.0);
    vec3 tD = exp(-dNorm * uBetaD);
    if (uMode == ${MODE_IDS.indexOf('transmittance')}) {
      color = tD;
    } else {
      vec3 veil = evalDome(dir) * (1.0 - exp(-dNorm * uBetaB));
      if (uMode == ${MODE_IDS.indexOf('backscatter')}) {
        color = veil;
      } else {
        vec3 vMod, bMod;
        if (uAppA == uAppB || uBlend >= 0.999) {
          fetchVsnf(uAppB, id, uVMinB, uVSpanB, uBMinB, uBSpanB, vMod, bMod);
        } else if (uBlend <= 0.001) {
          fetchVsnf(uAppA, id, uVMinA, uVSpanA, uBMinA, uBSpanA, vMod, bMod);
        } else {
          vec3 v0, b0, v1, b1;
          fetchVsnf(uAppA, id, uVMinA, uVSpanA, uBMinA, uBSpanA, v0, b0);
          fetchVsnf(uAppB, id, uVMinB, uVSpanB, uBMinB, uBSpanB, v1, b1);
          vMod = mix(v0, v1, uBlend);
          bMod = mix(b0, b1, uBlend);
        }
        // VSNF affine modulation (dc' = v dc + b, rest' = v rest) then Beer-Lambert I = J T_d + B_inf w_b
        int shDeg = min(int(tail.w & 3u), uShCap);
        vec3 dcMod = uintBitsToFloat(tail.xyz) * vMod + bMod;
        vec3 jRaw = ${float(SH_C0)} * dcMod + evalRestSh(int(tail.w >> 2u), shDeg, dir) * vMod + 0.5;
        if (uMode == ${MODE_IDS.indexOf('intrinsic')} || rings) {
          color = max(jRaw, 0.0);
        } else {
          color = max(jRaw * tD + veil, 0.0);
        }
      }
    }
  }
  vColor = vec4(color, opacity);
}`;

const SPLAT_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vOffset;
flat in vec4 vColor;
flat in vec2 vSigma;
out vec4 fragColor;

void main() {
#ifdef RINGS
  float r = length(vOffset);
  float pixel = max(fwidth(r), 1e-6);
  float ring = 1.0 - smoothstep(0.5, 1.3, abs(r - ${float(RING_SIGMA)}) / pixel);
  float core = 1.0 - smoothstep(0.8, 1.6, length(vOffset * vSigma));
  float fill = r < ${float(RING_SIGMA)} ? 0.06 : 0.0;
  float alpha = max(max(0.82 * ring, core), fill) * sqrt(vColor.a);
#else
  float alpha = min(${float(MAX_ALPHA)}, vColor.a * exp(-0.5 * dot(vOffset, vOffset)));
#endif
  if (alpha < ${float(MIN_ALPHA)}) discard;
  fragColor = vec4(vColor.rgb * alpha, alpha);
}`;

const FULLSCREEN_VERTEX = `#version 300 es
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
}`;

const GRID_FRAGMENT = `#version 300 es
precision highp float;
uniform mat3 uW2C;
uniform vec3 uEye, uUp, uAxisA, uAxisB, uColor;
uniform vec2 uViewport, uFocal;
uniform float uHeight, uSpacing;
out vec4 fragColor;

float lines(vec2 p, float width) {
  vec2 w = fwidth(p);
  vec2 d = abs(fract(p - 0.5) - 0.5) / max(w, 1e-5);
  vec2 line = (1.0 - smoothstep(width - 0.5, width + 0.5, d)) * (1.0 - smoothstep(0.2, 0.6, w));
  return max(line.x, line.y);
}

void main() {
  vec2 pixel = vec2(gl_FragCoord.x, uViewport.y - gl_FragCoord.y) - 0.5 * uViewport;
  vec3 ray = vec3(pixel / uFocal, 1.0) * uW2C;
  float denom = dot(ray, uUp);
  if (abs(denom) < 1e-6) discard;
  float travel = (uHeight - dot(uEye, uUp)) / denom;
  if (travel <= 0.0) discard;
  vec3 hit = uEye + ray * travel;
  vec2 p = vec2(dot(hit, uAxisA), dot(hit, uAxisB)) / uSpacing;
  float strength = max(0.16 * lines(p, 0.6), 0.34 * lines(p / 10.0, 0.7));
  float fade = exp(-length(ray * travel) / (uSpacing * 45.0));
  float alpha = strength * fade;
  fragColor = vec4(uColor * alpha, alpha);
}`;

const RESOLVE_FRAGMENT = `#version 300 es
precision highp float;
uniform highp sampler2D uAccumulated;
uniform mat3 uW2C;
uniform vec2 uViewport, uFocal;
uniform vec3 uSolidBg;
uniform int uUseDome;
out vec4 fragColor;

${DOME_GLSL}

void main() {
  vec4 sum = texelFetch(uAccumulated, ivec2(gl_FragCoord.xy), 0);
  vec3 bg = uSolidBg;
  if (uUseDome == 1) {
    vec2 pixel = vec2(gl_FragCoord.x, uViewport.y - gl_FragCoord.y) - 0.5 * uViewport;
    bg = evalDome(normalize(vec3(pixel / uFocal, 1.0) * uW2C));
  }
  fragColor = vec4(min(sum.rgb + max(0.0, 1.0 - sum.a) * bg, 1.0), 1.0);
}`;

const SEGMENT_VERTEX = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aFrom;
layout(location = 1) in vec3 aTo;
layout(location = 2) in vec4 aColor;
layout(location = 3) in float aWidth;
uniform mat3 uW2C;
uniform vec3 uEye;
uniform vec2 uViewport, uFocal;
uniform float uPixelRatio;
out float vAcross;
flat out float vHalf;
flat out vec4 vColor;

void main() {
  vec3 p = uW2C * (aFrom - uEye), q = uW2C * (aTo - uEye);
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
  const float near = 0.05;
  if (max(p.z, q.z) <= near) return;
  if (p.z < near) p = mix(q, p, (q.z - near) / (q.z - p.z));
  if (q.z < near) q = mix(p, q, (p.z - near) / (p.z - q.z));
  vec2 a = uFocal * p.xy / p.z, b = uFocal * q.xy / q.z;
  vec2 along = b - a;
  along = length(along) > 1e-4 ? normalize(along) : vec2(1.0, 0.0);
  vHalf = 0.5 * aWidth * uPixelRatio;
  vAcross = ((gl_VertexID & 1) == 0 ? -1.0 : 1.0) * (vHalf + 1.0);
  bool atEnd = gl_VertexID >= 2;
  vec2 pixel = (atEnd ? b : a) + vec2(-along.y, along.x) * vAcross + along * (atEnd ? vHalf : -vHalf);
  gl_Position = vec4(pixel / (0.5 * uViewport) * vec2(1.0, -1.0), 0.0, 1.0);
  vColor = aColor;
}`;

const SEGMENT_FRAGMENT = `#version 300 es
precision highp float;
in float vAcross;
flat in float vHalf;
flat in vec4 vColor;
out vec4 fragColor;
void main() {
  float alpha = vColor.a * clamp(vHalf + 0.5 - abs(vAcross), 0.0, 1.0);
  fragColor = vec4(vColor.rgb * alpha, alpha);
}`;

const SEGMENT_FLOATS = 11;

export class Segments {
  data = [];

  add(from, to, color, alpha = 1, width = 1.5) {
    this.data.push(...from, ...to, ...color, alpha, width);
  }

  polyline(points, color, alpha, width) {
    for (let i = 1; i < points.length; i++) this.add(points[i - 1], points[i], color, alpha, width);
  }

  frustum({ eye, rotation: R, fovX, fovY, width, height }, depth, color, alpha = 0.78, lineWidth = 1.3) {
    const halfY = Math.tan(fovY / 2) * depth;
    const halfX = fovX ? Math.tan(fovX / 2) * depth : halfY * (width / height || 1.5);
    const world = (x, y) => [0, 1, 2].map((r) => eye[r] + R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * depth);
    const corners = [world(-halfX, -halfY), world(halfX, -halfY), world(halfX, halfY), world(-halfX, halfY)];
    for (let i = 0; i < 4; i++) {
      this.add(eye, corners[i], color, alpha * 0.65, lineWidth);
      this.add(corners[i], corners[(i + 1) % 4], color, alpha, lineWidth);
    }
  }
}

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', {
      alpha: false, depth: false, stencil: false, antialias: false, preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 is required for the R-Splatting 3D Studio.');
    this.gl = gl;
    this.canvas = canvas;
    this.floatTarget = Boolean(gl.getExtension('EXT_color_buffer_float'));

    this.programs = {
      splat: this.#program(SPLAT_VERTEX, SPLAT_FRAGMENT),
      rings: this.#program(SPLAT_VERTEX, SPLAT_FRAGMENT.replace('es\n', 'es\n#define RINGS\n')),
      grid: this.#program(FULLSCREEN_VERTEX, GRID_FRAGMENT),
      resolve: this.#program(FULLSCREEN_VERTEX, RESOLVE_FRAGMENT),
      segment: this.#program(SEGMENT_VERTEX, SEGMENT_FRAGMENT),
    };
    this.emptyArray = gl.createVertexArray();
    this.quadArray = gl.createVertexArray();
    gl.bindVertexArray(this.quadArray);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    // Corner 3 is the provoking vertex of both triangles and alone shades the splat's flat color. D3D11 and
    // Metal natively provoke on the first vertex; selecting that convention skips ANGLE's emulation of GL's
    // last-vertex rule (a geometry shader on D3D11) whenever WEBGL_provoking_vertex is available
    const provoking = gl.getExtension('WEBGL_provoking_vertex');
    provoking?.provokingVertexWEBGL(provoking.FIRST_VERTEX_CONVENTION_WEBGL);
    const corners = provoking ? [3, 0, 1, 3, 2, 0] : [0, 1, 3, 2, 0, 3];
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from({ length: QUADS_PER_INSTANCE * 6 },
      (_, k) => Math.floor(k / 6) * 4 + corners[k % 6]), gl.STATIC_DRAW);

    this.segmentArray = gl.createVertexArray();
    this.segmentBuffer = gl.createBuffer();
    gl.bindVertexArray(this.segmentArray);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.segmentBuffer);
    [[3, 0], [3, 3], [4, 6], [1, 10]].forEach(([size, offset], location) => {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, gl.FLOAT, false, SEGMENT_FLOATS * 4, offset * 4);
      gl.vertexAttribDivisor(location, 1);
    });

    this.accumulation = gl.createFramebuffer();
    this.textures = {};
    this.drawn = 0;
    this.modelMeta = { count: 0, sDepth: 1.0, shScale: new Float32Array(45) };
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.disable(gl.DEPTH_TEST);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  #program(vertexSource, fragmentSource) {
    const gl = this.gl;
    const handle = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(handle, shader);
    }
    gl.linkProgram(handle);
    if (!gl.getProgramParameter(handle, gl.LINK_STATUS)) {
      const logs = gl.getAttachedShaders(handle).map((s) => gl.getShaderInfoLog(s));
      throw new Error(`Shader build failed:\n${[gl.getProgramInfoLog(handle), ...logs].join('\n')}`);
    }
    const uniforms = {};
    for (let k = 0; k < gl.getProgramParameter(handle, gl.ACTIVE_UNIFORMS); k++) {
      const { name } = gl.getActiveUniform(handle, k);
      const clean = name.replace(/\[0\]$/, '');
      uniforms[clean] = gl.getUniformLocation(handle, clean);
    }
    return { handle, uniforms };
  }

  #replaceTexture(name, internalFormat, width, height) {
    const gl = this.gl;
    gl.deleteTexture(this.textures[name]);
    const texture = this.textures[name] = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, width, Math.max(1, height));
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.NEAREST);
    return texture;
  }

  #uploadLinear(format, type, data, texels, channels) {
    const gl = this.gl;
    if (!texels) return;
    const rows = Math.floor(texels / TEXTURE_WIDTH), rest = texels % TEXTURE_WIDTH;
    if (rows) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXTURE_WIDTH, rows, format, type, data, 0);
    if (rest) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, rest, 1, format, type, data, rows * TEXTURE_WIDTH * channels);
  }

  setModel(model) {
    const gl = this.gl;
    const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const shHeight = Math.max(1, Math.ceil(model.totalShRows / TEXTURE_WIDTH));
    const vsnfTexels = model.modes.length * model.count;
    const vsnfHeight = Math.max(1, Math.ceil(vsnfTexels / TEXTURE_WIDTH));
    const geometryHeight = Math.ceil(model.count / GEOMETRY_PER_ROW);
    if (Math.max(shHeight, vsnfHeight, geometryHeight) > limit) {
      throw new Error(`Scene exceeds this GPU's ${limit}px texture limit.`);
    }

    this.drawn = 0;
    this.modelMeta = {
      count: model.count,
      sDepth: model.sDepth || 1.0,
      shScale: Float32Array.from(model.shScale, (s) => (s * 255) / 127),
    };

    this.#replaceTexture('order', gl.R32UI, TEXTURE_WIDTH, Math.ceil(model.count / TEXTURE_WIDTH));

    this.#replaceTexture('sh', gl.RGB8, TEXTURE_WIDTH, shHeight);
    if (model.totalShRows > 0) {
      this.#uploadLinear(gl.RGB, gl.UNSIGNED_BYTE, model.shU8, model.totalShRows, 3);
    }

    this.#replaceTexture('vsnfV', gl.RGB8, TEXTURE_WIDTH, vsnfHeight);
    this.#uploadLinear(gl.RGB, gl.UNSIGNED_BYTE, model.modeVU8, vsnfTexels, 3);

    this.#replaceTexture('vsnfB', gl.RGB8, TEXTURE_WIDTH, vsnfHeight);
    this.#uploadLinear(gl.RGB, gl.UNSIGNED_BYTE, model.modeBU8, vsnfTexels, 3);

    this.#replaceTexture('geometry', gl.RGBA32UI, TEXTURE_WIDTH, geometryHeight);
    this.#packGeometry(model);

    const error = gl.getError();
    if (error !== gl.NO_ERROR) throw new Error(`WebGL upload error 0x${error.toString(16)}.`);
  }

  #packGeometry({ count, xyz, alpha, cov, omega, nearFade, dc, shRowPtr, shLevels }) {
    const gl = this.gl;
    const batchRows = 64, stride = GEOMETRY_TEXELS * 4;
    const bits = new Uint32Array(batchRows * TEXTURE_WIDTH * 4);
    const values = new Float32Array(bits.buffer);
    for (let row = 0; row * GEOMETRY_PER_ROW < count; row += batchRows) {
      const first = row * GEOMETRY_PER_ROW;
      const n = Math.min(count - first, batchRows * GEOMETRY_PER_ROW);
      for (let k = 0; k < n; k++) {
        const i = first + k, i3 = i * 3, i6 = i * 6;
        const o = Math.floor(k / GEOMETRY_PER_ROW) * TEXTURE_WIDTH * 4 + (k % GEOMETRY_PER_ROW) * stride;
        values[o] = xyz[i3]; values[o + 1] = xyz[i3 + 1]; values[o + 2] = xyz[i3 + 2]; values[o + 3] = alpha[i];
        for (let c = 0; c < 6; c++) values[o + 4 + c] = cov[i6 + c];
        values[o + 10] = omega[i]; values[o + 11] = nearFade ? nearFade[i] : 0;
        values[o + 12] = dc[i3]; values[o + 13] = dc[i3 + 1]; values[o + 14] = dc[i3 + 2];
        bits[o + 15] = shRowPtr[i] * 4 + (shLevels[i] & 3);
      }
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row, TEXTURE_WIDTH, Math.ceil(n / GEOMETRY_PER_ROW), gl.RGBA_INTEGER, gl.UNSIGNED_INT, bits);
    }
  }

  setOrder(order, drawn) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.textures.order);
    this.#uploadLinear(gl.RED_INTEGER, gl.UNSIGNED_INT, order, drawn, 1);
    this.drawn = drawn;
  }

  resize(width, height) {
    if (this.canvas.width === width && this.canvas.height === height && this.textures.accumulated) return;
    const gl = this.gl;
    this.canvas.width = width;
    this.canvas.height = height;
    const texture = this.#replaceTexture('accumulated', this.floatTarget ? gl.RGBA16F : gl.RGBA8, width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accumulation);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  }

  #use(name, view) {
    const gl = this.gl;
    const { handle, uniforms } = this.programs[name];
    gl.useProgram(handle);
    if (view) {
      if (uniforms.uW2C) gl.uniformMatrix3fv(uniforms.uW2C, true, view.w2c);
      if (uniforms.uEye) gl.uniform3fv(uniforms.uEye, view.eye);
      if (uniforms.uViewport) gl.uniform2f(uniforms.uViewport, view.width, view.height);
      if (uniforms.uFocal) gl.uniform2fv(uniforms.uFocal, view.focal);
    }
    return uniforms;
  }

  render({ view, panes, display, grid, segments, pixelRatio }) {
    const gl = this.gl;
    gl.viewport(0, 0, view.width, view.height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accumulation);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);

    if (grid) {
      const u = this.#use('grid', view);
      const refBg = panes[0]?.solidBg || [0.06, 0.14, 0.19];
      gl.uniform3fv(u.uUp, grid.up);
      gl.uniform3fv(u.uAxisA, grid.axisA);
      gl.uniform3fv(u.uAxisB, grid.axisB);
      gl.uniform3fv(u.uColor, refBg[0] > 0.5 ? [0.1, 0.13, 0.17] : [0.55, 0.75, 0.85]);
      gl.uniform1f(u.uHeight, grid.height);
      gl.uniform1f(u.uSpacing, grid.spacing);
      gl.bindVertexArray(this.emptyArray);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    if (this.drawn > 0) {
      gl.bindVertexArray(this.quadArray);
      ['order', 'geometry', 'sh', 'vsnfV', 'vsnfB'].forEach((name, unit) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, this.textures[name]);
      });
      gl.activeTexture(gl.TEXTURE0);
      gl.enable(gl.SCISSOR_TEST);
      for (const pane of panes) {
        const left = Math.round(pane.from * view.width);
        gl.scissor(left, 0, Math.round(pane.to * view.width) - left, view.height);
        const u = this.#use(pane.mode === 'rings' ? 'rings' : 'splat', view);
        gl.uniform1i(u.uOrder, 0);
        gl.uniform1i(u.uGeometry, 1);
        gl.uniform1i(u.uSh, 2);
        gl.uniform1i(u.uVsnfV, 3);
        gl.uniform1i(u.uVsnfB, 4);
        gl.uniform1i(u.uDrawn, this.drawn);
        gl.uniform1i(u.uCount, this.modelMeta.count);
        gl.uniform1i(u.uShCap, pane.shCap);
        gl.uniform1i(u.uMode, MODE_IDS.indexOf(pane.mode));
        gl.uniform1i(u.uAppA, pane.appA);
        gl.uniform1i(u.uAppB, pane.appB);
        gl.uniform1f(u.uBlend, pane.blend);
        gl.uniform1f(u.uSDepth, this.modelMeta.sDepth);
        gl.uniform3fv(u.uShScale, this.modelMeta.shScale);
        gl.uniform3fv(u.uVMinA, pane.modeA.vMin);
        gl.uniform3fv(u.uVSpanA, pane.modeA.vSpan);
        gl.uniform3fv(u.uBMinA, pane.modeA.bMin);
        gl.uniform3fv(u.uBSpanA, pane.modeA.bSpan);
        gl.uniform3fv(u.uVMinB, pane.modeB.vMin);
        gl.uniform3fv(u.uVSpanB, pane.modeB.vSpan);
        gl.uniform3fv(u.uBMinB, pane.modeB.bMin);
        gl.uniform3fv(u.uBSpanB, pane.modeB.bSpan);
        gl.uniform3fv(u.uBetaD, pane.betaD);
        gl.uniform3fv(u.uBetaB, pane.betaB);
        gl.uniform3fv(u.uBgSh, pane.bgSh);
        gl.uniform2fv(u.uLimit, view.limit);
        gl.uniform1f(u.uDilation, view.dilation ?? PIXEL_VARIANCE);
        gl.uniform1f(u.uScale, display.scale);
        gl.uniform1f(u.uOpacityGain, display.opacityGain);
        gl.uniform1f(u.uOpacityMin, display.opacityMin);
        gl.uniform1f(u.uOmegaMin, display.omegaMin);
        gl.uniform2fv(u.uDepthRange, display.depthRange);
        gl.drawElementsInstanced(
          gl.TRIANGLES, QUADS_PER_INSTANCE * 6, gl.UNSIGNED_SHORT, 0,
          Math.ceil(this.drawn / QUADS_PER_INSTANCE),
        );
      }
      gl.disable(gl.SCISSOR_TEST);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.BLEND);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.accumulated);
    gl.bindVertexArray(this.emptyArray);
    gl.enable(gl.SCISSOR_TEST);
    for (const pane of panes) {
      const left = Math.round(pane.from * view.width);
      gl.scissor(left, 0, Math.round(pane.to * view.width) - left, view.height);
      const u = this.#use('resolve', view);
      gl.uniform1i(u.uAccumulated, 0);
      gl.uniform3fv(u.uSolidBg, pane.solidBg);
      gl.uniform3fv(u.uBgSh, pane.bgSh);
      gl.uniform1i(u.uUseDome, pane.useDome ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.disable(gl.SCISSOR_TEST);

    if (panes.length > 1) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(Math.round(panes[0].to * view.width) - 1, 0, 2, view.height);
      gl.clearColor(1, 1, 1, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.disable(gl.SCISSOR_TEST);
    }

    if (segments?.data.length) {
      gl.enable(gl.BLEND);
      const u = this.#use('segment', view);
      gl.uniform1f(u.uPixelRatio, pixelRatio);
      gl.bindVertexArray(this.segmentArray);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.segmentBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(segments.data), gl.DYNAMIC_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, segments.data.length / SEGMENT_FLOATS);
    }
  }
}
