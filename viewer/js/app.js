// Main R-Splatting 3D Studio controller: presets, local files, VSNF medium switching & blending,
// 3D split-screen Raw-vs-Restored Compare wipe, PGSO reliability filtering, Alt+click Gaussian
// inspection, off-thread depth sorting, 3D camera tour, and PNG / WebM export.

import {
  CameraController, CameraPath, frameScene, recordWebm, rigPose, savePng,
} from './camera.js';
import { AxisGizmo } from './gizmo.js';
import { showGaussian, updateMediumTelemetry } from './inspector.js';
import {
  createDemoCoralScene, fetchBytes, loadPly, loadRsplatNpz, loadSplat, parseCamerasJson,
} from './loaders.js';
import { RENDER_MODES, Renderer, Segments } from './renderer.js';
import { ellipsoidRings, projectGaussian } from './rsplat-math.js';

const DEFAULT_PRESETS = [
  { id: 'curacao', group: 'SeaThru-NeRF', title: 'Curaçao', url: 'scenes/curacao.npz', metaUrl: 'scenes/curacao_meta.json', note: '204 FPS' },
  { id: 'panama', group: 'SeaThru-NeRF', title: 'Panama', url: 'scenes/panama.npz', metaUrl: 'scenes/panama_meta.json', note: '214 FPS' },
  { id: 'iui3_redsea', group: 'SeaThru-NeRF', title: 'IUI3 Red Sea', url: 'scenes/iui3_redsea.npz', metaUrl: 'scenes/iui3_redsea_meta.json', note: '211 FPS' },
  { id: 'japanese_gardens', group: 'SeaThru-NeRF', title: 'Japanese Gardens', url: 'scenes/japanese_gardens.npz', metaUrl: 'scenes/japanese_gardens_meta.json', note: '243 FPS' },
  { id: 'bluecoral_s1', group: 'BlueCoral3D 360°', title: 'Scene 1 · Coral Reef', url: 'scenes/bluecoral_s1.npz', metaUrl: 'scenes/bluecoral_s1_meta.json', note: '360°' },
  { id: 'bluecoral_s2', group: 'BlueCoral3D 360°', title: 'Scene 2 · Reef Arch', url: 'scenes/bluecoral_s2.npz', metaUrl: 'scenes/bluecoral_s2_meta.json', note: '360°' },
  { id: 'bluecoral_s3', group: 'BlueCoral3D 360°', title: 'Scene 3 · Outcrop', url: 'scenes/bluecoral_s3.npz', metaUrl: 'scenes/bluecoral_s3_meta.json', note: '360°' },
  { id: 'bluecoral_s4', group: 'BlueCoral3D 360°', title: 'Scene 4 · Deep Reef', url: 'scenes/bluecoral_s4.npz', metaUrl: 'scenes/bluecoral_s4_meta.json', note: '360°' },
];

const DISPLAY_DEFAULTS = { scale: 1, opacityGain: 1, opacityMin: 0, omegaMin: 0 };
const MEDIUM_DEFAULTS = { blend: 1, gammaD: 1, gammaB: 1 };

const $ = (id) => document.getElementById(id);
const integer = (n) => n.toLocaleString('en-US');
const megabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MB`;
const hexToRgb = (hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255);
const rgbHex = (rgb) => `#${rgb.map((c) => Math.round(Math.min(1, Math.max(0, c)) * 255).toString(16).padStart(2, '0')).join('')}`;

let renderer, camera, gizmo, worker;
try {
  renderer = new Renderer($('canvas'));
} catch (err) {
  $('toast').textContent = err.message;
  $('toast').classList.add('error');
  $('toast').hidden = false;
  throw err;
}

const state = {
  presets: DEFAULT_PRESETS,
  presetId: null,
  model: null,
  sceneTitle: 'Coral Demo',
  cameras: [],
  activeCamera: -1,
  framing: null,
  forcedUp: null,

  mode: 'full',
  modeIndex: 0,
  rawModeIndex: 0,
  shCap: 2,
  medium: { ...MEDIUM_DEFAULTS },
  display: { ...DISPLAY_DEFAULTS, depthRange: [0.2, 25] },

  compare: false,
  split: 0.5,
  reference: 'app:raw', // 'app:<idx>' or 'mode:<renderMode>'

  layers: { grid: false, frustums: false, path: true, selection: true },
  backdrop: 'dome',
  tool: 'orbit',
  selected: -1,
  updateSelectedCard: null,

  playing: false,
  tourProgress: 0,
  tourMode: 'orbit',
  tourSpeed: 1,
  path: new CameraPath(),
  rigPath: new CameraPath(),
  stopRecording: null,

  order: null,
  alive: 0,
  sortMs: 0,
  sorting: false,
  sortDirty: false,
  recycled: null,
  lastSortEye: [NaN, NaN, NaN],
  lastSortFwd: [NaN, NaN, NaN],
  lastSortOmega: -1,
};

let rafPending = false;
let lastFrameNow = performance.now();
let fpsEma = 0;
let activeAbort = null;
let toastTimer = null;

function wake() {
  if (!rafPending) {
    rafPending = true;
    requestAnimationFrame(frame);
  }
}

function toast(msg, isError = false) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.toggle('error', isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 3200);
}

// ---------------------------------------------------------------- off-thread depth sort

worker = new Worker(new URL('./sort-worker.js', import.meta.url), { type: 'module' });
worker.addEventListener('message', ({ data }) => {
  state.sorting = false;
  if (state.order) state.recycled = state.order;
  state.order = data.order;
  state.alive = data.alive;
  state.sortMs = data.ms;
  state.display.depthRange = [Math.max(0.05, data.near), Math.max(data.near * 1.05, data.far)];
  renderer.setOrder(data.order, data.drawn);
  $('hud-alive').textContent = integer(data.drawn);
  $('hud-sort').textContent = `${data.ms.toFixed(1)} ms`;
  if (state.sortDirty) requestSort(true);
  wake();
});

function requestSort(force = false) {
  if (!state.model) return;
  const { eye } = camera.pose, fwd = camera.forward;
  const moved = Math.hypot(
    eye[0] - state.lastSortEye[0], eye[1] - state.lastSortEye[1], eye[2] - state.lastSortEye[2],
  ) > camera.sceneRadius * 0.004 || Math.hypot(
    fwd[0] - state.lastSortFwd[0], fwd[1] - state.lastSortFwd[1], fwd[2] - state.lastSortFwd[2],
  ) > 0.008 || Math.abs(state.display.omegaMin - state.lastSortOmega) > 1e-4;

  if (!force && !moved) return;
  if (state.sorting) {
    state.sortDirty = true;
    return;
  }
  state.sorting = true;
  state.sortDirty = false;
  state.lastSortEye = [...eye];
  state.lastSortFwd = [...fwd];
  state.lastSortOmega = state.display.omegaMin;
  const transfer = state.recycled ? [state.recycled.buffer] : [];
  worker.postMessage({ eye, forward: fwd, omegaMin: state.display.omegaMin, recycled: state.recycled }, transfer);
  state.recycled = null;
}

// ---------------------------------------------------------------- camera & picking

camera = new CameraController($('canvas'), {
  wake,
  moved: () => {
    if (state.activeCamera >= 0) {
      state.activeCamera = -1;
      syncCameraButtons();
    }
    if (state.playing && state.tourMode !== 'orbit') setPlaying(false);
    requestSort();
  },
  tap: (x, y, event) => {
    if (state.tool === 'inspect' || event.altKey) pickGaussianAt(x, y);
  },
  focus: (x, y) => {
    const idx = findGaussianNear(x, y, 28);
    if (idx >= 0) {
      const p = state.model.xyz.subarray(idx * 3, idx * 3 + 3);
      camera.focusOn([p[0], p[1], p[2]]);
    }
  },
});

gizmo = new AxisGizmo($('gizmo'), (axis) => camera.viewFrom(axis));

function findGaussianNear(cssX, cssY, maxRadiusCss = 22) {
  if (!state.model || !state.order) return -1;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const view = camera.view(renderer.canvas.width, renderer.canvas.height);
  const px = cssX * dpr, py = cssY * dpr, maxR2 = (maxRadiusCss * dpr) ** 2;
  let best = -1, bestScore = Infinity;
  // Traverse front-to-back (end of back-to-front `order` is closest to camera)
  for (let slot = renderer.drawn - 1; slot >= 0; slot--) {
    const id = state.order[slot];
    const proj = projectGaussian(state.model, id, view, state.display);
    if (!proj) continue;
    const dx = px - proj.x, dy = py - proj.y;
    const d2 = dx * dx + dy * dy;
    if (d2 > maxR2) continue;
    const [a, b, c] = proj.cov2d;
    const det = Math.max(a * c - b * b, 1e-4);
    const maha = (c * dx * dx - 2 * b * dx * dy + a * dy * dy) / det;
    if (maha > 9) continue;
    const score = maha + proj.depth / Math.max(camera.sceneRadius, 1) * 0.35;
    if (score < bestScore) {
      bestScore = score;
      best = id;
      if (maha < 1.0 && proj.opacity > 0.5) break;
    }
  }
  return best;
}

function pickGaussianAt(cssX, cssY) {
  const idx = findGaussianNear(cssX, cssY);
  selectGaussian(idx);
}

function selectGaussian(idx) {
  state.selected = idx;
  $('deselect').hidden = idx < 0;
  if (idx < 0 || !state.model) {
    state.updateSelectedCard = null;
    $('inspector').innerHTML = '<p class="empty">Alt+click any 3D coral Gaussian (or select the Inspect tool <kbd>I</kbd>) to inspect its VSNF modulation, Beer–Lambert transmittance, and PGSO reliability gate.</p>';
  } else {
    if ($('studio').classList.contains('no-right')) {
      $('studio').classList.remove('no-right');
      $('toggle-right').setAttribute('aria-pressed', 'true');
    }
    state.updateSelectedCard = showGaussian($('inspector'), state.model, idx);
  }
  wake();
}

// ---------------------------------------------------------------- UI builders & sync

function syncRangeFill(input) {
  const min = Number(input.min) || 0, max = Number(input.max) || 1, val = Number(input.value) || 0;
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 100;
  input.style.setProperty('--fill', `${pct.toFixed(1)}%`);
}

function buildRenderModePills() {
  const host = $('modes');
  host.innerHTML = '';
  RENDER_MODES.forEach((m, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.role = 'radio';
    btn.dataset.mode = m.id;
    btn.title = `${m.label} (${idx + 1})`;
    btn.textContent = m.label;
    btn.addEventListener('click', () => setRenderMode(m.id));
    host.append(btn);
  });
}

function setRenderMode(modeId) {
  state.mode = modeId;
  for (const btn of $('modes').children) {
    btn.setAttribute('aria-checked', String(btn.dataset.mode === modeId));
  }
  updateLegend();
  syncCompareTags();
  wake();
}

function updateLegend() {
  const el = $('legend');
  if (state.mode === 'pgso') {
    el.hidden = false;
    el.innerHTML = `<b>PGSO Reliability Gate ω_i = exp(−γ_ω σ_i²)</b>
      <div class="ramp" style="background:linear-gradient(90deg,#e84f30,#f2c442,#1f9e94)"></div>
      <div class="ends"><span>0.55 (conflict / floater)</span><span>1.00 (multi-view surface)</span></div>`;
  } else if (state.mode === 'depth') {
    const [n, f] = state.display.depthRange;
    el.hidden = false;
    el.innerHTML = `<b>3D Camera Depth z_cam</b>
      <div class="ramp" style="background:linear-gradient(90deg,#d9472e,#f2c73d,#1c8f96,#142442)"></div>
      <div class="ends"><span>Near ${n.toFixed(2)}</span><span>Far ${f.toFixed(2)}</span></div>`;
  } else if (state.mode === 'transmittance') {
    el.hidden = false;
    el.innerHTML = `<b>3D Beer–Lambert Direct Transmission T_d = exp(−d̃ · γ_d β_d)</b>
      <div style="font-size:11px">RGB channels attenuate at wavelength-specific rates with 3D range.</div>`;
  } else if (state.mode === 'backscatter') {
    el.hidden = false;
    el.innerHTML = `<b>3D Underwater Veiling Light B_∞(d)(1 − exp(−d̃ · γ_b β_b))</b>
      <div style="font-size:11px">Isolates the directional water-column scattering veil estimated by VSNF.</div>`;
  } else if (state.mode === 'intrinsic') {
    el.hidden = false;
    el.innerHTML = `<b>Medium-Free Intrinsic Surface Radiance J^m(d_i)</b>
      <div style="font-size:11px">Water attenuation T_d and backscatter veil B_∞ stripped away.</div>`;
  } else {
    el.hidden = true;
  }
}

function buildPresetList() {
  const host = $('presets');
  host.innerHTML = '';
  $('preset-count').textContent = `${state.presets.length} scenes`;
  const groups = new Map();
  for (const p of state.presets) {
    if (!groups.has(p.group)) groups.set(p.group, []);
    groups.get(p.group).push(p);
  }
  for (const [groupName, items] of groups) {
    const det = document.createElement('details');
    det.open = true;
    const sum = document.createElement('summary');
    sum.textContent = groupName;
    det.append(sum);
    for (const item of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset';
      btn.dataset.preset = item.id;
      const note = item.cachedFps ? `${Math.round(item.cachedFps)} FPS` : (item.note || '');
      btn.innerHTML = `${item.title}<span>${note}</span>`;
      btn.addEventListener('click', () => loadPreset(item));
      det.append(btn);
    }
    host.append(det);
  }
  syncPresetHighlight();
}

function syncPresetHighlight() {
  for (const btn of $('presets').querySelectorAll('.preset')) {
    btn.setAttribute('aria-current', String(btn.dataset.preset === state.presetId));
  }
}

function buildAppearanceList() {
  const host = $('appearances');
  host.innerHTML = '';
  if (!state.model) return;
  const { modes } = state.model;
  $('mode-count').textContent = `${modes.length} cached`;
  modes.forEach((m, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.role = 'radio';
    btn.className = 'appearance';
    btn.setAttribute('aria-checked', String(idx === state.modeIndex));
    const badge = m.kind === 'restored' ? '<em class="badge star">m*</em>'
      : m.kind === 'raw' ? '<em class="badge">RAW</em>' : '';
    btn.innerHTML = `<i class="swatch" style="background:${rgbHex(m.domeRgb)}"></i>
      <span style="margin:0;color:inherit;font-weight:inherit;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${m.label}</span>
      <span style="margin-left:auto">${badge}</span>`;
    btn.addEventListener('click', () => setAppearanceMode(idx));
    host.append(btn);
  });

  // Populate Compare left-side selector
  const ref = $('reference');
  ref.innerHTML = '';
  modes.forEach((m, idx) => {
    const opt = document.createElement('option');
    opt.value = `app:${idx}`;
    opt.textContent = `Left: ${m.label}`;
    ref.append(opt);
  });
  for (const [id, label] of [
    ['mode:intrinsic', 'Left: Intrinsic J^m (Dehazed)'],
    ['mode:pgso', 'Left: PGSO Reliability ω'],
    ['mode:transmittance', 'Left: Transmission T_d'],
    ['mode:depth', 'Left: 3D Depth'],
  ]) {
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = label;
    ref.append(opt);
  }
  const defaultRef = state.rawModeIndex !== state.modeIndex
    ? `app:${state.rawModeIndex}`
    : (modes.length > 1 ? `app:${(state.modeIndex + 1) % modes.length}` : 'mode:intrinsic');
  state.reference = defaultRef;
  ref.value = defaultRef;

  syncSwapButton();
  syncCompareTags();
}

function setAppearanceMode(idx) {
  if (!state.model || idx < 0 || idx >= state.model.modes.length) return;
  state.modeIndex = idx;
  // Reset blend to 100% when explicitly clicking a mode so the selected mode shows immediately
  state.medium.blend = 1;
  const blendInput = $('medium-blend');
  blendInput.value = '1';
  syncRangeFill(blendInput);
  $('blend-val').textContent = '100%';
  $('readout-blend').textContent = '100%';

  [...$('appearances').children].forEach((btn, k) => btn.setAttribute('aria-checked', String(k === idx)));
  if (state.reference === `app:${idx}` && state.model.modes.length > 1) {
    const alt = idx === state.rawModeIndex ? 0 : state.rawModeIndex;
    state.reference = `app:${alt}`;
    $('reference').value = state.reference;
  }
  syncSwapButton();
  syncCompareTags();
  updateMediumTelemetry(state.model, currentMediumState());
  wake();
}

function syncSwapButton() {
  const btn = $('swap-raw');
  if (!state.model || state.model.modes.length < 2) {
    btn.hidden = true;
    return;
  }
  btn.hidden = false;
  const isRaw = state.modeIndex === state.rawModeIndex;
  btn.textContent = isRaw ? '⇄ Restored (m*)' : '⇄ Raw (m=0)';
}

function syncCompareTags() {
  if (!state.model) return;
  const activeMode = state.model.modes[state.modeIndex] || state.model.modes[0];
  const renderInfo = RENDER_MODES.find((m) => m.id === state.mode);
  $('wipe-after').textContent = state.mode === 'full' ? activeMode.label : `${renderInfo?.label} · ${activeMode.label}`;
}

function buildCameraList() {
  const host = $('cameras');
  host.innerHTML = '';
  const cams = state.cameras;
  const testCount = cams.filter((c) => c.test).length;
  $('camera-count').textContent = cams.length ? `${cams.length} (${testCount} test)` : 'None';
  if (!cams.length) {
    host.innerHTML = '<p class="empty">No COLMAP cameras loaded. Drop a cameras.json file to add rig views.</p>';
    return;
  }
  cams.forEach((cam, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'camera';
    btn.innerHTML = `${cam.name}${cam.test ? '<em class="badge">TEST</em>' : ''}<span>#${cam.id}</span>`;
    btn.addEventListener('click', () => {
      state.activeCamera = idx;
      syncCameraButtons();
      camera.flyTo(rigPose(cam, state.framing.center));
      wake();
    });
    host.append(btn);
  });
  syncCameraButtons();

  // Build automatic smooth spline through held-out test views (or sampled rig views)
  state.rigPath = new CameraPath();
  const tourCams = cams.filter((c) => c.test);
  const chosen = tourCams.length >= 3 ? tourCams : cams.filter((_, i) => i % Math.max(1, Math.floor(cams.length / 10)) === 0);
  if (chosen.length >= 2) {
    chosen.forEach((c, k) => {
      state.rigPath.add(k / (chosen.length - 1), rigPose(c, state.framing.center));
    });
  }
}

function syncCameraButtons() {
  [...$('cameras').children].forEach((btn, idx) => {
    if (btn.classList.contains('camera')) btn.setAttribute('aria-current', String(idx === state.activeCamera));
  });
}

function currentMediumState() {
  return {
    modeIndex: state.modeIndex,
    rawModeIndex: state.rawModeIndex,
    blend: state.medium.blend,
    shCap: state.shCap,
    gammaD: state.medium.gammaD,
    gammaB: state.medium.gammaB,
    omegaMin: state.display.omegaMin,
  };
}

// ---------------------------------------------------------------- model installation & loading

function installScene(model, { title, cameras = [], presetId = null } = {}) {
  renderer.setModel(model);
  state.model = model;
  state.presetId = presetId;
  state.sceneTitle = title;
  state.cameras = cameras;
  state.activeCamera = -1;
  state.order = null;
  state.recycled = null;
  state.lastSortEye = [NaN, NaN, NaN];

  const rawIdx = model.modes.findIndex((m) => m.kind === 'raw');
  state.rawModeIndex = rawIdx >= 0 ? rawIdx : 0;
  const restIdx = model.modes.findIndex((m) => m.kind === 'restored');
  state.modeIndex = restIdx >= 0 ? restIdx : 0;

  state.shCap = model.maxDegree;
  const shSlider = $('sh-cap');
  shSlider.max = String(Math.max(0, model.maxDegree));
  shSlider.value = String(state.shCap);
  shSlider.disabled = model.maxDegree === 0;
  shSlider.previousElementSibling.textContent = String(state.shCap);
  syncRangeFill(shSlider);

  $('scene-name').textContent = title;
  const metaParts = [`${integer(model.count)} splats`];
  if (model.modes.length > 1) metaParts.push(`${model.modes.length} VSNF mediums`);
  if (model.cachedFps) metaParts.push(`${Math.round(model.cachedFps)} FPS paper`);
  metaParts.push(megabytes(model.bytes));
  $('scene-meta').textContent = metaParts.join(' · ');

  state.framing = frameScene(model, cameras, state.forcedUp);
  camera.up = state.framing.up;
  camera.sceneRadius = state.framing.radius;
  camera.snapTo(state.framing.home);

  worker.postMessage({ model: { xyz: model.xyz, omega: model.omega } });
  selectGaussian(-1);
  syncPresetHighlight();
  buildAppearanceList();
  buildCameraList();
  updateMediumTelemetry(model, currentMediumState());
  updateLegend();
  requestSort(true);
  wake();
}

async function loadPreset(preset) {
  activeAbort?.abort();
  const abort = new AbortController();
  activeAbort = abort;

  const prog = $('progress');
  $('progress-name').textContent = `Loading ${preset.title}…`;
  $('progress-bar').style.width = '8%';
  $('progress-text').textContent = 'Fetching scene metadata…';
  prog.hidden = false;

  try {
    let meta = null;
    if (preset.metaUrl) {
      const res = await fetch(preset.metaUrl, { signal: abort.signal });
      if (res.ok) meta = await res.json();
    }
    const bytes = await fetchBytes(preset.url, (loaded, total) => {
      const pct = total ? Math.min(100, (loaded / total) * 100) : 65;
      $('progress-bar').style.width = `${pct.toFixed(1)}%`;
      $('progress-text').textContent = total ? `${megabytes(loaded)} / ${megabytes(total)}` : megabytes(loaded);
    }, abort.signal);

    $('progress-text').textContent = 'Unpacking VSNF & 3D Gaussians…';
    const model = await loadRsplatNpz(bytes, meta);
    const cameras = meta?.cameras ? parseCamerasJson(JSON.stringify(meta.cameras)) : [];
    prog.hidden = true;
    installScene(model, { title: meta?.title || preset.title, cameras, presetId: preset.id });
  } catch (err) {
    prog.hidden = true;
    if (err.name === 'AbortError') return;
    toast(`Could not load ${preset.title}: ${err.message}`, true);
  }
}

async function openLocalFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const byExt = (ext) => files.find((f) => f.name.toLowerCase().endsWith(ext));
  const metaFile = files.find((f) => f.name.toLowerCase().endsWith('_meta.json'));
  const camFile = files.find((f) => f.name.toLowerCase() === 'cameras.json');
  const sceneFile = byExt('.npz') || byExt('.ply') || byExt('.splat');

  try {
    if (!sceneFile && camFile && state.model) {
      state.cameras = parseCamerasJson(await camFile.text());
      state.framing = frameScene(state.model, state.cameras, state.forcedUp);
      buildCameraList();
      toast(`Loaded ${state.cameras.length} COLMAP cameras.`);
      wake();
      return;
    }
    if (!sceneFile) {
      toast('No .npz, .ply, .splat, or cameras.json found in selection.', true);
      return;
    }
    $('progress-name').textContent = `Opening ${sceneFile.name}…`;
    $('progress-bar').style.width = '50%';
    $('progress-text').textContent = megabytes(sceneFile.size);
    $('progress').hidden = false;

    const bytes = new Uint8Array(await sceneFile.arrayBuffer());
    const meta = metaFile ? JSON.parse(await metaFile.text()) : null;
    const lower = sceneFile.name.toLowerCase();
    const model = lower.endsWith('.npz') ? await loadRsplatNpz(bytes, meta)
      : lower.endsWith('.ply') ? loadPly(bytes)
      : loadSplat(bytes);

    let cameras = meta?.cameras ? parseCamerasJson(JSON.stringify(meta.cameras)) : [];
    if (camFile) cameras = parseCamerasJson(await camFile.text());

    $('progress').hidden = true;
    installScene(model, {
      title: meta?.title || sceneFile.name.replace(/\.(npz|ply|splat)$/i, ''),
      cameras,
      presetId: null,
    });
    toast(`Opened ${sceneFile.name} (${integer(model.count)} Gaussians).`);
  } catch (err) {
    $('progress').hidden = true;
    toast(`Open failed: ${err.message}`, true);
  }
}

// ---------------------------------------------------------------- pane resolution & render loop

function buildPaneDescriptor(modeId, appIdx, blendOverride = null, from = 0, to = 1) {
  const modes = state.model.modes;
  const mRaw = modes[state.rawModeIndex] || modes[0];
  const mCur = modes[appIdx] || modes[0];
  const s = blendOverride !== null ? blendOverride : (mRaw === mCur ? 1 : state.medium.blend);
  const mix = (a, b) => a + (b - a) * s;

  const gammaD = modeId === 'intrinsic' ? 0 : state.medium.gammaD;
  const gammaB = modeId === 'intrinsic' ? 0 : state.medium.gammaB;
  const betaD = Float32Array.from([0, 1, 2], (c) => mix(mRaw.betaD[c], mCur.betaD[c]) * gammaD);
  const betaB = Float32Array.from([0, 1, 2], (c) => mix(mRaw.betaB[c], mCur.betaB[c]) * gammaB);
  const bgSh = Float32Array.from({ length: 27 }, (_, k) => mix(mRaw.bgSh[k], mCur.bgSh[k]));

  const wantsDome = state.backdrop === 'dome' && (modeId === 'full' || modeId === 'backscatter');
  const solidBg = state.backdrop === 'dome'
    ? (modeId === 'intrinsic' ? [0.06, 0.11, 0.16] : [0.05, 0.10, 0.15])
    : hexToRgb(state.backdrop);

  return {
    from,
    to,
    mode: modeId,
    appA: state.rawModeIndex,
    appB: appIdx,
    modeA: mRaw,
    modeB: mCur,
    blend: s,
    shCap: state.shCap,
    betaD,
    betaB,
    bgSh,
    useDome: wantsDome,
    solidBg,
  };
}

function activePanes() {
  if (!state.compare) {
    return [buildPaneDescriptor(state.mode, state.modeIndex, null, 0, 1)];
  }
  const right = buildPaneDescriptor(state.mode, state.modeIndex, null, state.split, 1);
  let left;
  if (state.reference.startsWith('app:')) {
    const refIdx = Math.min(state.model.modes.length - 1, Math.max(0, Number(state.reference.slice(4)) || 0));
    left = buildPaneDescriptor(state.mode, refIdx, 1.0, 0, state.split);
  } else {
    const refMode = state.reference.slice(5);
    left = buildPaneDescriptor(refMode, state.modeIndex, null, 0, state.split);
  }
  return [left, right];
}

function collectSegments() {
  const segs = new Segments();
  if (!state.model || !state.framing) return segs;
  const r = state.framing.radius;

  if (state.layers.frustums && state.cameras.length) {
    const depth = r * 0.085;
    state.cameras.forEach((cam, idx) => {
      const isCurrent = idx === state.activeCamera;
      const color = isCurrent ? [0.06, 0.72, 0.65] : cam.test ? [0.92, 0.45, 0.18] : [0.55, 0.68, 0.82];
      segs.frustum(cam, depth, color, isCurrent ? 1 : 0.72, isCurrent ? 2.2 : 1.25);
    });
  }

  if (state.layers.path) {
    const activePath = state.tourMode === 'keys' ? state.path : (state.tourMode === 'rig' ? state.rigPath : null);
    const pts = activePath?.curve(96) || [];
    if (pts.length > 1) segs.polyline(pts, [0.95, 0.62, 0.2], 0.85, 1.8);
  }

  if (state.layers.selection && state.selected >= 0 && state.selected < state.model.count) {
    for (const ring of ellipsoidRings(state.model, state.selected)) {
      segs.polyline(ring, [0.16, 0.92, 0.82], 0.95, 1.9);
    }
  }
  return segs;
}

function setTourProgress(p) {
  state.tourProgress = ((p % 1) + 1) % 1;
  const pct = `${(state.tourProgress * 100).toFixed(1)}%`;
  $('playhead').style.left = pct;
  $('track-fill').style.width = pct;
  $('tour-value').textContent = pct;
}

function applyTourPose(dt) {
  if (state.tourMode === 'orbit') {
    camera.orbitBy(dt * 0.45 * state.tourSpeed);
    requestSort();
  } else {
    const activePath = state.tourMode === 'keys' && state.path.keys.length >= 2 ? state.path : state.rigPath;
    if (activePath.keys.length >= 2) {
      camera.snapTo(activePath.at(state.tourProgress));
      requestSort();
    } else {
      camera.orbitBy(dt * 0.45 * state.tourSpeed);
      requestSort();
    }
  }
}

function frame(now) {
  rafPending = false;
  const dt = Math.min(0.1, Math.max(1e-4, (now - lastFrameNow) / 1000));
  lastFrameNow = now;

  if (state.playing) {
    const prev = state.tourProgress;
    const next = prev + (dt * state.tourSpeed) / 10.0;
    if (state.stopRecording && next >= 1) {
      setTourProgress(1);
      stopWebmRecording();
      setPlaying(false);
    } else {
      setTourProgress(next);
      applyTourPose(dt);
    }
    if (state.stopRecording) {
      $('recording-text').textContent = `${Math.round(state.tourProgress * 100)}%`;
    }
  }

  const moving = camera.update(dt, now);
  if (moving) requestSort();

  const viewport = $('viewport');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(viewport.clientWidth * dpr));
  const h = Math.max(1, Math.round(viewport.clientHeight * dpr));
  renderer.resize(w, h);
  $('hud-size').textContent = `${w}×${h}`;

  if (state.model) {
    const view = camera.view(w, h);
    renderer.render({
      view,
      panes: activePanes(),
      display: state.display,
      grid: state.layers.grid ? state.framing?.grid : null,
      segments: collectSegments(),
      pixelRatio: dpr,
    });
    gizmo.draw(view.w2c);
    state.updateSelectedCard?.(view.eye, currentMediumState());
  }

  const instFps = 1 / dt;
  fpsEma = fpsEma ? fpsEma * 0.9 + instFps * 0.1 : instFps;
  if (moving || state.playing || state.sorting) {
    $('hud-fps').textContent = Math.round(fpsEma);
  } else if ($('hud-fps').textContent === '—') {
    $('hud-fps').textContent = '60';
  }

  if (moving || state.playing) wake();
}

// ---------------------------------------------------------------- controls & events

function setPlaying(on) {
  state.playing = on;
  $('play').innerHTML = `<svg><use href="#i-${on ? 'pause' : 'play'}"/></svg>`;
  if (on) {
    lastFrameNow = performance.now();
    wake();
  }
}

function stopWebmRecording() {
  if (!state.stopRecording) return;
  const stop = state.stopRecording;
  state.stopRecording = null;
  $('recording').hidden = true;
  stop();
  toast('Saved WebM 3D capture.');
}

function renderKeyDiamonds() {
  const host = $('keys');
  host.innerHTML = '';
  for (const key of state.path.keys) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.style.left = `${(key.t * 100).toFixed(2)}%`;
    btn.title = `Keyframe at ${(key.t * 100).toFixed(0)}% (click to jump, right-click to remove)`;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      setTourProgress(key.t);
      camera.flyTo(key);
      wake();
    });
    btn.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      e.stopPropagation();
      state.path.remove(key.t);
      renderKeyDiamonds();
      wake();
    });
    host.append(btn);
  }
}

function bindEvents() {
  buildRenderModePills();
  setRenderMode('full');

  $('toggle-left').addEventListener('click', (e) => {
    const on = !$('studio').classList.toggle('no-left');
    e.currentTarget.setAttribute('aria-pressed', String(on));
    wake();
  });
  $('toggle-right').addEventListener('click', (e) => {
    const on = !$('studio').classList.toggle('no-right');
    e.currentTarget.setAttribute('aria-pressed', String(on));
    wake();
  });
  $('zen').addEventListener('click', () => {
    $('studio').classList.toggle('zen');
    wake();
  });
  $('help').addEventListener('click', () => $('shortcuts').showModal());
  $('reset-view').addEventListener('click', () => {
    if (state.framing) camera.flyTo(state.framing.home);
    wake();
  });
  $('save-png').addEventListener('click', () => {
    wake();
    requestAnimationFrame(() => savePng(renderer.canvas, `rsplatting_${state.presetId || 'view'}.png`));
  });

  $('swap-raw').addEventListener('click', () => {
    if (!state.model || state.model.modes.length < 2) return;
    const target = state.modeIndex === state.rawModeIndex ? 0 : state.rawModeIndex;
    setAppearanceMode(target);
  });

  // File / folder open & drag-and-drop
  $('open-files').addEventListener('click', () => $('file-input').click());
  $('open-folder').addEventListener('click', () => $('folder-input').click());
  $('file-input').addEventListener('change', (e) => openLocalFiles(e.target.files));
  $('folder-input').addEventListener('change', (e) => openLocalFiles(e.target.files));
  $('progress-cancel').addEventListener('click', () => {
    activeAbort?.abort();
    $('progress').hidden = true;
  });

  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    e.preventDefault();
    dragDepth++;
    $('drop-target').hidden = false;
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) $('drop-target').hidden = true;
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    $('drop-target').hidden = true;
    if (e.dataTransfer?.files?.length) openLocalFiles(e.dataTransfer.files);
  });

  // Orbit vs Inspect tool
  const setTool = (tool) => {
    state.tool = tool;
    $('tool-orbit').setAttribute('aria-pressed', String(tool === 'orbit'));
    $('tool-inspect').setAttribute('aria-pressed', String(tool === 'inspect'));
    $('viewport').classList.toggle('inspecting', tool === 'inspect');
  };
  $('tool-orbit').addEventListener('click', () => setTool('orbit'));
  $('tool-inspect').addEventListener('click', () => setTool(state.tool === 'inspect' ? 'orbit' : 'inspect'));
  $('deselect').addEventListener('click', () => selectGaussian(-1));

  // Layers
  const syncLayers = () => {
    for (const node of document.querySelectorAll('[data-layer]')) {
      const key = node.dataset.layer;
      if (node.tagName === 'INPUT') node.checked = state.layers[key];
      else node.setAttribute('aria-pressed', String(state.layers[key]));
    }
    wake();
  };
  for (const node of document.querySelectorAll('[data-layer]')) {
    const key = node.dataset.layer;
    node.addEventListener(node.tagName === 'INPUT' ? 'change' : 'click', () => {
      state.layers[key] = !state.layers[key];
      syncLayers();
    });
  }
  syncLayers();

  $('background').addEventListener('change', (e) => {
    state.backdrop = e.target.value;
    wake();
  });
  $('up-axis').addEventListener('change', (e) => {
    state.forcedUp = e.target.value === 'auto' ? null : e.target.value.split(',').map(Number);
    if (state.model) {
      state.framing = frameScene(state.model, state.cameras, state.forcedUp);
      camera.up = state.framing.up;
      wake();
    }
  });

  // Split-screen 3D Compare wipe
  const toggleCompare = (force) => {
    state.compare = typeof force === 'boolean' ? force : !state.compare;
    $('compare').setAttribute('aria-pressed', String(state.compare));
    $('wipe').hidden = !state.compare;
    syncCompareTags();
    wake();
  };
  $('compare').addEventListener('click', () => toggleCompare());
  $('reference').addEventListener('change', (e) => {
    state.reference = e.target.value;
    wake();
  });

  const wipeHandle = $('wipe-handle');
  wipeHandle.addEventListener('pointerdown', (e) => {
    wipeHandle.setPointerCapture(e.pointerId);
    const move = (ev) => {
      const rect = $('viewport').getBoundingClientRect();
      state.split = Math.min(0.95, Math.max(0.05, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      $('wipe').style.left = `${(state.split * 100).toFixed(2)}%`;
      wake();
    };
    const up = () => {
      wipeHandle.removeEventListener('pointermove', move);
      wipeHandle.removeEventListener('pointerup', up);
    };
    wipeHandle.addEventListener('pointermove', move);
    wipeHandle.addEventListener('pointerup', up);
  });

  // Right dock: VSNF & Beer-Lambert sliders
  const blendSlider = $('medium-blend');
  syncRangeFill(blendSlider);
  blendSlider.addEventListener('input', () => {
    state.medium.blend = Number(blendSlider.value);
    syncRangeFill(blendSlider);
    const txt = `${Math.round(state.medium.blend * 100)}%`;
    $('blend-val').textContent = txt;
    $('readout-blend').textContent = txt;
    updateMediumTelemetry(state.model, currentMediumState());
    wake();
  });

  for (const input of document.querySelectorAll('[data-medium]')) {
    const key = input.dataset.medium;
    syncRangeFill(input);
    input.addEventListener('input', () => {
      state.medium[key] = Number(input.value);
      syncRangeFill(input);
      input.previousElementSibling.textContent = `${state.medium[key].toFixed(2)}×`;
      updateMediumTelemetry(state.model, currentMediumState());
      wake();
    });
  }

  const shSlider = $('sh-cap');
  syncRangeFill(shSlider);
  shSlider.addEventListener('input', () => {
    state.shCap = Number(shSlider.value);
    syncRangeFill(shSlider);
    shSlider.previousElementSibling.textContent = String(state.shCap);
    wake();
  });

  $('medium-reset').addEventListener('click', () => {
    Object.assign(state.medium, MEDIUM_DEFAULTS);
    blendSlider.value = '1';
    syncRangeFill(blendSlider);
    $('blend-val').textContent = '100%';
    $('readout-blend').textContent = '100%';
    for (const input of document.querySelectorAll('[data-medium]')) {
      const key = input.dataset.medium;
      input.value = String(MEDIUM_DEFAULTS[key]);
      syncRangeFill(input);
      input.previousElementSibling.textContent = `${MEDIUM_DEFAULTS[key].toFixed(2)}×`;
    }
    if (state.model) {
      state.shCap = state.model.maxDegree;
      shSlider.value = String(state.shCap);
      syncRangeFill(shSlider);
      shSlider.previousElementSibling.textContent = String(state.shCap);
      updateMediumTelemetry(state.model, currentMediumState());
    }
    wake();
  });

  // Right dock: PGSO & Splat display sliders
  const formatDisplay = (key, v) => (key === 'scale' || key === 'opacityGain' ? `${v.toFixed(2)}×` : v.toFixed(2));
  for (const input of document.querySelectorAll('[data-display]')) {
    const key = input.dataset.display;
    syncRangeFill(input);
    input.addEventListener('input', () => {
      state.display[key] = Number(input.value);
      syncRangeFill(input);
      input.previousElementSibling.textContent = formatDisplay(key, state.display[key]);
      if (key === 'omegaMin') {
        updateMediumTelemetry(state.model, currentMediumState());
        requestSort(true);
      }
      wake();
    });
  }

  $('display-reset').addEventListener('click', () => {
    Object.assign(state.display, DISPLAY_DEFAULTS);
    for (const input of document.querySelectorAll('[data-display]')) {
      const key = input.dataset.display;
      input.value = String(DISPLAY_DEFAULTS[key]);
      syncRangeFill(input);
      input.previousElementSibling.textContent = formatDisplay(key, DISPLAY_DEFAULTS[key]);
    }
    updateMediumTelemetry(state.model, currentMediumState());
    requestSort(true);
    wake();
  });

  // Bottom transport: 3D Camera Tour & WebM recording
  $('play').addEventListener('click', () => setPlaying(!state.playing));
  $('tour-mode').addEventListener('change', (e) => {
    state.tourMode = e.target.value;
    wake();
  });
  $('speed').addEventListener('change', (e) => {
    state.tourSpeed = Number(e.target.value);
  });

  const track = $('track');
  track.addEventListener('pointerdown', (e) => {
    if (e.target.closest('.keys')) return;
    track.setPointerCapture(e.pointerId);
    const scrub = (ev) => {
      const rect = track.getBoundingClientRect();
      const p = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const delta = p - state.tourProgress;
      setTourProgress(p);
      if (state.tourMode === 'orbit') {
        camera.orbitBy(delta * Math.PI * 2);
        requestSort();
      } else {
        applyTourPose(0);
      }
      wake();
    };
    scrub(e);
    const up = () => {
      track.removeEventListener('pointermove', scrub);
      track.removeEventListener('pointerup', up);
    };
    track.addEventListener('pointermove', scrub);
    track.addEventListener('pointerup', up);
  });

  $('add-key').addEventListener('click', () => {
    state.path.add(state.tourProgress, camera.pose);
    state.tourMode = 'keys';
    $('tour-mode').value = 'keys';
    renderKeyDiamonds();
    toast(`Added camera keyframe (${state.path.keys.length} total).`);
    wake();
  });
  $('clear-keys').addEventListener('click', () => {
    state.path.keys = [];
    renderKeyDiamonds();
    wake();
  });

  $('record').addEventListener('click', () => {
    if (state.stopRecording) {
      stopWebmRecording();
      setPlaying(false);
      return;
    }
    try {
      setTourProgress(0);
      state.stopRecording = recordWebm(renderer.canvas, `rsplatting_${state.presetId || 'tour'}.webm`);
      $('recording').hidden = false;
      $('recording-text').textContent = '0%';
      setPlaying(true);
    } catch (err) {
      toast(err.message, true);
    }
  });
  $('recording-stop').addEventListener('click', () => {
    stopWebmRecording();
    setPlaying(false);
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea')) return;
    if (camera.key(e, true)) return;
    if (e.key >= '1' && e.key <= '7') {
      const m = RENDER_MODES[Number(e.key) - 1];
      if (m) setRenderMode(m.id);
      return;
    }
    switch (e.key.toLowerCase()) {
      case ' ':
        e.preventDefault();
        setPlaying(!state.playing);
        break;
      case 'm':
        $('swap-raw').click();
        break;
      case 'v':
        toggleCompare();
        break;
      case 'g':
        state.layers.grid = !state.layers.grid;
        syncLayers();
        break;
      case 'c':
        state.layers.frustums = !state.layers.frustums;
        syncLayers();
        break;
      case 'i':
        setTool(state.tool === 'inspect' ? 'orbit' : 'inspect');
        break;
      case 'f':
        if (state.selected >= 0 && state.model) {
          const p = state.model.xyz.subarray(state.selected * 3, state.selected * 3 + 3);
          camera.focusOn([p[0], p[1], p[2]]);
        }
        break;
      case 'r':
        if (state.framing) camera.flyTo(state.framing.home);
        wake();
        break;
      case 'k':
        $('add-key').click();
        break;
      case 'h':
        $('studio').classList.toggle('zen');
        wake();
        break;
      case '?':
        $('shortcuts').showModal();
        break;
      case 'escape':
        if ($('studio').classList.contains('zen')) $('studio').classList.remove('zen');
        else selectGaussian(-1);
        wake();
        break;
    }
  });
  window.addEventListener('keyup', (e) => camera.key(e, false));
  new ResizeObserver(() => wake()).observe($('viewport'));
}

// ---------------------------------------------------------------- startup

async function init() {
  bindEvents();
  if (window.innerWidth < 1060) {
    $('studio').classList.add('no-right');
    $('toggle-right').setAttribute('aria-pressed', 'false');
  }
  try {
    const res = await fetch('scenes/manifest.json');
    if (res.ok) {
      const manifest = await res.json();
      if (Array.isArray(manifest) && manifest.length) state.presets = manifest;
    }
  } catch {
    // Offline standalone mode: keep DEFAULT_PRESETS and fall back cleanly to procedural coral demo
  }
  buildPresetList();

  const params = new URLSearchParams(window.location.search);
  const requested = params.get('scene');
  if (params.get('compare') === '1') {
    state.compare = true;
    $('compare').setAttribute('aria-pressed', 'true');
    $('wipe').hidden = false;
  }

  // Install procedural coral reef immediately so canvas is live on frame 1 while streaming real scene
  installScene(createDemoCoralScene(), { title: 'Coral Reef Preview', presetId: null });

  const targetPreset = state.presets.find((p) => p.id === requested) || state.presets[0];
  if (targetPreset) {
    await loadPreset(targetPreset);
  }
}

init();
