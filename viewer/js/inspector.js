// Right dock: VSNF & 3D Beer-Lambert medium telemetry + Alt+click 3D Gaussian inspector card.

import { SH_BAND_NAMES, evaluateGaussianRadiance, shBandNorms } from './rsplat-math.js';

const $ = (id) => document.getElementById(id);
const integer = (n) => n.toLocaleString('en-US');
const rgbHex = (rgb) => `#${rgb.map((c) => Math.round(Math.min(1, Math.max(0, c)) * 255).toString(16).padStart(2, '0')).join('')}`;
const vector = (v, digits = 3) => Array.from(v, (x) => Number(x).toFixed(digits)).join('  ');

/** Updates the VSNF & Beer-Lambert Medium telemetry summary in the right dock. */
export function updateMediumTelemetry(model, mediumState) {
  const container = $('medium-stats');
  if (!model || !container) return;
  const mA = model.modes[mediumState.rawModeIndex] || model.modes[0];
  const mB = model.modes[mediumState.modeIndex] || model.modes[0];
  const s = mA === mB ? 1 : mediumState.blend;
  const mix = (a, b) => a + (b - a) * s;

  const betaD = [0, 1, 2].map((c) => mix(mA.betaD[c], mB.betaD[c]) * mediumState.gammaD);
  const betaB = [0, 1, 2].map((c) => mix(mA.betaB[c], mB.betaB[c]) * mediumState.gammaB);
  const dome = [0, 1, 2].map((c) => 1 / (1 + Math.exp(-mix(mA.bgSh[c], mB.bgSh[c]))));

  let omegaSum = 0, kept = 0;
  const step = Math.max(1, Math.floor(model.count / 4096));
  let sampled = 0;
  for (let i = 0; i < model.count; i += step) {
    sampled++;
    omegaSum += model.omega[i];
    if (model.omega[i] >= mediumState.omegaMin) kept++;
  }
  const meanOmega = sampled ? omegaSum / sampled : 1;
  const keptEst = Math.round((kept / Math.max(1, sampled)) * model.count);
  const hex = rgbHex(dome);
  const line = (dt, dd) => `<div><dt>${dt}</dt><dd>${dd}</dd></div>`;

  container.innerHTML = `
    <div class="headline"><dt>Active mode</dt><dd style="font-size:12px;font-weight:600">${mB.label}</dd></div>
    ${line('Far-water dome B_∞', `<span style="display:inline-flex;align-items:center;gap:6px"><i class="swatch" style="background:${hex}"></i>${vector(dome, 2)}</span>`)}
    ${line('Attenuation β_d (RGB)', vector(betaD, 3))}
    ${line('Backscatter β_b (RGB)', vector(betaB, 3))}
    ${line('Depth scale s_depth', model.sDepth.toFixed(2))}
    ${line('PGSO mean reliability ω', meanOmega.toFixed(3))}
    ${line('Visible Gaussians', `${integer(keptEst)} / ${integer(model.count)}`)}
    ${model.cachedFps ? line('Paper cached FPS', `${model.cachedFps.toFixed(1)} FPS`) : ''}`;
}

/** Renders the per-Gaussian telemetry card in the right dock; returns an updater fn(eye, mediumState). */
export function showGaussian(container, model, index) {
  const at3 = (arr) => Array.from(arr.subarray(index * 3, index * 3 + 3));
  const omega = model.omega[index];
  const alpha = model.alpha[index];
  const norms = shBandNorms(model, index);
  const largest = Math.max(...norms.filter((n) => n !== null), 1e-9);
  const omegaColor = omega >= 0.9 ? '#1f9d92' : omega >= 0.72 ? '#d98a2b' : '#dc3e26';
  const line = (name, value) => `<div><dt>${name}</dt><dd>${value}</dd></div>`;

  container.innerHTML = `<div class="card">
    <div class="card-head">
      <b>#${index}</b>
      <span><i class="swatch" style="background:${omegaColor}"></i>PGSO ω = ${omega.toFixed(3)}</span>
    </div>
    <dl>
      ${line('3D position xyz', vector(at3(model.xyz)))}
      ${line('3D scale exp(s)', vector(at3(model.scale), 4))}
      ${line('Expected opacity α', alpha.toFixed(3))}
      ${line('VSNF scale v_i^m', '<span data-live="v"></span>')}
      ${line('VSNF DC shift b_i^m', '<span data-live="b"></span>')}
      ${line('Transmission T_d', '<span data-live="td"></span>')}
      ${line('Intrinsic RGB J^m', '<span data-live="intr"></span>')}
      ${line('Transported RGB', '<span data-live="full"></span>')}
    </dl>
    <div>
      <h4>PGSO cross-view reliability gate ω_i</h4>
      <div class="meter" style="height:6px;margin:4px 0 2px"><i style="width:${(omega * 100).toFixed(1)}%;background:${omegaColor}"></i></div>
      <div class="scale-ends"><span>0.0 (floater)</span><span>ω = ${omega.toFixed(3)}</span><span>1.0 (consistent)</span></div>
    </div>
    <div>
      <h4>Base SH coefficient norm per band</h4>
      ${norms.map((norm, band) => `<div class="norm${norm === null ? ' off' : ''}">
        <span>${SH_BAND_NAMES[band].split(' ')[0]}</span>
        <span class="bar">${norm === null ? '' : `<i style="width:${(norm / largest * 100).toFixed(1)}%"></i>`}</span>
        <span>${norm === null ? 'none' : norm.toFixed(3)}</span>
      </div>`).join('')}
    </div>
  </div>`;

  const live = Object.fromEntries([...container.querySelectorAll('[data-live]')].map((el) => [el.dataset.live, el]));
  let shown = '';
  return (eye, mediumState) => {
    const rad = evaluateGaussianRadiance(model, index, eye, mediumState);
    // Called every animation frame: only touch the DOM when a displayed value actually changes
    const key = [rad.v, rad.b, rad.tD, rad.intrinsic, rad.full].map((x) => vector(x, 3)).join('|');
    if (key === shown) return;
    shown = key;
    const chip = (rgb) => `<span style="display:inline-flex;align-items:center;gap:5px"><i class="swatch" style="background:${rgbHex(rgb)}"></i>${vector(rgb, 2)}</span>`;
    live.v.textContent = vector(rad.v, 3);
    live.b.textContent = vector(rad.b, 3);
    live.td.innerHTML = chip(rad.tD);
    live.intr.innerHTML = chip(rad.intrinsic);
    live.full.innerHTML = chip(rad.full);
  };
}
