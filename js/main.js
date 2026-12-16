// Interactive demo: a Unitree G1 walks in MuJoCo (WebAssembly); its dynamics zeta are set by the visitor; gradient descent through a learned
// world model recovers zeta from the last seconds of recorded states and actions.
import { loadScene, G1Env, NOMINAL, quatRotInv, quatRot } from './sim.js';
import { loadPolicy } from './policy.js';
import { loadWorldModel, Identifier } from './wm.js';
import { Viewer } from './viewer.js';

const $ = (id) => document.getElementById(id);
// the identified entries of zeta (indices into the simulator's 7-vector come from the world model's header); the torso COM offset stays at its nominal value
const LABELS = { 0: { label: 'Floor friction', unit: '', k: 1, dg: 2 }, 1: { label: 'Mass added to the torso', unit: 'kg', k: 1, dg: 2 }, 2: { label: 'Torso COM offset, forward', unit: 'cm', k: 100, dg: 1 }, 3: { label: 'Torso COM offset, left', unit: 'cm', k: 100, dg: 1 },
  4: { label: 'Torso COM offset, up', unit: 'cm', k: 100, dg: 1 }, 5: { label: 'Payload in the left hand', unit: 'kg', k: 1, dg: 2 }, 6: { label: 'Payload in the right hand', unit: 'kg', k: 1, dg: 2 } };
let PARAMS = [];
const DT = 0.02, K = 8, W = 32, MIN_REC = 100, WM_DIR = 'assets/wm';
const st = { zTrue: NOMINAL.slice(), zHat: null, it: 0, losses: [], running: false, want: true, onScreen: false, S: [], A: [], V: [], ghost: { valid: false, age: 0 }, gapJ: null, gapB: null, falls: 0, cmdLeft: 0, cmd: [0, 0, 0], paused: false, msStep: null, token: 0 };
let BUF = 500;                          // length of the recording in control steps (the moving window gradient descent draws from), set in card 2
let env, pol, wm, viewer, dg, lo, hi, ZI, id, pool = [], gradId = 0;
const pending = new Map(), tru = () => ZI.map((i) => st.zTrue[i]);

// ---------------------------------------------------------------- quaternions (w, x, y, z)
const qmul = (a, b) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2], a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
const qconj = (q) => [q[0], -q[1], -q[2], -q[3]];
function tiltFromGravity(g) {          // shortest rotation R with R g = (0, 0, -1): the roll and pitch of a base whose projected gravity is g
  const n = Math.hypot(g[0], g[1], g[2]) || 1, x = g[0] / n, y = g[1] / n, z = g[2] / n, q = [1 - z, -y, x, 0], m = Math.hypot(...q);
  return m < 1e-9 ? [0, 1, 0, 0] : q.map((v) => v / m);
}
const ghostQuat = (g) => qmul([Math.cos(g.yaw / 2), 0, 0, Math.sin(g.yaw / 2)], tiltFromGravity([g.s[1], g.s[2], g.s[3]]));

// ---------------------------------------------------------------- UI: parameter rows
function buildRows() {
  const host = $('params'); host.innerHTML = '';
  PARAMS.forEach((p, i) => {
    const row = document.createElement('div'); row.className = 'prow';
    row.innerHTML = `<div class="plabel"><span>${p.label}</span><span class="pval"><b id="tv${i}"></b><i id="ev${i}"></i></span></div>
      <input type="range" id="sl${i}" min="0" max="1000" step="1" aria-label="${p.label}, true value">
      <div class="track" title="blue: estimate; dark tick: true value"><div class="mid"></div><div class="tick" id="tk${i}"></div><div class="dot" id="dt${i}"></div></div>`;
    host.appendChild(row);
    $(`sl${i}`).addEventListener('input', (e) => { st.zTrue[ZI[i]] = lo[i] + (hi[i] - lo[i]) * e.target.value / 1000; applyTrue(); });
  });
}
const fmt = (i, v) => `${(v * PARAMS[i].k).toFixed(PARAMS[i].dg)}${PARAMS[i].unit ? ' ' + PARAMS[i].unit : ''}`;
function drawRows() {
  let err = 0; const zt = tru();
  PARAMS.forEach((p, i) => {
    const ft = (zt[i] - lo[i]) / (hi[i] - lo[i]), fe = (st.zHat[i] - lo[i]) / (hi[i] - lo[i]); err += Math.abs(fe - ft) / PARAMS.length;
    $(`sl${i}`).value = Math.round(ft * 1000); $(`tv${i}`).textContent = fmt(i, zt[i]); $(`ev${i}`).textContent = 'estimate ' + fmt(i, st.zHat[i]);
    $(`tk${i}`).style.left = `${ft * 100}%`; $(`dt${i}`).style.left = `${fe * 100}%`;
  });
  $('err').textContent = `${(err * 100).toFixed(1)} %`; $('iter').textContent = st.it;
  $('loss').textContent = st.losses.length ? st.losses.at(-1).toFixed(2) : '–'; $('stepms').textContent = st.msStep ? `${st.msStep.toFixed(0)} ms per step` : '';
}
function drawLoss() {
  const c = $('losschart'), g = c.getContext('2d'), r = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); } g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h);
  g.strokeStyle = '#dee2e6'; g.lineWidth = 1; g.beginPath(); g.moveTo(34, 6); g.lineTo(34, h - 18); g.lineTo(w - 4, h - 18); g.stroke();
  g.fillStyle = '#6b757f'; g.font = '11px system-ui'; g.textAlign = 'center'; g.fillText('gradient step', (w + 30) / 2, h - 4);
  const L = st.losses; if (L.length < 2) { g.textAlign = 'left'; g.fillText('prediction loss', 40, 16); return; }
  const mx = Math.max(...L), mn = Math.min(...L), y = (v) => 8 + (h - 30) * (1 - (v - mn) / (mx - mn || 1)), x = (k) => 36 + (w - 44) * k / (L.length - 1);
  g.textAlign = 'right'; g.fillText(mx.toFixed(0), 30, 14); g.fillText(mn.toFixed(0), 30, h - 20); g.fillText('prediction loss', w - 4, 16); g.textAlign = 'right'; g.fillText(String(L.length), w - 4, h - 4);
  g.strokeStyle = '#1a73d9'; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); L.forEach((v, k) => (k ? g.lineTo(x(k), y(v)) : g.moveTo(x(k), y(v)))); g.stroke();
}

// ---------------------------------------------------------------- true dynamics
function applyTrue() {
  env.setZeta(st.zTrue); st.S.length = st.A.length = st.V.length = 0; st.ghost.valid = false;      // the recording belongs to one zeta: start it again
  drawRows();
}
function randomTrue() { ZI.forEach((k, i) => { st.zTrue[k] = lo[i] + (hi[i] - lo[i]) * (0.08 + 0.84 * Math.random()); }); applyTrue(); }

// ---------------------------------------------------------------- simulation step (50 Hz)
function command() {
  if ($('autocmd').checked) {
    st.cmdLeft -= DT;
    if (st.cmdLeft <= 0) {                      // new draw every 3-8 s, inside the range of tools/g1env.py Commands, but for the page: 2 % standing (10 % there) and no draw slower than 0.3 m/s
      st.cmdLeft = 3 + 5 * Math.random(); const u = () => 2 * Math.random() - 1;
      if (Math.random() < 0.02) st.cmd = [0, 0, 0];
      else do { st.cmd = Math.random() > 0.3 ? [u(), u(), 0.5 * u()] : [u(), 0, 0.5 * u()]; } while (Math.hypot(st.cmd[0], st.cmd[1]) < 0.3);
      ['vx', 'vy', 'wz'].forEach((k, i) => { $(k).value = st.cmd[i]; });
    }
  } else st.cmd = [+$('vx').value, +$('vy').value, +$('wz').value];
  $('cmdtxt').textContent = `forward ${st.cmd[0].toFixed(2)} m/s · sideways ${st.cmd[1].toFixed(2)} m/s · turn ${st.cmd[2].toFixed(2)} rad/s`;
  return st.cmd;
}
function ghostZeta() { const m = $('ghostsrc').value; return m === 'true' ? tru() : m === 'mid' ? Array.from(lo, (l, i) => 0.5 * (l + hi[i])) : st.zHat; }
function controlStep() {
  env.cmd = command();
  const s = env.state(), a = pol.act(env.obs()), a32 = Float32Array.from(a), g = st.ghost, H = Math.round(+$('horizon').value / DT), q = env.quat(), d = env.d;
  if (!g.valid || g.age >= H) {
    if (g.valid) {                                // how far the prediction is from the robot at the end of the horizon
      let e = 0; for (let j = 0; j < 29; j++) e += (g.s[10 + j] - s[10 + j]) ** 2;
      const ej = Math.sqrt(e / 29) * 180 / Math.PI, eb = Math.hypot(g.x - d.qpos[0], g.y - d.qpos[1]) * 100;
      st.gapJ = st.gapJ === null ? ej : 0.7 * st.gapJ + 0.3 * ej; st.gapB = st.gapB === null ? eb : 0.7 * st.gapB + 0.3 * eb;
    }
    const qz = qmul(q, qconj(tiltFromGravity([s[1], s[2], s[3]])));
    Object.assign(g, { valid: true, age: 0, s: Float32Array.from(s), x: d.qpos[0], y: d.qpos[1], yaw: 2 * Math.atan2(qz[3], qz[0]) });
  }
  g.s = wm.step(g.s, a32, ghostZeta()); g.age++;
  const gq = ghostQuat(g), v = quatRot(gq, [g.s[4], g.s[5], g.s[6]]), w = quatRot(gq, [g.s[7], g.s[8], g.s[9]]); g.x += v[0] * DT; g.y += v[1] * DT; g.yaw += w[2] * DT;
  env.step(a);
  let valid = true;
  if (env.fallen()) { const yaw = 2 * Math.atan2(d.qpos[6], d.qpos[3]); env.reset(yaw, [d.qpos[0], d.qpos[1]]); valid = false; g.valid = false; st.falls++; }
  st.S.push(s); st.A.push(a32); st.V.push(valid);
  trim();
}
function trim() { const n = st.S.length - BUF; if (n > 0) for (const b of [st.S, st.A, st.V]) b.splice(0, n); }
function poseGhost() {
  const g = st.ghost; if (!g.valid || $('ghostsrc').value === 'off') return null;
  const q = ghostQuat(g), p = dg.qpos; p[0] = g.x; p[1] = g.y; p[2] = g.s[0]; p[3] = q[0]; p[4] = q[1]; p[5] = q[2]; p[6] = q[3];
  env.qadr.forEach((adr, j) => { p[adr] = g.s[10 + j]; }); env.mj.mj_kinematics(env.m, dg); return dg;
}

// ---------------------------------------------------------------- identification
function sampleWindows() {
  const n = st.S.length, cand = [];
  for (let i = 0; i + K < n; i++) { let ok = true; for (let k = 0; k < K; k++) ok = ok && st.V[i + k]; if (ok) cand.push(i); }
  if (cand.length < W) return null;
  for (let i = cand.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [cand[i], cand[j]] = [cand[j], cand[i]]; }
  const s0 = new Float32Array(W * 68), acts = new Float32Array(W * K * 29), tgt = new Float32Array(W * K * 68);
  cand.slice(0, W).forEach((t, i) => { s0.set(st.S[t], i * 68); for (let k = 0; k < K; k++) { acts.set(st.A[t + k], (i * K + k) * 29); tgt.set(st.S[t + k + 1], (i * K + k) * 68); } });
  return { n: W, K, ds: 68, da: 29, s0, acts, tgt };
}
// The gradient is computed by a few workers in parallel, each on its share of the windows; the Adam step on zeta is taken here.
function initPool(dir) {
  const n = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) - 1));
  return Promise.all(Array.from({ length: n }, () => new Promise((res) => {
    const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    w.onmessage = (e) => { const m = e.data; if (m.type === 'ready') res(w); else { pending.get(m.id)?.(m); pending.delete(m.id); } };
    w.postMessage({ type: 'init', dir });
  }))).then((ws) => { pool = ws; });
}
function sendWindows() {
  const all = sampleWindows(); if (!all) return false;
  pool.forEach((w, p) => {
    const a = Math.floor(W * p / pool.length), b = Math.floor(W * (p + 1) / pool.length);
    w.postMessage({ type: 'windows', w: { n: b - a, K, ds: 68, da: 29, s0: all.s0.slice(a * 68, b * 68), acts: all.acts.slice(a * K * 29, b * K * 29), tgt: all.tgt.slice(a * K * 68, b * K * 68) } });
  });
  return true;
}
async function gradStep() {
  const zeta = Array.from(id.zeta()), t0 = performance.now();
  const rs = await Promise.all(pool.map((w) => new Promise((res) => { const k = ++gradId; pending.set(k, res); w.postMessage({ type: 'grad', id: k, zeta }); })));
  let N = 0, loss = 0; const g = new Float64Array(zeta.length);
  for (const r of rs) { N += r.n; loss += r.loss * r.n; r.grad.forEach((v, i) => { g[i] += v * r.n; }); }
  return { loss: loss / N, grad: g.map((v) => v / N), ms: performance.now() - t0 };
}
const active = () => st.onScreen && !document.hidden;                                  // no gradient steps while nobody is looking at the demo
async function run(iters) {
  if (!sendWindows()) return;
  const token = ++st.token; st.running = true; buttons();
  for (let k = 0; st.running && active() && st.token === token && k < iters; k++) {
    const r = await gradStep(); if (st.token !== token) return;                         // reset while the gradient was being computed
    id.apply(r.loss, r.grad); st.zHat = Array.from(id.zeta()); st.it = id.t; st.losses.push(r.loss); if (st.losses.length > 600) st.losses.shift();
    st.msStep = st.msStep ? 0.8 * st.msStep + 0.2 * r.ms : r.ms;
    if (id.t % 8 === 0) sendWindows();                                                  // online estimation: new windows from the live recording
    drawRows(); drawLoss();
  }
  if (st.token === token) { st.running = false; buttons(); }
}
function stop() { st.want = st.running = false; buttons(); }
function resetGuess() { st.token++; st.running = false; id.reset(); st.zHat = Array.from(id.zeta()); st.losses = []; st.it = 0; buttons(); drawRows(); drawLoss(); }
function buttons() {
  const ready = st.S.length >= MIN_REC;
  $('run').textContent = st.want ? 'Stop gradient descent' : 'Run gradient descent'; $('run').classList.toggle('primary', !st.want);
  $('rec').style.width = `${100 * st.S.length / BUF}%`; $('rectxt').textContent = `${(st.S.length * DT).toFixed(1)} s recorded` + (ready ? '' : ` · need ${(MIN_REC * DT).toFixed(0)} s`);
}

// ---------------------------------------------------------------- main loop
let last = null, acc = 0;
function frame(t) {
  if (last !== null && !st.paused) { acc = Math.min(acc + (t - last) / 1000, 3 * DT); while (acc >= DT) { controlStep(); acc -= DT; } }
  last = t;
  if (st.want && !st.running && active() && st.S.length >= MIN_REC) run(Infinity);        // on by default, from the first 2 s of recording until the visitor stops it
  const est = $('ghostsrc').value === 'off' ? null : ghostZeta();
  viewer.update(env.d, poseGhost(), { bodies: env.pay, real: [st.zTrue[5], st.zTrue[6]], est: est && [est[ZI.indexOf(5)], est[ZI.indexOf(6)]] }, st.zTrue[0]);
  buttons(); $('gap').textContent = st.gapJ === null ? '–' : `${st.gapJ.toFixed(1)}° joint RMS · ${st.gapB.toFixed(1)} cm base`; $('falls').textContent = st.falls ? `falls: ${st.falls}` : '';
  requestAnimationFrame(frame);
}

async function main() {
  const status = (s) => { $('status').textContent = s; };
  try {
    status('Loading MuJoCo (WebAssembly) and the robot model…');
    const cfg = await fetch('assets/config.json').then((r) => r.json()), { mj, model } = await loadScene();
    status('Loading the policy and the world model…');
    [pol, wm] = await Promise.all([loadPolicy('assets/policy'), loadWorldModel(WM_DIR)]);
    lo = Array.from(wm.lo); hi = Array.from(wm.hi); ZI = wm.zeta_index; PARAMS = ZI.map((i) => LABELS[i]); id = new Identifier(wm, 0.1); $('ntrain').textContent = wm.n_train_robots.toLocaleString('en-US'); $('heldout').textContent = `${(100 * wm.heldout_error.W32_it300.all).toFixed(0)} %`; st.zHat = lo.map((l, i) => 0.5 * (l + hi[i]));
    env = new G1Env(mj, model, cfg); dg = new mj.MjData(model); env.setZeta(st.zTrue); env.reset(0.6);
    viewer = new Viewer($('view'), mj, model); buildRows(); drawRows(); drawLoss();
    await initPool(new URL('../' + WM_DIR, import.meta.url).href);
    $('run').onclick = () => { if (st.want) stop(); else { st.want = true; buttons(); } }; $('reset').onclick = resetGuess;
    $('nominal').onclick = () => { st.zTrue = NOMINAL.slice(); applyTrue(); }; $('random').onclick = () => { $('random').classList.remove('pulse'); randomTrue(); };
    $('pause').onclick = () => { st.paused = !st.paused; $('pause').textContent = st.paused ? 'Resume' : 'Pause'; };
    $('autocmd').onchange = () => { for (const k of ['vx', 'vy', 'wz']) $(k).disabled = $('autocmd').checked; }; $('autocmd').onchange();
    $('window').onchange = () => { BUF = Math.round(+$('window').value / DT); trim(); buttons(); }; $('window').onchange();
    $('ghostsrc').onchange = () => { st.gapJ = st.gapB = null; st.ghost.valid = false; };
    window.addEventListener('resize', drawLoss); new IntersectionObserver((es) => { st.onScreen = es.at(-1).isIntersecting; }).observe(document.querySelector('.demo')); $('overlay').remove(); window.wmDemo = { st, env, run, stop, tru, lo, hi, workers: pool.length }; requestAnimationFrame(frame);
  } catch (e) { status('Could not start the demo: ' + e.message); console.error(e); }
}
main();
