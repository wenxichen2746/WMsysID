// Computes the loss and its gradient for a share of the windows, off the main thread. Several of these run in parallel (js/main.js).
import { loadWorldModel } from './wm.js';
let wm = null, windows = null;
const unpack = (w) => { const { K, ds, da, n, s0, acts, tgt } = w, out = []; for (let i = 0; i < n; i++) { const a = [], t = []; for (let k = 0; k < K; k++) { a.push(acts.subarray((i * K + k) * da, (i * K + k + 1) * da)); t.push(tgt.subarray((i * K + k) * ds, (i * K + k + 1) * ds)); } out.push({ s0: s0.subarray(i * ds, (i + 1) * ds), acts: a, tgt: t }); } return out; };
onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') { wm = await loadWorldModel(m.dir); postMessage({ type: 'ready' }); }
  else if (m.type === 'windows') { windows = unpack(m.w); }
  else if (m.type === 'grad') { const t0 = performance.now(), r = wm.lossAndGrad(windows, m.zeta); postMessage({ type: 'grad', id: m.id, n: windows.length, loss: r.loss, grad: Array.from(r.grad), ms: performance.now() - t0 }); }
};
