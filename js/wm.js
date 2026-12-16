// World model and WMsysID in plain JavaScript.
//   s_{t+1} = s_t + d_sd * MLP(norm(s_t), norm(a_t), box(zeta))          (3 hidden layers, SiLU)
// loss(zeta) = mean over windows and steps of cap*log(1 + v/cap),  v = sum over measured channels of ((pred - target)/scale)^2
// The gradient d loss / d zeta is computed by reverse-mode differentiation through the K-step rollout, written out by hand below
// (checked against PyTorch autograd by test.html).

export class WorldModel {
  constructor(meta, weights) {
    Object.assign(this, meta);
    this.W = []; this.b = []; let o = 0;
    for (const [nin, nout] of meta.layers) { this.W.push(weights.subarray(o, o + nin * nout)); o += nin * nout; this.b.push(weights.subarray(o, o + nout)); o += nout; }
    this.din = this.ds + this.da + this.dz; this.L = meta.layers.length;
    this.f32 = (a) => Float32Array.from(a);
    for (const k of ['s_mu', 's_sd', 'a_mu', 'a_sd', 'd_sd', 'lo', 'hi', 'scale']) this[k] = this.f32(meta[k]);
    this.measured = meta.meas.map((m) => (m ? 1 : 0));
  }

  // one step for one sample. x: input buffer (din), h[l]: activations, returns next state in `out`
  _input(x, s, a, zbox) {
    const { ds, da, dz } = this;
    for (let i = 0; i < ds; i++) x[i] = (s[i] - this.s_mu[i]) / this.s_sd[i];
    for (let i = 0; i < da; i++) x[ds + i] = (a[i] - this.a_mu[i]) / this.a_sd[i];
    for (let i = 0; i < dz; i++) x[ds + da + i] = zbox[i];
  }

  _forward(x, pre, act) {     // pre[l], act[l]: pre-activations and activations of layer l; returns act of last (linear) layer in pre[L-1]
    let inp = x;
    for (let l = 0; l < this.L; l++) {
      const [nin, nout] = this.layers[l], W = this.W[l], b = this.b[l], z = pre[l];
      for (let j = 0; j < nout; j++) {
        let acc = b[j]; const row = j * nin;
        for (let i = 0; i < nin; i++) acc += W[row + i] * inp[i];
        z[j] = acc;
      }
      if (l < this.L - 1) { const h = act[l]; for (let j = 0; j < nout; j++) h[j] = z[j] / (1 + Math.exp(-z[j])); inp = h; }
    }
    return pre[this.L - 1];
  }

  box(zeta) { const o = new Float32Array(this.dz); for (let i = 0; i < this.dz; i++) o[i] = this.hi[i] > this.lo[i] ? 2 * (zeta[i] - this.lo[i]) / (this.hi[i] - this.lo[i]) - 1 : 0; return o; }

  // One prediction step (allocates its buffers once).
  step(s, a, zeta) {
    const b = (this._sb ??= { x: new Float32Array(this.din), pre: this.layers.map(([, n]) => new Float32Array(n)), act: this.layers.map(([, n]) => new Float32Array(n)) });
    this._input(b.x, s, a, this.box(zeta)); const dl = this._forward(b.x, b.pre, b.act), n = new Float32Array(this.ds);
    for (let i = 0; i < this.ds; i++) n[i] = s[i] + this.d_sd[i] * dl[i];
    return n;
  }

  // Open-loop rollout from s0 with the given actions (array of Float32Array) -> array of predicted states.
  rollout(s0, acts, zeta) {
    const zb = this.box(zeta), x = new Float32Array(this.din), pre = this.layers.map(([, n]) => new Float32Array(n)), act = this.layers.map(([, n]) => new Float32Array(n));
    const out = []; let s = Float32Array.from(s0);
    for (const a of acts) {
      this._input(x, s, a, zb); const dl = this._forward(x, pre, act); const n = new Float32Array(this.ds);
      for (let i = 0; i < this.ds; i++) n[i] = s[i] + this.d_sd[i] * dl[i];
      out.push(n); s = n;
    }
    return out;
  }

  // Loss over windows and its gradient with respect to zeta.  windows: [{s0, acts:[K], tgt:[K]}]
  lossAndGrad(windows, zeta) {
    const { ds, da, dz, L, din } = this, K = windows[0].acts.length, zb = this.box(zeta), cap = this.cap;
    const gzb = new Float64Array(dz); let loss = 0;
    // buffers for one window: inputs, pre-activations and activations of every step are kept for the backward pass
    const X = [], PRE = [], ACT = [], S = [];
    for (let k = 0; k < K; k++) { X.push(new Float32Array(din)); PRE.push(this.layers.map(([, n]) => new Float32Array(n))); ACT.push(this.layers.map(([, n]) => new Float32Array(n))); S.push(new Float32Array(ds)); }
    const gs = new Float32Array(ds), gin = new Float32Array(din), gl = this.layers.map(([, n]) => new Float32Array(n)), dv = new Float32Array(K), err = [];
    for (let k = 0; k < K; k++) err.push(new Float32Array(ds));
    const norm = 1 / (windows.length * K);
    for (const w of windows) {
      // forward
      let s = w.s0;
      for (let k = 0; k < K; k++) {
        this._input(X[k], s, w.acts[k], zb); const dl = this._forward(X[k], PRE[k], ACT[k]); const n = S[k]; let v = 0;
        for (let i = 0; i < ds; i++) { n[i] = s[i] + this.d_sd[i] * dl[i]; const e = (n[i] - w.tgt[k][i]) / this.scale[i]; err[k][i] = this.measured[i] ? e : 0; v += err[k][i] * err[k][i]; }
        loss += cap * Math.log1p(v / cap) * norm; dv[k] = norm / (1 + v / cap); s = n;
      }
      // backward: gs = d loss / d s_{k+1}
      gs.fill(0);
      for (let k = K - 1; k >= 0; k--) {
        for (let i = 0; i < ds; i++) gs[i] += dv[k] * 2 * err[k][i] / this.scale[i];
        // s_{k+1} = s_k + d_sd * net(x_k):  gradient at the network output
        let g = gl[L - 1]; for (let i = 0; i < ds; i++) g[i] = gs[i] * this.d_sd[i];
        for (let l = L - 1; l >= 0; l--) {
          const [nin, nout] = this.layers[l], W = this.W[l], gprev = l > 0 ? gl[l - 1] : gin;
          gprev.fill(0);
          for (let j = 0; j < nout; j++) { const gj = g[j]; if (gj === 0) continue; const row = j * nin; for (let i = 0; i < nin; i++) gprev[i] += W[row + i] * gj; }
          if (l > 0) { const z = PRE[k][l - 1]; for (let i = 0; i < nin; i++) { const sg = 1 / (1 + Math.exp(-z[i])); gprev[i] *= sg * (1 + z[i] * (1 - sg)); } }   // SiLU'
          g = gprev;
        }
        for (let i = 0; i < dz; i++) gzb[i] += gin[ds + da + i];
        for (let i = 0; i < ds; i++) gs[i] += gin[i] / this.s_sd[i];        // through the input s_k (the identity path is already in gs)
      }
    }
    const grad = new Float64Array(dz);
    for (let i = 0; i < dz; i++) grad[i] = this.hi[i] > this.lo[i] ? gzb[i] * 2 / (this.hi[i] - this.lo[i]) : 0;
    return { loss, grad };
  }
}

// zeta = lo + (hi - lo) * sigmoid(u); Adam on u, started at the middle of the range (u = 0), as in the paper's implementation.
export class Identifier {
  constructor(wm, lr = 0.1) { this.wm = wm; this.lr = lr; this.reset(); }
  reset() { const n = this.wm.dz; this.u = new Float64Array(n); this.m = new Float64Array(n); this.v = new Float64Array(n); this.t = 0; this.loss = NaN; }
  zeta() { const { lo, hi } = this.wm; return Float64Array.from(this.u, (u, i) => lo[i] + (hi[i] - lo[i]) / (1 + Math.exp(-u))); }
  step(windows) { const r = this.wm.lossAndGrad(windows, this.zeta()); return this.apply(r.loss, r.grad); }
  // one Adam step given the loss and d loss / d zeta at the current zeta (the gradient may come from parallel workers)
  apply(loss, grad) {
    const { lo, hi } = this.wm, b1 = 0.9, b2 = 0.999; this.t++;
    for (let i = 0; i < this.u.length; i++) {
      const sg = 1 / (1 + Math.exp(-this.u[i])), g = grad[i] * (hi[i] - lo[i]) * sg * (1 - sg);
      this.m[i] = b1 * this.m[i] + (1 - b1) * g; this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
      this.u[i] -= this.lr * (this.m[i] / (1 - b1 ** this.t)) / (Math.sqrt(this.v[i] / (1 - b2 ** this.t)) + 1e-8);
    }
    this.loss = loss;
    return loss;
  }
}

export async function loadWorldModel(dir) {
  const [meta, buf] = await Promise.all([fetch(`${dir}/meta.json`).then((r) => r.json()), fetch(`${dir}/weights.bin`).then((r) => r.arrayBuffer())]);
  return new WorldModel(meta, new Float32Array(buf));
}
