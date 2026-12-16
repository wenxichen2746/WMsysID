// Walking policy: observation normalizer + MLP with ELU, weights from assets/policy/weights.bin (same arithmetic as tools/g1env.py).
export class Policy {
  constructor(meta, w) {
    const n = meta.obs; this.n = n; this.mean = w.subarray(0, n); this.std = w.subarray(n, 2 * n); this.layers = []; let o = 2 * n;
    for (const [nin, nout] of meta.layers) { this.layers.push({ nin, nout, W: w.subarray(o, o + nin * nout), b: w.subarray(o + nin * nout, o + nin * nout + nout), out: new Float64Array(nout) }); o += nin * nout + nout; }
    this.x = new Float64Array(n);
  }
  act(obs) {
    let x = this.x; for (let i = 0; i < this.n; i++) x[i] = (Math.fround(obs[i]) - this.mean[i]) / this.std[i];
    this.layers.forEach((l, k) => {
      const last = k === this.layers.length - 1;
      for (let j = 0; j < l.nout; j++) { let acc = l.b[j]; const row = j * l.nin; for (let i = 0; i < l.nin; i++) acc += l.W[row + i] * x[i]; l.out[j] = last || acc > 0 ? acc : Math.expm1(acc); }
      x = l.out;
    });
    return Float64Array.from(x, Math.fround);
  }
}
export async function loadPolicy(dir) {
  const [meta, buf] = await Promise.all([fetch(`${dir}/meta.json`).then((r) => r.json()), fetch(`${dir}/weights.bin`).then((r) => r.arrayBuffer())]);
  return new Policy(meta, new Float32Array(buf));
}
