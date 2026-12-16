"""Rollouts of the walking policy on plain MuJoCo under randomized dynamics, in the rollout format of the WMsysID code (states, actions, valid, zeta, lo, hi, names, meas).
  uv run --with mujoco==3.11.0 --with numpy --with onnxruntime python tools/collect.py --n 8192 --steps 500 --out data/g1_web.npz"""
import argparse, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g1env


def work(args):
  seeds, steps, zs = args; env = g1env.G1Env(); pol = g1env.Policy(); out = []
  for seed, z in zip(seeds, zs):
    rng = np.random.default_rng(seed); env.set_zeta(z); env.reset(rng); cm = g1env.Commands(rng)
    S = np.zeros((steps, 68), np.float32); A = np.zeros((steps, 29), np.float32); V = np.zeros(steps, bool); C = np.zeros((steps, 3), np.float32)
    for t in range(steps):
      env.cmd[:] = cm.step(); a = pol(env.obs()); S[t] = env.state(); A[t] = a; C[t] = env.cmd
      env.step(a); V[t] = not env.fallen()
      if not V[t]: env.reset(rng)
    out.append((S, A, V, C))
  return out


if __name__ == "__main__":
  ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8192); ap.add_argument("--steps", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--procs", type=int, default=os.cpu_count() // 2); ap.add_argument("--params", default="0,1,2,3,4,5,6", help="indices of the randomized entries of zeta; the others stay at the nominal model"); ap.add_argument("--out", required=True); a = ap.parse_args()
  rng = np.random.default_rng(a.seed); idx = [int(i) for i in a.params.split(",")]; Z = np.tile(g1env.NOMINAL, (a.n, 1)); Z[:, idx] = rng.uniform(g1env.LO[idx], g1env.HI[idx], (a.n, len(idx))); t0 = time.time()
  chunks = np.array_split(np.arange(a.n), a.procs * 4)
  with Pool(a.procs) as p: res = p.map(work, [(a.seed * 1000003 + c, a.steps, Z[c]) for c in chunks])
  flat = [r for ch in res for r in ch]
  d = dict(states=np.stack([r[0] for r in flat], 1), actions=np.stack([r[1] for r in flat], 1), valid=np.stack([r[2] for r in flat], 1), cmd=np.stack([r[3] for r in flat], 1), zeta=Z[:, idx].astype(np.float32),
           lo=g1env.LO[idx].astype(np.float32), hi=g1env.HI[idx].astype(np.float32), names=np.array(g1env.ZNAMES)[idx], zeta_index=np.array(idx), meas=np.array(g1env.CFG["meas"]))
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez(a.out, **d)
  v = d["valid"]; print(f"{a.n} robots x {a.steps} steps in {time.time() - t0:.0f} s; valid {v.mean():.4f}; robots with a fall {(~v).any(0).mean():.3f}; mean |base vel| {np.abs(d['states'][..., 4:6]).mean():.3f}; mean |cmd| {np.abs(d['cmd'][..., :2]).mean():.3f}")
