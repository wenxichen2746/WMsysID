"""Train the parameter-conditioned world model of the demo on the collected rollouts and score WMsysID on held-out robots.
Uses the WMsysID package (wmsysid.core) unchanged.   python tools/train_wm.py data/g1_web.npz --width 512 --out data/wm_512.pt"""
import argparse, json, os, sys, time
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--width", type=int, default=1024); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--held", type=int, default=512); ap.add_argument("--out", required=True); ap.add_argument("--repo", default=os.environ.get("WMSYSID_REPO", "")); a = ap.parse_args()
if a.repo: sys.path.insert(0, a.repo)
from wmsysid import core
d = core.load(a.data); N = d["states"].shape[1]; train, held = np.arange(N - a.held), np.arange(N - a.held, N)
wm, info = core.train_wm(d, train, width=a.width, depth=a.depth, epochs=a.epochs)
torch.save(dict(state=wm.state_dict(), ds=68, da=29, dz=int(d["zeta"].shape[1]), width=a.width, depth=a.depth), a.out)
span = d["hi"] - d["lo"]; res = dict(width=a.width, train=info, names=[str(n) for n in d["names"]])
for W, iters in ((32, 300), (32, 60), (8, 60)):
  p = core.Problem(d, held, K=8, W=W, scale_envs=train); t0 = time.time(); z, snaps = core.fit_gd(wm, p, iters=iters, lr=0.1)
  e = np.sqrt((((z - p.true) / span) ** 2).mean(0)); res[f"W{W}_it{iters}"] = dict(err=e.tolist(), all=float(np.sqrt((((z - p.true) / span) ** 2).mean())))
  print(f"width {a.width} W={W} iters={iters}: normalized RMS error per parameter {e.round(3)}  all {res[f'W{W}_it{iters}']['all']:.3f}  (midpoint 0.289)", flush=True)
res["scale"] = core.meas_scale(d, train).tolist(); json.dump(res, open(a.out.replace(".pt", ".json"), "w"))
