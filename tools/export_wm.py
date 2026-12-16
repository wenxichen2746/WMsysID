"""Write the trained world model for the browser: raw float32 weights, a JSON with the normalization and loss constants, and a test vector
(loss and gradient from PyTorch autograd) that the page's own gradient code is checked against.   python tools/export_wm.py data/wm_512.pt data/g1_web.npz assets/wm"""
import json, os, sys
import numpy as np, torch
pt, data, out = sys.argv[1:4]; repo = os.environ.get("WMSYSID_REPO", "")
if repo: sys.path.insert(0, repo)
from wmsysid import core
ck = torch.load(pt, map_location="cpu"); wm = core.WorldModel(ck["ds"], ck["da"], ck["dz"], ck["width"], ck["depth"]); wm.load_state_dict(ck["state"]); wm.eval().requires_grad_(False)
rec = json.load(open(pt.replace(".pt", ".json"))); os.makedirs(out, exist_ok=True)
lin = [m for m in wm.net if isinstance(m, torch.nn.Linear)]
blob = np.concatenate([np.concatenate((l.weight.numpy().ravel(), l.bias.numpy().ravel())) for l in lin]).astype("<f4"); blob.tofile(f"{out}/weights.bin")
d = core.load(data); N = d["states"].shape[1]; held = np.arange(N - 512, N)
f = lambda x: [float(v) for v in np.asarray(x).ravel()]  # noqa: E731
meta = dict(ds=ck["ds"], da=ck["da"], dz=ck["dz"], width=ck["width"], depth=ck["depth"], layers=[[l.in_features, l.out_features] for l in lin], activation="silu",
            s_mu=f(wm.s_mu), s_sd=f(wm.s_sd), a_mu=f(wm.a_mu), a_sd=f(wm.a_sd), d_sd=f(wm.d_sd), lo=f(wm.lo), hi=f(wm.hi), scale=rec["scale"], meas=[bool(m) for m in d["meas"]], cap=200.0,
            names=rec["names"], zeta_index=[int(i) for i in np.load(data)["zeta_index"]], K=8, heldout_error={k: v for k, v in rec.items() if k.startswith("W")}, n_train_robots=int(N - 512), steps_per_robot=int(d["states"].shape[0]))
json.dump(meta, open(f"{out}/meta.json", "w"))
# test vector: 6 windows of one held-out robot, loss and d loss / d u at two points
p = core.Problem(d, held[:1], K=8, W=6, dev="cpu", scale_envs=np.arange(N - 512)); tv = dict(s0=p.s0.numpy().tolist(), acts=p.acts.numpy().tolist(), tgt=p.tgt.numpy().tolist(), cases=[])
dz = ck["dz"]
for u0 in (torch.zeros(dz), torch.tensor([0.8, -1.2, 0.3, -0.5, 1.1, -0.7, 0.4])[:dz]):
  u = u0.clone().requires_grad_(True); z = p.lo + (p.hi - p.lo) * torch.sigmoid(u); l = p.wm_loss(wm, z.expand(6, dz)).mean(); l.backward()
  tv["cases"].append(dict(u=u0.tolist(), zeta=z.tolist(), loss=float(l), grad=u.grad.tolist(), pred_last=wm.rollout(p.s0, p.acts, z.detach().expand(6, dz))[0, -1].tolist()))
json.dump(tv, open(f"{out}/testvector.json", "w")); print("weights", blob.size, "floats;", os.path.getsize(f"{out}/weights.bin") / 1e6, "MB; test loss", [c["loss"] for c in tv["cases"]])
