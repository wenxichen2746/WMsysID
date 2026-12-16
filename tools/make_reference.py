"""Reference trajectory of tools/g1env.py for the browser's self-test (test.html): one robot with non-nominal dynamics, fixed command.
  uv run --with mujoco==3.11.0 --with numpy python tools/make_reference.py"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g1env
env = g1env.G1Env(); pol = g1env.Policy(); z = [0.6, 3.0, 0.02, -0.01, 0.03, 1.5, 0.2]; env.set_zeta(z); env.reset(yaw=0.3); env.cmd[:] = [0.6, 0.0, 0.2]
S, A, O, Q = [], [], [], []
for t in range(200):
  o = env.obs(); a = pol(o); O.append(o.tolist()); S.append(env.state().tolist()); A.append(a.tolist()); Q.append(env.d.qpos.tolist()); env.step(a)
json.dump(dict(zeta=z, yaw=0.3, cmd=[0.6, 0.0, 0.2], obs0=O[0], obs=O[::20], states=S, actions=A, qpos=Q[::10], mass_total=float(env.m.body_mass.sum())), open(f"{g1env.HERE}/../assets/test/sim_reference.json", "w"))
print("height", env.d.qpos[2], "vel", env.state()[4:7])
