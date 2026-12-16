"""Check tools/g1env.py against the trace recorded in the study simulator (MuJoCo-Warp): observation function, action-to-control map, one-step and free-running agreement.
  uv run --with mujoco==3.11.0 --with numpy --with onnxruntime python tools/check_parity.py"""
import numpy as np, mujoco, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g1env
T = np.load(f"{g1env.HERE}/export/trace.npz"); env = g1env.G1Env(); pol = g1env.Policy(); m, d = env.m, env.d
EO = []
for e in range(T["qpos"].shape[1]):
  z = T["zeta"][e]; env.set_zeta(z); eo, ec, es, e1, ep = [], [], [], [], []
  for t in range(1, 399):
    q = T["qpos"][t, e].copy(); q[:3] -= T["origins"][e]; d.qpos[:] = q; d.qvel[:] = T["qvel"][t, e]; env.act[:] = T["act"][t - 1, e]; env.cmd[:] = T["cmd"][t, e]; mujoco.mj_forward(m, d)
    o = env.obs(); eo.append(T["obs"][t, e] - o); es.append(np.abs(env.state() - T["state"][t, e]).max()); ep.append(np.abs(pol(T["obs"][t, e]) - T["act"][t, e]).max())   # policy on the recorded (noisy) observation
    d.ctrl[:] = T["ctrl"][t - 1, e]; d.act[:] = 0; mujoco.mj_forward(m, d)                # warm start does not matter for the comparison
    env.step(T["act"][t, e]); ec.append(np.abs(d.ctrl - T["ctrl"][t, e]).max())
    q1 = T["qpos"][t + 1, e].copy(); q1[:3] -= T["origins"][e]; e1.append(np.abs(d.qpos - q1).max())
  print(f"robot {e}: state {max(es):.2e}  policy {max(ep):.2e}  ctrl {max(ec):.2e}  one-step qpos: median {np.median(e1):.2e} max {max(e1):.2e}")
  EO.append(np.array(eo))
# The study's rollouts add uniform noise to the policy observation (task setting). Recorded minus recomputed observation must then be
# that noise: within the bound of every term, zero mean, standard deviation bound/sqrt(3); the action and command terms carry no noise.
EO = np.concatenate(EO); ok = True
for name, (a, b), bound in (("base lin vel", (0, 3), 0.5), ("base ang vel", (3, 6), 0.2), ("gravity", (6, 9), 0.05), ("joint pos", (9, 38), 0.01), ("joint vel", (38, 67), 1.5), ("last action", (67, 96), 0.0), ("command", (96, 99), 0.0)):
  x = EO[:, a:b]; good = np.abs(x).max() <= bound + 1e-5 and (bound == 0 or (abs(x.mean()) < 0.02 * bound and abs(x.std() / (bound / np.sqrt(3)) - 1) < 0.03)); ok &= bool(good)
  print(f"  obs term {name:12s} noise bound {bound:<5} max |diff| {np.abs(x).max():.4f}  mean {x.mean():+.5f}  std/(bound/sqrt 3) {x.std() / (bound / np.sqrt(3)) if bound else 0:.3f}  {'ok' if good else 'MISMATCH'}")
assert ok, "observation differs from the recorded one by more than the task's observation noise"
# free run from the recorded start with the recorded commands
e = 0; env.set_zeta(T["zeta"][e]); q = T["qpos"][0, e].copy(); q[:3] -= T["origins"][e]; d.qpos[:] = q; d.qvel[:] = T["qvel"][0, e]; env.act[:] = 0; d.ctrl[env.act_of_joint] = env.offset; mujoco.mj_forward(m, d)
for t in range(399):
  env.cmd[:] = T["cmd"][t, e]; env.step(pol(env.obs()))
  if t in (24, 49, 99, 199, 398): print(f"free run t={t + 1}: height {d.qpos[2]:.3f} (study {T['qpos'][t + 1, e, 2]:.3f})  base vel {env.state()[4:7].round(2)} (study {T['state'][t + 1, e, 4:7].round(2)})  cmd {T['cmd'][t, e].round(2)}")
