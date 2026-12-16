"""Export what the browser demo needs from the mjlab G1 walking task: model (XML, MJB), policy (ONNX), constants and a reference trace.
  WMSYSID_REPO=<repo> G1_CHECKPOINT=<model.pt> python tools/export_from_mjlab.py   (mjlab environment, one GPU)"""
import sys, os, json, numpy as np, torch, mujoco
sys.path.insert(0, os.environ["WMSYSID_REPO"])
from adapters.mjlab_adapter import MjlabAdapter
OUT = os.environ.get("OUT", "export"); os.makedirs(OUT + "/assets", exist_ok=True)
N = 4
ad = MjlabAdapter("g1", N, "cuda:0", os.environ["G1_CHECKPOINT"], blocks=("friction", "base_mass", "base_com", "payload"))
env = ad.env; mj = env.sim.mj_model
spec = env.scene.spec
xml = spec.to_xml(); open(f"{OUT}/g1_scene.xml", "w").write(xml)
for k, v in spec.assets.items():
  p = f"{OUT}/assets/{k}"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(v)
print("assets", len(spec.assets), sum(len(v) for v in spec.assets.values()) / 1e6, "MB", list(spec.assets)[:4])
mujoco.mj_saveModel(mj, f"{OUT}/g1_scene.mjb")
# policy
pol = ad.policy
class Wrap(torch.nn.Module):
  def __init__(s): super().__init__(); s.norm = pol.obs_normalizer; s.mlp = pol.mlp
  def forward(s, x): return s.mlp(s.norm(x))
import copy; obs = ad.policy_reset(); w = copy.deepcopy(Wrap()).cpu().eval()
ob = obs["actor"] if not torch.is_tensor(obs) else obs
print("obs", ob.shape, "wrap-vs-policy", float((w(ob.cpu()) - pol(obs).cpu()).abs().max()))
torch.onnx.export(w, torch.zeros(1, ob.shape[1]), f"{OUT}/policy.onnx", input_names=["obs"], output_names=["action"], opset_version=17, dynamo=False)
# trace
z = ad.sample_zeta(0); z[0] = torch.as_tensor(0.5 * (ad.lo + ad.hi)); z[0, 1] = 0; z[0, 0] = 1.0; z[0, 5:] = 0   # env 0: nominal model
ad.set_zeta(z); obs = ad.policy_reset()
d = env.sim.data
def g(x):
  if isinstance(x, np.ndarray): return x
  if hasattr(x, "_tensor"): x = x._tensor
  if hasattr(x, "detach"): return x.detach().cpu().numpy().copy()
  return torch.as_tensor(x).detach().cpu().numpy().copy()
cm = env.command_manager.get_term("twist")
tr = {k: [] for k in ("obs", "act", "qpos", "qvel", "ctrl", "cmd", "state", "sensordata", "done")}
for t in range(400):
  ob = obs["actor"] if not torch.is_tensor(obs) else obs
  a = pol(obs)
  tr["obs"].append(g(ob)); tr["act"].append(g(a)); tr["qpos"].append(g(d.qpos)); tr["qvel"].append(g(d.qvel)); tr["cmd"].append(g(env.command_manager.get_command("twist"))); tr["state"].append(g(ad.state())); tr["sensordata"].append(g(d.sensordata))
  obs, done = ad.policy_step(a)
  tr["ctrl"].append(g(d.ctrl)); tr["done"].append(g(done))
np.savez(f"{OUT}/trace.npz", zeta=g(ad.read_zeta()), origins=g(ad.origins), **{k: np.stack(v) for k, v in tr.items()})
J = dict(joint_names=list(ad.robot.joint_names), actuator_names=[mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(mj.nu)], actuator_joint=[mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, int(mj.actuator_trnid[i, 0])) for i in range(mj.nu)],
         action_scale=ad.term._scale[0].tolist(), action_offset=ad.off0[0].tolist(), target_ids=g(ad.term._target_ids).tolist(), clip_actions=ad.wrapped.clip_actions,
         default_joint_pos=g(ad.robot.data.default_joint_pos[0]).tolist(), timestep=mj.opt.timestep, decimation=env.cfg.decimation, zeta_names=ad.names, lo=ad.lo.tolist(), hi=ad.hi.tolist(),
         foot_geoms=[mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, int(i)) for i in g(ad.foot)], base_body=mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, int(ad.base)), payload_bodies=[mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, int(b)) for b in ad.pay],
         sensors={mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_SENSOR, i): [int(mj.sensor_adr[i]), int(mj.sensor_dim[i])] for i in range(mj.nsensor)}, meas=ad.meas.tolist(),
         cmd_cfg=dict(heading_stiffness=cm.cfg.heading_control_stiffness, rel_standing=cm.cfg.rel_standing_envs, rel_heading=cm.cfg.rel_heading_envs, rel_forward=getattr(cm.cfg, "rel_forward_envs", None), resample=list(cm.cfg.resampling_time_range), ranges={k: list(getattr(cm.cfg.ranges, k)) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}),
         reset_events={k: str(v.params) for k, v in env.cfg.events.items()}, mujoco=mujoco.__version__)
json.dump(J, open(f"{OUT}/config.json", "w"), indent=1)
print("clip", J["clip_actions"], "done any", np.stack(tr["done"]).any(0), "events", J["reset_events"])
