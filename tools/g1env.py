"""Reference implementation of the G1 walking loop on plain MuJoCo (CPU). The browser demo (js/sim.js) is a line-by-line port of this file,
and the world model of the demo is trained on rollouts from it, so simulator, policy loop and data are the same on both sides.

Mirrors the mjlab task "Velocity-Flat-Unitree-G1" as it was run for the paper's G1 experiments: 200 Hz physics, 50 Hz policy, position actuators,
policy observation = base linear velocity, base angular velocity, projected gravity, joint positions (relative), joint velocities, last action, command.
"""
import json, os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = f"{HERE}/../assets/model"
CFG = json.load(open(f"{HERE}/export/config.json"))
ZNAMES = ["friction", "base_mass", "base_com_x", "base_com_y", "base_com_z", "payload_left", "payload_right"]
LO = np.array(CFG["lo"]); HI = np.array(CFG["hi"])
NOMINAL = np.array([1.0, 0, 0, 0, 0, 0, 0])   # the unmodified model


def load_model():
  files = {f: open(f"{MODEL}/{f}", "rb").read() for f in json.load(open(f"{MODEL}/files.json"))}
  return mujoco.MjModel.from_xml_string(open(f"{MODEL}/g1_scene.xml").read(), files)


def quat_rot_inv(q, v):
  """Rotate world vector v into the frame of unit quaternion q (w, x, y, z)."""
  w, u = q[0], q[1:]
  return v - 2 * w * np.cross(u, v) + 2 * np.cross(u, np.cross(u, v))


class G1Env:
  def __init__(self, model=None):
    m = self.m = model or load_model(); self.d = mujoco.MjData(m)
    nid = lambda t, n: mujoco.mj_name2id(m, t, n)  # noqa: E731
    O = mujoco.mjtObj
    jn = CFG["joint_names"]; self.nj = len(jn)
    self.qadr = np.array([m.jnt_qposadr[nid(O.mjOBJ_JOINT, "robot/" + n)] for n in jn]); self.vadr = np.array([m.jnt_dofadr[nid(O.mjOBJ_JOINT, "robot/" + n)] for n in jn])
    self.act_of_joint = np.array([CFG["actuator_joint"].index("robot/" + n) for n in jn])       # ctrl index of every joint, in joint order
    self.scale = np.array(CFG["action_scale"]); self.offset = np.array(CFG["action_offset"]); self.default = np.array(CFG["default_joint_pos"])
    self.s_lin = slice(*np.cumsum(CFG["sensors"]["robot/imu_lin_vel"])); self.s_ang = slice(*np.cumsum(CFG["sensors"]["robot/imu_ang_vel"]))
    self.foot = np.array([nid(O.mjOBJ_GEOM, n) for n in CFG["foot_geoms"]]); self.base = nid(O.mjOBJ_BODY, CFG["base_body"]); self.pay = [nid(O.mjOBJ_BODY, n) for n in CFG["payload_bodies"]]
    self.mass0, self.ipos0, self.fric0 = m.body_mass.copy(), m.body_ipos.copy(), m.geom_friction.copy()
    self.decim = CFG["decimation"]; self.act = np.zeros(self.nj); self.cmd = np.zeros(3)
    self.zeta = NOMINAL.copy()

  def set_zeta(self, z):
    """zeta = floor friction of the foot geoms, mass added to the torso (kg), torso COM offset x y z (m), mass added at the left and right wrist (kg)."""
    m = self.m; self.zeta = np.asarray(z, float).copy()
    m.geom_friction[:] = self.fric0; m.geom_friction[self.foot, 0] = z[0]
    m.body_mass[:] = self.mass0; m.body_ipos[:] = self.ipos0
    m.body_mass[self.base] += z[1]; m.body_ipos[self.base] += z[2:5]
    for k, b in enumerate(self.pay): m.body_mass[b] += z[5 + k]
    mujoco.mj_setConst(m, self.d)

  def reset(self, rng=None, yaw=None):
    m, d = self.m, self.d
    mujoco.mj_resetDataKeyframe(m, d, 0)
    if rng is not None:
      d.qpos[0:2] += rng.uniform(-0.5, 0.5, 2); d.qpos[2] += rng.uniform(0.01, 0.05); yaw = rng.uniform(-3.14, 3.14) if yaw is None else yaw
    if yaw is not None: d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.ctrl[self.act_of_joint] = self.offset
    self.act[:] = 0; mujoco.mj_forward(m, d)

  def obs(self):
    d = self.d
    grav = quat_rot_inv(d.qpos[3:7], np.array([0, 0, -1.0]))
    return np.concatenate((d.sensordata[self.s_lin], d.sensordata[self.s_ang], grav, d.qpos[self.qadr] - self.default, d.qvel[self.vadr], self.act, self.cmd))

  def state(self):
    """The 68 channels the world model predicts: base height, projected gravity, base linear and angular velocity in the base frame, joint positions, joint velocities."""
    d = self.d; q = d.qpos[3:7]
    return np.concatenate((d.qpos[2:3], quat_rot_inv(q, np.array([0, 0, -1.0])), quat_rot_inv(q, d.qvel[0:3]), d.qvel[3:6], d.qpos[self.qadr], d.qvel[self.vadr]))

  def step(self, action):
    m, d = self.m, self.d; self.act[:] = action
    d.ctrl[self.act_of_joint] = self.offset + self.scale * action
    for _ in range(self.decim): mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)   # sensors and kinematics at the new state, as the task does before it builds the observation

  def fallen(self):
    return self.d.qpos[2] < 0.35 or quat_rot_inv(self.d.qpos[3:7], np.array([0, 0, -1.0]))[2] > -0.5


class Policy:
  """Observation normalizer and MLP (ELU), from assets/policy/weights.bin. Same arithmetic as js/policy.js."""
  def __init__(self):
    meta = json.load(open(f"{HERE}/../assets/policy/meta.json")); w = np.fromfile(f"{HERE}/../assets/policy/weights.bin", "<f4").astype(np.float64); n = meta["obs"]
    self.mean, self.std = w[:n], w[n:2 * n]; o = 2 * n; self.layers = []
    for nin, nout in meta["layers"]:
      self.layers.append((w[o:o + nin * nout].reshape(nout, nin), w[o + nin * nout:o + nin * nout + nout])); o += nin * nout + nout

  def __call__(self, obs):
    x = (np.float32(obs).astype(np.float64) - self.mean) / self.std
    for k, (W, b) in enumerate(self.layers):
      x = W @ x + b
      if k < len(self.layers) - 1: x = np.where(x > 0, x, np.expm1(x))
    return np.float32(x).astype(np.float64)


class Commands:
  """Piecewise-constant velocity command, as in training but without the heading mode: vx, vy in [-1, 1] m/s, yaw rate in [-0.5, 0.5] rad/s, 10 % standing, new draw every 3-8 s."""
  def __init__(self, rng, dt=0.02): self.rng, self.dt, self.left = rng, dt, 0.0; self.cmd = np.zeros(3)
  def step(self):
    self.left -= self.dt
    if self.left <= 0:
      r = self.rng; self.left = r.uniform(3, 8)
      self.cmd = np.zeros(3) if r.random() < 0.1 else np.array([r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-0.5, 0.5)]) if r.random() > 0.3 else np.array([r.uniform(-1, 1), 0, r.uniform(-0.5, 0.5)])
    return self.cmd
