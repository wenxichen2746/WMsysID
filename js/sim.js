// The G1 walking loop on MuJoCo (WebAssembly). Line-by-line port of tools/g1env.py: 200 Hz physics, 50 Hz policy, position actuators.
import loadMujoco from '../vendor/mujoco/mujoco.js';

export const ZNAMES = ['friction', 'base_mass', 'base_com_x', 'base_com_y', 'base_com_z', 'payload_left', 'payload_right'];
export const NOMINAL = [1.0, 0, 0, 0, 0, 0, 0];

// rotate world vector v into the frame of unit quaternion q = (w, x, y, z)
export function quatRotInv(q, v) {
  const w = q[0], ux = q[1], uy = q[2], uz = q[3];
  const cx = uy * v[2] - uz * v[1], cy = uz * v[0] - ux * v[2], cz = ux * v[1] - uy * v[0];       // u x v
  const dx = uy * cz - uz * cy, dy = uz * cx - ux * cz, dz = ux * cy - uy * cx;                   // u x (u x v)
  return [v[0] - 2 * w * cx + 2 * dx, v[1] - 2 * w * cy + 2 * dy, v[2] - 2 * w * cz + 2 * dz];
}
export function quatRot(q, v) { return quatRotInv([q[0], -q[1], -q[2], -q[3]], v); }

let mjPromise = null;
export async function loadScene(dir = 'assets/model') {
  mjPromise ??= loadMujoco(); const mj = await mjPromise;
  if (!mj.FS.analyzePath('/model').exists) {
    mj.FS.mkdir('/model');
    const files = await fetch(`${dir}/files.json`).then((r) => r.json());
    await Promise.all(files.map(async (f) => mj.FS.writeFile('/model/' + f, new Uint8Array(await fetch(`${dir}/${f}`).then((r) => r.arrayBuffer())))));
    mj.FS.writeFile('/model/g1_scene.xml', await fetch(`${dir}/g1_scene.xml`).then((r) => r.text()));
  }
  return { mj, model: mj.MjModel.from_xml_path('/model/g1_scene.xml') };
}

export class G1Env {
  constructor(mj, model, cfg) {
    this.mj = mj; const m = this.m = model; this.d = new mj.MjData(m); this.cfg = cfg;
    const O = mj.mjtObj, id = (t, n) => { const i = mj.mj_name2id(m, t.value, n); if (i < 0) throw new Error('no ' + n); return i; };
    const jn = cfg.joint_names; this.nj = jn.length;
    this.qadr = jn.map((n) => m.jnt_qposadr[id(O.mjOBJ_JOINT, 'robot/' + n)]); this.vadr = jn.map((n) => m.jnt_dofadr[id(O.mjOBJ_JOINT, 'robot/' + n)]);
    this.actOfJoint = jn.map((n) => cfg.actuator_joint.indexOf('robot/' + n));
    this.scale = cfg.action_scale; this.offset = cfg.action_offset; this.default = cfg.default_joint_pos;
    this.sLin = cfg.sensors['robot/imu_lin_vel'][0]; this.sAng = cfg.sensors['robot/imu_ang_vel'][0];
    this.foot = cfg.foot_geoms.map((n) => id(O.mjOBJ_GEOM, n)); this.base = id(O.mjOBJ_BODY, cfg.base_body); this.pay = cfg.payload_bodies.map((n) => id(O.mjOBJ_BODY, n));
    this.mass0 = Float64Array.from(m.body_mass); this.ipos0 = Float64Array.from(m.body_ipos); this.fric0 = Float64Array.from(m.geom_friction);
    this.decim = cfg.decimation; this.act = new Float64Array(this.nj); this.cmd = [0, 0, 0]; this.zeta = NOMINAL.slice();
  }

  // zeta = floor friction of the foot geoms, mass added to the torso (kg), torso COM offset x y z (m), mass added at the left and right wrist (kg)
  setZeta(z) {
    const m = this.m; this.zeta = Array.from(z);
    m.geom_friction.set(this.fric0); for (const g of this.foot) m.geom_friction[3 * g] = z[0];
    m.body_mass.set(this.mass0); m.body_ipos.set(this.ipos0);
    m.body_mass[this.base] += z[1]; for (let k = 0; k < 3; k++) m.body_ipos[3 * this.base + k] += z[2 + k];
    this.pay.forEach((b, k) => { m.body_mass[b] += z[5 + k]; });
    this.mj.mj_setConst(m, this.d);
  }

  reset(yaw = null, xy = null) {
    const { mj, m, d } = this; mj.mj_resetDataKeyframe(m, d, 0);
    if (xy) { d.qpos[0] += xy[0]; d.qpos[1] += xy[1]; }
    if (yaw !== null) { d.qpos[3] = Math.cos(yaw / 2); d.qpos[4] = 0; d.qpos[5] = 0; d.qpos[6] = Math.sin(yaw / 2); }
    this.actOfJoint.forEach((a, j) => { d.ctrl[a] = this.offset[j]; });
    this.act.fill(0); mj.mj_forward(m, d);
  }

  quat() { const q = this.d.qpos; return [q[3], q[4], q[5], q[6]]; }

  obs() {
    const d = this.d, s = d.sensordata, o = new Float64Array(99), g = quatRotInv(this.quat(), [0, 0, -1]);
    for (let k = 0; k < 3; k++) { o[k] = s[this.sLin + k]; o[3 + k] = s[this.sAng + k]; o[6 + k] = g[k]; o[96 + k] = this.cmd[k]; }
    for (let j = 0; j < this.nj; j++) { o[9 + j] = d.qpos[this.qadr[j]] - this.default[j]; o[38 + j] = d.qvel[this.vadr[j]]; o[67 + j] = this.act[j]; }
    return o;
  }

  // the 68 channels the world model predicts: base height, projected gravity, base linear and angular velocity (base frame), joint positions, joint velocities
  state() {
    const d = this.d, q = this.quat(), s = new Float32Array(68), g = quatRotInv(q, [0, 0, -1]), v = quatRotInv(q, [d.qvel[0], d.qvel[1], d.qvel[2]]);
    s[0] = d.qpos[2]; for (let k = 0; k < 3; k++) { s[1 + k] = g[k]; s[4 + k] = v[k]; s[7 + k] = d.qvel[3 + k]; }
    for (let j = 0; j < this.nj; j++) { s[10 + j] = d.qpos[this.qadr[j]]; s[39 + j] = d.qvel[this.vadr[j]]; }
    return s;
  }

  step(action) {
    const { mj, m, d } = this; this.act.set(action);
    this.actOfJoint.forEach((a, j) => { d.ctrl[a] = this.offset[j] + this.scale[j] * action[j]; });
    for (let i = 0; i < this.decim; i++) mj.mj_step(m, d);
    mj.mj_forward(m, d);
  }

  fallen() { return this.d.qpos[2] < 0.35 || quatRotInv(this.quat(), [0, 0, -1])[2] > -0.5; }
}
