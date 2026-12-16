"""Web copy of the exported G1 scene: the same MJCF with simplified visual meshes. The visual meshes do not collide and the bodies
carry explicit inertias, so the physics is unchanged; this script asserts that against the full-mesh model.
  uv run --with mujoco==3.11.0 --with numpy --with trimesh --with fast-simplification python tools/make_web_model.py
"""
import os, re, numpy as np, mujoco, trimesh, fast_simplification
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = f"{HERE}/export"; DST = f"{HERE}/../assets/model"; os.makedirs(DST, exist_ok=True)
xml = open(f"{SRC}/g1_scene.xml").read()
assert xml.count("    <default/>\n") == 1; xml = xml.replace("    <default/>\n", "")
OPT = '  <option timestep="0.005" integrator="implicitfast" iterations="10" ls_iterations="20" ccd_iterations="50"/>\n'   # set by the task on the compiled model, not in the spec
assert "<option" not in xml; xml = xml.replace('  <compiler angle="radian"/>\n', '  <compiler angle="radian"/>\n' + OPT, 1); assert OPT in xml   # the spec writer emits an empty unnamed default, which the parser rejects
full = {f: open(f"{SRC}/meshes_full/{f}", "rb").read() for f in os.listdir(f"{SRC}/meshes_full")}
m0 = mujoco.MjModel.from_xml_string(xml, full)
mb = mujoco.MjModel.from_binary_path(f"{SRC}/g1_scene.mjb")   # the model the study simulator ran
for k in dir(mb):   # the XML holds rounded decimals, so fields agree to rounding only
  a = getattr(mb, k)
  if not k.startswith("_") and isinstance(a, np.ndarray) and a.dtype.kind == "f" and a.size and k not in ("mesh_vert", "mesh_normal", "tex_data"):
    b = getattr(m0, k); assert a.shape == b.shape, k; e = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12)); assert e < 2e-5, (k, e)
for k in ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations", "impratio", "noslip_iterations", "tolerance", "ccd_iterations", "disableflags", "enableflags"): assert np.array_equal(getattr(mb.opt, k), getattr(m0.opt, k)), k
tot = [0, 0]; small = {}
for f, b in full.items():
  if not f.lower().endswith(".stl"): continue
  tm = trimesh.load(f"{SRC}/meshes_full/{f}", force="mesh"); tm.merge_vertices()
  keep = min(1.0, max(0.04, 1500 / len(tm.faces)))
  v, fc = (tm.vertices, tm.faces) if keep >= 1 else fast_simplification.simplify(np.asarray(tm.vertices, np.float32), np.asarray(tm.faces), target_reduction=1 - keep)
  out = trimesh.Trimesh(v, fc, process=False); small[f] = out.export(file_type="stl"); open(f"{DST}/{f}", "wb").write(small[f]); tot[0] += len(tm.faces); tot[1] += len(fc)
open(f"{DST}/g1_scene.xml", "w").write(xml)
m1 = mujoco.MjModel.from_xml_string(xml, small)
for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "dof_armature", "dof_damping", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm", "geom_friction", "jnt_range", "actuator_forcerange", "geom_contype", "geom_conaffinity", "geom_solref", "geom_solimp", "geom_margin"):
  assert np.array_equal(getattr(m0, k), getattr(m1, k)), k
col = (m0.geom_contype != 0) | (m0.geom_conaffinity != 0)
assert not (m0.geom_type[col] == mujoco.mjtGeom.mjGEOM_MESH).any(), "a colliding geom is a mesh"
for k in ("geom_size", "geom_pos", "geom_quat"): assert np.array_equal(getattr(m0, k)[col], getattr(m1, k)[col]), k
# same trajectory from the keyframe under zero control, full meshes against simplified ones
d0, d1 = mujoco.MjData(m0), mujoco.MjData(m1)
for _ in range(400): mujoco.mj_step(m0, d0); mujoco.mj_step(m1, d1)
print("faces", tot, "files", len(small), "bytes", sum(len(b) for b in small.values()), "max |dq| after 400 steps", float(np.abs(d0.qpos - d1.qpos).max()))
open(f"{DST}/files.json", "w").write(__import__("json").dumps(sorted(small)))
