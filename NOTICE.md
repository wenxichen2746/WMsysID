# Third-party components

| Component | Where | Licence |
|---|---|---|
| MuJoCo WebAssembly bindings 3.11.0 (`@mujoco/mujoco`), Google DeepMind | `vendor/mujoco/` | Apache-2.0 |
| three.js r170 and its OrbitControls | `vendor/three/` | MIT (`vendor/three/LICENSE`) |
| Unitree G1 model (MJCF and meshes), as shipped in the asset zoo of mjlab; visual meshes simplified by `tools/make_web_model.py` | `assets/model/` | mjlab is Apache-2.0; the G1 description originates from Unitree Robotics (BSD-3-Clause). Confirm before publishing. |
| Walking policy | `assets/policy/` | trained by the authors with mjlab's task "Velocity-Flat-Unitree-G1" |
| World model | `assets/wm/` | trained by the authors (see README) |
