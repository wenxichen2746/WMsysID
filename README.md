# WMsysID project page

Static site (no build step, no server code) with an interactive demo of world-model-based system identification:
a Unitree G1 walks in MuJoCo compiled to WebAssembly, the visitor sets its dynamics ζ, and gradient descent through a
learned world model recovers ζ from the last seconds of recorded states and actions. Everything runs in the browser.

## View it locally

```
cd project_webpage
python3 -m http.server 8765
```

Open <http://localhost:8765/>. The page must be served over HTTP (opening `index.html` from disk does not work, because
browsers block module and WebAssembly loading from `file://`). `test.html` is the self-test.

## Publish on GitHub Pages

Push this folder as the root of a repository and enable Pages for the branch (Settings → Pages → "Deploy from a branch",
folder `/`). `.nojekyll` is present so that every file is served as is. The site needs no special HTTP headers: the
single-threaded MuJoCo build is used. Total size about 28 MB.

## Layout

```
index.html, css/site.css      the page
test.html                     self-test: gradient against PyTorch autograd, walking loop against the Python reference
js/sim.js                     the walking loop on MuJoCo WebAssembly (port of tools/g1env.py)
js/policy.js                  walking policy (MLP), plain JavaScript
js/wm.js                      world model, loss, hand-written reverse-mode gradient, Adam on ζ
js/worker.js                  computes loss and gradient for a share of the windows; up to four run in parallel
js/page.js                    clips play while on screen, sections fade in
js/viewer.js                  three.js view: simulated robot and world-model prediction
js/main.js                    demo logic and controls
assets/model/                 G1 scene (MJCF) with simplified visual meshes
assets/policy/, assets/wm/    weights (raw float32) and their JSON headers
assets/video/                 clips of the project video (G1 in simulation only), re-encoded for the web, with poster frames
assets/config.json            joint order, action scale and offsets, parameter ranges
assets/test/                  reference data of the self-test
vendor/                       MuJoCo WebAssembly 3.11.0, three.js
tools/                        how the assets were produced (Python)
```

## The demo, precisely

- **Simulator.** MuJoCo 3.11.0, time step 5 ms, 4 physics steps per policy step (50 Hz), position actuators. The same MJCF is
  loaded by the Python reference (`tools/g1env.py`, MuJoCo 3.11.0) and by the page.
- **Policy.** The G1 flat-terrain velocity policy of the paper's G1 experiments (mjlab task "Velocity-Flat-Unitree-G1"), exported
  as plain weights. Two differences from the paper's G1 rollouts: the page and its training data add no noise to the policy
  observation, and commands are direct velocity commands (no heading mode).
- **ζ (6 parameters).** Floor friction of the feet 0.3–1.2; mass added to the torso −1…5 kg; torso COM offset ±4 cm in x and y;
  payload 0–2 kg at each wrist. The vertical COM offset is not identified on the page: it stays at the nominal value in the
  simulator and is not an input of the world model (requested 2026-12-15; it was the least accurate entry, 0.117 of its range).
- **World model.** `s' = s + d_sd · MLP(norm(s), norm(a), box(ζ))`, 3 hidden layers of 512 units, SiLU; 68 state channels
  (base height, projected gravity, base linear and angular velocity, 29 joint positions, 29 joint velocities). Trained with the
  WMsysID code unchanged (`wmsysid.core.train_wm`, 30 epochs) on 7,680 robots × 500 steps collected with
  `tools/collect.py --params 0,1,2,3,5,6`.
- **Identification.** As `wmsysid.core.fit_gd`: 32 windows of 8 steps, loss on the measured channels (gravity, angular velocity,
  joint positions and velocities) in units of the one-step change, saturated at 200; ζ = lo + (hi − lo)·sigmoid(u), Adam on u,
  step size 0.1, start at mid-range. The windows are split over up to four workers; the Adam step is taken on the main thread.
- **Held-out accuracy** (512 robots not used for training, Python, same settings): normalized RMS error 0.027 over the six
  parameters after 300 steps, 0.038 after 60 steps; a mid-range answer gives 0.289. Per parameter after 300 steps: friction 0.060,
  torso mass 0.024, COM x 0.009, y 0.012, payloads 0.005 and 0.006. In the page (headless Chrome, three random robots, 200 steps):
  friction up to 0.09, torso mass up to 0.08, the others below 0.02; about 120–180 ms per step with four workers.
- **Blue robot.** The world model's open-loop prediction from the robot's state, restarted every 0.5–2 s. Base position and
  heading are integrated from the predicted base velocities; roll and pitch come from the predicted gravity direction.

Limits: the target is the simulator the world model was trained on, so there is no sim-to-real gap on this page; six
parameters only; the walking policy is the only motion.

## Checks

| Check | Result |
|---|---|
| `tools/check_parity.py`: Python reference against a trace from the study's simulator (MuJoCo-Warp, mjlab) | state function 3e-7, control map 9e-8, policy on the recorded observation 7e-7, one-step joint and base position: median 2e-6, max 4e-4 |
| same script: policy observation | recorded minus recomputed observation is the task's uniform observation noise: inside the bound of every term, zero mean, standard deviation 0.99–1.00 of bound/√3; action and command terms equal |
| `tools/make_web_model.py`: simplified visual meshes against full meshes | physics fields identical; 400-step trajectory identical |
| `test.html`: page gradient against PyTorch autograd | relative error 2e-7 |
| `test.html`: page walking loop against the Python reference | 3e-7 over 2 s |
| page, driven in headless Chrome | 100 steps from a 10 s recording: mean error 3–5 % of range on the robots tried; prediction gap after 1 s on a robot far from mid-range: 19 cm base / 5.6° joints with the mid-range guess, 7 cm / 2.8° with the true ζ; online mode followed a payload moved from one hand to the other |

## Rebuilding the assets

The export from mjlab (`tools/export/`: scene XML, policy ONNX, constants, trace) was made once on the training machine with
`tools/export_from_mjlab.py` (needs mjlab 1.6, the WMsysID repository and the policy checkpoint) and is kept here. From it:

```
uv run --with mujoco==3.11.0 --with numpy --with trimesh --with fast-simplification python tools/make_web_model.py   # needs tools/export/meshes_full
uv run --with onnx --with numpy python tools/export_policy.py
uv run --with mujoco==3.11.0 --with numpy python tools/check_parity.py
uv run --with mujoco==3.11.0 --with numpy python tools/collect.py --n 8192 --steps 500 --params 0,1,2,3,5,6 --out data/g1_web6.npz
python tools/train_wm.py data/g1_web6.npz --width 512 --out data/wm6_512.pt      # needs torch and the wmsysid package (WMSYSID_REPO=<path>)
python tools/export_wm.py data/wm6_512.pt data/g1_web6.npz assets/wm             # then move testvector.json to assets/test/wm_testvector.json
uv run --with mujoco==3.11.0 --with numpy python tools/make_reference.py
```

Third-party components and licences: `NOTICE.md`.

Not checked: rendering on a real GPU (tests used software rendering), browsers other than Chrome, phones.
Before publishing: choose a licence for this repository and confirm the licence of the G1 model files (`NOTICE.md`).

## Page content (2026-12-15)

Sections: hero (authors linked to their pages, internship note), world model (clip `motions`), domain randomization parameter ζ in context (`worldmodel`),
identification (`drift`, `fit`, the one equation), speed (`race`, `scaling`), interactive demo, uncertainty (`curvature`, `scatter`,
`coupling`), paper. The clips are the simulation shots of the project video (`../video/clips`: clip1, 2, 3a, 3b, 4a, 4b, 9a, 9b, 9c),
re-encoded without audio; the hardware shots are not used. Numbers quoted in the section texts are the ones shown in the clips.
The earlier 7-parameter, 256-unit numbers in the "Checks" table (page driven in headless Chrome) predate the 6-parameter model.

Demo: gradient descent starts by itself when the demo is on screen and estimation is always online (runs until Stop, pauses off screen, new windows from the live recording every 8 steps; the recording is a moving window of 5, 10 (default) or 20 s; no step-count, one-step or online option since 2026-12-16); the random walking command stands still in 2 % of the draws (10 % in the training data) and never commands less than 0.3 m/s, both inside the trained command range.
