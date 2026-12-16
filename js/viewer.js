// three.js view of the MuJoCo scene: the simulated robot (solid) and the world-model prediction (blue, transparent).
import * as THREE from 'three';
import { OrbitControls } from '../vendor/three/OrbitControls.js';

const BLUE = 0x1a73d9;

function checker() {
  const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d');
  g.fillStyle = '#ffffff'; g.fillRect(0, 0, 256, 256); g.fillStyle = '#e9ecef'; g.fillRect(0, 0, 128, 128); g.fillRect(128, 128, 128, 128);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(40, 40); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

export class Viewer {
  constructor(canvas, mj, model) {
    this.mj = mj; this.m = model; this.canvas = canvas;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true }); r.setPixelRatio(Math.min(window.devicePixelRatio, 2)); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
    const sc = this.scene = new THREE.Scene(); sc.background = new THREE.Color(0xf5f6f8); sc.fog = new THREE.Fog(0xf5f6f8, 9, 26);
    const cam = this.camera = new THREE.PerspectiveCamera(38, 1.6, 0.05, 80); cam.up.set(0, 0, 1); cam.position.set(2.6, -2.6, 1.35);
    this.controls = new OrbitControls(cam, canvas); this.controls.target.set(0, 0, 0.75); this.controls.enablePan = false; this.controls.minDistance = 1.5; this.controls.maxDistance = 9; this.controls.maxPolarAngle = Math.PI * 0.495; this.controls.update();
    sc.add(new THREE.HemisphereLight(0xffffff, 0xb9c0c8, 1.15));
    const sun = this.sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 0.5, far: 20 }); sun.shadow.bias = -0.0005; sc.add(sun); sc.add(sun.target);
    this.floorMat = new THREE.MeshStandardMaterial({ map: checker(), roughness: 0.9, metalness: 0 });
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), this.floorMat); this.floor.receiveShadow = true; sc.add(this.floor);
    this.geoms = this._meshGeometries();
    this.real = this._robot(false); this.ghost = this._robot(true); this.ghost.group.visible = false;
    this.payReal = [0, 1].map(() => this._ball(new THREE.MeshStandardMaterial({ color: 0x343a40, roughness: 0.5, metalness: 0.3 }), true));
    this.payGhost = [0, 1].map(() => this._ball(new THREE.MeshBasicMaterial({ color: BLUE, wireframe: true, transparent: true, opacity: 0.8 }), false));
    this.M = new THREE.Matrix4(); this.resize(); new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
  }

  _ball(mat, shadow) { const b = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), mat); b.castShadow = shadow; b.visible = false; this.scene.add(b); return b; }

  _meshGeometries() {
    const m = this.m, out = new Map();
    for (let g = 0; g < m.ngeom; g++) {
      const id = m.geom_dataid[g]; if (m.geom_group[g] !== 2 || id < 0 || out.has(id)) continue;      // group 2 = visual meshes
      const v0 = m.mesh_vertadr[id], nv = m.mesh_vertnum[id], f0 = m.mesh_faceadr[id], nf = m.mesh_facenum[id];
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(m.mesh_vert.subarray(3 * v0, 3 * (v0 + nv))), 3));
      geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(m.mesh_face.subarray(3 * f0, 3 * (f0 + nf))), 1)); geo.computeVertexNormals(); out.set(id, geo);
    }
    return out;
  }

  _robot(ghost) {
    const m = this.m, group = new THREE.Group(), items = [];
    const gm = ghost ? new THREE.MeshStandardMaterial({ color: BLUE, transparent: true, opacity: 0.34, roughness: 0.6, depthWrite: false }) : null;
    for (let g = 0; g < m.ngeom; g++) {
      const id = m.geom_dataid[g]; if (m.geom_group[g] !== 2 || id < 0) continue;
      let mat = gm;
      if (!ghost) {
        const k = m.geom_matid[g], c = k >= 0 ? m.mat_rgba.subarray(4 * k, 4 * k + 4) : m.geom_rgba.subarray(4 * g, 4 * g + 4);
        mat = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace), roughness: 0.45, metalness: 0.35 });
      }
      const mesh = new THREE.Mesh(this.geoms.get(id), mat); mesh.matrixAutoUpdate = false; mesh.castShadow = !ghost; mesh.renderOrder = ghost ? 2 : 1; group.add(mesh); items.push([g, mesh]);
    }
    this.scene.add(group); return { group, items };
  }

  _pose(robot, d) {
    const p = d.geom_xpos, R = d.geom_xmat;
    for (const [g, mesh] of robot.items) {
      const a = 9 * g, b = 3 * g;
      mesh.matrix.set(R[a], R[a + 1], R[a + 2], p[b], R[a + 3], R[a + 4], R[a + 5], p[b + 1], R[a + 6], R[a + 7], R[a + 8], p[b + 2], 0, 0, 0, 1);
    }
  }

  // d: MjData of the simulated robot; dg: MjData holding the predicted pose (or null); pay: {bodies, real:[kg, kg], est:[kg, kg] | null}
  update(d, dg, pay, friction) {
    this._pose(this.real, d); this.ghost.group.visible = !!dg; if (dg) this._pose(this.ghost, dg);
    const rad = (kg) => 0.075 * Math.cbrt(Math.max(kg, 0) / 2);
    pay.bodies.forEach((b, k) => {
      const s = this.payReal[k], r = rad(pay.real[k]); s.visible = r > 0.012; s.scale.setScalar(r); s.position.set(d.xpos[3 * b], d.xpos[3 * b + 1], d.xpos[3 * b + 2] - 0.02);
      const e = this.payGhost[k]; e.visible = !!dg && !!pay.est && rad(pay.est[k]) > 0.012;
      if (e.visible) { e.scale.setScalar(rad(pay.est[k]) * 1.04); e.position.set(dg.xpos[3 * b], dg.xpos[3 * b + 1], dg.xpos[3 * b + 2] - 0.02); }
    });
    // floor colour follows the friction coefficient: pale blue (slippery) to neutral
    const t = Math.min(1, Math.max(0, (friction - 0.3) / 0.9)); this.floorMat.color.setRGB(0.80 + 0.20 * t, 0.90 + 0.10 * t, 1.0);
    // camera follows the pelvis
    const x = d.qpos[0], y = d.qpos[1], tg = this.controls.target, dx = (x - tg.x) * 0.08, dy = (y - tg.y) * 0.08;
    tg.x += dx; tg.y += dy; this.camera.position.x += dx; this.camera.position.y += dy;
    this.floor.position.set(Math.round(x / 4) * 4, Math.round(y / 4) * 4, 0);
    this.sun.position.set(tg.x + 2.5, tg.y - 1.5, 6); this.sun.target.position.set(tg.x, tg.y, 0);
    this.controls.update(); this.renderer.render(this.scene, this.camera);
  }

  resize() {
    const w = this.canvas.parentElement.clientWidth, h = this.canvas.parentElement.clientHeight; if (!w || !h) return;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }
}
