import * as THREE from './vendor/three/three.module.js';
import { OrbitControls } from './vendor/three/examples/jsm/controls/OrbitControls.js';

const root = document.getElementById('sim3d');
const controlsHost = document.getElementById('controls');
const pauseBtn = document.getElementById('pauseBtn');
const resetBtn = document.getElementById('resetBtn');
const randomBtn = document.getElementById('randomBtn');
const presetFigure8 = document.getElementById('presetFigure8');
const presetBinary = document.getElementById('presetBinary');
const presetChaos = document.getElementById('presetChaos');

const params = {
  G: 1.0,
  dt: 0.004,
  simSpeed: 2.0,
  softening: 0.12,
  trailLength: 700,
  showTrails: true,
  showVectors: false,
  showGrid: true,
  showAxes: false,
  starScale: 0.22,
  emissive: 1.35,
  autoRotate: 0.0,
  camDistance: 19,
  camTilt: 52,
  camYaw: 35,
};

const controlDefs = [
  ['G', 'Gravity G', 0.2, 3.0, 0.01],
  ['dt', 'Time Step', 0.001, 0.02, 0.001],
  ['simSpeed', 'Sim Speed', 0.2, 12, 0.1],
  ['softening', 'Softening', 0.02, 0.6, 0.01],
  ['trailLength', 'Trail Length', 100, 2000, 10],
  ['starScale', 'Star Radius', 0.08, 0.65, 0.01],
  ['emissive', 'Glow Power', 0.3, 3.0, 0.01],
  ['camDistance', 'Camera Distance', 8, 40, 0.1],
  ['camTilt', 'Camera Tilt', 15, 88, 1],
  ['camYaw', 'Camera Yaw', -180, 180, 1],
  ['autoRotate', 'Auto Orbit', -1.5, 1.5, 0.01],
];

const boolDefs = [
  ['showTrails', 'Show Trails'],
  ['showVectors', 'Show Velocity Vectors'],
  ['showGrid', 'Show Grid'],
  ['showAxes', 'Show Axes'],
];

function buildControls() {
  controlDefs.forEach(([key, label, min, max, step]) => {
    const wrap = document.createElement('div');
    wrap.className = 'control';
    const lab = document.createElement('label');
    const value = document.createElement('span');
    value.id = `${key}Val`;
    lab.textContent = label;
    lab.appendChild(value);
    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(params[key]);
    input.id = key;
    wrap.appendChild(lab);
    wrap.appendChild(input);
    controlsHost.appendChild(wrap);
  });

  boolDefs.forEach(([key, label]) => {
    const wrap = document.createElement('div');
    wrap.className = 'control';
    const lab = document.createElement('label');
    lab.textContent = label;
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = !!params[key];
    input.id = key;
    lab.appendChild(input);
    wrap.appendChild(lab);
    controlsHost.appendChild(wrap);
  });
}
buildControls();

const inputs = {};
[...controlDefs.map(d => d[0]), ...boolDefs.map(d => d[0])].forEach((id) => {
  inputs[id] = document.getElementById(id);
});

function syncLabels() {
  controlDefs.forEach(([key]) => {
    const v = +inputs[key].value;
    params[key] = v;
    const place = document.getElementById(`${key}Val`);
    place.textContent = key === 'trailLength' ? `${Math.round(v)}` : `${v.toFixed(2)}`;
  });
  boolDefs.forEach(([key]) => {
    params[key] = !!inputs[key].checked;
  });
}
Object.values(inputs).forEach((el) => el.addEventListener('input', syncLabels));
syncLabels();

const scene = new THREE.Scene();
scene.background = new THREE.Color('#060b14');
scene.fog = new THREE.Fog('#060b14', 25, 90);

const camera = new THREE.PerspectiveCamera(52, root.clientWidth / root.clientHeight, 0.1, 200);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(root.clientWidth, root.clientHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;
root.appendChild(renderer.domElement);

const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
orbit.enablePan = false;
orbit.target.set(0, 0, 0);

scene.add(new THREE.HemisphereLight('#93bfff', '#141d2d', 0.42));
const sunLight = new THREE.PointLight('#ffffff', 1.1, 160);
sunLight.position.set(0, 0, 0);
scene.add(sunLight);

const grid = new THREE.GridHelper(60, 60, '#334f7c', '#203552');
grid.position.y = -10;
scene.add(grid);
const axes = new THREE.AxesHelper(8);
scene.add(axes);

function star(color, radius = 0.22) {
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 26, 22),
    new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: params.emissive,
      roughness: 0.25,
      metalness: 0.05,
    })
  );
  const glow = new THREE.PointLight(color, 1.8, 50);
  mesh.add(glow);
  scene.add(mesh);
  return mesh;
}

function trail(color) {
  const max = 2200;
  const geom = new THREE.BufferGeometry();
  const data = new Float32Array(max * 3);
  geom.setAttribute('position', new THREE.BufferAttribute(data, 3));
  geom.setDrawRange(0, 2);
  const line = new THREE.Line(
    geom,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 })
  );
  scene.add(line);
  return { line, data, geom, max, idx: 0, filled: 0 };
}

function vector(color) {
  const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.65 });
  const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const ln = new THREE.Line(geo, mat);
  scene.add(ln);
  return ln;
}

const stars = [
  { mass: 1.0, mesh: star('#ffb347'), trail: trail('#ffb347'), vec: vector('#ffd9a1') },
  { mass: 1.0, mesh: star('#87ceff'), trail: trail('#87ceff'), vec: vector('#bfe7ff') },
  { mass: 1.0, mesh: star('#ff8be0'), trail: trail('#ff8be0'), vec: vector('#ffc8f0') },
];

const sim = {
  paused: false,
  time: 0,
  pos: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()],
  vel: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()],
};

function setFigure8() {
  // Classic equal-mass figure-8 (scaled)
  const s = 6;
  sim.pos[0].set(0.97000436 * s, -0.24308753 * s, 0);
  sim.pos[1].set(-0.97000436 * s, 0.24308753 * s, 0);
  sim.pos[2].set(0, 0, 0);

  sim.vel[0].set(0.4662036850, 0.4323657300, 0).multiplyScalar(0.95);
  sim.vel[1].set(0.4662036850, 0.4323657300, 0).multiplyScalar(0.95);
  sim.vel[2].set(-0.93240737, -0.86473146, 0).multiplyScalar(0.95);

  stars.forEach((sObj) => (sObj.mass = 1.0));
  clearTrails();
}

function setBinaryPlusOne() {
  const s = 5.8;
  sim.pos[0].set(-s, 0, 0);
  sim.pos[1].set(s, 0, 0);
  sim.pos[2].set(0, 10.5, 0);

  sim.vel[0].set(0, -0.67, 0.18);
  sim.vel[1].set(0, 0.67, -0.18);
  sim.vel[2].set(-1.0, 0, 0.0);

  stars[0].mass = 1.2;
  stars[1].mass = 1.2;
  stars[2].mass = 0.5;
  clearTrails();
}

function setChaotic() {
  sim.pos[0].set(-7, -2, 1);
  sim.pos[1].set(5, 1, -1.2);
  sim.pos[2].set(2.2, 6, 0.7);

  sim.vel[0].set(0.5, -0.25, 0.15);
  sim.vel[1].set(-0.45, 0.38, -0.18);
  sim.vel[2].set(-0.1, -0.2, 0.05);

  stars[0].mass = 1.1;
  stars[1].mass = 0.95;
  stars[2].mass = 0.85;
  clearTrails();
}

function clearTrails() {
  stars.forEach((s) => {
    s.trail.idx = 0;
    s.trail.filled = 0;
    s.trail.data.fill(0);
    s.trail.geom.setDrawRange(0, 2);
    s.trail.geom.attributes.position.needsUpdate = true;
  });
}

function accelerationFor(i) {
  const a = new THREE.Vector3();
  const pi = sim.pos[i];
  for (let j = 0; j < 3; j++) {
    if (j === i) continue;
    const d = new THREE.Vector3().subVectors(sim.pos[j], pi);
    const r2 = d.lengthSq() + params.softening * params.softening;
    const invR3 = 1 / Math.pow(r2, 1.5);
    a.addScaledVector(d, params.G * stars[j].mass * invR3);
  }
  return a;
}

function integrate(dt) {
  // Leapfrog-like step for stability
  const a0 = [accelerationFor(0), accelerationFor(1), accelerationFor(2)];
  for (let i = 0; i < 3; i++) sim.vel[i].addScaledVector(a0[i], 0.5 * dt);
  for (let i = 0; i < 3; i++) sim.pos[i].addScaledVector(sim.vel[i], dt);
  const a1 = [accelerationFor(0), accelerationFor(1), accelerationFor(2)];
  for (let i = 0; i < 3; i++) sim.vel[i].addScaledVector(a1[i], 0.5 * dt);
}

function updateTrail(starObj, p) {
  const t = starObj.trail;
  const i = t.idx % t.max;
  t.data[i * 3] = p.x;
  t.data[i * 3 + 1] = p.y;
  t.data[i * 3 + 2] = p.z;
  t.idx += 1;
  t.filled = Math.min(t.filled + 1, t.max);

  const use = Math.min(t.filled, Math.floor(params.trailLength));
  const start = Math.max(0, t.filled - use);
  for (let k = 0; k < use; k++) {
    const src = ((start + k) % t.max) * 3;
    t.data[k * 3] = t.data[src];
    t.data[k * 3 + 1] = t.data[src + 1];
    t.data[k * 3 + 2] = t.data[src + 2];
  }
  t.geom.setDrawRange(0, Math.max(2, use));
  t.geom.attributes.position.needsUpdate = true;
}

function updateVisuals() {
  stars.forEach((sObj, i) => {
    const p = sim.pos[i];
    sObj.mesh.position.copy(p);
    sObj.mesh.scale.setScalar(params.starScale);
    sObj.mesh.material.emissiveIntensity = params.emissive;

    sObj.trail.line.visible = params.showTrails;
    if (params.showTrails) updateTrail(sObj, p);

    const vEnd = new THREE.Vector3().copy(p).addScaledVector(sim.vel[i], 2.2);
    sObj.vec.geometry.setFromPoints([p, vEnd]);
    sObj.vec.visible = params.showVectors;
  });

  grid.visible = params.showGrid;
  axes.visible = params.showAxes;
}

function updateCamera(dtRender) {
  params.camYaw += params.autoRotate * dtRender * 30;
  const yaw = THREE.MathUtils.degToRad(params.camYaw);
  const tilt = THREE.MathUtils.degToRad(params.camTilt);
  const dist = params.camDistance;

  const h = Math.cos(tilt) * dist;
  camera.position.set(Math.cos(yaw) * h, Math.sin(tilt) * dist, Math.sin(yaw) * h);
  orbit.update();
}

let last = performance.now();
function animate(now) {
  const dtRender = Math.min(0.05, (now - last) / 1000);
  last = now;

  syncLabels();

  if (!sim.paused) {
    const steps = Math.max(1, Math.floor(params.simSpeed));
    const scaledDt = params.dt * (params.simSpeed / steps);
    for (let i = 0; i < steps; i++) integrate(scaledDt);
    sim.time += params.dt * params.simSpeed;
  }

  updateVisuals();
  updateCamera(dtRender);
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

function resetDefaults() {
  Object.assign(params, {
    G: 1.0,
    dt: 0.004,
    simSpeed: 2.0,
    softening: 0.12,
    trailLength: 700,
    showTrails: true,
    showVectors: false,
    showGrid: true,
    showAxes: false,
    starScale: 0.22,
    emissive: 1.35,
    autoRotate: 0.0,
    camDistance: 19,
    camTilt: 52,
    camYaw: 35,
  });
  for (const [k] of controlDefs) inputs[k].value = String(params[k]);
  for (const [k] of boolDefs) inputs[k].checked = !!params[k];
  sim.time = 0;
  sim.paused = false;
  pauseBtn.textContent = 'Pause';
  setFigure8();
  syncLabels();
}

pauseBtn.addEventListener('click', () => {
  sim.paused = !sim.paused;
  pauseBtn.textContent = sim.paused ? 'Resume' : 'Pause';
});

resetBtn.addEventListener('click', resetDefaults);

randomBtn.addEventListener('click', () => {
  sim.pos.forEach((p) => p.set((Math.random() - 0.5) * 16, (Math.random() - 0.5) * 16, (Math.random() - 0.5) * 6));
  sim.vel.forEach((v) => v.set((Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 0.8));
  stars.forEach((s) => (s.mass = 0.6 + Math.random() * 1.4));
  clearTrails();
});

presetFigure8.addEventListener('click', setFigure8);
presetBinary.addEventListener('click', setBinaryPlusOne);
presetChaos.addEventListener('click', setChaotic);

window.addEventListener('resize', () => {
  camera.aspect = root.clientWidth / root.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(root.clientWidth, root.clientHeight);
});

resetDefaults();
requestAnimationFrame(animate);
