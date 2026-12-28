// COFFWE digital twin — the virtual estate in 3D (Three.js) with a hierarchical navigator.
// World coordinates from the server: x east, y north (metres), z elevation (m a.s.l.).
// Three.js: X = x, Y = z - Z0 (up), Z = -y.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import * as models from "./models.js?v=m5-3";

const $ = (id) => document.getElementById(id);
const Z0 = 1200;
const v3 = (x, y, z) => new THREE.Vector3(x, z - Z0, -y);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const hash = (i) => { const s = Math.sin(i * 12.9898 + 78.233) * 43758.5453; return s - Math.floor(s); };

let W = null; // world: blocks, boundary, terrain …
let E = null; // entities, column-wise
let state = null; // live twin state (server-sent events)
const PARAMS = new URLSearchParams(location.search);

// --- scene -------------------------------------------------------------------------------

const canvas = $("scene");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
const sky = new THREE.Color(0xc4d9e6);
scene.background = sky;
scene.fog = new THREE.Fog(sky, 900, 2800);
const camera = new THREE.PerspectiveCamera(50, 1, 0.3, 7000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.48;
controls.minDistance = 2;
controls.maxDistance = 2600;
const hemi = new THREE.HemisphereLight(0xf0f7ff, 0x445536, 1.15);
scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff6e0, 1.5);
sun.position.set(-400, 600, 250);
scene.add(sun);

function resize() {
  const el = canvas.parentElement;
  renderer.setSize(el.clientWidth, el.clientHeight, false);
  camera.aspect = el.clientWidth / el.clientHeight;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

// --- weather you can see: sun, sky, clouds, rain, wind (from the twin's sensors) -------------

// Trees sway: the vertex shader pushes each vertex sideways in proportion to its height,
// with the wind speed and a phase that differs from tree to tree.
const windU = { uTime: { value: 0 }, uWind: { value: 0.3 } };
const SWAY = models.SOLID.clone();
SWAY.onBeforeCompile = (shader) => {
  shader.uniforms.uTime = windU.uTime;
  shader.uniforms.uWind = windU.uWind;
  shader.vertexShader = "uniform float uTime;\nuniform float uWind;\n" + shader.vertexShader.replace(
    "#include <begin_vertex>",
    `#include <begin_vertex>
    #ifdef USE_INSTANCING
      float h = max(position.y, 0.0);
      float ph = instanceMatrix[3][0] * 0.13 + instanceMatrix[3][2] * 0.07;
      float gust = 0.6 + 0.4 * sin(uTime * 0.31 + ph * 0.5);
      transformed.x += sin(uTime * 1.7 + ph) * uWind * gust * h * 0.012;
      transformed.z += cos(uTime * 1.3 + ph) * uWind * gust * h * 0.008;
    #endif`);
};

const LAT = 13.38 * Math.PI / 180, LON = 75.78;
const SKY = { night: new THREE.Color(0x0b1730), dawn: new THREE.Color(0xf0a868), day: new THREE.Color(0xc4d9e6), grey: new THREE.Color(0x98a3ab) };
const wx = { simMs: null, wallMs: 0, speed: 1, running: false, cloud: 0.3, rain: 0, wind: 1.5 };
window.coffweWeather = wx; // for screenshots and curious people in the browser console
window.coffweSelect = (key) => select(E.key.indexOf(key));
window.coffweFly = (x, y, dist = 60) => flyTo(v3(x, y, heightAt(x, y)), dist, 0.45);
window.coffweArea = (code) => flyToArea(code);

function sunPosition(ms) {
  // IST date-time -> solar elevation and azimuth at the estate (degrees -> radians)
  const t = new Date(ms);
  const start = Date.UTC(t.getUTCFullYear(), 0, 0);
  const n = Math.floor((ms - start) / 86400000);
  const decl = 23.44 * Math.PI / 180 * Math.sin(2 * Math.PI * (284 + n) / 365);
  const istHours = ((ms / 3600000) + 5.5) % 24;
  const solar = istHours + (LON - 82.5) * 4 / 60; // IST is set for 82.5 E
  const hAngle = (solar - 12) * 15 * Math.PI / 180;
  const sinE = Math.sin(LAT) * Math.sin(decl) + Math.cos(LAT) * Math.cos(decl) * Math.cos(hAngle);
  const elev = Math.asin(sinE);
  let cosA = (Math.sin(decl) - sinE * Math.sin(LAT)) / (Math.cos(elev) * Math.cos(LAT));
  let az = Math.acos(Math.max(-1, Math.min(1, cosA)));
  if (hAngle > 0) az = 2 * Math.PI - az;
  return { elev, az };
}

function estateMs() {
  if (wx.simMs === null) return Date.now();
  return wx.simMs + (wx.running ? (performance.now() - wx.wallMs) * wx.speed : 0);
}

const sunDisc = new THREE.Mesh(new THREE.SphereGeometry(40, 16, 12), new THREE.MeshBasicMaterial({ color: 0xfff2c0, fog: false }));
scene.add(sunDisc);

// clouds: a few big soft slabs drifting over the estate
const clouds = new THREE.Group();
for (let i = 0; i < 14; i++) {
  const c = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true, opacity: 0.0, depthWrite: false }));
  c.scale.set(90 + 60 * hash(i), 14 + 8 * hash(i + 3), 60 + 40 * hash(i + 7));
  c.position.set((hash(i + 11) - 0.5) * 1600, 260 + 40 * hash(i + 13), (hash(i + 17) - 0.5) * 1400);
  clouds.add(c);
}
scene.add(clouds);

// rain: streaks in a box around what you're looking at
const RAIN_N = 6000;
const rainGeo = new THREE.BufferGeometry();
rainGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(RAIN_N * 6), 3));
const rain = new THREE.LineSegments(rainGeo, new THREE.LineBasicMaterial({ color: 0xaac4d8, transparent: true, opacity: 0.55 }));
rain.frustumCulled = false;
scene.add(rain);
const drops = Array.from({ length: RAIN_N }, (_, i) => [hash(i * 3) - 0.5, hash(i * 3 + 1), hash(i * 3 + 2) - 0.5]);

function updateWeather(dtSec) {
  const { elev, az } = sunPosition(estateMs());
  const up = Math.sin(elev);
  const dir = new THREE.Vector3(Math.sin(az) * Math.cos(elev), up, -Math.cos(az) * Math.cos(elev));
  sun.position.copy(dir.clone().multiplyScalar(1000));
  sunDisc.position.copy(camera.position.clone().add(dir.clone().multiplyScalar(1800)));
  sunDisc.visible = up > -0.05 && wx.cloud < 0.85;
  const day = Math.max(0, Math.min(1, (up + 0.05) / 0.25)); // 0 night .. 1 full day
  const glow = Math.max(0, 1 - Math.abs(up - 0.05) / 0.15) * (1 - wx.cloud); // dawn / dusk
  const c = SKY.night.clone().lerp(SKY.day, day).lerp(SKY.grey, wx.cloud * 0.7 * day).lerp(SKY.dawn, glow * 0.6);
  scene.background.copy(c);
  scene.fog.color.copy(c);
  sun.intensity = 1.6 * day * (1 - 0.75 * wx.cloud);
  sun.color.setHSL(0.11, 0.6 * (1 - day) + 0.2, 0.75 + 0.2 * day);
  hemi.intensity = 0.25 + 0.95 * day;
  // clouds and rain
  const t = performance.now() / 1000;
  windU.uTime.value = t;
  windU.uWind.value = Math.min(wx.wind, 20);
  const drift = (wx.wind + 0.5) * dtSec * 2;
  for (const cl of clouds.children) {
    cl.position.x += drift;
    if (cl.position.x > 900) cl.position.x = -900;
    cl.material.opacity = Math.min(0.85, wx.cloud * 0.9);
    cl.material.color.setScalar(0.55 + 0.45 * day * (1 - 0.4 * wx.cloud));
  }
  const raining = wx.rain > 0.05;
  rain.visible = raining;
  if (raining) {
    const shown = Math.min(RAIN_N, Math.round(400 + wx.rain * 700)); // heavier rain, more streaks
    rainGeo.setDrawRange(0, shown * 2);
    const box = Math.max(60, Math.min(500, camera.position.distanceTo(controls.target) * 1.2));
    const p = rainGeo.attributes.position.array, cx = controls.target.x, cy = controls.target.y, cz = controls.target.z;
    const fall = 9 * dtSec, len = 2.5, slant = wx.wind * 0.15;
    for (let i = 0; i < shown; i++) {
      const d = drops[i];
      d[1] -= fall / box * 3;
      if (d[1] < 0) d[1] += 1;
      const x = cx + d[0] * box, y = cy + d[1] * box * 0.6, z = cz + d[2] * box;
      p.set([x, y, z, x + slant, y - len, z], i * 6);
    }
    rainGeo.attributes.position.needsUpdate = true;
  }
}

// --- weather extras: wet ground and puddles, dawn mist, lightning, sprinklers ---------------

let wetness = 0; // 0 dry .. 1 soaked; builds with reported rain, dries over ~6 estate hours
let lastWetMs = null, flashUntil = 0;
const puddles = new THREE.Group();
scene.add(puddles);
let sprays = null;

function buildPuddles() {
  const t = W.terrain;
  for (let k = 0, n = 0; k < 30000 && n < 160; k++) {
    const x = t.x0 + hash(k * 5 + 3) * (t.nx - 1) * t.step, y = t.y0 + hash(k * 5 + 4) * (t.ny - 1) * t.step;
    if (clsAt(x, y) !== W.classes.estate_ground) continue;
    const r = 0.8 + 2.2 * hash(k * 9);
    const pd = new THREE.Mesh(new THREE.CircleGeometry(r, 14), new THREE.MeshLambertMaterial({ color: 0x6f8fa8, transparent: true, opacity: 0, depthWrite: false }));
    pd.rotation.x = -Math.PI / 2;
    pd.scale.set(1, 0.6 + 0.6 * hash(k), 1);
    pd.position.copy(v3(x, y, heightAt(x, y) + 0.08));
    puddles.add(pd);
    n++;
  }
}

function weatherExtras(nowMs) {
  // wet ground: rain the gauge reported raises it, estate time dries it
  const t = estateMs();
  if (lastWetMs !== null) {
    const hours = Math.max(0, (t - lastWetMs) / 3600000);
    wetness *= Math.pow(0.5, hours / 3);
  }
  lastWetMs = t;
  wetness = Math.min(1, wetness + wx.rain * 0.002); // called every frame: small steps
  if (terrain) terrain.material.color.setScalar(1 - 0.28 * wetness);
  for (const pd of puddles.children) pd.material.opacity = Math.max(0, wetness - 0.25) * 0.9;
  // dawn mist: saturated air and a low sun
  const rh = state && state.weather ? state.weather.relative_humidity : null;
  const { elev } = sunPosition(t);
  const misty = rh !== null && rh >= 95 && Math.sin(elev) < 0.3;
  scene.fog.near += ((misty ? 40 : 900) - scene.fog.near) * 0.02;
  scene.fog.far += ((misty ? 450 : 2800) - scene.fog.far) * 0.02;
  // lightning in a storm: heavy rain and strong wind
  if (wx.rain >= 3 && wx.wind >= 6 && Math.random() < 0.004) flashUntil = nowMs + 90 + Math.random() * 120;
  if (nowMs < flashUntil) { hemi.intensity = 3.0; scene.background.setRGB(0.85, 0.88, 1.0); }
  // sprinklers over blocks being irrigated
  drawSprinklers(nowMs);
}

function drawSprinklers(nowMs) {
  const blocks = live.irrigating || [];
  const N = 220;
  if (!sprays) {
    sprays = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xcfe8ff, size: 0.35, transparent: true, opacity: 0.7, depthWrite: false }));
    sprays.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 12 * 3), 3));
    sprays.frustumCulled = false;
    scene.add(sprays);
  }
  const arr = sprays.geometry.attributes.position.array;
  let n = 0;
  for (const code of blocks) {
    const cells = W.blocks.filter((b) => b.code === code);
    if (!cells.length) continue;
    const pts = cells[0].outline;
    for (let h = 0; h < 12; h++) { // a dozen sprinkler heads across the block
      const p = pts[Math.floor((h / 12) * pts.length)];
      const cx = cells[0].outline.reduce((s2, q) => s2 + q[0], 0) / pts.length, cy = cells[0].outline.reduce((s2, q) => s2 + q[1], 0) / pts.length;
      const x = cx + (p[0] - cx) * 0.55, y = cy + (p[1] - cy) * 0.55, z = heightAt(x, y);
      for (let k = 0; k < N / 12 && n < N * 12; k++) {
        const u = ((nowMs / 900) + k / (N / 12)) % 1, ang = k * 2.4 + nowMs / 1500;
        const r = 7 * u;
        arr.set([x + r * Math.cos(ang), z - Z0 + 1.2 + 3.2 * u * (1 - u) * 4, -(y + r * Math.sin(ang))], n * 3);
        n++;
      }
    }
  }
  sprays.geometry.setDrawRange(0, n);
  sprays.geometry.attributes.position.needsUpdate = true;
  sprays.visible = n > 0;
}

function weatherFromState() {
  if (!state) return;
  wx.simMs = new Date(state.as_of).getTime();
  wx.wallMs = performance.now();
  if (state.clock) { wx.speed = state.clock.speed; wx.running = state.clock.running; }
  const w = state.weather || {};
  if (w.wind_speed != null) wx.wind = w.wind_speed;
  wx.rain = w.rainfall != null ? w.rainfall : 0; // mm in the last 15 minutes
  const { elev } = sunPosition(wx.simMs);
  if (w.solar_radiation != null && Math.sin(elev) > 0.15) {
    const clear = 1050 * Math.sin(elev); // a rough clear-sky irradiance
    wx.cloud = Math.max(0, Math.min(1, 1 - w.solar_radiation / clear));
  }
  if (wx.rain > 0.2) wx.cloud = Math.max(wx.cloud, 0.8);
}

// --- terrain -----------------------------------------------------------------------------

function heightAt(x, y) {
  const t = W.terrain;
  const fx = (x - t.x0) / t.step, fy = (y - t.y0) / t.step;
  const i = clamp(Math.floor(fx), 0, t.nx - 2), j = clamp(Math.floor(fy), 0, t.ny - 2);
  const u = clamp(fx - i, 0, 1), v = clamp(fy - j, 0, 1);
  const z = (a, b) => t.z[b * t.nx + a];
  return z(i, j) * (1 - u) * (1 - v) + z(i + 1, j) * u * (1 - v) + z(i, j + 1) * (1 - u) * v + z(i + 1, j + 1) * u * v;
}
function clsAt(x, y) {
  const t = W.terrain;
  const i = clamp(Math.round((x - t.x0) / t.step), 0, t.nx - 1), j = clamp(Math.round((y - t.y0) / t.step), 0, t.ny - 1);
  return t.cls[j * t.nx + i];
}
const waterLevel = () => Math.min(...W.reservoir.map(([x, y]) => heightAt(x, y))) - 0.5;

const RAMPS = {
  soil_moisture: { unit: "m³/m³", stops: [[0.08, "#a8663b"], [0.2, "#d9c36a"], [0.3, "#6fbf73"], [0.42, "#2b6cb0"]] },
  leaf_wetness: { unit: "%", stops: [[0, "#efe9d6"], [50, "#7fb3d5"], [100, "#1f4e79"]] },
  air_temperature: { unit: "°C", stops: [[14, "#3b6fb6"], [21, "#f2e6a6"], [30, "#c0392b"]] },
};
function ramp(layer, v) {
  const s = RAMPS[layer].stops;
  if (v === null || v === undefined) return new THREE.Color("#8a8a80");
  if (v <= s[0][0]) return new THREE.Color(s[0][1]);
  for (let i = 1; i < s.length; i++) {
    if (v <= s[i][0]) {
      const t = (v - s[i - 1][0]) / (s[i][0] - s[i - 1][0]);
      return new THREE.Color(s[i - 1][1]).lerp(new THREE.Color(s[i][1]), t);
    }
  }
  return new THREE.Color(s[s.length - 1][1]);
}

let terrain;
function buildTerrain() {
  const t = W.terrain;
  const pos = new Float32Array(t.nx * t.ny * 3);
  const water = waterLevel();
  for (let j = 0; j < t.ny; j++) {
    for (let i = 0; i < t.nx; i++) {
      const k = j * t.nx + i;
      const z = t.cls[k] === W.classes.reservoir ? water - 2.5 : t.z[k];
      pos.set([t.x0 + i * t.step, z - Z0, -(t.y0 + j * t.step)], k * 3);
    }
  }
  const idx = [];
  for (let j = 0; j < t.ny - 1; j++) {
    for (let i = 0; i < t.nx - 1; i++) {
      const a = j * t.nx + i, b = a + 1, c = a + t.nx, d = c + 1;
      idx.push(a, b, c, b, d, c); // counter-clockwise seen from above
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(t.nx * t.ny * 3), 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  terrain = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true }));
  scene.add(terrain);
  paintGround();
}

const BLOCK_GREENS = ["#5f8f3e", "#6b9a45", "#557f37", "#739f4c", "#4f7a34", "#68964a"];
function paintGround() {
  if (!terrain) return;
  const mode = $("ground").value;
  if (mode === "twin_soil") return paintTwinSoil();
  const t = W.terrain;
  const col = terrain.geometry.attributes.color;
  const blockColour = W.blocks.map((b, i) => {
    if (mode !== "blocks" && state && state.blocks[b.code]) return ramp(mode, state.blocks[b.code][mode]);
    if (b.code === "CORE") return new THREE.Color("#a99c7c");
    const c = new THREE.Color(BLOCK_GREENS[i % BLOCK_GREENS.length]);
    return b.pilot ? c : c.lerp(new THREE.Color("#a3a77a"), 0.35);
  });
  const outside = new THREE.Color("#2f4f2a"), ground = new THREE.Color("#a48a62"), res = new THREE.Color("#2a6f97");
  const c = new THREE.Color();
  for (let k = 0; k < t.cls.length; k++) {
    const cl = t.cls[k];
    if (cl >= 0) c.copy(blockColour[cl]);
    else if (cl === W.classes.estate_ground) c.copy(ground);
    else if (cl === W.classes.reservoir) c.copy(res);
    else c.copy(outside);
    const n = 0.9 + 0.2 * hash(k);
    col.setXYZ(k, c.r * n, c.g * n, c.b * n);
  }
  col.needsUpdate = true;
  legend(mode);
}

function buildWater() {
  const lvl = waterLevel();
  const shape = new THREE.Shape(W.reservoir.map(([x, y]) => new THREE.Vector2(x, y)));
  const g = new THREE.ShapeGeometry(shape);
  g.rotateX(-Math.PI / 2); // shape (x, y) -> world (x, -z): north is -Z
  const m = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color: 0x3a86b4, transparent: true, opacity: 0.88 }));
  m.position.y = lvl - Z0;
  scene.add(m);
  for (const pts of Object.values(W.streams)) {
    const curve = new THREE.CatmullRomCurve3(pts.map(([x, y]) => v3(x, y, heightAt(x, y) + 0.25)));
    scene.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 300, 1.3, 6), new THREE.MeshLambertMaterial({ color: 0x4f9fd0 })));
  }
  const fence = W.boundary.map(([x, y]) => v3(x, y, heightAt(x, y) + 1.2));
  fence.push(fence[0]);
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(fence), new THREE.LineBasicMaterial({ color: 0x6b4f2a })));
}

// Scenery (not entities): the Western Ghats forest around the estate.
function buildScenery() {
  const t = W.terrain;
  const d = new THREE.Object3D();
  const trees = [];
  for (let k = 0; k < 14000 && trees.length < 2600; k++) {
    const x = t.x0 + hash(k * 3 + 1) * (t.nx - 1) * t.step, y = t.y0 + hash(k * 3 + 2) * (t.ny - 1) * t.step;
    if (clsAt(x, y) === W.classes.outside) trees.push([x, y, 0.75 + hash(k * 7) * 0.7, k]);
  }
  const forms = ["broad", "dense", "broad", "silverOak"];
  for (const [f, form] of forms.entries()) {
    const mine = trees.filter((tr) => tr[3] % forms.length === f);
    const m = new THREE.InstancedMesh(models.tree(form, true).solid, SWAY, mine.length);
    const c = new THREE.Color();
    mine.forEach(([x, y, s, k], i) => {
      d.position.copy(v3(x, y, heightAt(x, y) - 0.3)); d.scale.setScalar(s); d.rotation.set(0, hash(k) * 6.28, 0);
      d.updateMatrix(); m.setMatrixAt(i, d.matrix);
      const v = 0.7 + 0.25 * hash(k * 5);
      m.setColorAt(i, c.setRGB(v * 0.9, v, v * 0.85));
    });
    scene.add(m);
  }
}

// --- entities ---------------------------------------------------------------------------

const ROLE_COLOUR = { picker: "#c0392b", field_worker: "#d35400", manager: "#2c3e50", supervisor: "#8e44ad",
  lab_technician: "#f4f4f4", processing_operator: "#2980b9", mechanic: "#34495e", nursery_keeper: "#27ae60",
  livestock_keeper: "#a0522d", driver: "#7f8c8d", watchman: "#16a085" };
const HEALTH_COLOUR = { ok: "#2fbf71", stale: "#f0b429", offline: "#f0b429", "no data": "#e0413a" };
const COATS = ["#7a4a2c", "#3a2a22", "#b8956a", "#5e3b26"];

const pickables = [];
const canopy = []; // shade trees and palms: can be hidden to see the coffee beneath
const plantMeshes = []; // instanced plant meshes (recoloured by health)
const entIndex = new Map(); // entity key -> index (filled at boot)
let henMesh = null;
const objOf = []; // entity index -> its scene object (one-off models)
let stationLeds = null;
const dummy = new THREE.Object3D();

function instanced(geom, colour, list, place, colourOf, material = models.SOLID) {
  const mesh = new THREE.InstancedMesh(geom, material, Math.max(1, list.length));
  mesh.count = list.length;
  const c = new THREE.Color();
  list.forEach((ei, id) => {
    dummy.position.set(0, 0, 0); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1);
    place(ei, dummy, id);
    dummy.updateMatrix();
    mesh.setMatrixAt(id, dummy.matrix);
    mesh.setColorAt(id, c.set(colourOf ? colourOf(ei) : colour));
  });
  if (mesh.instanceColor) {
    mesh.instanceColor.needsUpdate = true;
    mesh.userData.natural = mesh.instanceColor.array.slice(); // to restore after health mode
  }
  mesh.userData.idx = list;
  pickables.push(mesh);
  scene.add(mesh);
  return mesh;
}

// one-off models (buildings, machines, animals, people): a scene object per entity
function place(model, ei, pos, rotY = 0, scale = 1) {
  const obj = models.objectOf(model);
  obj.position.copy(pos);
  obj.rotation.y = rotY;
  obj.scale.setScalar(scale);
  obj.traverse((m) => { if (m.isMesh) { m.userData.ei = ei; pickables.push(m); } });
  scene.add(obj);
  objOf[ei] = obj;
  return obj;
}

const base = (ei, lift = 0) => v3(E.x[ei], E.y[ei], E.z[ei] + lift);
const spin = (i) => hash(i + 11) * Math.PI * 2;
const strHash = (s) => [...s].reduce((h, ch) => (h * 31 + ch.charCodeAt(0)) % 9973, 7) / 9973;

function buildEntities() {
  const all = E.key.map((_, i) => i);
  const by = (pred) => all.filter(pred);
  const plant = (sp) => by((i) => E.kind[i] === "plant" && E.species[i] === sp);

  // coffee bushes (instanced: tens of thousands share one model)
  for (const sp of ["AR", "RB"]) {
    plantMeshes.push(instanced(models.coffee(sp).solid, "#ffffff", plant(sp), (i, d) => {
      d.position.copy(base(i, -0.05)); d.scale.setScalar(0.8 + 0.35 * hash(i)); d.rotation.y = spin(i);
    }));
  }
  plantMeshes.push(instanced(models.arecaPalm().solid, "#ffffff", plant("AN"), (i, d) => {
    d.position.copy(base(i, -0.1)); d.scale.setScalar(0.85 + 0.3 * hash(i)); d.rotation.y = spin(i);
  }));
  canopy.push(plantMeshes.at(-1));
  plantMeshes.at(-1).userData.sway = true;
  plantMeshes.push(instanced(models.pepperVine().solid, "#ffffff", plant("PP"), (i, d) => {
    d.position.copy(base(i, -0.05)); d.scale.set(1, 0.85 + 0.3 * hash(i), 1); d.rotation.y = spin(i);
  }));
  // shade and forest trees, grouped by form; each species gets its own subtle tint
  const forms = {};
  for (const i of by((i) => E.kind[i] === "plant" && !["AR", "RB", "AN", "PP"].includes(E.species[i]))) {
    (forms[models.TREE_FORM[E.species[i]] || "broad"] ||= []).push(i);
  }
  for (const [form, list] of Object.entries(forms)) {
    plantMeshes.push(instanced(models.tree(form).solid, null, list, (i, d) => {
      d.position.copy(base(i, -0.2)); d.scale.setScalar(0.75 + 0.4 * hash(i)); d.rotation.y = spin(i);
    }, (i) => { const h = strHash(E.species[i]), v = 0.85 + 0.2 * hash(i * 3); return new THREE.Color(v * (0.9 + 0.15 * h), v, v * (0.95 - 0.1 * h)); }));
    canopy.push(plantMeshes.at(-1));
    plantMeshes.at(-1).userData.sway = true;
  plantMeshes.at(-1).userData.sway = true;
  }

  // buildings
  const bld = Object.fromEntries(W.buildings.map((b) => [b.code, b]));
  for (const b of W.buildings) {
    place(models.building(b), E.key.indexOf(`building:${b.code}`), v3(b.x, b.y, heightAt(b.x, b.y) - 0.15));
  }
  // machines, standing on the processing floor / drying yard / apron; solar on the store roof
  for (const i of by((i) => E.kind[i] === "asset")) {
    const code = E.code[i];
    let pos = base(i), rot = 0;
    if (code.startsWith("SOLAR")) { const s = bld.STORE; pos = v3(s.x, s.y, heightAt(s.x, s.y) + s.h + 0.4); }
    else if (["BEDS-01", "POLY-01", "POLY-01-CURTAIN"].includes(code)) pos = base(i, 0.3);
    else if (["PULPER-01", "RECV-SCALE", "FERM-01", "FERM-02", "SETTLE-01", "SETTLE-02", "WASH-01"].includes(code)) pos = base(i, 0.25);
    if (["PICKUP-01", "TILLER-01"].includes(code)) rot = -Math.PI / 2 + 0.3 * (hash(i) - 0.5); // parked nose-out
    else if (/^(BRUSH|SPRAY|CHAINSAW|LAB)/.test(code)) rot = 0;
    place(models.machine(code), i, pos, rot);
  }
  // cattle: Malnad Gidda coats; this year's calves are small
  for (const i of by((i) => E.kind[i] === "animal")) {
    const calf = (E.born[i] || "") >= "2026";
    place(models.cow({ coat: COATS[Math.floor(hash(i * 13) * COATS.length)], male: E.sex[i] === "male" && !calf }), i, base(i), spin(i), calf ? 0.62 : 1);
  }
  const flock = by((i) => E.kind[i] === "flock").flatMap((i) => Array(24).fill(i));
  henMesh = instanced(models.hen().solid, "#ffffff", flock, (i, d, id) => {
    d.position.copy(base(i).add(new THREE.Vector3((hash(id) - 0.5) * 9, 0, (hash(id + 50) - 0.5) * 6))); d.rotation.y = hash(id + 9) * 6.28;
  });
  instanced(models.hive().solid, "#ffffff", by((i) => E.kind[i] === "hive"), (i, d) => { d.position.copy(base(i)); d.rotation.y = Math.PI / 2 + 0.3 * (hash(i) - 0.5); });
  // sensor stations, with a status light coloured by the station's health
  const stations = by((i) => E.kind[i] === "station");
  for (const i of stations) place(models.station(E.sub[i] || "field"), i, base(i), spin(i));
  stationLeds = instanced(new THREE.SphereGeometry(0.11, 10, 8), "#888888", stations, (i, d) => d.position.copy(base(i, 3.45)), null,
    new THREE.MeshBasicMaterial({ color: 0xffffff }));
  // status lights (health mode): one small glowing ball over every animal, hive, machine, person
  statusLights = instanced(new THREE.SphereGeometry(0.22, 10, 8), "#888888",
    by((i) => ["animal", "hive", "asset", "worker"].includes(E.kind[i])), (i, d) => d.position.copy(lightPos(i)), null,
    new THREE.MeshBasicMaterial({ color: 0xffffff }));
  statusLights.visible = false;
  pickables.splice(pickables.indexOf(statusLights), 1);
  // people
  for (const i of by((i) => E.kind[i] === "worker")) {
    const role = E.sub[i];
    const hat = role === "picker" || role === "field_worker" ? "scarf" : ["manager", "supervisor", "watchman"].includes(role) ? "cap" : null;
    place(models.person({ shirt: ROLE_COLOUR[role] || "#555555", picker: role === "picker", hat }), i, base(i), spin(i));
  }
}

const LIGHT_LIFT = { animal: 2.0, hive: 1.5, asset: 3.0, worker: 2.3 };
const lightPos = (i) => (objOf[i] ? objOf[i].position.clone() : base(i)).add(new THREE.Vector3(0, LIGHT_LIFT[E.kind[i]] || 2, 0));
let statusLights = null;

function paintStations() {
  if (!stationLeds || !state) return;
  const c = new THREE.Color();
  stationLeds.userData.idx.forEach((ei, id) => {
    const s = state.stations[E.code[ei]];
    stationLeds.setColorAt(id, c.set(HEALTH_COLOUR[s ? s.health : "no data"]));
  });
  stationLeds.instanceColor.needsUpdate = true;
}

// --- health: truth (simulator) or known (scouting records) ------------------------------------

const STATUS_COLOUR = { healthy: "#3fae5a", young: "#9bd770", "water stress": "#e2c044", rust: "#e8843a",
  "severe rust": "#b8432c", borer: "#8e5bd6", "quick wilt": "#7a5230", "fruit rot": "#d9534f", dead: "#3b3b3b", gap: "#a8875f",
  unknown: "#b4bcc2" };
const HEALTH_MAT = new THREE.MeshLambertMaterial({ flatShading: true }); // colour = status only
let H = null; // the latest /api/health payload
const plantStatus = new Map(); // tag -> [status, health, observation age]
const entStatus = new Map(); // key -> {status, health, detail}
let healthDay = null;
const mode = () => $("show").value; // natural | truth | known

async function loadHealth() {
  const view = ["known", "twin"].includes(mode()) ? mode() : "truth";
  H = await (await fetch(`/api/health?view=${view}`)).json();
  plantStatus.clear();
  H.plants.tags.forEach((t, k) => plantStatus.set(t, [H.statuses[H.plants.status[k]], H.plants.health[k], H.plants.obs_age_days ? H.plants.obs_age_days[k] : null]));
  entStatus.clear();
  for (const [k, v] of Object.entries(H.entities)) entStatus.set(k, v);
  moveWorkers();
  paintHealth();
  updateDots();
}

function statusOf(ei) {
  if (E.kind[ei] === "plant") {
    const s = plantStatus.get(E.code[ei]);
    return s ? { status: s[0], health: s[1], age: s[2] } : { status: "unknown", health: null };
  }
  return entStatus.get(E.key[ei]) || null;
}
const healthColour = (h) => (h === null || h === undefined ? "#b4bcc2" : h >= 0.8 ? "#3fae5a" : h >= 0.5 ? "#e2a03a" : "#d0453a");
function dotColour(ei) {
  const s = statusOf(ei);
  if (!s) return "transparent";
  return E.kind[ei] === "plant" ? STATUS_COLOUR[s.status] || "#888" : healthColour(s.health);
}

function paintHealth() {
  const on = mode() !== "natural";
  const c = new THREE.Color();
  for (const m of plantMeshes) {
    m.material = on ? HEALTH_MAT : m.userData.sway ? SWAY : models.SOLID;
    if (on) m.userData.idx.forEach((ei, id) => m.setColorAt(id, c.set(STATUS_COLOUR[statusOf(ei).status] || "#888")));
    else m.instanceColor.array.set(m.userData.natural);
    m.instanceColor.needsUpdate = true;
  }
  if (statusLights) {
    statusLights.visible = on;
    statusLights.userData.idx.forEach((ei, id) => {
      const s = statusOf(ei);
      statusLights.setColorAt(id, c.set(s ? healthColour(s.health) : "#b4bcc2"));
    });
    statusLights.instanceColor.needsUpdate = true;
  }
  legend($("ground").value);
}

// Workers go where today's work is: their block, their workplace, or (off) nowhere on the map.
function moveWorkers() {
  if (!H) return;
  for (const [key, pos] of Object.entries(H.workers)) {
    const ei = E.key.indexOf(key);
    const obj = objOf[ei];
    if (!obj || live.agents.has(key)) continue; // live tracks move them instead
    obj.visible = !!pos;
    if (pos) { obj.position.copy(v3(pos.x, pos.y, pos.z)); E.x[ei] = pos.x; E.y[ei] = pos.y; E.z[ei] = pos.z; }
  }
  if (statusLights) {
    statusLights.userData.idx.forEach((ei, id) => {
      dummy.position.copy(lightPos(ei)); dummy.rotation.set(0, 0, 0);
      dummy.scale.setScalar(objOf[ei] && !objOf[ei].visible ? 0 : 1);
      dummy.updateMatrix(); statusLights.setMatrixAt(id, dummy.matrix);
    });
    statusLights.instanceMatrix.needsUpdate = true;
  }
}

function updateDots() {
  document.querySelectorAll(".ent .sdot").forEach((d) => { d.style.background = dotColour(Number(d.parentElement.dataset.ei)); });
}

// a small line chart of health over time (and rust / borer for coffee)
function sparkline(hist) {
  if (!hist || hist.length < 2) return "";
  const W2 = 290, H2 = 64, n = hist.length;
  const xs = (k) => 4 + (k / (n - 1)) * (W2 - 8), ys = (v) => H2 - 6 - v * (H2 - 14);
  const line = (key, col) => `<polyline fill="none" stroke="${col}" stroke-width="1.6" points="${hist.map((p, k) => `${xs(k).toFixed(1)},${ys(Math.min(1, p[key] ?? 0)).toFixed(1)}`).join(" ")}"/>`;
  const extra = "rust" in hist[0] ? line("rust", STATUS_COLOUR.rust) + line("borer", STATUS_COLOUR.borer) : "";
  return `<svg class="spark" viewBox="0 0 ${W2} ${H2}" width="100%" height="${H2}"><line x1="4" x2="${W2 - 4}" y1="${ys(1)}" y2="${ys(1)}" class="grid"/><line x1="4" x2="${W2 - 4}" y1="${ys(0)}" y2="${ys(0)}" class="grid"/>${line("health", "#3fae5a")}${extra}</svg>
    <div class="note">${hist[0].t} → ${hist[n - 1].t}: <span style="color:#3fae5a">health</span>${extra ? ` · <span style="color:${STATUS_COLOUR.rust}">rust (leaf share)</span> · <span style="color:${STATUS_COLOUR.borer}">borer (berries bored)</span>` : ""}</div>`;
}

function renderHealth(d) {
  const hh = d.health;
  if (!hh || !hh.truth) return "";
  const pct = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
  const chip = (st) => `<span class="badge" style="background:${STATUS_COLOUR[st] || healthColour(null)}">${st}</span>`;
  let h = "";
  if (d.kind === "plant") {
    const t = hh.truth, k = hh.known;
    h += `<h4>Health · truth (simulator)</h4>${table({ status: chip(t.status), health: pct(t.health), "rust (leaf area)": pct(t.rust),
      "leaves lost": pct(t.defoliation), "berries bored": pct(t.borer), "cherries on bush": `${Number(t.cherry_kg).toFixed(2)} kg`,
      age: `${Number(t.age_years).toFixed(1)} years`, snapshot: t.as_of_snapshot })}`;
    h += `<h4>Health · known to the estate</h4>` + (k.status === "unknown"
      ? `<p class="note">Not scouted yet — the estate doesn't know how this bush is doing.</p>`
      : table({ status: chip(k.status), "last seen": `${k.observed_on} (${k.days_ago} days ago)` }));
    if (hh.twin) { // M8c: what the twin believes about this bush
      const w = hh.twin;
      h += `<h4>Twin's belief <span class="muted small">(per bush, ${w.as_of})</span></h4>${table({
        "rust grade": `${Number(w.rust_grade).toFixed(1)} of 3 <span class="muted">(sure ${pct(w.sure)})</span>`,
        "chance of grade 2+": pct(w.p_rust2),
        "berries bored": `${pct(w.borer)} <span class="muted">± ${pct(2 * w.borer_sd)}</span>`,
        "last seen": w.last_seen ? `${w.last_seen} by ${w.seen_by}` : "not yet" })}`;
    }
    if (hh.observations.length) {
      h += `<h4>Scouting records</h4>${table(Object.fromEntries(hh.observations.slice(0, 5).map((o) => [o.day,
        `${o.observer} · ${o.seen}${o.rust_class !== null ? ` · rust ${["none", "light", "moderate", "severe"][o.rust_class]}` : ""}${o.bored_of_30 !== null ? ` · ${o.bored_of_30}/30 bored` : ""}`])))}`;
    }
    if (hh.events.length) { // the place's life history: deaths, uprootings, replantings (same tag)
      const replants = hh.events.filter((e) => e.event === "replanted");
      const last = replants[replants.length - 1];
      const icon = { died: "✝", uprooted: "⛏", replanted: "🌱", infected: "•" };
      const latest = hh.events[hh.events.length - 1].event; // (the weekly snapshot can lag)
      const now = latest === "uprooted" ? "a gap: the dead plant has been uprooted; replanting waits for the rains (or watering)"
        : latest === "died" ? "dead; the field gang will uproot it within about two weeks"
        : last ? `planting no. ${replants.length + 1}, planted on ${last.day}` : "the original planting";
      h += `<h4>Life history <span class="muted small">(this place, tag ${d.code})</span></h4><p class="note">Now: ${now}.${replants.length ? ` Replaced ${replants.length} time${replants.length > 1 ? "s" : ""}.` : ""}</p>` +
        `<table>${[...hh.events].reverse().map((e) => `<tr><td>${e.day}</td><td class="v">${icon[e.event] || ""} ${e.event} <span class="muted small">${e.cause}</span></td></tr>`).join("")}</table>`;
    }
  } else {
    const t = hh.truth;
    const asOf = hh.history && hh.history.length ? hh.history[hh.history.length - 1].t : "";
    h += `<h4>Estate record${asOf ? ` · ${asOf}` : ""}</h4>${table({ status: `<span class="badge" style="background:${healthColour(t.health)}">${t.status}</span>`, health: pct(t.health), ...(t.detail || {}) })}`;
  }
  return h + sparkline(hh.history);
}

// --- selection marker, labels, camera flights ----------------------------------------------

const marker = new THREE.Mesh(new THREE.RingGeometry(0.8, 1, 40),
  new THREE.MeshBasicMaterial({ color: 0xffd23f, side: THREE.DoubleSide, depthTest: false, transparent: true }));
marker.rotation.x = -Math.PI / 2;
marker.renderOrder = 10;
marker.visible = false;
scene.add(marker);

function extent(ei) {
  const k = E.kind[ei];
  if (k === "building") { const b = W.buildings.find((x) => `building:${x.code}` === E.key[ei]); return b ? Math.max(b.w, b.d) : 20; }
  if (k === "plant") return ["AR", "RB"].includes(E.species[ei]) ? 2.5 : E.species[ei] === "PP" ? 5 : E.species[ei] === "AN" ? 11 : 14;
  if (k === "flock") return 8;
  if (k === "asset") return /PICKUP|TILLER|POLY|WASH|BEDS/.test(E.code[ei]) ? 7 : /SETTLE|FERM|BIOGAS|VERMI|SOLAR|GENSET/.test(E.code[ei]) ? 4 : 2.2;
  if (k === "worker") return 1.6;
  return 3;
}

let flight = null;
function flyTo(target, dist, tilt = 0.75) {
  const dir = camera.position.clone().sub(controls.target);
  dir.y = 0;
  if (dir.lengthSq() < 1e-6) dir.set(1, 0, 1);
  dir.normalize().multiplyScalar(Math.cos(tilt));
  dir.y = Math.sin(tilt);
  flight = { t0: performance.now(), dur: 1100, fromPos: camera.position.clone(), fromTgt: controls.target.clone(),
    toTgt: target.clone(), toPos: target.clone().add(dir.multiplyScalar(dist)) };
}
function stepFlight(now) {
  if (!flight) return;
  const u = clamp((now - flight.t0) / flight.dur, 0, 1), e = u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
  camera.position.lerpVectors(flight.fromPos, flight.toPos, e);
  controls.target.lerpVectors(flight.fromTgt, flight.toTgt, e);
  if (u >= 1) flight = null;
}

function wholeEstate() {
  const b = W.boundary;
  const cx = b.reduce((s, p) => s + p[0], 0) / b.length, cy = b.reduce((s, p) => s + p[1], 0) / b.length;
  if (camera.position.lengthSq() === 0) camera.position.copy(v3(cx + 380, cy - 620, 1640));
  flyTo(v3(cx, cy, heightAt(cx, cy)), 900, 0.62);
}

const labels = [];
function addLabel(text, x, y, z, cls = "lbl", maxDist = 1e9) {
  const el = document.createElement("div");
  el.className = cls;
  el.textContent = text;
  $("labels").appendChild(el);
  const l = { el, pos: v3(x, y, z), maxDist };
  labels.push(l);
  return l;
}
let selLabel = null;
const proj = new THREE.Vector3();
function updateLabels() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  for (const l of labels) {
    proj.copy(l.pos).project(camera);
    const show = proj.z < 1 && camera.position.distanceTo(l.pos) < l.maxDist && Math.abs(proj.x) < 1.1 && Math.abs(proj.y) < 1.1;
    l.el.style.display = show ? "" : "none";
    if (show) { l.el.style.left = `${((proj.x + 1) / 2) * w}px`; l.el.style.top = `${((1 - proj.y) / 2) * h}px`; }
  }
}

const k3 = (ei) => (E.kind[ei] === "plant" ? 2 : E.kind[ei] === "building" ? 30 : 4); // marker radius cap
let selected = -1;
let follow = false;
function select(ei, { fly = true, fromTree = false } = {}) {
  selected = ei;
  follow = live.agents.has(E.key[ei]) || ["worker", "animal"].includes(E.kind[ei]);
  if (follow && live.agents.has(E.key[ei])) { // fly to where they are now, not where they were placed
    const a = live.agents.get(E.key[ei]);
    const p = trackAt(a, estateMs());
    if (p) { E.x[ei] = p.x; E.y[ei] = p.y; E.z[ei] = heightAt(p.x, p.y); }
  }
  const r = extent(ei);
  marker.position.copy(base(ei, 0.15));
  marker.scale.setScalar(Math.min(r * 0.7, k3(ei)));
  marker.visible = true;
  if (selLabel) { selLabel.el.remove(); labels.splice(labels.indexOf(selLabel), 1); }
  selLabel = addLabel(`${E.code[ei]} · ${E.name[ei]}`, E.x[ei], E.y[ei], E.z[ei] + r + 1, "lbl sel");
  if (fly) flyTo(base(ei, r * (E.kind[ei] === "plant" ? 0.45 : 0.3)), Math.max(9, r * (E.kind[ei] === "plant" && r > 4 ? 2.2 : 3.2)), 0.45);
  if (!fromTree) revealInTree(ei);
}

// clicks in the 3D view (a drag is not a click)
const ray = new THREE.Raycaster();
let downAt = null;
canvas.addEventListener("pointerdown", (e) => (downAt = [e.clientX, e.clientY]));
canvas.addEventListener("pointerup", (e) => {
  if (!downAt || picking || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = ray.intersectObjects(pickables, false)[0];
  if (!hit) return;
  const ei = hit.object.isInstancedMesh ? hit.object.userData.idx[hit.instanceId] : hit.object.userData.ei;
  if (ei >= 0) select(ei, { fly: false });
});

// --- navigator: estate → area → category → (row / species) → entity --------------------------

const AREA_ORDER = ["PEOPLE", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "CORE", "CORRIDOR", "WATER"];
const AREA_NAME = { PEOPLE: "Everyone on the payroll", CORE: "Estate core", CORRIDOR: "Elephant corridor fence", WATER: "Reservoir & streams" };
const CAT_RANK = ["Coffee bushes", "Areca palms", "Pepper vines", "Shade trees", "Buildings", "Machines", "Cattle",
  "Poultry", "Beehive fence", "Sensor stations", "Irrigation valves", "Workers in the field", "Staff at work"];
const rank = (c) => (CAT_RANK.indexOf(c) < 0 ? 99 : CAT_RANK.indexOf(c));
const tree = {}; // area -> category -> sub -> [entity indices]

function areaOf(ei) {
  return E.kind[ei] === "worker" ? "PEOPLE" : E.area[ei]; // people move: one branch for all
}
const ROLE_GROUP = { picker: "Pickers", field_worker: "Field gang", processing_operator: "Processing",
  livestock_keeper: "Livestock & bees", driver: "Drivers", mechanic: "Workshop", nursery_keeper: "Nursery",
  lab_technician: "Lab", manager: "Management", supervisor: "Management", watchman: "Security" };
function categorise(ei) {
  if (E.kind[ei] === "worker") return [ROLE_GROUP[E.sub[ei]] || "Staff", null];
  const g = E.group[ei];
  const m = g.match(/^Coffee row (\d+)/);
  if (m) return ["Coffee bushes", `Row ${m[1]}`];
  if (g.includes(" · ")) return g.split(" · ");
  return [g, null];
}

function el(tag, props = {}) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "dataset") Object.assign(e.dataset, v);
    else e[k] = v;
  }
  return e;
}

function buildTree() {
  for (let i = 0; i < E.key.length; i++) {
    const [cat, sub] = categorise(i);
    const c = ((tree[areaOf(i)] ||= {})[cat] ||= {});
    (c[sub ?? ""] ||= []).push(i);
  }
  const est = el("details", { open: true });
  est.append(el("summary", { className: "area", innerHTML: `COFFWE estate <span class="count">${E.key.length.toLocaleString()} entities</span>` }));
  $("tree").append(est);
  const count = (area) => Object.values(tree[area]).flatMap((c) => Object.values(c)).reduce((s, l) => s + l.length, 0);
  for (const area of AREA_ORDER.filter((a) => tree[a])) {
    const block = W.blocks.find((b) => b.code === area);
    est.append(areaNode(area, `${area} <span class="muted">${block ? block.name : AREA_NAME[area]}</span><span class="count">${count(area).toLocaleString()}</span>`));
  }
  const rest = W.blocks.filter((x) => !x.pilot && !x.cell.endsWith("b"));
  if (!rest.length) return; // every block is at entity level
  const others = el("details");
  others.append(el("summary", { innerHTML: `Other blocks <span class="tag">block level for now</span>` }));
  for (const b of rest) {
    others.append(areaNode(b.code, `${b.code} <span class="muted">${b.name}</span>`));
  }
  est.append(others);
}

function areaNode(area, label) {
  const d = el("details", { dataset: { area } });
  d.append(el("summary", { className: "area", innerHTML: label }));
  d.addEventListener("toggle", () => {
    if (!d.open) return;
    if (d.dataset.quiet) delete d.dataset.quiet; // opened by a selection: don't fly away from it
    else flyToArea(area);
    fillArea(d, area);
  });
  return d;
}

function fillArea(d, area) {
  if (d.dataset.filled) return;
  d.dataset.filled = "1";
  const info = el("div", { className: "attrs", innerHTML: "<span class='muted'>loading…</span>" });
  d.append(info);
  fillAreaInfo(info, area);
  for (const [cat, subs] of Object.entries(tree[area] || {}).sort(([a], [b]) => rank(a) - rank(b))) {
    const keys = Object.keys(subs).sort();
    const total = keys.reduce((s, k) => s + subs[k].length, 0);
    const cd = el("details", { dataset: { cat } });
    cd.append(el("summary", { innerHTML: `${cat}<span class="count">${total.toLocaleString()}</span>` }));
    cd.fill = () => {
      if (cd.dataset.filled) return;
      cd.dataset.filled = "1";
      if (keys.length === 1 && keys[0] === "") return entityList(cd, subs[""]);
      for (const sub of keys) {
        const sd = el("details", { dataset: { sub } });
        sd.append(el("summary", { innerHTML: `${sub}<span class="count">${subs[sub].length.toLocaleString()}</span>` }));
        sd.fill = () => { if (!sd.dataset.filled) { sd.dataset.filled = "1"; entityList(sd, subs[sub]); } };
        sd.addEventListener("toggle", () => sd.open && sd.fill());
        cd.append(sd);
      }
    };
    cd.addEventListener("toggle", () => cd.open && cd.fill());
    d.append(cd);
  }
}

const CHUNK = 150;
function entityList(container, list) {
  let shown = 0;
  const more = el("div", { className: "more" });
  container.append(more);
  container.renderUpTo = (upto) => {
    while (shown < Math.min(upto, list.length)) container.insertBefore(entityRow(list[shown++]), more);
    more.textContent = `Show more (${(list.length - shown).toLocaleString()} left)`;
    more.style.display = shown < list.length ? "" : "none";
  };
  more.addEventListener("click", () => container.renderUpTo(shown + CHUNK));
  container.renderUpTo(CHUNK);
}

function entityRow(ei) {
  const row = el("div", { className: "ent", dataset: { ei: String(ei) } });
  const label = E.kind[ei] === "plant" ? E.name[ei] : E.name[ei] === E.code[ei] ? "" : E.name[ei];
  row.innerHTML = `<span class="sdot" style="background:${dotColour(ei)}"></span><span>${E.code[ei]}</span><span class="muted">${label}</span><span class="doing muted" data-doing="${E.key[ei]}"></span>`;
  row.addEventListener("click", () => { select(ei, { fromTree: true }); openDetail(row, ei); });
  return row;
}

let openAttrs = null;
let detailAt = 0;
function openDetail(row, ei) {
  document.querySelectorAll(".ent.selected").forEach((r) => r.classList.remove("selected"));
  row.classList.add("selected");
  if (openAttrs) openAttrs.remove();
  openAttrs = el("div", { className: "attrs", innerHTML: "<span class='muted'>loading…</span>" });
  openAttrs.dataset.ei = String(ei);
  row.after(openAttrs);
  refreshDetail();
}
async function refreshDetail() {
  if (!openAttrs) return;
  const box = openAttrs, ei = Number(box.dataset.ei);
  detailAt = performance.now();
  const d = await (await fetch(`/api/entity/${encodeURIComponent(E.key[ei])}`)).json();
  if (openAttrs === box) box.innerHTML = renderDetail(d);
}

const badge = (h) => `<span class="badge ${String(h).replace(" ", "")}">${h}</span>`;
function table(o) {
  const rows = Object.entries(o).filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => {
    const val = Array.isArray(v) ? v.join(", ") : typeof v === "object" ? table(v) : v;
    return `<tr><td>${k.replaceAll("_", " ")}</td><td class="v">${val}</td></tr>`;
  });
  return `<table>${rows.join("")}</table>`;
}
function conditions(c) {
  const f = (v, dp, u) => (v === null || v === undefined ? "—" : `${Number(v).toFixed(dp)} ${u}`);
  return { "soil moisture": f(c.soil_moisture, 3, "m³/m³"), "soil temperature": f(c.soil_temperature, 1, "°C"),
    "leaf wetness": f(c.leaf_wetness, 0, "%"), "air temperature": f(c.air_temperature, 1, "°C"),
    humidity: f(c.relative_humidity, 0, "%"), "field station": badge(c.station_health) };
}
function renderDetail(d) {
  const liveBox = ["worker", "animal", "asset"].includes(d.kind) ? `<div class="live-agent">${liveWorkerHtml(d.key)}</div>` : "";
  const readings = d.kind === "station" ? `<div class="live-readings" data-station="${d.code}">${readingsHtml(d.code)}</div>` : "";
  const est = d.key.startsWith("animal:") || d.key.startsWith("hive:") ? twinBox([d.key])
    : d.kind === "station" && d.code.startsWith("FS-") ? twinBox([`sensor:${d.code}-soil_moisture`]) : "";
  const diag = d.kind === "station" ? `<div class="station-diag" data-station="${d.code}">${stationAlertsHtml(d.code)}</div>` : "";
  const fc = ["animal", "hive", "asset"].some((k) => d.key.startsWith(k + ":")) ? fcBox([d.key])
    : d.kind === "station" ? fcBox([`station:${d.code}`]) : "";
  return liveBox + est + fc + diag + readings + renderDetailBody(d);
}

// A station's sensors, live: redrawn on every state the twin pushes; changed values flash.
const lastValues = new Map();
function readingsHtml(station) {
  if (!state) return "";
  const rows = Object.entries(state.sensors).filter(([, v]) => v.station === station);
  if (!rows.length) return "<h4>Live readings</h4><p class='note'>No readings have arrived yet.</p>";
  return `<h4>Live readings · as they arrive</h4><table>${rows.map(([code, v]) => {
    const prev = lastValues.get(code);
    const changed = prev !== undefined && prev !== v.value;
    lastValues.set(code, v.value);
    const flag = v.quality !== "ok" ? ` <span class="badge stale">${v.quality.replace("_", " ")}</span>` : v.stale ? ` <span class="badge stale">stale</span>` : "";
    return `<tr><td>${v.measurement.replaceAll("_", " ")}</td><td class="v"><span class="${changed ? "flash" : ""}">${v.value ?? "—"}</span> ${v.unit}${flag}<div class="muted small">${v.age_minutes} min ago</div></td></tr>`;
  }).join("")}</table>`;
}
function updateReadings() {
  document.querySelectorAll(".live-readings").forEach((box) => { box.innerHTML = readingsHtml(box.dataset.station); });
}
function renderDetailBody(d) {
  const p = d.position;
  let h = `<h4>${d.kind}</h4>${table({ name: d.name, area: d.area, group: d.group,
    elevation: `${p.elevation_m.toFixed(1)} m`, position: `${p.x.toFixed(1)} m E, ${p.y.toFixed(1)} m N` })}`;
  const attrs = { ...d.attrs };
  if (attrs.support) attrs.support = attrs.support.replace(/^plant:/, "");
  h += `<h4>Attributes</h4>${table(attrs)}`;
  if (d.record) h += `<h4>Estate record</h4>${table(d.record)}`;
  if (d.colony) h += `<h4>Colony</h4>${table(d.colony)}`;
  if (d.milk) h += `<h4>Milk</h4>${table(d.milk)}`;
  const s = d.live.station;
  if (s) h += `<h4>Live · station</h4>${table({ health: badge(s.health), status: s.status, battery: s.battery_v ? `${s.battery_v} V` : "—", "last data": s.age_minutes != null ? `${s.age_minutes} min ago` : "—" })}`;
  if (d.live.readings) h += `<h4>Live · readings</h4>${table(Object.fromEntries(Object.entries(d.live.readings).map(([m, r]) => [m, `${r.value ?? "—"} ${r.unit}${r.quality !== "ok" ? ` ⚠ ${r.quality}` : ""}`])))}`;
  if (d.live.block_conditions) h += `<h4>Live · conditions in ${d.area}</h4>${table(conditions(d.live.block_conditions))}`;
  return renderHealth(d) + h;
}

async function fillAreaInfo(box, area) {
  if (["CORE", "CORRIDOR", "WATER", "PEOPLE"].includes(area)) {
    box.innerHTML = { PEOPLE: "Every worker, by job: where they are and what they're doing now (live), and their day so far.",
      CORE: "Buildings, machines, cattle, poultry and the staff at work.",
      CORRIDOR: "The beehive fence along the ridge, and the corridor's motion sensors.",
      WATER: "The reservoir, its pump, and the stream gauge." }[area];
    box.className = "note";
    return;
  }
  const a = await (await fetch(`/api/area/${area}`)).json();
  box.innerHTML = `<h4>Block</h4>${table({ name: a.name, area: `${a.acres} ac`, slope: a.slope, shade: `${a.shade_pct}%`, elevation: `${a.elevation_m[0]}–${a.elevation_m[1]} m` })}` +
    (a.conditions ? `<h4>Live conditions</h4>${table(conditions(a.conditions))}` : "") +
    twinBox([`block:${area}`, `crop:${area}-AR`, `crop:${area}-RB`]) +
    fcBox([`block:${area}`, `crop:${area}-AR`, `crop:${area}-RB`]) +
    (a.plant_status ? `<h4>Plants · truth</h4>${statusBar(a.plant_status.truth)}<h4>Plants · known to the estate</h4>${statusBar(a.plant_status.known)}` : "") +
    (a.pilot ? "" : "<p class='note'>Simulated at block level for now; individual plants come when the pilot expands.</p>");
}

function statusBar(counts) {
  const order = Object.keys(STATUS_COLOUR).filter((k) => counts[k]);
  const total = order.reduce((s, k) => s + counts[k], 0) || 1;
  return `<div class="sbar">${order.map((k) => `<span title="${k}: ${counts[k]}" style="flex:${counts[k]};background:${STATUS_COLOUR[k]}"></span>`).join("")}</div>` +
    `<div class="note">${order.map((k) => `<span class="sdot" style="background:${STATUS_COLOUR[k]}"></span>${k} ${counts[k].toLocaleString()} (${Math.round((100 * counts[k]) / total)}%)`).join(" · ")}</div>`;
}

function flyToArea(area) {
  let pts = W.blocks.filter((b) => b.code === area).flatMap((b) => b.outline);
  if (!pts.length) pts = E.key.map((_, i) => i).filter((i) => E.area[i] === area).map((i) => [E.x[i], E.y[i]]);
  if (!pts.length) return;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 40);
  flyTo(v3(cx, cy, heightAt(cx, cy)), span * 1.25, 0.7);
}

function revealInTree(ei) {
  const area = document.querySelector(`#tree details[data-area="${areaOf(ei)}"]`);
  if (!area) return;
  area.parentElement.closest("details").open = true;
  fillArea(area, areaOf(ei));
  if (!area.open) { area.dataset.quiet = "1"; area.open = true; }
  const [cat, sub] = categorise(ei);
  const cd = [...area.children].find((x) => x.dataset && x.dataset.cat === cat);
  if (!cd) return;
  cd.fill(); cd.open = true;
  let list = cd;
  if (sub) {
    list = [...cd.children].find((x) => x.dataset && x.dataset.sub === sub);
    if (!list) return;
    list.fill(); list.open = true;
  }
  const pos = tree[areaOf(ei)][cat][sub ?? ""].indexOf(ei);
  list.renderUpTo(pos + 1);
  const row = list.querySelector(`:scope > .ent[data-ei="${ei}"]`);
  if (row) { openDetail(row, ei); row.scrollIntoView({ block: "center", behavior: "smooth" }); }
}

$("search").addEventListener("input", (e) => {
  const q = e.target.value.trim().toLowerCase();
  const out = $("results");
  out.innerHTML = "";
  if (q.length < 2) return;
  const hits = [];
  for (let i = 0; i < E.key.length && hits.length < 40; i++) {
    if (E.code[i].toLowerCase().includes(q) || E.name[i].toLowerCase().includes(q)) hits.push(i);
  }
  for (const i of hits) {
    const r = el("div", { innerHTML: `${E.code[i]} <span class="muted">${E.name[i]} · ${E.area[i]}</span>` });
    r.addEventListener("click", () => { out.innerHTML = ""; e.target.value = ""; select(i); });
    out.append(r);
  }
  if (!hits.length) out.append(el("div", { className: "muted", textContent: "No match" }));
});

// --- legend, header, live updates ----------------------------------------------------------

function legend(mode) {
  const health = ["ok", "stale", "no data"].map((k) => `<span class="badge" style="background:${HEALTH_COLOUR[k]}">${k}</span>`).join(" ");
  if ($("show") && $("show").value !== "natural") {
    const view = $("show").value === "known" ? "known to the estate (scouting)" : "truth (simulator)";
    const keys = Object.keys(STATUS_COLOUR).filter((k) => $("show").value === "known" || k !== "unknown");
    $("legend").innerHTML = `<b>Health · ${view}${H ? ` · ${H.day}` : ""}</b> ${keys.map((k) => `<span class="badge" style="background:${STATUS_COLOUR[k]}">${k}</span>`).join(" ")} · lights: <span class="badge" style="background:#3fae5a">good</span> <span class="badge" style="background:#e2a03a">fair</span> <span class="badge" style="background:#d0453a">poor</span>`;
    return;
  }
  if (mode === "blocks") { $("legend").innerHTML = `Sensor stations: ${health}`; return; }
  const s = RAMPS[mode].stops;
  $("legend").innerHTML = `${s[0][0]}<span class="ramp" style="background:linear-gradient(90deg,${s.map((x) => x[1]).join(",")})"></span>${s[s.length - 1][0]} ${RAMPS[mode].unit} · Stations: ${health}`;
}

function header() {
  const c = state.clock, w = state.weather;
  $("clock-time").textContent = new Date(state.as_of).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }) + " IST";
  $("clock-speed").textContent = c ? (c.running ? `${Number(c.speed).toLocaleString()}×` : "paused") : "";
  $("live-dot").className = "dot " + (c && c.running ? "live" : "paused");
  const n = (v, d, u) => (v === null || v === undefined ? "—" : `${Number(v).toFixed(d)}${u}`);
  $("weather").innerHTML = [["Air", n(w.air_temperature, 1, " °C")], ["Humidity", n(w.relative_humidity, 0, " %")],
    ["Rain 15 min", n(w.rainfall, 1, " mm")], ["Wind", n(w.wind_speed, 1, " m/s")],
    ["Reservoir", n(state.water.reservoir_level_m, 2, " m")]].map(([k, v]) => `<span class="muted">${k} <b>${v}</b></span>`).join("");
}

function connect() {
  const es = new EventSource("/api/stream");
  es.addEventListener("state", (e) => {
    state = JSON.parse(e.data);
    weatherFromState();
    updateReadings();
    header();
    paintStations();
    if ($("ground").value !== "blocks") paintGround();
    if (openAttrs && performance.now() - detailAt > 5000) refreshDetail();
    const day = new Date(state.as_of).toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
    if (day !== healthDay) { healthDay = day; loadHealth(); } // a new estate day: new health picture
  });
  es.onerror = () => { $("live-dot").className = "dot"; $("clock-time").textContent = "reconnecting…"; };
}

$("ground").addEventListener("change", paintGround);
$("movement").addEventListener("change", () => { live.lastPoll = 0; });
function setTrees(on) {
  $("canopy").checked = on;
  $("canopy").dispatchEvent(new Event("change"));
}
let lastShow = "natural";
$("show").addEventListener("change", () => {
  // entering a health view: lower the shade canopy so the coffee's colours show; leaving: restore
  if (lastShow === "natural" && mode() !== "natural") setTrees(false);
  if (lastShow !== "natural" && mode() === "natural") setTrees(true);
  lastShow = mode();
  const was = H && H.view;
  const want = ["known", "twin"].includes(mode()) ? mode() : "truth";
  if (want !== was) loadHealth(); else paintHealth();
});
$("canopy").addEventListener("change", (e) => {
  for (const m of canopy) m.visible = e.target.checked;
  // hidden crowns must not catch clicks either
  for (const m of canopy) { const k = pickables.indexOf(m); if (!e.target.checked && k >= 0) pickables.splice(k, 1); else if (e.target.checked && k < 0) pickables.push(m); }
});
$("reset").addEventListener("click", wholeEstate);
$("toggle-nav").addEventListener("click", () => $("nav").classList.toggle("open"));

// --- the living estate's clock (only when running under `python -m coffwe.live`) ----------

let estate = null;
async function estateStatus() {
  try { estate = await (await fetch("/api/estate")).json(); } catch { return; }
  $("estate-controls").hidden = !estate.live;
  if (!estate.live) return;
  $("pause").textContent = estate.running ? "⏸" : "▶";
  const sp = String(Math.round(estate.speed));
  if ([...$("speed").options].some((o) => o.value === sp)) $("speed").value = sp;
  $("behind").textContent = estate.behind_hours > 1 ? `simulating… ${Math.round(estate.behind_hours)} h behind` : "";
  if (estate.error) { // the estate couldn't write its records: say so, don't fail quietly
    $("behind").innerHTML = `<span class="badge nodata" title="${estate.error.error.replaceAll('"', "'")}">⚠ estate records not being written</span>`;
  }
}
async function setClock(body) {
  const r = await fetch("/api/estate/clock", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (r.ok) estate = { live: true, ...(await r.json()) };
  estateStatus();
}
$("pause").addEventListener("click", () => setClock({ running: !(estate && estate.running) }));
$("speed").addEventListener("change", (e) => setClock({ speed: Number(e.target.value) }));
setInterval(estateStatus, 3000);

// --- Nature panel: you play the weather and the pests (the simulator side) --------------------

let catalog = null;
let pickSpot = null; // {x, y} chosen on the map, or null = a random bush
let picking = false;

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const out = await r.json();
  if (!r.ok) throw new Error(out.detail || r.statusText);
  return out;
}
const fmtTime = (iso) => new Date(iso).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });

function describe(c) {
  const p = c.params;
  switch (c.kind) {
    case "weather_sliders": return `Weather sliders: ${p.temp_c >= 0 ? "+" : ""}${p.temp_c} °C, rain ${p.rain_pct}%, cloud ${p.cloud_pct}%, wind ${p.wind_pct}%, humidity ${p.humidity_pct >= 0 ? "+" : ""}${p.humidity_pct}%`;
    case "scenario": return `Scenario: ${p.name.replaceAll("_", " ")}`;
    case "climate_shift": return `Climate shift: ${p.temp_c >= 0 ? "+" : ""}${p.temp_c} °C, rain ${p.rain_pct}%`;
    case "weather_plan": return `Weather calendar: ${p.what === "rain" ? `${p.mm} mm rain` : p.what.replaceAll("_", " ")}`;
    case "outbreak": return `Outbreak: ${p.pest.replaceAll("_", " ")}${p.block ? ` in ${p.block}` : ""}`;
    default: return `${c.kind}: ${JSON.stringify(p)}`;
  }
}

async function refreshControls() {
  if (!estate) await estateStatus();
  if (!estate || !estate.live) return;
  catalog = await (await fetch("/api/estate/controls")).json();
  const box = $("nature-log");
  const mine = catalog.controls.filter((c) => c.side === "nature");
  box.innerHTML = mine.length ? "" : "<p class='note'>Nothing changed yet — nature is running its own course.</p>";
  for (const c of mine.slice(0, 30)) {
    const res = Object.keys(c.result || {}).length ? ` · ${Object.entries(c.result).filter(([k]) => !["x", "y"].includes(k)).map(([k, v]) => `${k.replaceAll("_", " ")} ${v}`).join(", ")}` : "";
    const div = el("div", { className: "ctl", innerHTML: `${c.status === "active" ? `<button data-cancel="${c.id}" type="button">Stop</button>` : ""}<b>${describe(c)}</b>
      <div class="meta">#${c.id} · ${c.status} · from ${fmtTime(c.start)}${c.end ? ` to ${fmtTime(c.end)}` : " on"}${res}</div>` });
    box.append(div);
  }
  box.querySelectorAll("[data-cancel]").forEach((b) => b.addEventListener("click", async () => {
    await fetch(`/api/estate/controls/${b.dataset.cancel}`, { method: "DELETE" });
    refreshControls();
  }));
}

function sliderValues() {
  return { temp_c: Number($("s-temp").value), rain_pct: Number($("s-rain").value), cloud_pct: Number($("s-cloud").value),
    wind_pct: Number($("s-wind").value), humidity_pct: Number($("s-hum").value) };
}
for (const inp of document.querySelectorAll(".drawer input[type=range]")) {
  const show = () => { inp.nextElementSibling.textContent = inp.value; };
  inp.addEventListener("input", show);
  show();
}
async function act(fn) {
  try { await fn(); refreshControls(); } catch (e) { alert(e.message); }
}
$("open-nature").addEventListener("click", async () => {
  $("nature").hidden = !$("nature").hidden;
  if (!$("nature").hidden) {
    await refreshControls();
    if (!$("scenario").options.length) {
      for (const [k, v] of Object.entries(catalog.scenarios)) $("scenario").append(el("option", { value: k, textContent: k.replaceAll("_", " ") }));
      $("scenario").dispatchEvent(new Event("change"));
      for (const b of [...new Set(W.blocks.filter((x) => x.code !== "CORE").map((x) => x.code))].sort((p, q) => Number(p.slice(1)) - Number(q.slice(1)))) $("pest-block").append(el("option", { value: b, textContent: b }));
      $("w-date").value = new Date(catalog.estate_now).toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
    }
  }
});
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => { $(b.dataset.close).hidden = true; }));
$("scenario").addEventListener("change", (e) => {
  const sc = catalog && catalog.scenarios[e.target.value];
  if (sc) { $("scenario-about").textContent = sc.about; $("scenario-days").value = sc.days; }
});
$("sliders-apply").addEventListener("click", () => act(() => post("/api/estate/controls", { kind: "weather_sliders", params: sliderValues() })));
$("sliders-reset").addEventListener("click", () => act(async () => {
  for (const c of catalog.controls.filter((x) => x.kind === "weather_sliders" && x.status === "active")) {
    await fetch(`/api/estate/controls/${c.id}`, { method: "DELETE" });
  }
  for (const [id, v] of [["s-temp", 0], ["s-rain", 100], ["s-cloud", 0], ["s-wind", 100], ["s-hum", 0]]) { $(id).value = v; $(id).dispatchEvent(new Event("input")); }
}));
$("scenario-go").addEventListener("click", () => act(() => post("/api/estate/controls", { kind: "scenario", params: { name: $("scenario").value }, days: Number($("scenario-days").value) })));
$("climate-go").addEventListener("click", () => act(() => post("/api/estate/controls", { kind: "climate_shift", params: { temp_c: Number($("c-temp").value), rain_pct: Number($("c-rain").value) } })));
$("w-add").addEventListener("click", () => act(() => {
  const what = $("w-what").value, amount = Number($("w-amount").value);
  const start = `${$("w-date").value}T00:00:00+05:30`;
  if (what === "rain") return post("/api/estate/controls", { kind: "weather_plan", params: { what, mm: amount }, start, days: 1 });
  return post("/api/estate/controls", { kind: "weather_plan", params: { what }, start, days: what === "cloudburst" ? 1 : amount });
}));
$("pest-pick").addEventListener("click", () => {
  picking = true;
  document.body.classList.add("picking");
  $("pest-spot").textContent = "click on the map…";
});
$("pest-go").addEventListener("click", () => act(async () => {
  const params = { pest: $("pest").value, block: $("pest-block").value, severity: Number($("pest-sev").value), radius_m: Number($("pest-radius").value) };
  if (pickSpot) Object.assign(params, pickSpot);
  const c = await post("/api/estate/controls", { kind: "outbreak", params });
  pickSpot = null;
  $("pest-spot").textContent = "a random bush";
  return c;
}));
// picking a spot: the next click on the land sets it (and the block it falls in)
canvas.addEventListener("pointerup", (e) => {
  if (!picking) return;
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = ray.intersectObject(terrain, false)[0];
  picking = false;
  document.body.classList.remove("picking");
  if (!hit) { $("pest-spot").textContent = "a random bush"; return; }
  const x = hit.point.x, y = -hit.point.z;
  pickSpot = { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
  const cl = clsAt(x, y);
  if (cl >= 0 && W.blocks[cl].code !== "CORE") $("pest-block").value = W.blocks[cl].code;
  $("pest-spot").textContent = `the spot at ${pickSpot.x} E, ${pickSpot.y} N`;
  marker.position.copy(v3(x, y, heightAt(x, y) + 0.2)); marker.scale.setScalar(6); marker.visible = true;
});
setInterval(() => { if (!$("nature").hidden) refreshControls(); }, 10000);

// --- Manage panel: advisor, policies, fertilizer calendar, orders (the twin side) -----------

const BLOCK_CODES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10"];
const opt = (v, t = v) => `<option value="${v}">${t}</option>`;
function showTab(name) {
  document.querySelectorAll("#manage .tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll("#manage .tab").forEach((t) => { t.hidden = t.id !== `tab-${name}`; });
  ({ advisor: loadAdvice, policies: loadPolicies, fertilizer: loadFertilizer, orders: orderFields, whatif: loadWhatIf, mlog: loadManageLog })[name]();
}
document.querySelectorAll("#manage .tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
$("open-manage").addEventListener("click", async () => {
  $("manage").hidden = !$("manage").hidden;
  if (!$("manage").hidden) {
    if (!estate) await estateStatus();
    const now = catalog ? catalog.estate_now : new Date().toISOString();
    $("o-date").value = new Date(now).toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
    showTab([...document.querySelectorAll("#manage .tabs button")].find((b) => b.classList.contains("on")).dataset.tab);
  }
});

async function sendOrder(params, start, note) {
  await post("/api/estate/controls", { kind: "order", params, start, note });
}
const describeOrder = (o) => ({
  spray: `spray ${o.product} on ${o.block}`, fertilize: `${o.kg_per_ha} kg/ha ${o.product} on ${o.block}`,
  irrigate: `irrigate ${o.block} with ${o.mm} mm`, pick: `${o.pickers} pickers to ${o.block}`,
  replant: `replant the gaps in ${o.block}`, soil_test: `soil test ${o.block === "all" ? "every block" : o.block}`,
  service: `service ${o.asset}`, hive: `${o.do} hive ${o.hive}`, glean: `glean ${o.block} (collect the fallen berries)`,
  sensor_service: `${o.job} ${o.sensor || o.station}` })[o.action] || JSON.stringify(o);

async function loadAdvice() {
  const box = $("advice");
  box.innerHTML = "<p class='muted'>Thinking…</p>";
  const d = await (await fetch("/api/advisor")).json();
  if (!d.recommendations.length) { box.innerHTML = `<p class="note">Nothing needs doing as of ${d.day}. 🌱</p>`; return; }
  box.innerHTML = `<p class="note">As of ${d.day}: ${d.recommendations.length} recommendations.</p>`;
  for (const r of d.recommendations) {
    const div = el("div", { className: `rec ${r.severity}` });
    div.innerHTML = `<span class="sev ${r.severity}">${r.severity}</span> <b>${r.title}</b> · ${r.target}
      <div class="ev">${r.evidence}</div>
      <details><summary class="muted">Signs & why</summary><div class="note">${r.signs}<br>${r.why}</div></details>
      <ul>${r.actions.map((a, k) => `<li>${a.do} <span class="muted">(${a.when})</span>${a.order ? ` <button data-k="${k}" type="button">Do it: ${describeOrder(a.order)}</button>` : ""}</li>`).join("")}</ul>`;
    div.querySelectorAll("button[data-k]").forEach((b) => b.addEventListener("click", () => act(async () => {
      await sendOrder(r.actions[b.dataset.k].order, null, `advisor: ${r.title} (${r.target})`);
      b.textContent = "✓ sent";
      b.disabled = true;
    })));
    box.append(div);
  }
}

async function loadPolicies() {
  const d = await (await fetch("/api/estate/policies")).json();
  const box = $("policy-form");
  box.innerHTML = "";
  for (const g of d.groups) {
    const sec = el("div");
    sec.innerHTML = `<h4>${g.group}</h4>`;
    for (const it of g.items) {
      const row = el("div", { className: "pol" });
      const cur = it.current;
      let input;
      if (it.choices) input = `<select data-key="${it.key}" data-choice="1">${it.choices.map((c) => `<option ${c === cur ? "selected" : ""}>${c}</option>`).join("")}</select>`;
      else if (typeof it.default === "boolean") input = `<input type="checkbox" data-key="${it.key}" ${cur ? "checked" : ""}>`;
      else if (typeof it.default === "number" || it.default === null) input = `<input type="number" step="any" data-key="${it.key}" value="${cur ?? ""}" placeholder="—">`;
      else input = `<input type="text" data-key="${it.key}" value='${JSON.stringify(cur)}'>`;
      const changed = JSON.stringify(cur) !== JSON.stringify(it.default) ? " <span class='tag'>changed</span>" : "";
      row.innerHTML = `<label>${it.label}${changed}</label>${input}${it.help ? `<div class="help">${it.help}</div>` : ""}`;
      sec.append(row);
    }
    const save = el("button", { className: "primary", type: "button", textContent: `Apply ${g.group.toLowerCase()} changes` });
    save.addEventListener("click", () => act(async () => {
      const params = {};
      for (const inp of sec.querySelectorAll("[data-key]")) {
        const it = g.items.find((x) => x.key === inp.dataset.key);
        let v = inp.dataset.choice ? inp.value : inp.type === "checkbox" ? inp.checked : inp.type === "number" ? (inp.value === "" ? null : Number(inp.value)) : JSON.parse(inp.value);
        if (JSON.stringify(v) !== JSON.stringify(it.current)) params[it.key] = v;
      }
      if (!Object.keys(params).length) throw new Error("Nothing changed in this group.");
      await post("/api/estate/controls", { kind: "policy", params, note: g.group });
      loadPolicies();
    }));
    const buttons = el("div", { className: "row" });
    buttons.append(save);
    sec.append(buttons);
    box.append(sec);
  }
}

let fert = null;
async function loadFertilizer() {
  fert = await (await fetch("/api/estate/fertilizer")).json();
  drawCalendar(fert.calendar);
  $("fert-products").innerHTML = "<h4>Products</h4>" + Object.entries(fert.products).map(([k, v]) => `<b>${v.name}</b>: ${v.about}`).join("<br>");
}
function drawCalendar(entries) {
  const products = Object.entries(fert.products).map(([k, v]) => opt(k, v.name)).join("");
  $("fert-table").innerHTML = "<tr><th>Month</th><th>Day</th><th>Product</th><th>kg/ha</th><th>Every (y)</th><th>Why</th><th></th></tr>" +
    entries.map((e, k) => `<tr data-k="${k}"><td><input type="number" min="1" max="12" value="${e.month}" data-f="month"></td>
      <td><input type="number" min="1" max="31" value="${e.day}" data-f="day"></td>
      <td><select data-f="product">${products}</select></td>
      <td><input type="number" min="1" value="${e.kg_per_ha}" data-f="kg_per_ha"></td>
      <td><input type="number" min="1" value="${e.every_years || 1}" data-f="every_years"></td>
      <td><input type="text" value="${e.why || ""}" data-f="why"></td><td><button data-del="${k}" type="button">✕</button></td></tr>`).join("");
  $("fert-table").querySelectorAll("tr[data-k]").forEach((tr) => { tr.querySelector("[data-f=product]").value = entries[tr.dataset.k].product; });
  $("fert-table").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => {
    const cur = readCalendar(); cur.splice(Number(b.dataset.del), 1); drawCalendar(cur);
  }));
}
function readCalendar() {
  return [...$("fert-table").querySelectorAll("tr[data-k]")].map((tr) => {
    const v = (f) => tr.querySelector(`[data-f=${f}]`).value;
    return { month: Number(v("month")), day: Number(v("day")), product: v("product"), kg_per_ha: Number(v("kg_per_ha")), every_years: Number(v("every_years")), why: v("why") };
  });
}
$("fert-add").addEventListener("click", () => drawCalendar([...readCalendar(), { month: 6, day: 15, product: "VERMICOMPOST", kg_per_ha: 1000, every_years: 1, why: "" }]));
$("fert-reset").addEventListener("click", () => drawCalendar(fert.default));
$("fert-save").addEventListener("click", () => act(async () => {
  await post("/api/estate/controls", { kind: "fertilizer_plan", params: { entries: readCalendar() }, note: "fertilizer calendar" });
  loadFertilizer();
}));

function orderFields() {
  const a = $("o-action").value;
  const blocks = (all = false) => `<select data-o="block">${all ? opt("all", "every block") : ""}${BLOCK_CODES.map((b) => opt(b)).join("")}</select>`;
  const hives = Array.from({ length: 24 }, (_, i) => `HV-${String(i + 1).padStart(2, "0")}`);
  const machines = E ? E.key.map((k, i) => [k, i]).filter(([k]) => k.startsWith("asset:")).map(([, i]) => opt(E.code[i], `${E.code[i]} · ${E.name[i]}`)).join("") : "";
  const products = fert ? Object.entries(fert.products).map(([k, v]) => opt(k, v.name)).join("") : ["VERMICOMPOST", "NEEM-CAKE", "ROCK-PHOS", "MOP", "DOLOMITE"].map((k) => opt(k)).join("");
  $("o-fields").innerHTML = {
    irrigate: `${blocks()} with <input data-o="mm" type="number" value="25" min="1" max="100"> mm`,
    spray: `${blocks()} with <select data-o="product">${opt("bordeaux", "1% Bordeaux mixture")}${opt("beauveria", "Beauveria bassiana")}</select>`,
    fertilize: `${blocks()} <select data-o="product">${products}</select> <input data-o="kg_per_ha" type="number" value="100" min="1"> kg/ha`,
    pick: `<input data-o="pickers" type="number" value="10" min="1" max="60"> pickers to ${blocks()}`,
    hive: `<select data-o="hive">${hives.map((h) => opt(h)).join("")}</select> <select data-o="do">${opt("harvest", "harvest honey")}${opt("feed", "feed sugar")}${opt("requeen", "requeen")}</select>`,
    service: `<select data-o="asset">${machines}</select>`,
    replant: blocks(),
    soil_test: blocks(true),
    sensor_service: `${stationSelect("station")} <select data-o="sensor">${opt("", "the whole station")}</select> <select data-o="job">${opt("clean", "clean (rain gauge)")}${opt("recalibrate", "recalibrate")}${opt("replace", "replace the sensor")}${opt("battery", "new battery")}${opt("radio", "fix the radio")}</select>`,
  }[a];
  if (a === "sensor_service") {
    const st = $("o-fields").querySelector('[data-o="station"]'), sn = $("o-fields").querySelector('[data-o="sensor"]');
    const fill = () => { sn.innerHTML = opt("", "the whole station") + sensorsOf(st.value).map((c) => opt(c, c.slice(st.value.length + 1).replaceAll("_", " "))).join(""); };
    st.addEventListener("change", fill); fill();
  }
}
$("o-action").addEventListener("change", orderFields);
$("o-send").addEventListener("click", () => act(async () => {
  const params = { action: $("o-action").value };
  for (const f of $("o-fields").querySelectorAll("[data-o]")) {
    if (f.value === "" && f.dataset.o === "sensor") continue; // (the whole station)
    params[f.dataset.o] = f.type === "number" ? Number(f.value) : f.value;
  }
  const today = new Date(catalog ? catalog.estate_now : Date.now()).toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
  const start = $("o-date").value && $("o-date").value !== today ? `${$("o-date").value}T00:00:00+05:30` : null;
  await sendOrder(params, start, "your order");
  showTab("mlog");
}));

async function loadManageLog() {
  await refreshControls();
  const box = $("manage-log");
  const mine = catalog.controls.filter((c) => c.side === "manage");
  box.innerHTML = mine.length ? "" : "<p class='note'>No management changes yet — the estate runs on its default rules.</p>";
  for (const c of mine.slice(0, 40)) {
    const what = c.kind === "order" ? `Order: ${describeOrder(c.params)}` : c.kind === "policy" ? `Policy: ${Object.entries(c.params).map(([k, v]) => `${k.replaceAll("_", " ")} = ${JSON.stringify(v)}`).join(", ")}` : `Fertilizer calendar (${c.params.entries.length} entries)`;
    const res = Object.keys(c.result || {}).length ? ` · ${Object.entries(c.result).map(([k, v]) => `${k.replaceAll("_", " ")} ${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ")}` : "";
    const div = el("div", { className: "ctl", innerHTML: `${c.status === "active" ? `<button data-cancel="${c.id}" type="button">${c.kind === "order" ? "Cancel" : "Revert"}</button>` : ""}<b>${what}</b>
      <div class="meta">#${c.id} · ${c.status} · ${c.note || ""} · from ${fmtTime(c.start)}${res}</div>` });
    box.append(div);
  }
  box.querySelectorAll("[data-cancel]").forEach((b) => b.addEventListener("click", async () => {
    await fetch(`/api/estate/controls/${b.dataset.cancel}`, { method: "DELETE" });
    loadManageLog();
  }));
}

// --- the working estate: people, cattle and vehicles moving (simulator truth) ----------------

const live = { agents: new Map(), known: new Map(), lastPoll: 0, polling: false };
const tracked = () => $("movement").value === "known";
const zoneRings = new Map();
let lorry = null, mist = null;
const herd = new Map(); // elephants, created when a herd visits

async function pollAgents() {
  if (live.polling || !estate || !estate.live) return;
  live.polling = true;
  try {
    if (tracked()) {
      const k = await (await fetch("/api/agents?view=known")).json();
      live.known.clear();
      for (const r of k.known) live.known.set(r.key, r);
    }
    const ahead = Math.max(5, Math.min(120, Math.round(((estate.speed || 1) * 20) / 60)));
    const d = await (await fetch(`/api/agents?ahead_min=${ahead}`)).json();
    live.agents.clear();
    const first = live.agents.size === 0;
    for (const a of d.agents) live.agents.set(a.key, a);
    for (const [key, o] of herd) if (!live.agents.has(key)) o.visible = false;
    live.irrigating = d.irrigating || [];
    updateLiveDetail();
    if (first && selected >= 0 && live.agents.has(E.key[selected])) select(selected, { fromTree: true });
  } finally { live.polling = false; live.lastPoll = performance.now(); }
}

function trackAt(a, t) {
  // interpolate the minute-by-minute track at estate time t (ms); null = off the estate
  const tr = a.track;
  if (!tr || !tr.length) return a.visible ? { x: a.x, y: a.y, act: a.activity, dx: 0, dy: 0 } : null;
  let i = tr.findIndex((p) => p[0] > t);
  if (i === -1) i = tr.length;
  const p0 = tr[Math.max(0, i - 1)], p1 = tr[Math.min(tr.length - 1, i)];
  if (p0[3] === "away") return null;
  const u = p1[0] > p0[0] ? Math.max(0, Math.min(1, (t - p0[0]) / (p1[0] - p0[0]))) : 0;
  return { x: p0[1] + (p1[1] - p0[1]) * u, y: p0[2] + (p1[2] - p0[2]) * u, act: p0[3], dx: p1[1] - p0[1], dy: p1[2] - p0[2],
    worked: p0[4], kg: p0[5], carrying: p0[6], breaks: p0[7], walked: p0[8] };
}

function placeTracked() {
  // tracked view: only what the badges, GPS units and collars have reported
  const inZone = new Map();
  for (const ring of zoneRings.values()) ring.visible = false;
  for (const [key, a] of live.agents) {
    const ei = entIndex.get(key);
    const obj = ei !== undefined ? objOf[ei] : key === "vehicle:LORRY" ? lorry : null;
    if (key === "flock:HENS" && henMesh) henMesh.visible = false;
    if (!obj) continue;
    const k = live.known.get(key);
    obj.visible = !!k;
    if (!k) continue;
    let { x, y } = k;
    if (k.zone && !k.device.startsWith("GPS") && !k.device.startsWith("COLLAR")) {
      const n = inZone.get(k.zone) || 0; // spread the people heard in a zone around its centre
      inZone.set(k.zone, n + 1);
      const ang = n * 2.399, r = Math.min(k.radius_m * 0.6, 3 + 2.2 * Math.sqrt(n));
      x += r * Math.cos(ang); y += r * Math.sin(ang);
      let ring = zoneRings.get(k.zone);
      if (!ring) {
        ring = new THREE.Mesh(new THREE.RingGeometry(0.96, 1, 64), new THREE.MeshBasicMaterial({ color: 0x7fb3d5, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthTest: false }));
        ring.rotation.x = -Math.PI / 2; ring.renderOrder = 9; scene.add(ring); zoneRings.set(k.zone, ring);
      }
      ring.position.copy(v3(k.x, k.y, heightAt(k.x, k.y) + 1)); ring.scale.setScalar(k.radius_m); ring.visible = true;
    }
    obj.position.copy(v3(x, y, heightAt(x, y)));
    obj.rotation.z = 0;
    if (ei !== undefined) { E.x[ei] = x; E.y[ei] = y; E.z[ei] = heightAt(x, y); }
  }
  if (mist) mist.visible = false;
}

function animateAgents(nowMs) {
  if (!live.agents.size || !E) return;
  if (tracked()) { placeTracked(); return; }
  for (const ring of zoneRings.values()) ring.visible = false;
  const t = estateMs();
  const wave = Math.sin(nowMs / 140);
  const sprayers = [];
  for (const [key, a] of live.agents) {
    let obj;
    if (key === "vehicle:LORRY") {
      if (!lorry) { lorry = models.objectOf(models.machine("LORRY")); scene.add(lorry); }
      obj = lorry;
    } else if (a.kind === "elephant") {
      if (!herd.has(key)) {
        const o = models.objectOf(models.elephant(key.endsWith(":0") && hash(key.length * 7) > 0.3));
        o.scale.setScalar(0.85 + 0.3 * hash(key.charCodeAt(key.length - 1)));
        scene.add(o); herd.set(key, o);
      }
      obj = herd.get(key);
    } else if (key === "flock:HENS") {
      const p = trackAt(a, t);
      if (henMesh) henMesh.visible = !!p;
      if (p && henMesh) {
        henMesh.userData.idx.forEach((ei, id) => {
          dummy.position.copy(v3(p.x + (hash(id) - 0.5) * 12 + Math.sin(nowMs / 900 + id) * 0.6, p.y + (hash(id + 50) - 0.5) * 8, heightAt(p.x, p.y)));
          dummy.rotation.set(0, hash(id + 9) * 6.28 + Math.sin(nowMs / 700 + id), 0); dummy.scale.setScalar(1);
          dummy.updateMatrix(); henMesh.setMatrixAt(id, dummy.matrix);
        });
        henMesh.instanceMatrix.needsUpdate = true;
      }
      continue;
    } else {
      const ei = entIndex.get(key);
      if (ei === undefined) continue;
      obj = objOf[ei];
      if (!obj) continue;
    }
    const p = trackAt(a, t);
    obj.visible = !!p;
    if (!p) continue;
    const z = heightAt(p.x, p.y);
    obj.position.copy(v3(p.x, p.y, z));
    if (Math.hypot(p.dx, p.dy) > 0.05) obj.rotation.y = Math.atan2(p.dy, p.dx);
    const act = p.act || "";
    if (a.kind === "worker") {
      obj.position.y += act === "picking" ? 0.04 * wave : 0;
      obj.rotation.z = act === "picking" ? 0.12 + 0.05 * wave : act.startsWith("sheltering") ? 0.0 : 0;
      if (act.startsWith("spraying")) sprayers.push(obj.position);
    } else if (a.kind === "cow") {
      obj.rotation.z = act === "grazing" ? -0.22 : 0;
    } else if (a.kind === "drone") {
      obj.position.y += 12 + 0.3 * wave; // surveying from above the canopy
    }
    const ei = entIndex.get(key);
    if (ei !== undefined) { E.x[ei] = p.x; E.y[ei] = p.y; E.z[ei] = z; }
  }
  drawMist(sprayers, nowMs);
  if (statusLights && statusLights.visible) {
    statusLights.userData.idx.forEach((ei, id) => {
      dummy.position.copy(lightPos(ei)); dummy.rotation.set(0, 0, 0);
      dummy.scale.setScalar(objOf[ei] && !objOf[ei].visible ? 0 : 1);
      dummy.updateMatrix(); statusLights.setMatrixAt(id, dummy.matrix);
    });
    statusLights.instanceMatrix.needsUpdate = true;
  }
  if (selected >= 0 && marker.visible && live.agents.has(E.key[selected])) {
    const was = marker.position.clone();
    marker.position.copy(base(selected, 0.15));
    if (follow && !flight) { // keep the camera on them as they move
      const move = marker.position.clone().sub(was);
      camera.position.add(move); controls.target.add(move);
    }
    if (selLabel) selLabel.pos.copy(base(selected, extent(selected) + 1));
  }
}

function drawMist(points, nowMs) {
  const N = 40;
  if (!mist) {
    mist = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xe8f4ff, size: 0.25, transparent: true, opacity: 0.6, depthWrite: false }));
    mist.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 20 * 3), 3));
    mist.frustumCulled = false;
    scene.add(mist);
  }
  const arr = mist.geometry.attributes.position.array;
  let n = 0;
  for (const p of points.slice(0, 20)) {
    for (let k = 0; k < N; k++) {
      const s = (nowMs / 400 + k / N) % 1;
      arr.set([p.x + 0.8 + s * 1.6 + Math.sin(k * 7.1) * 0.3 * s, p.y + 0.9 + Math.sin(k * 3.3) * 0.4 * s, p.z + Math.cos(k * 5.7) * 0.5 * s], n * 3);
      n++;
    }
  }
  mist.geometry.setDrawRange(0, n);
  mist.geometry.attributes.position.needsUpdate = true;
  mist.visible = n > 0;
}

const fmtMin = (m) => `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
function liveWorkerHtml(key) {
  const a = live.agents.get(key);
  if (!a) return "";
  if (tracked()) {
    const k = live.known.get(key);
    if (!k) return `<h4>Tracked</h4><p class="note">No tracker report in the last two estate hours.</p>`;
    return `<h4>Tracked · what the estate knows</h4>${table({ device: k.device, where: k.zone ? `zone ${k.zone} (± ${Math.round(k.radius_m)} m)` : `${k.x.toFixed(1)} m E, ${k.y.toFixed(1)} m N (± ${k.radius_m} m)`,
      "last heard": `${k.age_min} min ago` })}`;
  }
  const d = a.day || {};
  const p = trackAt(a, estateMs()); // everything as of the clock, not the estate's look-ahead
  const now = new Date(estateMs()).toLocaleTimeString("en-GB", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit" });
  const started = d.started && d.started <= now ? d.started : "—";
  const ended = d.ended && d.ended <= now ? d.ended : "—";
  const rows = { "doing now": p ? p.act : "not on the estate", "where": d.where || "—", "started": started, "finished": ended,
    "worked": p && p.worked != null ? fmtMin(p.worked) : "—", "breaks": p && p.breaks != null ? fmtMin(p.breaks) : "—" };
  if (a.kind === "worker" && p && (p.kg || p.carrying)) Object.assign(rows, { "picked so far": `${Number(p.kg).toFixed(1)} kg weighed`, "in the basket now": `${Number(p.carrying).toFixed(1)} kg` });
  if (p && p.walked) rows["walked today"] = `${(p.walked / 1000).toFixed(2)} km`;
  if (d.absent) rows["today"] = d.absent;
  if (p) rows["coordinates"] = `${p.x.toFixed(1)} m E, ${p.y.toFixed(1)} m N`;
  if (a.kind !== "worker") { delete rows["started"]; delete rows["finished"]; delete rows["worked"]; delete rows["breaks"]; }
  return `<h4>Live · truth (simulator)</h4>${table(rows)}`;
}
function updateDoing() {
  document.querySelectorAll("[data-doing]").forEach((el2) => {
    const a = live.agents.get(el2.dataset.doing);
    const p = a && trackAt(a, estateMs());
    el2.textContent = p ? ` · ${p.act}${a.day && a.day.where ? ` (${a.day.where})` : ""}` : a ? " · off the estate" : "";
  });
}
function updateLiveDetail() {
  updateDoing();
  if (!openAttrs) return;
  const box = openAttrs.querySelector(".live-agent");
  if (box) box.innerHTML = liveWorkerHtml(E.key[Number(openAttrs.dataset.ei)]);
}

// --- boot --------------------------------------------------------------------------------

async function boot() {
  resize();
  [W, E] = await Promise.all([fetch("/api/world").then((r) => r.json()), fetch("/api/entities").then((r) => r.json())]);
  buildTerrain();
  buildWater();
  buildScenery();
  buildEntities();
  buildPuddles();
  E.key.forEach((k, i) => entIndex.set(k, i));
  const seen = new Set();
  for (const b of W.blocks) {
    if (seen.has(b.code)) continue;
    seen.add(b.code);
    const pts = W.blocks.filter((x) => x.code === b.code).flatMap((x) => x.outline);
    const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length, cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    addLabel(b.code === "CORE" ? "Estate core" : `${b.code} · ${b.name}`, cx, cy, heightAt(cx, cy) + 25);
  }
  for (const b of W.buildings) addLabel(b.label, b.x, b.y, heightAt(b.x, b.y) + b.h + 4, "lbl small", 260);
  buildTree();
  wholeEstate();
  $("loading").classList.add("done");
  await loadHealth();
  estateStatus();
  if (PARAMS.get("show")) { $("show").value = PARAMS.get("show"); $("show").dispatchEvent(new Event("change")); }
  if (!PARAMS.has("nolive")) connect(); // ?nolive: for headless screenshots
  if (PARAMS.get("select")) select(E.key.indexOf(PARAMS.get("select")));
  let last = performance.now();
  renderer.setAnimationLoop((now) => {
    updateWeather(Math.min(0.1, (now - last) / 1000));
    weatherExtras(now);
    if (now - live.lastPoll > (estate && estate.speed > 60 ? 700 : 2000)) pollAgents();
    animateAgents(now);
    last = now;
    stepFlight(now);
    controls.update();
    marker.material.opacity = 0.6 + 0.4 * Math.sin(now / 250);
    updateLabels();
    renderer.render(scene, camera);
  });
}
boot().catch((err) => { $("loading").textContent = `Could not build the estate: ${err}`; console.error(err); });


// --- the twin (M4): estimates +- sd, truth-vs-twin score, reconciliation log -------------

const twin = { est: {}, truth: {}, asOf: null };
async function refreshTwin() {
  try {
    const d = await (await fetch("/api/twin")).json();
    twin.est = d.estimates; twin.asOf = d.as_of;
    const sc = await (await fetch("/api/twin/score")).json();
    twin.truth = {};
    if (sc.available) for (const r of sc.rows) (twin.truth[r.entity] ||= {})[r.attribute] = r.truth;
    twin.score = sc;
    twin.alerts = (await (await fetch("/api/twin/alerts")).json()).alerts;
    twin.fc = await (await fetch("/api/twin/forecasts")).json();
    document.querySelectorAll(".fc-box").forEach((box) => { box.innerHTML = forecastHtml(box.dataset.entities.split(",")); });
    document.querySelectorAll(".station-diag").forEach((box) => { box.innerHTML = stationAlertsHtml(box.dataset.station); });
  } catch (e) { /* the twin process may still be starting */ }
}
setInterval(async () => {
  await refreshTwin();
  if ($("ground").value === "twin_soil") paintGround();
  document.querySelectorAll(".twin-box").forEach((box) => { box.innerHTML = twinHtml(box.dataset.entities.split(",")); });
  if (!$("twin").hidden) renderTwinDrawer();
}, 15000);
refreshTwin();

const TWIN_LABEL = {
  soil_moisture: ["soil water", "m³/m³", 3], available_water: ["available water", "of field capacity", 2],
  probe_bias: ["probe bias", "m³/m³", 3], ripe_kg: ["ripe", "kg", 0], overripe_kg: ["over-ripe", "kg", 0],
  hanging_kg: ["ripe + over-ripe hanging", "kg", 0], green_kg: ["green (this season)", "kg", 0],
  season_left_kg: ["crop still to come", "kg", 0], milk_l_day: ["milk", "L/day", 1],
  weight_kg: ["weight", "kg", 1], strength_frames: ["strength", "frames", 1], stores_kg: ["stores", "kg", 2],
};
function twinHtml(entities) {
  let h = "";
  for (const ent of entities) {
    const e = twin.est[ent];
    if (!e) continue;
    const rows = {};
    for (const [attr, v] of Object.entries(e)) {
      const [label, unit, dp] = TWIN_LABEL[attr] || [attr, "", 2];
      const t = (twin.truth[ent] || {})[attr];
      const fmt = (x) => (unit === "of field capacity" ? `${Math.round(100 * x)}%` : x.toFixed(dp));
      let cell = `${fmt(v.value)} <span class="muted">± ${fmt(2 * v.sd)}${unit === "of field capacity" ? "" : " " + unit}</span>`;
      if (t !== undefined) {
        const inside = Math.abs(v.value - t) <= 2 * v.sd + 1e-9;
        cell += `<div class="muted small">truth ${fmt(t)} ${inside ? "✓ inside" : "✗ outside"}</div>`;
      }
      rows[label] = cell;
    }
    const title = ent.startsWith("crop:") ? `Twin estimate · ${ent.slice(5)} crop` : ent.startsWith("sensor:") ? "Twin estimate · probe" : "Twin estimate";
    h += `<h4>${title} <span class="muted small">(±2σ)</span></h4>${table(rows)}`;
  }
  return h;
}
function twinBox(entities) {
  return `<div class="twin-box" data-entities="${entities.join(",")}">${twinHtml(entities)}</div>`;
}

function paintTwinSoil() {
  const t = W.terrain, col = terrain.geometry.attributes.color;
  const blockColour = W.blocks.map((b) => {
    const e = twin.est[`block:${b.code.replace(/[ab]$/, "")}`];
    if (e && e.soil_moisture) return ramp("soil_moisture", e.soil_moisture.value);
    return new THREE.Color(b.code === "CORE" ? "#a99c7c" : "#8f8f8f");
  });
  const outside = new THREE.Color("#2f4f2a"), ground = new THREE.Color("#a48a62"), res = new THREE.Color("#2a6f97"), c = new THREE.Color();
  for (let k = 0; k < t.cls.length; k++) {
    const cl = t.cls[k];
    if (cl >= 0) c.copy(blockColour[cl]);
    else if (cl === W.classes.estate_ground) c.copy(ground);
    else if (cl === W.classes.reservoir) c.copy(res);
    else c.copy(outside);
    const n = 0.9 + 0.2 * hash(k);
    col.setXYZ(k, c.r * n, c.g * n, c.b * n);
  }
  col.needsUpdate = true;
  legend("soil_moisture");
}

function renderTwinDrawer() {
  const sc = twin.score;
  if (sc && sc.available) {
    const rows = Object.entries(sc.summary).map(([cat, v]) => {
      const cov = v.coverage_2sd, cls = cov >= 0.85 ? "ok" : cov >= 0.6 ? "stale" : "nodata";
      return `<tr><td>${cat}</td><td class="v">${v.rmse < 10 ? v.rmse.toFixed(3) : v.rmse.toFixed(0)}</td><td class="v muted">${v.mean_truth < 10 ? v.mean_truth.toFixed(2) : v.mean_truth.toFixed(0)}</td><td class="v"><span class="badge ${cls}">${Math.round(100 * cov)}%</span></td><td class="v muted">${v.n}</td></tr>`;
    });
    $("score").innerHTML = rows.length
      ? `<table class="score"><tr><th>What</th><th>Error</th><th>Typical size</th><th>Inside ±2σ</th><th>n</th></tr>${rows.join("")}</table><p class="note">As of ${new Date(sc.as_of).toLocaleString("en-IN", { timeZone: "Asia/Kolkata" })} IST. Click a block, cow or hive to see its estimate beside the truth.</p>`
      : "<p class='note'>The twin hasn't written any estimates yet (it starts a minute or two after the estate).</p>";
  } else $("score").innerHTML = "<p class='note'>Scoring needs the live estate.</p>";
}
async function renderRecon() {
  const d = await (await fetch("/api/twin/events?limit=200")).json();
  const only = $("recon-mismatch").checked;
  const CLS = { matched: "ok", open: "stale", unverifiable: "stale", unrecorded: "nodata", unexplained: "nodata", "not done": "nodata" };
  const items = d.events.filter((e) => !only || !["matched", "open"].includes(e.status));
  $("recon").innerHTML = items.length ? items.map((e) => {
    const when = new Date(e.time).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
    const amt = e.amount != null ? ` ${e.amount > 0 ? "+" : ""}${Number(e.amount).toFixed(1)} ${e.unit || ""}` : "";
    const what = e.kind === "order check" ? `Order: ${(e.detail.action || "").replaceAll("_", " ")}` : e.kind;
    return `<div class="ctl"><span class="badge ${CLS[e.status] || "stale"}">${e.status}</span> <b>${e.entity.replace(/^\w+:/, "")}</b> · ${what}${amt}<div class="muted small">${when} · ${e.detail.note || e.detail.source || ""}${e.detail.days ? ` · ${e.detail.days} days` : ""}</div></div>`;
  }).join("") : "<p class='note'>Nothing yet.</p>";
}
function showTwinTab(name) {
  document.querySelectorAll("#twin .tabs button").forEach((b) => b.classList.toggle("on", b.dataset.ttab === name));
  document.querySelectorAll("#twin .ttab").forEach((s) => { s.hidden = s.id !== `ttab-${name}`; });
  if (name === "recon") renderRecon();
  else if (name === "alerts") renderAlerts();
  else if (name === "stores") renderStores();
  else if (name === "forecasts") renderForecasts();
  else if (name === "board") renderBoard();
  else { renderTwinDrawer(); renderDiagnosisScore(); renderScoutScore(); }
}
document.querySelectorAll("#twin .tabs button").forEach((b) => b.addEventListener("click", () => showTwinTab(b.dataset.ttab)));
$("recon-mismatch").addEventListener("change", renderRecon);
$("open-twin").addEventListener("click", async () => {
  $("twin").hidden = !$("twin").hidden;
  if (!$("twin").hidden) { await refreshTwin(); showTwinTab([...document.querySelectorAll("#twin .tabs button")].find((b) => b.classList.contains("on")).dataset.ttab); }
});


// --- M5: stations and their sensors (from the world's entities) -------------------------

function stations() {
  if (!E) return [];
  return E.key.map((k, i) => [k, i]).filter(([k]) => k.startsWith("station:")).map(([, i]) => ({ code: E.code[i], name: E.name[i] }));
}
function sensorsOf(code) { // (the live sensor state knows each sensor's station)
  return state ? Object.entries(state.sensors).filter(([, v]) => v.station === code).map(([c]) => c).sort() : [];
}
function stationSelect(name = "station") {
  return `<select data-o="${name}">${stations().map((s2) => opt(s2.code, `${s2.code} · ${s2.name}`)).join("")}</select>`;
}

// --- Nature: break a sensor --------------------------------------------------------------

function fillFaultForm() {
  const st = $("sf-station");
  if (!st.options.length) for (const s2 of stations()) st.append(el("option", { value: s2.code, textContent: `${s2.code} · ${s2.name}` }));
  const f = $("sf-fault").value, sensors = sensorsOf(st.value);
  const ok = (c) => (f === "clog" ? c.endsWith("-rainfall") : !/-(rainfall|rain_detected|motion_events)$/.test(c));
  $("sf-sensor").innerHTML = ["battery", "radio"].includes(f) ? opt("", "(the whole station)") : sensors.filter(ok).map((c) => opt(c, c.slice(st.value.length + 1).replaceAll("_", " "))).join("") || opt("", "(no such sensor here)");
  $("sf-rate").hidden = f !== "drift";
}
["sf-station", "sf-fault"].forEach((id) => $(id).addEventListener("change", fillFaultForm));
$("open-nature").addEventListener("click", () => setTimeout(fillFaultForm, 50));
$("sf-go").addEventListener("click", () => act(() => {
  const params = { fault: $("sf-fault").value, station: $("sf-station").value };
  if ($("sf-sensor").value) params.sensor = $("sf-sensor").value;
  if (params.fault === "drift") params.rate = Number($("sf-rate").value);
  return post("/api/estate/controls", { kind: "sensor_fault", params });
}));

// --- Twin drawer: alerts, stores, diagnosis score ------------------------------------------

const SEV = { urgent: "nodata", act: "stale", watch: "ok", info: "ok" };
const CAT_ORDER = ["sensor", "station", "block", "harvest", "cow", "hive", "machine", "inventory", "produce"];
async function renderAlerts() {
  const d = await (await fetch("/api/twin/alerts")).json();
  twin.alerts = d.alerts;
  const fmt = (t) => new Date(t).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
  const acted = (a) => (a.detail || {}).actioned;
  // an order that's done, given two days to work, and the problem's still there: back to you
  const open = d.alerts.filter((a) => !a.resolved_at && (!acted(a) || acted(a).stale));
  const actioned = d.alerts.filter((a) => !a.resolved_at && acted(a) && !acted(a).stale);
  const resolved = d.alerts.filter((a) => a.resolved_at);
  const card = (a, extra = "") => `<div class="ctl ${a.resolved_at ? "muted" : ""}"><span class="badge ${a.resolved_at ? "ok" : SEV[a.severity]}">${a.resolved_at ? "resolved" : a.severity}</span> <b>${a.title}</b>${a.quarantine && !a.resolved_at ? ' <span class="tag">quarantined</span>' : ""}
      <div class="small">${a.evidence}</div>
      <div class="muted small">since ${fmt(a.raised_at)}${a.resolved_at ? ` · ${(a.detail || {}).resolved || "resolved"} (${fmt(a.resolved_at)})` : ""}</div>${extra}</div>`;
  // 1. needs attention, by category, with "Do it"
  const by = {};
  for (const a of open) (by[a.category] ||= []).push(a);
  let h = `<h4>Needs attention · ${open.length}</h4>` + (open.length ? CAT_ORDER.filter((c) => by[c]).map((c) => `<div class="muted small">${c}s</div>` + by[c].map((a) => {
    const order = (a.detail || {}).order;
    const again = acted(a) ? `<div class="small">⚠ order #${acted(a).control_id} (${describeOrder(acted(a).order)}) was done on ${fmt(acted(a).at)}, but the twin still sees the problem</div>` : "";
    return card(a, again + (order ? `<button data-alert="${a.id}" type="button">${acted(a) ? "Do it again" : "Do it"}: ${describeOrder(order)}</button>` : ""));
  }).join("")).join("") : "<p class='note'>Nothing needs attention. 🌱</p>");
  // 2. actioned: the order went out; waiting for the twin to see it fixed
  if (actioned.length) {
    h += `<h4>Actioned · ${actioned.length} <span class="muted small">— order sent, waiting for the twin to see it fixed</span></h4>` + actioned.map((a) => {
      const act = a.detail.actioned;
      const st = act.order_status || "sent";
      return card(a, `<div class="small">✓ ${describeOrder(act.order)} · order #${act.control_id} <span class="badge ${st === "done" ? "ok" : st === "cancelled" ? "nodata" : "stale"}">${st === "active" ? "pending" : st}</span> · sent ${fmt(act.at)}</div>`);
    }).join("");
  }
  // 3. recently resolved (on request)
  if ($("alerts-resolved").checked) h += `<h4>Recently resolved · ${resolved.length}</h4>` + (resolved.map((a) => card(a, (a.detail || {}).actioned ? `<div class="small muted">after order #${a.detail.actioned.control_id}</div>` : "")).join("") || "<p class='note'>None in the last few days.</p>");
  $("alerts").innerHTML = h;
  $("alerts").querySelectorAll("[data-alert]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true; b.textContent = "sending…";
    const r = await fetch(`/api/twin/alerts/${b.dataset.alert}/action`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (!r.ok) { alert((await r.json()).detail || "couldn't send the order"); b.disabled = false; b.textContent = "Do it"; return; }
    renderAlerts(); // it moves to "Actioned"
  }));
}
$("alerts-resolved").addEventListener("change", renderAlerts);

async function renderStores() {
  const d = await (await fetch("/api/stores")).json();
  const num = (v, dp = 0) => (v == null ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: dp }));
  const inputs = d.inputs.map((s2) => {
    const low = s2.reorder_level != null && s2.on_hand < s2.reorder_level;
    const need = s2.next_need ? `${num(s2.next_need.kg)} by ${new Date(s2.next_need.on).toLocaleDateString("en-IN", { day: "2-digit", month: "short" })}` : "";
    return `<tr><td>${s2.name}<div class="muted small">${s2.category.replaceAll("_", " ")}</div></td><td class="v">${num(s2.on_hand, 1)} ${s2.unit}${low ? ' <span class="badge nodata">low</span>' : ""}</td><td class="v">${s2.days_of_cover != null ? num(s2.days_of_cover) + " d" : "—"}</td><td class="v">${need}</td></tr>`;
  }).join("");
  const produce = d.produce.length ? d.produce.map((p) => `<tr><td>${p.product}</td><td>${p.stage}</td><td class="v">${p.lots}</td><td class="v">${num(p.fresh_kg)} kg</td><td class="v">${p.dry_kg ? num(p.dry_kg) + " kg" : "—"}</td><td class="v">${p.days_in_stage ?? "—"} d</td></tr>`).join("") : "<tr><td colspan='6' class='muted'>Nothing in stock or in process.</td></tr>";
  $("stores").innerHTML = `<h4>Produce · by stage</h4><table class="score"><tr><th>Product</th><th>Stage</th><th>Lots</th><th>Fresh</th><th>Dry</th><th>Oldest</th></tr>${produce}</table>
    <h4>Inputs · ${d.day}</h4><table class="score"><tr><th>Item</th><th>On hand</th><th>Cover</th><th>Next need</th></tr>${inputs}</table>`;
}

async function renderDiagnosisScore() {
  const d = await (await fetch("/api/twin/diagnosis")).json();
  if (!d.available) { $("diag-score").innerHTML = "<p class='note'>No answer key yet.</p>"; return; }
  const names = { stuck: "stuck sensor", drift: "drifting sensor", clogged: "clogged rain gauge", spike: "spike", brownout: "battery / brownout", radio: "radio fault (12 h+)" };
  const rows = Object.entries(d.faults).map(([k, v]) => `<tr><td>${names[k] || k}</td><td class="v">${v.episodes}</td><td class="v"><span class="badge ${v.caught === v.episodes ? "ok" : v.caught ? "stale" : "nodata"}">${v.caught}</span></td><td class="v">${v.median_delay_h ?? "—"} h</td></tr>`).join("");
  $("diag-score").innerHTML = rows ? `<table class="score"><tr><th>Fault</th><th>Episodes</th><th>Caught</th><th>Median delay</th></tr>${rows}</table><p class="note">Alerts with no fault behind them: <b>${d.alerts_without_a_fault}</b> · network / data outages: <b>${d.network_outages}</b> (most stations silent at once).</p>` : "<p class='note'>No sensor faults in the answer key yet — try Nature → Break a sensor.</p>";
}

// station panels: the twin's diagnosis for this station and its sensors
function stationAlertsHtml(code) {
  const mine = (twin.alerts || []).filter((a) => !a.resolved_at && (a.entity === `station:${code}` || a.entity.startsWith(`sensor:${code}-`)));
  if (!mine.length) return `<h4>Twin diagnosis</h4><p class="note">No faults found.</p>`;
  return `<h4>Twin diagnosis</h4>` + mine.map((a) => `<div class="ctl"><span class="badge ${SEV[a.severity]}">${a.severity}</span> <b>${a.title}</b>${a.quarantine ? ' <span class="tag">quarantined: not used by the twin</span>' : ""}<div class="small">${a.evidence}</div></div>`).join("");
}


// --- M6: the twin's forecasts and the scoreboard -------------------------------------------

const FC_NAME = {
  weather_tmax: "max temp", weather_tmin: "min temp", weather_wet_day: "chance of rain", weather_rain_mm: "rain",
  soil_moisture: "soil water", rust_risk: "rust crosses 15% (4 weeks)", borer_risk: "borer crosses 5% (4 weeks)",
  picking_load: "ripening", yield_jun: "season yield", yield_oct: "season yield", machine_failure: "breakdown (30 days)",
  drying_days: "drying", milk_week: "milk, next 7 days", hive_stores: "stores in 2 weeks",
};
const dShort = (s) => new Date(s).toLocaleDateString("en-IN", { day: "2-digit", month: "short" });
const n0 = (v, dp = 0) => (v == null ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: dp, minimumFractionDigits: dp }));
const pct = (p) => `${Math.round(100 * p)}%`;
const riskBadge = (p) => `<span class="badge ${p >= 0.7 ? "nodata" : p >= 0.5 ? "stale" : "ok"}">${pct(p)}</span>`;
const rng = (r, dp, u = "") => (r.lo != null ? ` <span class="muted">(${n0(Math.max(0, r.lo), dp)}–${n0(r.hi, dp)}${u})</span>` : "");

function fcRows(model, entity) {
  const m = ((twin.fc || {}).models || {})[model] || [];
  return entity ? m.filter((r) => r.entity === entity) : m;
}
function forecastHtml(entities) {
  if (!twin.fc || !twin.fc.made_on) return "";
  let h = "";
  for (const ent of entities) {
    const rows = {};
    if (ent.startsWith("block:")) {
      const s = fcRows("soil_moisture", ent);
      if (s.length) rows["soil water, next 7 days"] = s.map((r) => `${dShort(r.target_day)} <b>${n0(r.value, 3)}</b> <span class="muted">(${pct(Math.max(0, r.detail.available))} avail.)</span>`).join("<br>");
    } else if (ent.startsWith("crop:")) {
      for (const m of ["rust_risk", "borer_risk"]) for (const r of fcRows(m, ent)) rows[FC_NAME[m]] = riskBadge(r.value) + (r.detail.scouted != null ? ` <span class="muted">scouted now ${pct(r.detail.scouted)}</span>` : "");
      const p = fcRows("picking_load", ent);
      if (p.length) rows["ripening, kg per week"] = p.map((r) => `wk ${r.detail.week}: <b>${n0(r.value)}</b>${rng(r, 0)} <span class="muted">twin physics ${n0(r.detail.twin_projection)}</span>`).join("<br>");
      for (const m of ["yield_oct", "yield_jun"]) for (const r of fcRows(m, ent)) rows[`season yield (ML, as of ${dShort(r.detail.asof)})`] = `<b>${n0(r.value)} kg</b>${rng(r, 0, " kg")}${r.detail.twin_kg > 0 ? `<div class="muted small">the twin's crop estimate: ${n0(r.detail.twin_kg)} kg still to come</div>` : ""}`;
    } else if (ent.startsWith("animal:")) {
      for (const r of fcRows("milk_week", ent)) rows["milk, next 7 days"] = `<b>${n0(r.value, 1)} L/day</b>${rng(r, 1)} <span class="muted">last week ${n0(r.detail.last_week, 1)}</span>`;
    } else if (ent.startsWith("hive:")) {
      for (const r of fcRows("hive_stores", ent)) rows[`stores on ${dShort(r.target_day)}`] = `<b>${n0(Math.max(0, r.value), 2)} kg</b>${rng(r, 2, " kg")} <span class="muted">inspected ${n0(r.detail.inspected, 2)} kg</span>`;
    } else if (ent.startsWith("asset:")) {
      for (const r of fcRows("machine_failure", ent)) rows["breakdown within 30 days"] = riskBadge(r.value) + ` <span class="muted">wear ${n0(r.detail.wear_pct)}%</span>`;
    } else if (ent.startsWith("station:")) {
      const code = ent.slice(8);
      const notes = (twin.fc.second_opinion || []).filter((x) => x.sensor.startsWith(code + "-"));
      if (notes.length) rows["learned detector"] = notes.slice(0, 4).map((x) => `${x.sensor.slice(code.length + 1).replaceAll("_", " ")}: looks <b>${x.kind}</b> (${pct(x.p)}) at ${new Date(x.at).toLocaleTimeString("en-IN", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit" })}`).join("<br>") + `<div class="muted small">a second opinion only: M5's rules decide alerts and quarantine</div>`;
    }
    if (Object.keys(rows).length) h += `<h4>Forecast <span class="muted small">(models, made ${dShort(twin.fc.made_on)})</span></h4>${table(rows)}`;
  }
  return h;
}
function fcBox(entities) {
  return `<div class="fc-box" data-entities="${entities.join(",")}">${forecastHtml(entities)}</div>`;
}

async function renderForecasts() {
  const d = await (await fetch("/api/twin/forecasts")).json();
  twin.fc = d;
  if (!d.made_on) { $("forecasts").innerHTML = "<p class='note'>No forecasts yet: the twin makes them each night once a day's books are in (and needs trained models: <code>python -m coffwe.ml train</code>).</p>"; return; }
  const M = d.models;
  let h = `<p class="muted small">Made on the night of ${dShort(d.made_on)}.</p>`;
  // weather: a 7-day strip, the twin's corrected forecast with the district's beside it
  const wx = {};
  for (const m of ["weather_tmax", "weather_tmin", "weather_wet_day", "weather_rain_mm"]) for (const r of M[m] || []) (wx[r.target_day] ||= {})[m] = r;
  const days = Object.keys(wx).sort();
  if (days.length) {
    h += `<h4>Weather · next 7 days</h4><table class="score"><tr><th>Day</th><th>Max</th><th>Min</th><th>Rain chance</th><th>Rain</th></tr>` + days.map((day) => {
      const w = wx[day], dist = (w.weather_tmax || w.weather_wet_day || {}).detail?.district || {};
      return `<tr><td>${dShort(day)}</td><td class="v">${n0(w.weather_tmax?.value, 1)}°<div class="muted small">district ${n0(dist.tmax_c, 1)}°</div></td><td class="v">${n0(w.weather_tmin?.value, 1)}°<div class="muted small">${n0(dist.tmin_c, 1)}°</div></td><td class="v">${w.weather_wet_day ? pct(w.weather_wet_day.value) : "—"}<div class="muted small">${dist.rain_chance != null ? pct(dist.rain_chance) : ""}</div></td><td class="v">${n0(w.weather_rain_mm?.value, 1)} mm<div class="muted small">${n0(dist.rain_mm, 1)} mm</div></td></tr>`;
    }).join("") + `</table><p class="note">Big numbers: the twin's forecast (the district forecast corrected with the estate's own mast). Small: the district forecast as issued.</p>`;
  }
  // soil: which blocks dry out this week
  const soil = M.soil_moisture || [];
  if (soil.length) {
    const blocks = [...new Set(soil.map((r) => r.entity))].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
    h += `<h4>Soil water · available to the bushes</h4><table class="score"><tr><th>Block</th>${[1, 3, 5, 7].map((k) => `<th>+${k} d</th>`).join("")}</tr>` + blocks.map((b) => {
      const mine = soil.filter((r) => r.entity === b);
      return `<tr><td>${b.slice(6)}</td>${[1, 3, 5, 7].map((k) => { const r = mine.find((x) => x.detail.lead === k); const a = r ? r.detail.available : null; return `<td class="v">${a == null ? "—" : `<span class="badge ${a < 0.15 ? "nodata" : a < 0.3 ? "stale" : "ok"}">${pct(Math.max(0, a))}</span>`}</td>`; }).join("")}</tr>`;
    }).join("") + `</table>`;
  }
  // pests
  const risk = [...(M.rust_risk || []).map((r) => ({ ...r, pest: "rust" })), ...(M.borer_risk || []).map((r) => ({ ...r, pest: "borer" }))].sort((a, b) => b.value - a.value);
  if (risk.length) h += `<h4>Pest risk · crossing the spray threshold within 4 weeks</h4><table class="score"><tr><th>Block</th><th>Pest</th><th>Risk</th></tr>` + risk.slice(0, 10).map((r) => `<tr><td>${r.entity.slice(5)}</td><td>${r.pest}</td><td class="v">${riskBadge(r.value)}</td></tr>`).join("") + `</table>`;
  // picking
  const pick = M.picking_load || [];
  if (pick.length) {
    const wk = [1, 2, 3, 4].map((k) => pick.filter((r) => r.detail.week === k));
    h += `<h4>Picking load · cherry ripening per week</h4><table class="score"><tr><th>Week</th><th>Estate total</th><th>Twin physics alone</th><th>Most in</th></tr>` + wk.map((rows, i) => {
      const tot = rows.reduce((s, r) => s + r.value, 0), phys = rows.reduce((s, r) => s + r.detail.twin_projection, 0);
      const top = [...rows].sort((a, b) => b.value - a.value).slice(0, 2).map((r) => `${r.entity.slice(5)} ${n0(r.value / 1000, 1)} t`).join(", ");
      return `<tr><td>${i + 1}</td><td class="v"><b>${n0(tot / 1000, 1)} t</b></td><td class="v">${n0(phys / 1000, 1)} t</td><td>${top}</td></tr>`;
    }).join("") + `</table><p class="note">45 seasonal pickers take roughly 11–15 t a week (Arabica 45, Robusta 60 kg a picker-day).</p>`;
  }
  // yield
  const yl = [...(M.yield_oct || []), ...(M.yield_jun || [])];
  if (yl.length) {
    const tot = yl.reduce((s, r) => s + r.value, 0), twinTot = yl.reduce((s, r) => s + (r.detail.twin_kg || 0), 0);
    h += `<h4>Season yield (cherry)</h4><p>ML forecast <b>${n0(tot / 1000, 1)} t</b> for the season (as of ${dShort(yl[0].detail.asof)})${twinTot > 0 ? ` · the twin's crop estimate: ${n0(twinTot / 1000, 1)} t still to come` : " · the twin's own crop estimate starts once the berries mature (from about October)"}.</p>`;
  }
  // machines, milk, hives, drying
  const mach = (M.machine_failure || []).filter((r) => r.value >= 0.05).sort((a, b) => b.value - a.value);
  h += `<h4>Machines · breakdown risk in 30 days</h4>` + (mach.length ? `<table class="score">${mach.slice(0, 8).map((r) => `<tr><td>${r.entity.slice(6)}</td><td class="v">${riskBadge(r.value)} <span class="muted">wear ${n0(r.detail.wear_pct)}%</span></td></tr>`).join("")}</table>` : "<p class='note'>No machine above 5%.</p>");
  const milk = M.milk_week || [];
  if (milk.length) h += `<h4>Milk · next 7 days</h4><p>Herd: <b>${n0(milk.reduce((s, r) => s + r.value, 0), 1)} L/day</b> <span class="muted">(last week ${n0(milk.reduce((s, r) => s + r.detail.last_week, 0), 1)})</span></p>`;
  const hv = (M.hive_stores || []).sort((a, b) => a.value - b.value);
  if (hv.length) h += `<h4>Hives · stores in 2 weeks (lowest first)</h4><table class="score">${hv.slice(0, 6).map((r) => `<tr><td>${r.entity.slice(5)}</td><td class="v"><b>${n0(Math.max(0, r.value), 2)} kg</b>${rng(r, 2)} <span class="muted">by ${dShort(r.target_day)}</span></td></tr>`).join("")}</table>`;
  const dry = M.drying_days || [];
  if (dry.length) h += `<h4>Drying yard · ${dry.length} batches</h4><table class="score">${dry.sort((a, b) => a.target_day.localeCompare(b.target_day)).slice(0, 8).map((r) => `<tr><td>${r.entity.slice(6)}</td><td class="v">dry by <b>${dShort(r.target_day)}</b> <span class="muted">(${r.detail.days_left} d)</span></td></tr>`).join("")}</table>`;
  $("forecasts").innerHTML = h;
}

async function renderBoard() {
  const d = await (await fetch("/api/twin/scoreboard")).json();
  if (!d.models || !d.models.length) { $("board").innerHTML = "<p class='note'>Nothing to grade yet: forecasts are graded once their day has passed (a day for tomorrow's weather, four weeks for pest risk).</p>"; return; }
  const f = (v, u) => (v == null ? "—" : u === "probability" ? Number(v).toFixed(3) : Number(v).toFixed(u === "m³/m³" ? 4 : u === "kg" ? 0 : 2));
  $("board").innerHTML = `<table class="score"><tr><th>Forecast</th><th>Score</th><th>vs answer key</th><th>vs estate records</th><th>District forecast</th></tr>` + d.models.map((m) => `<tr><td>${m.name}<div class="muted small">${m.unit}</div></td><td>${m.metric}</td><td class="v">${f(m.vs_truth, m.unit)}<div class="muted small">${m.graded_truth} graded${m.events_truth != null ? ` · ${m.events_truth} happened` : ""}</div></td><td class="v">${f(m.vs_records, m.unit)}<div class="muted small">${m.graded_records} graded</div></td><td class="v">${m.district_vs_truth != null ? f(m.district_vs_truth, m.unit) : ""}</td></tr>`).join("") + `</table>
    <p class="note">MAE: average miss in the forecast's units. Brier: for chances, 0 is perfect, 0.25 is a coin toss. The gap between the two columns is what the estate's records hide: a picking register counts what was picked, not what ripened; probes carry their bias.</p>`;
}


// --- M7: what-if --------------------------------------------------------------------------

const WI = { plans: [], policies: null, run: null, timer: null };
const WI_SCEN = { drought: "drought (no rain, hot)", failed_monsoon: "failed monsoon (a third of the rain)", heavy_monsoon: "heavy monsoon (2.5x rain)",
  heat_wave: "heat wave (+5 °C)", harvest_rain: "rain at harvest", storm: "storm", cloudburst: "cloudburst (150 mm)" };
const WI_PESTS = { rust: "leaf rust", borer: "berry borer", stem_borer: "white stem borer", quick_wilt: "quick wilt (pepper)", koleroga: "koleroga (areca)", drying_mould: "mould on the drying yard" };
const WI_KPI = [
  ["Harvest & losses", [["cherry_picked_kg", "coffee cherry picked", "kg", 0], ["cherry_fallen_kg", "cherry fallen (lost)", "kg", 0], ["borer_loss_kg", "lost to the borer", "kg", 0],
    ["pepper_dry_kg", "pepper (dry)", "kg", 0], ["areca_dry_kg", "areca (dry)", "kg", 0], ["honey_kg", "honey", "kg", 1], ["milk_l", "milk", "L", 0]]],
  ["Costs & resources", [["water_pumped_m3", "water pumped", "m³", 0], ["reservoir_end_m3", "reservoir at the end", "m³", 0], ["irrigation_mm", "irrigation given", "mm", 0],
    ["fertilizer_kg", "fertilizer used", "kg", 0], ["biocontrol_kg", "sprays used", "kg", 1], ["diesel_l", "diesel", "L", 0], ["labour_days", "labour", "worker-days", 0],
    ["scouting_person_days", "scouting by people", "person-days", 0], ["drone_days", "drone flying days", "days", 0], ["rover_days", "rover working days", "days", 0]]],
  ["Risks", [["stress_block_days", "drought-stressed block-days", "", 0], ["peak_rust", "peak rust (share of leaves)", "", 3], ["peak_borer", "peak borer (share of berries)", "", 3],
    ["machine_down_days", "machine-days broken down", "", 0], ["hive_low_days", "hive-days nearly out of stores", "", 0],
    ["sick_known_share", "rust-sick bushes known to the estate", "share", 2]]],
  ["Money", [["revenue_rs", "revenue", "₹", 0], ["costs_rs", "costs", "₹", 0], ["profit_rs", "profit", "₹", 0], ["lost_crop_rs", "value of the crop lost", "₹", 0]]],
];
const WI_BETTER_LOW = new Set(["scouting_person_days", "drone_days", "rover_days", "cherry_fallen_kg", "borer_loss_kg", "water_pumped_m3", "irrigation_mm", "fertilizer_kg", "biocontrol_kg", "diesel_l", "labour_days",
  "stress_block_days", "peak_rust", "peak_borer", "machine_down_days", "hive_low_days", "costs_rs", "lost_crop_rs"]);

async function loadWhatIf() {
  if (!WI.policies) WI.policies = (await (await fetch("/api/estate/policies")).json()).groups.flatMap((g) => g.items);
  if (!WI.plans.length) WI.plans.push({ name: "plan A", items: [] });
  drawPlans();
  loadWhatIfRuns();
  loadPrices();
}
function wiItemForm(it) {
  const blocks = (k) => `<select data-k="${k}">${BLOCK_CODES.map((b) => opt(b)).join("")}</select>`;
  const p = it.params || {};
  const when = `<span class="muted small">starting in</span> <input data-f="offset_days" type="number" min="0" max="300" value="${it.offset_days || 0}" style="width:4em"> <span class="muted small">days</span>`;
  if (it.type === "rule") return `<select data-f="key">${WI.policies.map((x) => `<option value="${x.key}" ${x.key === p.key ? "selected" : ""}>${x.label}</option>`).join("")}</select> = <input data-f="value" value="${p.value ?? ""}" style="width:9em" placeholder="new value"> <span class="muted small wi-cur"></span>`;
  if (it.type === "fert") return `fertilizer calendar × <input data-f="factor" type="number" step="0.1" min="0" max="3" value="${p.factor ?? 0.5}" style="width:4em"> <span class="muted small">(1 = as now)</span>`;
  if (it.type === "order") return `<select data-f="action">${["irrigate", "spray", "pick", "fertilize"].map((a) => `<option ${a === p.action ? "selected" : ""}>${a}</option>`).join("")}</select> ${blocks("block")} <input data-f="amount" type="number" value="${p.amount ?? 25}" style="width:4em"> <span class="muted small">(mm / pickers / kg per ha)</span> ${when}`;
  if (it.type === "nature") return `<select data-f="name">${Object.entries(WI_SCEN).map(([k, v]) => `<option value="${k}" ${k === p.name ? "selected" : ""}>${v}</option>`).join("")}</select> for <input data-f="days" type="number" min="1" max="120" value="${it.days || 30}" style="width:4em"> days, ${when}`;
  if (it.type === "pest") return `outbreak of <select data-f="pest">${Object.entries(WI_PESTS).map(([k, v]) => `<option value="${k}" ${k === p.pest ? "selected" : ""}>${v}</option>`).join("")}</select> in ${blocks("block")} ${when}`;
  return "";
}
function drawPlans() {
  $("wi-plans").innerHTML = WI.plans.map((pl, i) => `<div class="ctl wi-plan" data-i="${i}">
    <div class="row"><input class="wi-name" value="${pl.name}" style="width:12em"> <span class="muted small">vs carry on</span>
      ${WI.plans.length > 1 ? `<button class="wi-del-plan" type="button">remove plan</button>` : ""}</div>
    ${pl.items.map((it, j) => `<div class="row wi-item" data-j="${j}">${wiItemForm(it)} <button class="wi-del" type="button">✕</button></div>`).join("") || "<p class='note'>No changes yet: add one below.</p>"}
    <div class="row"><select class="wi-type"><option value="rule">a standing rule</option><option value="fert">the fertilizer calendar</option><option value="order">a one-off order</option>
      <option value="nature">stress test: weather</option><option value="pest">stress test: an outbreak</option></select> <button class="wi-add" type="button">+ add</button></div></div>`).join("");
  document.querySelectorAll(".wi-plan").forEach((box) => {
    const pl = WI.plans[box.dataset.i];
    box.querySelector(".wi-name").addEventListener("change", (e) => { pl.name = e.target.value; });
    box.querySelector(".wi-add").addEventListener("click", () => { readPlans(); pl.items.push({ type: box.querySelector(".wi-type").value, params: {} }); drawPlans(); });
    box.querySelector(".wi-del-plan")?.addEventListener("click", () => { readPlans(); WI.plans.splice(box.dataset.i, 1); drawPlans(); });
    box.querySelectorAll(".wi-item").forEach((row) => {
      row.querySelector(".wi-del").addEventListener("click", () => { readPlans(); pl.items.splice(row.dataset.j, 1); drawPlans(); });
      const key = row.querySelector('[data-f="key"]');
      if (key) {
        const show = () => { const x = WI.policies.find((q) => q.key === key.value); row.querySelector(".wi-cur").textContent = `now: ${JSON.stringify(x.current)} · ${x.help}`; };
        key.addEventListener("change", show); show();
      }
    });
  });
}
function readPlans() { // the form's current values back into WI.plans
  document.querySelectorAll(".wi-plan").forEach((box) => {
    const pl = WI.plans[box.dataset.i];
    pl.name = box.querySelector(".wi-name").value;
    box.querySelectorAll(".wi-item").forEach((row) => {
      const it = pl.items[row.dataset.j], v = (f) => row.querySelector(`[data-f="${f}"],[data-k="${f}"]`)?.value;
      it.params = {};
      for (const f of row.querySelectorAll("[data-f],[data-k]")) it.params[f.dataset.f || f.dataset.k] = f.value;
      it.offset_days = Number(v("offset_days") || 0);
      if (it.type === "nature") it.days = Number(v("days") || 30);
    });
  });
}
function parseValue(s) { // a rule's value: a number, true/false, a list, empty = none, or text
  s = String(s).trim();
  if (s === "") return null;
  try { return JSON.parse(s); } catch { return s; }
}
function planSpec() {
  readPlans();
  const plans = {};
  for (const pl of WI.plans) {
    plans[pl.name] = pl.items.map((it) => {
      const p = it.params, off = it.offset_days || 0;
      if (it.type === "rule") return { kind: "policy", params: { [p.key]: parseValue(p.value) } };
      if (it.type === "fert") return { kind: "fertilizer_scale", params: { factor: Number(p.factor) } };
      if (it.type === "order") {
        const a = p.action, n = Number(p.amount);
        const params = { action: a, block: p.block, ...(a === "irrigate" ? { mm: n } : a === "pick" ? { pickers: n } : a === "fertilize" ? { product: "VERMICOMPOST", kg_per_ha: n } : { product: "bordeaux" }) };
        return { kind: "order", params, offset_days: off };
      }
      if (it.type === "nature") return { kind: "scenario", params: { name: p.name }, offset_days: off, days: it.days };
      if (it.type === "pest") return { kind: "outbreak", params: { pest: p.pest, block: p.block }, offset_days: off };
      return null;
    }).filter(Boolean);
  }
  return { plans, horizon: $("wi-horizon").value, members: Number($("wi-members").value) };
}
$("wi-add-plan").addEventListener("click", () => { readPlans(); WI.plans.push({ name: `plan ${"ABC"[WI.plans.length] || WI.plans.length + 1}`, items: [] }); drawPlans(); });
$("wi-run").addEventListener("click", async () => {
  const r = await fetch("/api/whatif", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(planSpec()) });
  const d = await r.json();
  if (!r.ok) { $("wi-status").innerHTML = `<p class="note">⚠ ${d.detail}</p>`; return; }
  followRun(d.id);
});
function followRun(id) {
  clearInterval(WI.timer);
  const tick = async () => {
    const d = await (await fetch(`/api/whatif/${id}`)).json();
    WI.run = d;
    if (d.status === "running") { $("wi-status").innerHTML = `<p class="note">Running what-if #${id}… ${Math.round(100 * d.progress)}% <progress value="${d.progress}" max="1"></progress></p>`; return; }
    clearInterval(WI.timer);
    $("wi-status").innerHTML = d.status === "failed" ? `<p class="note">⚠ what-if #${id} failed: <code>${(d.error || "").split("\n")[0]}</code></p>` : "";
    if (d.status === "done") drawResult(d);
    loadWhatIfRuns();
  };
  tick(); WI.timer = setInterval(tick, 2000);
}
function wiNum(v, dp, u) {
  if (v == null || Number.isNaN(v)) return "—";
  const x = Number(v), s = Math.abs(x) >= 1e5 && u === "₹" ? `${(x / 1e5).toFixed(2)} lakh` : x.toLocaleString("en-IN", { maximumFractionDigits: dp, minimumFractionDigits: dp });
  return u === "₹" ? `₹ ${s}` : s;
}
function drawResult(d) {
  const r = d.result, plans = Object.keys(r.plans), starts = r.starts;
  const head = `<p class="muted small">What-if #${d.id}: forked at ${new Date(r.fork_at).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", year: "numeric" })}, ${r.horizon_days} days ahead, ${r.members} weathers. Each cell: median <span class="muted">(10–90% of weathers)</span>; under a plan: the change against carrying on, and in how many weathers it's better.</p>`;
  // the verdict, in a line per plan
  let verdict = "";
  for (const p of plans.filter((x) => x !== "carry on")) {
    const say = starts.map((s) => {
      const v = r.plans[p][s].vs_carry_on.profit_rs;
      return `${s}: ${v.median >= 0 ? "+" : "−"}${wiNum(Math.abs(v.median), 0, "₹")} profit, better in ${Math.round(v.ahead * r.members)} of ${r.members} weathers`;
    }).join(" · ");
    const items = d.spec.plans[p].filter((it) => !["scenario", "weather_sliders", "climate_shift", "weather_plan", "outbreak"].includes(it.kind)).length;
    verdict += `<div class="ctl"><b>${p}</b> — ${say}${items ? ` <button class="wi-apply" data-plan="${p}" type="button">Apply this plan to the estate</button>` : ""}</div>`;
  }
  let t = "";
  for (const [group, rows] of WI_KPI) {
    t += `<tr><th colspan="${1 + plans.length * starts.length}">${group}</th></tr>`;
    for (const [k, label, u, dp] of rows) {
      t += `<tr><td>${label}${u && u !== "₹" ? ` <span class="muted small">${u}</span>` : ""}</td>` + plans.flatMap((p) => starts.map((s) => {
        const st = r.plans[p][s][k];
        if (!st) return "<td></td>";
        let cell = `${wiNum(st.median, dp, u)}<div class="muted small">${wiNum(st.p10, dp, u)} – ${wiNum(st.p90, dp, u)}</div>`;
        const dv = r.plans[p][s].vs_carry_on?.[k];
        if (dv && Math.abs(dv.median) > 1e-9) {
          const good = WI_BETTER_LOW.has(k) ? dv.median < 0 : dv.median > 0;
          const ahead = WI_BETTER_LOW.has(k) ? 1 - dv.ahead : dv.ahead;
          cell += `<div class="small"><span class="badge ${good ? "ok" : "nodata"}">${dv.median > 0 ? "+" : "−"}${wiNum(Math.abs(dv.median), dp, u)}</span> <span class="muted">${Math.round(ahead * r.members)}/${r.members}</span></div>`;
        }
        return `<td class="v">${cell}</td>`;
      })).join("") + "</tr>";
    }
  }
  const cols = plans.flatMap((p) => starts.map((s) => `<th>${p}<div class="muted small">${s}</div></th>`)).join("");
  $("wi-result").innerHTML = head + verdict + `<div class="tablewrap"><table class="score"><tr><th></th>${cols}</tr>${t}</table></div>
    <p class="note"><b>Mind the horizon:</b> this season's crop was set at blossom, so fertilizer, dry-season watering and stress mostly show in <i>next</i> season's harvest. A what-if that ends before then counts their cost but not their benefit.</p>
    <p class="note">Truth vs belief: the gap is what the twin's uncertainty about soil water, crop and hives costs the advice. Money uses the price list below; the copies run without the people-level agents (crews planned the batch way), for every plan alike.</p>`;
  $("wi-result").querySelectorAll(".wi-apply").forEach((b) => b.addEventListener("click", async () => {
    const res = await fetch(`/api/whatif/${d.id}/apply`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ plan: b.dataset.plan }) });
    const x = await res.json();
    b.outerHTML = res.ok ? `<span class="badge ok">applied: ${x.added.length} change(s) in the Log</span>` : `<span class="badge nodata">${x.detail}</span>`;
  }));
}
async function loadWhatIfRuns() {
  const d = await (await fetch("/api/whatif")).json();
  $("wi-runs").innerHTML = d.runs.length ? d.runs.map((r) => `<div class="ctl"><a href="#" data-run="${r.id}">#${r.id}</a> · ${Object.keys(r.spec.plans).join(", ")} · ${r.spec.horizon_days} d × ${r.spec.members} <span class="badge ${r.status === "done" ? "ok" : r.status === "failed" ? "nodata" : "stale"}">${r.status}</span></div>`).join("") : "<p class='note'>None yet.</p>";
  $("wi-runs").querySelectorAll("[data-run]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); followRun(Number(a.dataset.run)); }));
}
async function loadPrices() {
  const d = await (await fetch("/api/whatif/prices")).json();
  $("wi-prices").innerHTML = `<table class="score">${d.prices.map((p) => `<tr><td>${p.label}</td><td class="v">₹ <input data-price="${p.code}" type="number" min="0" step="any" value="${p.rupees}" style="width:6em"> / ${p.unit}${p.rupees !== p.default ? ` <span class="muted small">(default ${p.default})</span>` : ""}</td></tr>`).join("")}</table>
    <div class="row"><button id="wi-save-prices" type="button">Save prices</button></div><p class="note">Placeholders typical of a Karnataka estate around 2026: edit them to your own. Coffee is valued as dried coffee from the cherry picked (outturn 20% Arabica washed, 42% Robusta natural).</p>`;
  $("wi-save-prices").addEventListener("click", async () => {
    const body = {};
    $("wi-prices").querySelectorAll("[data-price]").forEach((i) => { body[i.dataset.price] = Number(i.value); });
    const r = await fetch("/api/whatif/prices", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (r.ok) loadPrices();
  });
}


// --- M8: machine scouting -------------------------------------------------------------------

$("cf-go").addEventListener("click", () => act(() => post("/api/estate/controls", {
  kind: "camera_fault", params: { device: $("cf-device").value, fault: $("cf-fault").value }, days: Number($("cf-days").value),
})));

async function renderScoutScore() {
  const d = await (await fetch("/api/twin/scouting")).json();
  const p100 = (v) => (v == null ? "—" : `${Math.round(100 * v)}%`);
  let h = "";
  if (d.devices.length) {
    h += `<table class="score"><tr><th>Machine</th><th>Detections</th><th>Matched to the right bush</th><th>Rust grade exact</th><th>Sick bushes flagged</th><th>False alarms</th></tr>` +
      d.devices.map((x) => `<tr><td>${x.kind}</td><td class="v">${x.detections.toLocaleString("en-IN")}</td><td class="v">${p100(x.matched_right)}</td><td class="v">${p100(x.grade_exact)}</td><td class="v">${p100(x.sick_caught)}</td><td class="v">${p100(x.false_alarms)}</td></tr>`).join("") + `</table>`;
    const pr = Object.entries(d.processing).map(([k, n]) => `${k.replace(":", " · ")} ${n.toLocaleString("en-IN")}`).join(" · ");
    h += `<p class="note">Last ${d.days} days. Processing: ${pr}. <i>low</i> = a rust grade too unsure to use (mostly the drone under heavy shade); the bush still counts as seen.</p>`;
  } else h += "<p class='note'>No machine detections yet: set Manage → Policies → Scouting by to <b>machines</b> or <b>both</b>.</p>";
  const pl = d.plants;
  if (pl) h += `<table class="score"><tr><th>Every coffee bush (${pl.as_of})</th><th>Sick (grade 2+) found</th><th>False alarms</th></tr>
    <tr><td>The twin's belief (all observations)</td><td class="v"><b>${p100(pl.twin_found)}</b></td><td class="v">${p100(pl.twin_false)}</td></tr>
    <tr><td>People's scouting alone (a recent grade of 2+)</td><td class="v">${p100(pl.people_found)}</td><td class="v">—</td></tr></table>
    <p class="note">${pl.sick.toLocaleString("en-IN")} of ${pl.bushes.toLocaleString("en-IN")} bushes are at grade 2+. The twin's grade is off by ${Number(pl.twin_grade_mae).toFixed(2)} on average; people saw ${p100(pl.people_seen)} of the bushes in the last two weeks.</p>`;
  $("scout-score").innerHTML = h;
}


// --- the estate assistant (💬 Ask) -----------------------------------------------------------

const ASK = { history: [], busy: false };
const askEsc = (s) => String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
function askMd(s) { // a little markdown: bold, code, bullet lists, source tags
  return askEsc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[(records|twin|truth)\]/g, (m, k) => `<span class="badge ${k === "truth" ? "stale" : k === "twin" ? "ok" : "nodata"}" style="opacity:.8">${k}</span>`)
    .replace(/^- /gm, "• ");
}
$("open-ask").addEventListener("click", async () => {
  $("ask").hidden = !$("ask").hidden;
  if ($("ask").hidden) return;
  const s = await (await fetch("/api/assistant/status")).json();
  $("ask-model").textContent = s.ok ? s.model : `⚠ ${s.why}`;
  $("ask-q").focus();
});
$("ask-clear").addEventListener("click", () => { ASK.history = []; $("ask-log").innerHTML = ""; });
$("ask-q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask-go").click(); } });
$("ask-go").addEventListener("click", async () => {
  const q = $("ask-q").value.trim();
  if (!q || ASK.busy) return;
  ASK.busy = true; $("ask-go").disabled = true; $("ask-q").value = "";
  const log = $("ask-log");
  log.insertAdjacentHTML("beforeend", `<div class="ask-msg user">${askEsc(q)}</div>`);
  const box = el("div", { className: "ask-msg bot" });
  box.innerHTML = `<details class="ask-steps"><summary class="muted">working…</summary><div></div></details><div class="ask-text muted">thinking…</div>`;
  log.append(box); box.scrollIntoView({ block: "end" });
  const steps = box.querySelector(".ask-steps div"), text = box.querySelector(".ask-text"), summary = box.querySelector("summary");
  let n = 0, answer = "";
  try {
    const r = await fetch("/api/assistant/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, history: ASK.history, think: $("ask-think").checked }) });
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 1);
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === "step") {
          n += 1; summary.textContent = `${n} step${n > 1 ? "s" : ""}: ${ev.tool.replaceAll("_", " ")}…`;
          const res = JSON.stringify(ev.result);
          steps.insertAdjacentHTML("beforeend", `<div><b>${askEsc(ev.tool)}</b> <code>${askEsc(JSON.stringify(ev.args))}</code><div class="muted"><code>${askEsc(res.length > 600 ? res.slice(0, 600) + " …" : res)}</code></div></div>`);
          text.textContent = `looking at ${ev.tool.replaceAll("_", " ")}…`;
        } else if (ev.type === "draft") {
          const d = ev.draft;
          const card = el("div", { className: "ask-draft" });
          card.innerHTML = `📝 <b>Draft order</b>: ${askEsc(describeOrder ? describeOrder(d.params) : JSON.stringify(d.params))}${d.on_day ? ` on ${d.on_day}` : ""}<div class="small muted">${askEsc(d.reason)}</div>
            <div class="row"><button class="primary" data-v="confirm" type="button">Confirm: send to the estate</button><button data-v="discard" type="button">Discard</button></div>`;
          card.querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
            const x = await fetch(`/api/assistant/drafts/${d.id}/${b.dataset.v}`, { method: "POST" });
            const j = await x.json();
            card.querySelector(".row").innerHTML = x.ok ? `<span class="badge ${b.dataset.v === "confirm" ? "ok" : "stale"}">${b.dataset.v === "confirm" ? `sent: order #${j.control.id} (see Manage → Log)` : "discarded"}</span>` : `<span class="badge nodata">${askEsc(j.detail)}</span>`;
          }));
          box.append(card);
        } else if (ev.type === "answer" || ev.type === "error") {
          answer = ev.text || "(no answer)";
          text.className = ev.type === "error" ? "ask-text badge nodata" : "ask-text";
          text.innerHTML = askMd(answer);
          summary.textContent = n ? `how it found this: ${n} step${n > 1 ? "s" : ""}` : "answered without looking anything up";
        }
        box.scrollIntoView({ block: "end" });
      }
    }
  } catch (e) { text.textContent = `⚠ ${e}`; }
  if (answer) ASK.history.push({ role: "user", content: q }, { role: "assistant", content: answer });
  ASK.busy = false; $("ask-go").disabled = false;
});


// --- Phase 5: the AI brains and the Inbox (📥) ---------------------------------------------

const BRAIN_LEVELS = ["off", "advise", "act"];
async function inboxCount() {
  try {
    const s = await (await fetch("/api/brains")).json();
    const n = Object.values(s.pending || {}).reduce((a, b) => a + b, 0);
    $("inbox-count").textContent = n; $("inbox-count").hidden = !n;
    return s;
  } catch (e) { return null; }
}
setInterval(inboxCount, 60000);
inboxCount();

const pEsc = (s) => String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
function orderText(p) {
  const q = p.params || {};
  return typeof describeOrder === "function" ? describeOrder(q) : JSON.stringify(q);
}

async function renderInbox() {
  const s = await inboxCount();
  if (s) {
    $("brains-table").innerHTML = `<table class="score"><tr><th>Brain</th><th>What it decides</th><th>Level</th><th>Decides by</th></tr>` +
      s.brains.map((b) => `<tr><td><b>${pEsc(b.title)}</b><div class="muted small">${b.rules.map((r) => pEsc(r.name.replaceAll("_", " "))).join(" · ")}</div></td><td class="small">${pEsc(b.about)}</td>
        <td><select data-brain="${b.name}">${BRAIN_LEVELS.map((l) => `<option ${l === b.level ? "selected" : ""}>${l}</option>`).join("")}</select></td>
        <td><select data-engine="${b.name}" ${b.learned_available ? "" : "disabled title='no learned version yet'"}>${["rules", "learned"].map((l) => `<option ${l === (b.engine || "rules") ? "selected" : ""}>${l}</option>`).join("")}</select></td></tr>`).join("") + `</table>`;
    const l = s.last_run;
    $("brains-last").textContent = l ? `last plan ${fmtTime(l.at)} (${l.kind}): ${l.summary.sent || 0} sent, ${l.summary.inbox || 0} to you` +
      (l.summary.errors && Object.keys(l.summary.errors).length ? ", errors: " + JSON.stringify(l.summary.errors) : "") : "no plan yet";
  }
  const pend = (await (await fetch("/api/brains/proposals?status=pending")).json()).proposals;
  const box = $("inbox-pending");
  box.innerHTML = pend.length ? "" : `<p class="note">Nothing waiting.</p>`;
  for (const p of pend) {
    const card = el("div", { className: "card" });
    const editable = Object.entries(p.params).filter(([k, v]) => k !== "action" && typeof v === "number");
    card.innerHTML = `<div><span class="badge urg-${p.urgency}">${p.urgency}</span> <b>${pEsc(p.title)}</b></div>
      <div class="muted small">${pEsc(p.brain)} brain · ${pEsc(p.rule.replaceAll("_", " "))} · for ${fmtTime(p.start_at)} · proposed ${fmtTime(p.made_at)}</div>
      <div class="ev">${pEsc(p.evidence)}</div>
      ${p.why_inbox ? `<div class="why">Why it's here: ${pEsc(p.why_inbox)}</div>` : ""}
      <div class="edit">${editable.map(([k, v]) => `<label>${pEsc(k)} <input type="number" data-k="${k}" value="${v}"></label>`).join("")}
        <button class="primary" data-v="approve" type="button">Approve: send the order</button><button data-v="reject" type="button">Reject</button></div>`;
    card.querySelectorAll("button[data-v]").forEach((b) => b.addEventListener("click", async () => {
      try {
        if (b.dataset.v === "approve") {
          const params = {};
          card.querySelectorAll("input[data-k]").forEach((i) => { params[i.dataset.k] = Number(i.value); });
          await post(`/api/brains/proposals/${p.id}/approve`, { params });
        } else {
          await post(`/api/brains/proposals/${p.id}/reject`, { reason: "" });
        }
        renderInbox();
      } catch (e) { alert(e.message); }
    }));
    box.append(card);
  }
  const recent = (await (await fetch("/api/brains/proposals?status=all&limit=40")).json()).proposals.filter((p) => p.status !== "pending");
  $("inbox-recent").innerHTML = recent.length ? `<table class="score"><tr><th>When</th><th>What</th><th>Outcome</th></tr>` + recent.map((p) =>
    `<tr><td class="small">${fmtTime(p.decided_at || p.made_at)}</td><td class="small"><b>${pEsc(p.title)}</b><div class="muted">${pEsc(p.brain)} · ${pEsc(p.rule.replaceAll("_", " "))}</div></td>
     <td class="small">${{ sent: "✓ sent", rejected: "✗ rejected", failed: "⚠ refused", expired: "expired", superseded: "superseded" }[p.status] || p.status}${p.decided_by ? ` <span class="muted">by ${pEsc(p.decided_by)}</span>` : ""}${p.control_id ? ` · order #${p.control_id}` : ""}${p.detail && p.detail.why_failed ? `<div class="muted">${pEsc(p.detail.why_failed)}</div>` : ""}</td></tr>`).join("") + `</table>` : `<p class="note">Nothing yet.</p>`;
}
$("open-inbox").addEventListener("click", () => {
  $("inbox").hidden = !$("inbox").hidden;
  if (!$("inbox").hidden) renderInbox();
});
$("brains-apply").addEventListener("click", async () => {
  const body = {};
  document.querySelectorAll("#brains-table select[data-brain]").forEach((s) => { body[s.dataset.brain] = s.value; });
  document.querySelectorAll("#brains-table select[data-engine]:not([disabled])").forEach((s) => { body[`${s.dataset.engine}_engine`] = s.value; });
  try { await post("/api/brains/levels", body); renderInbox(); } catch (e) { alert(e.message); }
});
$("brains-run").addEventListener("click", async () => {
  $("brains-run").disabled = true;
  try { await post("/api/brains/run", {}); renderInbox(); } catch (e) { alert(e.message); }
  $("brains-run").disabled = false;
});
