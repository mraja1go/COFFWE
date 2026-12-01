// COFFWE digital twin — the virtual estate in 3D (Three.js) with a hierarchical navigator.
// World coordinates from the server: x east, y north (metres), z elevation (m a.s.l.).
// Three.js: X = x, Y = z - Z0 (up), Z = -y.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import * as models from "./models.js?v=health-1";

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
scene.add(new THREE.HemisphereLight(0xf0f7ff, 0x445536, 1.15));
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
    const m = new THREE.InstancedMesh(models.tree(form, true).solid, models.SOLID, mine.length);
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
  instanced(models.hen().solid, "#ffffff", flock, (i, d, id) => {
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
  "severe rust": "#b8432c", borer: "#8e5bd6", "quick wilt": "#7a5230", "fruit rot": "#d9534f", dead: "#3b3b3b",
  unknown: "#b4bcc2" };
const HEALTH_MAT = new THREE.MeshLambertMaterial({ flatShading: true }); // colour = status only
let H = null; // the latest /api/health payload
const plantStatus = new Map(); // tag -> [status, health, observation age]
const entStatus = new Map(); // key -> {status, health, detail}
let healthDay = null;
const mode = () => $("show").value; // natural | truth | known

async function loadHealth() {
  const view = mode() === "known" ? "known" : "truth";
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
    m.material = on ? HEALTH_MAT : models.SOLID;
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
    if (!obj) continue;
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
    if (hh.observations.length) {
      h += `<h4>Scouting records</h4>${table(Object.fromEntries(hh.observations.slice(0, 5).map((o) => [o.day,
        `${o.observer} · ${o.seen}${o.rust_class !== null ? ` · rust ${["none", "light", "moderate", "severe"][o.rust_class]}` : ""}${o.bored_of_30 !== null ? ` · ${o.bored_of_30}/30 bored` : ""}`])))}`;
    }
    if (hh.events.length) h += `<h4>Life events</h4>${table(Object.fromEntries(hh.events.map((e) => [e.day, `${e.event} (${e.cause})`])))}`;
  } else {
    const t = hh.truth;
    h += `<h4>Status today</h4>${table({ status: `<span class="badge" style="background:${healthColour(t.health)}">${t.status}</span>`, health: pct(t.health), ...(t.detail || {}) })}`;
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
function select(ei, { fly = true, fromTree = false } = {}) {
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
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = ray.intersectObjects(pickables, false)[0];
  if (!hit) return;
  const ei = hit.object.isInstancedMesh ? hit.object.userData.idx[hit.instanceId] : hit.object.userData.ei;
  if (ei >= 0) select(ei, { fly: false });
});

// --- navigator: estate → area → category → (row / species) → entity --------------------------

const AREA_ORDER = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "CORE", "CORRIDOR", "WATER"];
const AREA_NAME = { CORE: "Estate core", CORRIDOR: "Elephant corridor fence", WATER: "Reservoir & streams" };
const CAT_RANK = ["Coffee bushes", "Areca palms", "Pepper vines", "Shade trees", "Buildings", "Machines", "Cattle",
  "Poultry", "Beehive fence", "Sensor stations", "Irrigation valves", "Workers in the field", "Staff at work"];
const rank = (c) => (CAT_RANK.indexOf(c) < 0 ? 99 : CAT_RANK.indexOf(c));
const tree = {}; // area -> category -> sub -> [entity indices]

function categorise(ei) {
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
    const c = ((tree[E.area[i]] ||= {})[cat] ||= {});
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
  row.innerHTML = `<span class="sdot" style="background:${dotColour(ei)}"></span><span>${E.code[ei]}</span><span class="muted">${label}</span>`;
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
  if (["CORE", "CORRIDOR", "WATER"].includes(area)) {
    box.innerHTML = { CORE: "Buildings, machines, cattle, poultry and the staff at work.",
      CORRIDOR: "The beehive fence along the ridge, and the corridor's motion sensors.",
      WATER: "The reservoir, its pump, and the stream gauge." }[area];
    box.className = "note";
    return;
  }
  const a = await (await fetch(`/api/area/${area}`)).json();
  box.innerHTML = `<h4>Block</h4>${table({ name: a.name, area: `${a.acres} ac`, slope: a.slope, shade: `${a.shade_pct}%`, elevation: `${a.elevation_m[0]}–${a.elevation_m[1]} m` })}` +
    (a.conditions ? `<h4>Live conditions</h4>${table(conditions(a.conditions))}` : "") +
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
  const area = document.querySelector(`#tree details[data-area="${E.area[ei]}"]`);
  if (!area) return;
  area.parentElement.closest("details").open = true;
  fillArea(area, E.area[ei]);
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
  const pos = tree[E.area[ei]][cat][sub ?? ""].indexOf(ei);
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
  if ((mode() === "known") !== (was === "known")) loadHealth(); else paintHealth();
});
$("canopy").addEventListener("change", (e) => {
  for (const m of canopy) m.visible = e.target.checked;
  // hidden crowns must not catch clicks either
  for (const m of canopy) { const k = pickables.indexOf(m); if (!e.target.checked && k >= 0) pickables.splice(k, 1); else if (e.target.checked && k < 0) pickables.push(m); }
});
$("reset").addEventListener("click", wholeEstate);
$("toggle-nav").addEventListener("click", () => $("nav").classList.toggle("open"));

// --- boot --------------------------------------------------------------------------------

async function boot() {
  resize();
  [W, E] = await Promise.all([fetch("/api/world").then((r) => r.json()), fetch("/api/entities").then((r) => r.json())]);
  buildTerrain();
  buildWater();
  buildScenery();
  buildEntities();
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
  if (PARAMS.get("show")) { $("show").value = PARAMS.get("show"); $("show").dispatchEvent(new Event("change")); }
  if (!PARAMS.has("nolive")) connect(); // ?nolive: for headless screenshots
  if (PARAMS.get("select")) select(E.key.indexOf(PARAMS.get("select")));
  renderer.setAnimationLoop((now) => {
    stepFlight(now);
    controls.update();
    marker.material.opacity = 0.6 + 0.4 * Math.sin(now / 250);
    updateLabels();
    renderer.render(scene, camera);
  });
}
boot().catch((err) => { $("loading").textContent = `Could not build the estate: ${err}`; console.error(err); });
