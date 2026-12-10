// Low-poly 3D models for everything on the estate, built from simple shapes.
//
// Each model is assembled from parts (box, cylinder, ball …), each with its own colour,
// then merged into ONE geometry with per-vertex colours: one draw call per model (or per
// thousands of plants, via instancing). Units are metres; origin at the ground, +Y up;
// vehicles and animals face +X; a building's front faces +Z (south, toward the camera).

import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

export const SOLID = new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true });
export const GLASS = new THREE.MeshLambertMaterial({ vertexColors: true, transparent: true, opacity: 0.42, depthWrite: false, side: THREE.DoubleSide });

const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _e = new THREE.Euler(), _p = new THREE.Vector3(), _s = new THREE.Vector3();

function part(g, colour, p = [0, 0, 0], r = [0, 0, 0], s = [1, 1, 1]) {
  if (g.index) g = g.toNonIndexed();
  for (const k of Object.keys(g.attributes)) if (k !== "position" && k !== "normal") g.deleteAttribute(k);
  g.clearGroups();
  _m.compose(_p.set(...p), _q.setFromEuler(_e.set(r[0], r[1], r[2], "XYZ")), _s.set(...s));
  g.applyMatrix4(_m);
  const c = new THREE.Color(colour), n = g.attributes.position.count, a = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) a.set([c.r, c.g, c.b], i * 3);
  g.setAttribute("color", new THREE.BufferAttribute(a, 3));
  return g;
}

// A kit collects parts; build() merges them into {solid, glass} geometries.
class Kit {
  constructor() { this.s = []; this.g = []; }
  add(g, c, p, r, s) { this.s.push(part(g, c, p, r, s)); return this; }
  glass(g, c, p, r, s) { this.g.push(part(g, c, p, r, s)); return this; }
  box(w, h, d, c, p = [0, 0, 0], r, s) { return this.add(new THREE.BoxGeometry(w, h, d), c, p, r, s); }
  cyl(rt, rb, h, c, p = [0, 0, 0], r, seg = 8) { return this.add(new THREE.CylinderGeometry(rt, rb, h, seg), c, p, r); }
  ball(rad, c, p = [0, 0, 0], s, detail = 0) { return this.add(new THREE.IcosahedronGeometry(rad, detail), c, p, [0, 0, 0], s); }
  // a wheel on an axle along Z (vehicles face +X)
  wheel(rad, width, p, tyre = "#1b1b1b", hub = "#9a9a9a") {
    this.add(new THREE.CylinderGeometry(rad, rad, width, 14), tyre, p, [Math.PI / 2, 0, 0]);
    return this.add(new THREE.CylinderGeometry(rad * 0.45, rad * 0.45, width * 1.08, 8), hub, p, [Math.PI / 2, 0, 0]);
  }
  // a post from the ground up
  post(x, z, h, c = "#6b5a46", r = 0.08) { return this.cyl(r, r, h, c, [x, h / 2, z], [0, 0, 0], 6); }
  build() {
    return { solid: this.s.length ? mergeGeometries(this.s) : null, glass: this.g.length ? mergeGeometries(this.g) : null };
  }
}

// A model as a scene object (meshes share the model's geometry).
export function objectOf(model) {
  const g = new THREE.Group();
  if (model.solid) g.add(new THREE.Mesh(model.solid, SOLID));
  if (model.glass) g.add(new THREE.Mesh(model.glass, GLASS));
  return g;
}

const cache = new Map();
const memo = (key, make) => (cache.has(key) ? cache.get(key) : cache.set(key, make()).get(key));

// --- plants --------------------------------------------------------------------------------

export function coffee(variety) {
  return memo(`coffee:${variety}`, () => {
    const k = new Kit();
    const [leaf, leaf2] = variety === "AR" ? ["#2d6332", "#3b7a3c"] : ["#3c7a2d", "#4f8c36"];
    k.ball(0.55, leaf, [0, 0.78, 0], [1, 0.9, 1]);
    k.ball(0.42, leaf2, [0.3, 0.6, 0.18]);
    k.ball(0.4, leaf2, [-0.28, 0.66, -0.16]);
    k.ball(0.34, leaf, [0.04, 1.16, 0.02]);
    // ripening cherries on the branches (harvest season)
    const tet = () => new THREE.TetrahedronGeometry(0.07);
    for (let i = 0; i < 6; i++) {
      const a = i * 1.05;
      k.add(tet(), i % 3 ? "#b3261e" : "#d9a21b", [0.5 * Math.cos(a), 0.55 + 0.12 * (i % 3), 0.5 * Math.sin(a)]);
    }
    return k.build();
  });
}

export function arecaPalm() {
  return memo("areca", () => {
    const k = new Kit();
    k.cyl(0.11, 0.16, 10, "#a89f8a", [0, 5, 0], [0, 0, 0], 7);
    for (let y = 1; y < 10; y += 0.9) k.cyl(0.165, 0.165, 0.05, "#8d8572", [0, y, 0], [0, 0, 0], 7); // leaf scars
    k.cyl(0.13, 0.15, 1.3, "#6f9a3a", [0, 10.6, 0], [0, 0, 0], 7); // green crownshaft
    for (let i = 0; i < 9; i++) {
      const a = (i / 9) * Math.PI * 2;
      const g = new THREE.ConeGeometry(0.4, 3.4, 4);
      g.translate(0, 1.7, 0);
      k.add(g, i % 2 ? "#5e9b3b" : "#4f8a32", [0, 11.2, 0], [0, a, -1.15 - 0.2 * (i % 3)], [1, 1, 0.25]);
    }
    k.ball(0.32, "#d9822b", [0.28, 9.9, 0.05], [1, 1.3, 1]); // a bunch of areca nuts
    return k.build();
  });
}

export function pepperVine() {
  return memo("pepper", () => {
    const k = new Kit();
    for (let i = 0; i < 8; i++) {
      const a = i * 2.4;
      k.ball(0.34 - i * 0.015, i % 2 ? "#3f8f3a" : "#2f7a30", [0.12 * Math.cos(a), 0.5 + i * 0.68, 0.12 * Math.sin(a)], [1, 1.2, 1]);
      if (i % 2) k.add(new THREE.CylinderGeometry(0.03, 0.02, 0.22, 4), "#7a9a2a", [0.3 * Math.cos(a + 1), 0.4 + i * 0.68, 0.3 * Math.sin(a + 1)]);
    }
    return k.build();
  });
}

// Shade-tree archetypes; species tint comes from the instance colour.
export const TREE_FORM = { SO: "silverOak", BB: "bamboo", BY: "banyan", AT: "banyan", DD: "dadap", JF: "dense", MG: "dense", JM: "dense" };

export function tree(form, light = false) {
  return memo(`tree:${form}:${light}`, () => {
    const k = new Kit(), d = light ? 0 : 1;
    const trunk = "#6e5a44", leaf = "#3f7033", leaf2 = "#4d7f39";
    if (form === "silverOak") {
      k.cyl(0.22, 0.38, 18, trunk, [0, 9, 0]);
      for (let i = 0; i < 5; i++) k.ball(1.5 - i * 0.12, i % 2 ? "#6b8a4e" : "#5c7d45", [0.3 * Math.sin(i * 2), 9 + i * 2.2, 0.3 * Math.cos(i * 2)], [1, 1.5, 1], d);
    } else if (form === "bamboo") {
      for (let i = 0; i < 12; i++) {
        const a = i * 0.52, r = 0.35 + 0.15 * (i % 3), lean = 0.08 + 0.04 * (i % 4);
        k.add(new THREE.CylinderGeometry(0.05, 0.07, 11, 5), "#a7b03a", [r * Math.cos(a), 5.4, r * Math.sin(a)], [Math.sin(a) * lean, 0, -Math.cos(a) * lean]);
        k.ball(0.9, i % 2 ? "#8aa83a" : "#7a9a32", [(r + 0.9) * Math.cos(a), 10.2, (r + 0.9) * Math.sin(a)], [1, 0.7, 1]);
      }
    } else if (form === "banyan") {
      k.cyl(0.6, 0.95, 7, trunk, [0, 3.5, 0]);
      for (let i = 0; i < 6; i++) { const a = i * 1.05; k.cyl(0.05, 0.05, 6, "#7d6a52", [4.5 * Math.cos(a), 3, 4.5 * Math.sin(a)], [0, 0, 0], 4); }
      for (let i = 0; i < 8; i++) { const a = i * 0.785; k.ball(3.2, i % 2 ? leaf : leaf2, [4.6 * Math.cos(a), 8 + (i % 2), 4.6 * Math.sin(a)], [1, 0.7, 1], d); }
      k.ball(3.6, leaf2, [0, 9.5, 0], [1, 0.75, 1], d);
    } else if (form === "dadap") {
      k.cyl(0.16, 0.26, 6, "#7a6a54", [0, 3, 0]);
      for (let i = 0; i < 3; i++) k.ball(1.8, "#5f8f3a", [1.1 * Math.cos(i * 2.1), 6.5 + 0.4 * i, 1.1 * Math.sin(i * 2.1)], [1, 0.75, 1], d);
      for (let i = 0; i < 8; i++) k.add(new THREE.TetrahedronGeometry(0.2), "#d2452a", [2.2 * Math.cos(i * 0.8), 6.8 + 0.5 * (i % 3), 2.2 * Math.sin(i * 0.8)]);
    } else {
      const dense = form === "dense";
      k.cyl(0.26, 0.45, 8, trunk, [0, 4, 0]);
      k.cyl(0.1, 0.14, 3.5, trunk, [0.9, 7.2, 0], [0, 0, -0.6], 5);
      k.cyl(0.1, 0.14, 3.5, trunk, [-0.7, 7.4, 0.4], [0.4, 0, 0.6], 5);
      const n = light ? 3 : 5;
      for (let i = 0; i < n; i++) {
        const a = i * 1.26;
        k.ball(dense ? 2.8 : 2.4, i % 2 ? leaf : leaf2, [1.9 * Math.cos(a), 9.5 + (i % 2) * 1.2, 1.9 * Math.sin(a)], [1, 0.8, 1], d);
      }
      k.ball(dense ? 3 : 2.6, dense ? "#33602c" : leaf2, [0, 11.2, 0], [1, 0.8, 1], d);
    }
    return k.build();
  });
}

// --- animals ------------------------------------------------------------------------------

// Malnad Gidda: small, hardy hill cattle with a zebu hump; coat brown, black or fawn.
export function cow({ coat = "#7a4a2c", male = false } = {}) {
  return memo(`cow:${coat}:${male}`, () => {
    const k = new Kit(), dark = "#2a1f18", horn = "#d8cdb5";
    k.ball(1, coat, [0, 0.95, 0], [0.85, 0.42, 0.36], 1); // body
    k.ball(1, coat, [0.42, 1.3, 0], male ? [0.24, 0.24, 0.18] : [0.17, 0.14, 0.14], 1); // hump
    k.cyl(0.15, 0.2, 0.55, coat, [0.8, 1.12, 0], [0, 0, -0.95]); // neck
    k.box(0.44, 0.24, 0.24, coat, [1.08, 1.27, 0], [0, 0, -0.35]); // head
    k.box(0.14, 0.17, 0.2, dark, [1.3, 1.17, 0], [0, 0, -0.35]); // muzzle
    for (const z of [-1, 1]) {
      k.add(new THREE.ConeGeometry(0.035, 0.24, 5), horn, [0.98, 1.47, z * 0.1], [z * 0.5, 0, 0.2]);
      k.box(0.12, 0.04, 0.09, coat, [0.98, 1.33, z * 0.17], [z * 0.4, 0, 0]);
      k.ball(0.035, "#111", [1.15, 1.34, z * 0.11]);
    }
    for (const [x, z] of [[0.5, 0.17], [0.5, -0.17], [-0.52, 0.17], [-0.52, -0.17]]) {
      k.cyl(0.065, 0.05, 0.82, coat, [x, 0.43, z]);
      k.cyl(0.055, 0.06, 0.08, dark, [x, 0.04, z]);
    }
    k.cyl(0.025, 0.02, 0.75, coat, [-0.88, 0.78, 0], [0, 0, -0.2], 4);
    k.ball(0.07, dark, [-0.95, 0.42, 0]); // tail switch
    if (!male) k.ball(0.15, "#d9a0a0", [-0.25, 0.58, 0], [1, 0.7, 1]);
    return k.build();
  });
}

// Asian elephant: grey bulk, pillar legs, trunk to the ground, small ears; tuskers have tusks.
export function elephant(tusker = false) {
  return memo(`elephant:${tusker}`, () => {
    const k = new Kit(), grey = "#6e6a66", dark = "#4f4b47";
    k.ball(1, grey, [0, 2.0, 0], [1.7, 1.15, 0.95], 1); // body
    k.ball(0.75, grey, [1.65, 2.35, 0], [0.8, 0.85, 0.7], 1); // head
    k.add(new THREE.CylinderGeometry(0.16, 0.1, 1.9, 8), dark, [2.15, 1.35, 0], [0, 0, 0.18]); // trunk
    for (const z of [-0.55, 0.55]) k.box(0.1, 0.75, 0.55, dark, [1.35, 2.45, z], [0, z * 0.6, 0]); // ears
    for (const [x, z] of [[0.9, 0.45], [0.9, -0.45], [-0.9, 0.45], [-0.9, -0.45]]) k.cyl(0.28, 0.3, 1.4, grey, [x, 0.7, z]);
    k.cyl(0.04, 0.02, 0.9, dark, [-1.65, 1.7, 0], [0, 0, -0.4], 5); // tail
    if (tusker) for (const z of [-0.22, 0.22]) k.add(new THREE.ConeGeometry(0.07, 0.8, 6), "#efe6d2", [2.05, 1.85, z], [0, 0, -1.9]);
    return k.build();
  });
}

export function hen() {
  return memo("hen", () => {
    const k = new Kit();
    k.ball(0.18, "#f1ede4", [0, 0.25, 0], [1.2, 0.9, 0.8]);
    k.ball(0.09, "#f1ede4", [0.17, 0.4, 0]);
    k.add(new THREE.ConeGeometry(0.03, 0.08, 4), "#e0a020", [0.27, 0.4, 0], [0, 0, -Math.PI / 2]);
    k.box(0.08, 0.06, 0.02, "#c0262d", [0.17, 0.5, 0]);
    k.ball(0.1, "#e8e2d4", [-0.17, 0.32, 0], [0.8, 1.2, 0.6]);
    k.cyl(0.015, 0.015, 0.15, "#e0a020", [0.02, 0.07, 0.05], [0, 0, 0], 4).cyl(0.015, 0.015, 0.15, "#e0a020", [0.02, 0.07, -0.05], [0, 0, 0], 4);
    return k.build();
  });
}

// --- people --------------------------------------------------------------------------------

export function person({ shirt = "#c0392b", trousers = "#3a3f4a", picker = false, hat = null } = {}) {
  return memo(`person:${shirt}:${trousers}:${picker}:${hat}`, () => {
    const k = new Kit(), skin = "#8d5b3e";
    for (const z of [-0.1, 0.1]) {
      k.cyl(0.075, 0.065, 0.85, trousers, [0, 0.45, z]);
      k.box(0.24, 0.07, 0.11, "#2b2b2b", [0.05, 0.035, z]);
    }
    k.box(0.26, 0.62, 0.4, shirt, [0, 1.17, 0]); // torso
    for (const z of [-0.25, 0.25]) {
      k.cyl(0.06, 0.055, 0.58, shirt, [picker ? 0.16 : 0, 1.15, z], [0, 0, picker ? 0.6 : 0.05]);
      k.ball(0.06, skin, [picker ? 0.34 : 0.02, picker ? 0.95 : 0.84, z]);
    }
    k.cyl(0.06, 0.07, 0.1, skin, [0, 1.53, 0]);
    k.ball(0.13, skin, [0, 1.68, 0], [1, 1.12, 1], 1);
    k.ball(0.135, "#1a1410", [-0.03, 1.73, 0], [1, 0.75, 1], 1); // hair
    if (hat === "cap") k.cyl(0.15, 0.15, 0.06, "#e8e2d0", [0, 1.81, 0], [0, 0, 0], 10).box(0.12, 0.02, 0.2, "#e8e2d0", [0.15, 1.79, 0]);
    if (hat === "scarf") k.ball(0.15, shirt, [-0.02, 1.76, 0], [1, 0.75, 1], 1);
    if (picker) k.cyl(0.2, 0.15, 0.42, "#a8874f", [-0.28, 1.15, 0], [0, 0, 0.15], 10).cyl(0.2, 0.2, 0.03, "#7f6237", [-0.31, 1.36, 0], [0, 0, 0.15], 10); // basket
    return k.build();
  });
}

// --- equipment --------------------------------------------------------------------------------

export function hive() {
  return memo("hive", () => {
    const k = new Kit(), wood = "#c9a26b";
    for (const [x, z] of [[-0.2, -0.15], [0.2, -0.15], [-0.2, 0.15], [0.2, 0.15]]) k.post(x, z, 0.45, "#5b4a36", 0.025);
    k.box(0.55, 0.04, 0.45, wood, [0, 0.47, 0]);
    k.box(0.5, 0.3, 0.4, "#e7c45a", [0, 0.64, 0]); // brood box
    k.box(0.5, 0.16, 0.4, "#f0d47a", [0, 0.87, 0]); // super
    k.box(0.58, 0.05, 0.48, "#9aa1a6", [0, 0.97, 0], [0.08, 0, 0]); // sloping lid
    k.box(0.02, 0.025, 0.2, "#2a2014", [0.26, 0.5, 0]); // entrance
    return k.build();
  });
}

export function station(type = "field") {
  return memo(`station:${type}`, () => {
    const k = new Kit(), steel = "#9aa0a6";
    k.cyl(0.04, 0.05, 2.8, steel, [0, 1.4, 0], [0, 0, 0], 6);
    k.box(0.6, 0.04, 0.6, "#c9c4b8", [0, 0.02, 0]);
    k.box(0.32, 0.4, 0.18, "#f2f2ee", [0, 1.55, 0.1]); // logger enclosure
    k.box(0.55, 0.03, 0.4, "#1f3a5f", [0, 2.45, 0.12], [0.5, 0, 0]); // solar panel
    k.cyl(0.008, 0.008, 0.6, "#333", [0.1, 3.1, 0], [0, 0, 0], 4); // antenna
    if (type.includes("weather")) {
      k.cyl(0.01, 0.01, 0.5, steel, [0, 3.0, 0]);
      for (let i = 0; i < 3; i++) { const a = i * 2.09; k.ball(0.04, "#222", [0.16 * Math.cos(a), 3.25, 0.16 * Math.sin(a)]); }
      k.cyl(0.08, 0.08, 0.3, "#f2f2ee", [0.45, 1.0, 0], [0, 0, 0], 10); // rain gauge
      k.cyl(0.02, 0.02, 0.85, steel, [0.45, 0.42, 0], [0, 0, 0], 4);
    }
    if (type.includes("soil") || type.includes("field")) k.cyl(0.015, 0.015, 0.5, "#555", [0.25, 0.2, 0.2], [0.3, 0, 0], 4);
    return k.build();
  });
}

// Machines by asset code (prefix) — each roughly to scale.
export function machine(code, type) {
  const key = code.endsWith("CURTAIN") ? "POLY_CURTAIN" : code.startsWith("LAB-") ? code : code.split("-")[0];
  return memo(`machine:${key}`, () => {
    const k = new Kit();
    const steel = "#a7adb3", paint = "#2f6f9f", conc = "#b8b2a6", water = "#5a87a8";
    switch (key) {
      case "PICKUP": { // 4x4 pickup truck
        const body = "#e8e8e4";
        k.box(5.2, 0.35, 1.8, "#2a2a2a", [0, 0.55, 0]); // chassis
        k.box(1.6, 0.75, 1.8, body, [1.75, 1.05, 0]); // engine bay
        k.box(1.5, 1.0, 1.75, body, [0.35, 1.3, 0]); // cab
        k.box(1.1, 0.55, 1.78, "#2c3e50", [0.45, 1.5, 0]); // windows
        k.box(0.06, 0.5, 1.5, "#2c3e50", [1.12, 1.48, 0]); // windscreen
        k.box(2.2, 0.12, 1.8, body, [-1.55, 0.78, 0]); // bed floor
        for (const z of [-0.87, 0.87]) k.box(2.2, 0.5, 0.06, body, [-1.55, 1.05, z]);
        k.box(0.06, 0.5, 1.8, body, [-2.63, 1.05, 0]);
        k.box(0.15, 0.25, 1.85, "#555", [2.6, 0.75, 0]); // bumper
        for (const z of [-0.65, 0.65]) k.box(0.05, 0.12, 0.25, "#fff6c0", [2.56, 1.15, z]);
        for (const x of [1.65, -1.6]) for (const z of [-0.88, 0.88]) k.wheel(0.42, 0.3, [x, 0.42, z]);
        break;
      }
      case "LORRY": { // the curing works' lorry, on dispatch days
        k.box(2.4, 2.2, 2.3, "#2f6f9f", [3.2, 1.6, 0]); // cab
        k.box(0.06, 0.9, 2.0, "#2c3e50", [4.42, 2.0, 0]); // windscreen
        k.box(6.0, 2.6, 2.4, "#c9b37e", [-1.2, 1.9, 0]); // cargo body
        k.box(8.8, 0.35, 2.2, "#2a2a2a", [0.4, 0.55, 0]); // chassis
        for (const x of [3.0, -1.0, -3.2]) for (const z of [-1.05, 1.05]) k.wheel(0.55, 0.35, [x, 0.55, z]);
        break;
      }
      case "TILLER": { // power tiller (walk-behind tractor) towing a trailer
        const red = "#c0392b";
        k.box(0.9, 0.55, 0.6, red, [0.9, 0.85, 0]); // engine + gearbox
        k.box(0.35, 0.35, 0.35, "#333", [1.3, 1.25, 0]); // radiator / air filter
        k.cyl(0.06, 0.06, 0.6, "#222", [1.05, 1.45, 0.15], [0, 0, 0], 6); // exhaust
        for (const z of [-0.45, 0.45]) {
          k.wheel(0.42, 0.22, [0.85, 0.42, z]);
          // handlebars rise from the gearbox back toward the driver on the trailer
          k.cyl(0.03, 0.03, 1.8, "#444", [0.15, 1.3, z * 0.75], [0, 0, 1.1], 5);
        }
        k.cyl(0.04, 0.04, 0.95, "#444", [-0.62, 1.68, 0], [Math.PI / 2, 0, 0], 5); // grip bar
        k.cyl(0.04, 0.04, 1.0, "#444", [0.1, 0.6, 0], [0, 0, Math.PI / 2], 5); // hitch
        k.box(1.9, 0.08, 1.4, "#7d6b4f", [-1.0, 0.75, 0]); // trailer
        for (const z of [-0.7, 0.7]) k.box(1.9, 0.4, 0.05, "#7d6b4f", [-1.0, 0.98, z]);
        k.box(0.05, 0.4, 1.4, "#7d6b4f", [-1.95, 0.98, 0]);
        for (const z of [-0.78, 0.78]) k.wheel(0.35, 0.18, [-1.0, 0.35, z]);
        break;
      }
      case "PULPER": { // drum pulper with a cherry hopper
        for (const [x, z] of [[-0.6, -0.4], [0.6, -0.4], [-0.6, 0.4], [0.6, 0.4]]) k.post(x, z, 0.9, "#555", 0.05);
        k.box(1.4, 0.08, 1.0, "#555", [0, 0.9, 0]);
        k.cyl(0.38, 0.38, 1.1, steel, [0, 1.35, 0], [Math.PI / 2, 0, 0], 14); // drum
        k.cyl(0.75, 0.2, 0.7, "#8e969d", [0, 2.05, 0], [0, Math.PI / 4, 0], 4); // hopper
        k.box(0.4, 0.35, 0.35, paint, [0.7, 1.05, 0]); // motor
        k.box(0.8, 0.06, 0.4, steel, [-0.8, 0.95, 0], [0, 0, 0.4]); // outlet chute
        break;
      }
      case "RECV": // cherry receiving platform scale
        k.box(1.5, 0.12, 1.5, "#6f757b", [0, 0.06, 0]).box(1.3, 0.02, 1.3, "#8d949a", [0, 0.13, 0]);
        k.post(0.85, 0, 1.1, "#555", 0.04).box(0.35, 0.25, 0.08, "#222", [0.85, 1.2, 0]).box(0.25, 0.1, 0.02, "#7cf08a", [0.85, 1.22, 0.05]);
        break;
      case "SETTLE": // round wastewater settling tank
        k.add(new THREE.CylinderGeometry(1.4, 1.4, 1.2, 18, 1, true), conc, [0, 0.6, 0]);
        k.cyl(1.38, 1.38, 0.05, "#6b6a4a", [0, 0.9, 0], [0, 0, 0], 18);
        break;
      case "FERM": // fermentation tank (rectangular, tiled)
        for (const z of [-0.9, 0.9]) k.box(2.4, 1.0, 0.15, conc, [0, 0.5, z]);
        for (const x of [-1.15, 1.15]) k.box(0.15, 1.0, 1.9, conc, [x, 0.5, 0]);
        k.box(2.2, 0.05, 1.7, "#9c7a4a", [0, 0.75, 0]);
        break;
      case "WASH": // long washing channel
        for (const z of [-0.35, 0.35]) k.box(7, 0.6, 0.1, conc, [0, 0.3, z]);
        k.box(7, 0.1, 0.8, conc, [0, 0.05, 0]).box(6.9, 0.04, 0.6, water, [0, 0.4, 0]);
        break;
      case "HULLER":
        k.box(1.2, 1.0, 0.8, "#3d6b4a", [0, 0.6, 0]).box(1.3, 0.1, 0.9, "#333", [0, 0.05, 0]);
        k.cyl(0.55, 0.15, 0.6, steel, [-0.2, 1.4, 0], [0, Math.PI / 4, 0], 4);
        k.box(0.4, 0.35, 0.35, paint, [0.75, 0.4, 0]).box(0.6, 0.06, 0.3, steel, [0.75, 0.8, 0.45], [0.5, 0, 0]);
        break;
      case "BEDS": // raised African drying beds with coffee on them
        for (let i = 0; i < 4; i++) {
          const z = (i - 1.5) * 1.6;
          for (const x of [-2.2, 0, 2.2]) for (const dz of [-0.45, 0.45]) k.post(x, z + dz, 0.9, "#6b5a46", 0.04);
          k.box(5, 0.05, 1.0, "#7d7d6b", [0, 0.92, z]).box(4.8, 0.05, 0.9, "#7a3b1e", [0, 0.97, z]);
        }
        break;
      case "POLY": // parabolic polyhouse dryer
        k.box(8, 0.1, 4.2, "#9a9488", [0, 0.05, 0]);
        k.glass(new THREE.CylinderGeometry(2.1, 2.1, 8, 16, 1, true, 0, Math.PI), "#f4f6f8", [0, 0.05, 0], [0, 0, Math.PI / 2]);
        for (let x = -4; x <= 4; x += 2) k.add(new THREE.TorusGeometry(2.1, 0.03, 4, 16, Math.PI), "#cfd3d6", [x, 0.05, 0], [0, Math.PI / 2, 0]);
        k.box(7.4, 0.05, 3.2, "#7a3b1e", [0, 0.6, 0]);
        break;
      case "POLY_CURTAIN":
        k.post(0, 0, 1.2, "#666", 0.04).box(0.3, 0.25, 0.2, "#e0a020", [0, 1.25, 0]);
        break;
      case "BIOGAS": // floating-dome biogas digester
        k.cyl(1.6, 1.6, 0.4, conc, [0, 0.2, 0], [0, 0, 0], 18);
        k.add(new THREE.SphereGeometry(1.5, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2), "#4a6d8c", [0, 0.4, 0]);
        k.cyl(0.05, 0.05, 1.2, "#c0392b", [0, 2.4, 0], [0, 0, 0], 6).cyl(0.25, 0.25, 0.5, conc, [2.1, 0.25, 0], [0, 0, 0], 10);
        break;
      case "VERMI": // vermicompost pit under a thatched roof
        for (const z of [-0.6, 0.6]) k.box(2.5, 0.6, 0.12, conc, [0, 0.3, z]);
        for (const x of [-1.2, 1.2]) k.box(0.12, 0.6, 1.3, conc, [x, 0.3, 0]);
        k.box(2.3, 0.05, 1.1, "#4a3424", [0, 0.5, 0]);
        for (const [x, z] of [[-1.3, -0.7], [1.3, -0.7], [-1.3, 0.7], [1.3, 0.7]]) k.post(x, z, 1.9, "#7a6a50", 0.05);
        k.box(3.0, 0.15, 1.8, "#b59a5a", [0, 1.95, 0], [0.12, 0, 0]);
        break;
      case "GENSET": // 15 kVA diesel generator on a skid
        k.box(2.0, 0.12, 0.9, "#333", [0, 0.06, 0]).box(1.8, 1.1, 0.8, "#e0b020", [0, 0.67, 0]);
        k.box(0.4, 0.5, 0.05, "#222", [0.6, 0.8, 0.43]).cyl(0.05, 0.05, 0.6, "#555", [-0.6, 1.5, 0], [0, 0, 0], 6);
        for (let i = 0; i < 4; i++) k.box(0.02, 0.6, 0.6, "#b8901a", [-0.85 + i * 0.12, 0.7, 0]);
        break;
      case "SOLAR": // 10 kW rooftop array (sits on the store roof)
        for (let r = 0; r < 3; r++) for (let c = 0; c < 6; c++) {
          k.box(1.65, 0.04, 1.0, "#1c3557", [(c - 2.5) * 1.75, 0.5, (r - 1) * 1.6], [-0.35, 0, 0]);
          k.post((c - 2.5) * 1.75, (r - 1) * 1.6 - 0.4, 0.4, "#888", 0.03);
        }
        break;
      case "PUMP": // electric pump set with pipes to the reservoir
        k.box(1.4, 0.15, 0.7, conc, [0, 0.07, 0]);
        k.cyl(0.25, 0.25, 0.6, paint, [-0.3, 0.45, 0], [0, 0, Math.PI / 2], 12); // motor
        k.ball(0.28, "#2f4f6f", [0.2, 0.45, 0], [1, 1, 0.9], 1); // volute
        k.cyl(0.08, 0.08, 3, "#555", [-1.7, 0.45, 0], [0, 0, Math.PI / 2], 8).cyl(0.07, 0.07, 1.5, "#555", [0.2, 1.2, 0], [0, 0, 0], 8);
        break;
      case "VALVE": // irrigation zone valve in a small chamber
        k.box(0.8, 0.3, 0.6, conc, [0, 0.15, 0]);
        k.cyl(0.06, 0.06, 1.4, "#3b6ea5", [0, 0.4, 0], [0, 0, Math.PI / 2], 8);
        k.cyl(0.05, 0.05, 0.35, "#444", [0, 0.6, 0], [0, 0, 0], 6);
        k.add(new THREE.TorusGeometry(0.14, 0.025, 6, 14), "#c0392b", [0, 0.78, 0], [Math.PI / 2, 0, 0]);
        break;
      case "BRUSH": // brush cutter resting on a stand
        k.box(1.6, 0.05, 0.4, "#6b5a46", [0, 0.5, 0]).post(-0.7, 0, 0.5, "#6b5a46", 0.03).post(0.7, 0, 0.5, "#6b5a46", 0.03);
        k.cyl(0.02, 0.02, 1.7, "#888", [0, 0.6, 0], [0, 0, Math.PI / 2], 5);
        k.box(0.28, 0.22, 0.22, "#e07020", [-0.85, 0.65, 0]).cyl(0.13, 0.13, 0.02, "#ccc", [0.9, 0.58, 0], [0, 0, 0], 12);
        k.cyl(0.015, 0.015, 0.5, "#333", [-0.2, 0.7, 0], [Math.PI / 2, 0, 0], 4);
        break;
      case "SPRAY": // backpack sprayer
        k.box(0.36, 0.5, 0.2, "#e8d24a", [0, 0.3, 0]).cyl(0.07, 0.07, 0.05, "#c0392b", [0, 0.58, 0], [0, 0, 0], 8);
        k.cyl(0.012, 0.012, 0.9, "#555", [0.35, 0.3, 0], [0, 0, 1.2], 4).cyl(0.04, 0.02, 0.1, "#333", [0.75, 0.48, 0], [0, 0, 1.2], 6);
        break;
      case "DRONE": { // scouting quadcopter: body, four arms and rotors, a camera underneath
        k.box(0.35, 0.12, 0.35, "#e6e6e6", [0, 0, 0]).box(0.12, 0.1, 0.12, "#222", [0, -0.1, 0]);
        for (const a of [0.785, 2.356, 3.927, 5.498]) {
          const x = 0.32 * Math.cos(a), z = 0.32 * Math.sin(a);
          k.box(0.45, 0.04, 0.05, "#444", [x / 2, 0.02, z / 2], [0, -a, 0]).cyl(0.16, 0.16, 0.01, "#9aa", [x, 0.08, z], [0, 0, 0], 12);
        }
        break;
      }
      case "ROVER": { // scouting rover: a low body on four wheels, a camera mast
        k.box(0.9, 0.3, 0.6, "#3c7a4e", [0, 0.35, 0]).box(0.05, 0.6, 0.05, "#333", [0.3, 0.8, 0]).box(0.12, 0.1, 0.25, "#111", [0.3, 1.1, 0]);
        for (const [x, z] of [[-0.35, -0.33], [0.35, -0.33], [-0.35, 0.33], [0.35, 0.33]]) k.cyl(0.18, 0.18, 0.1, "#222", [x, 0.18, z], [Math.PI / 2, 0, 0], 12);
        break;
      }
      case "CHAINSAW":
        k.box(0.36, 0.22, 0.2, "#e07020", [0, 0.15, 0]).box(0.55, 0.04, 0.06, "#bbb", [0.45, 0.13, 0]).box(0.05, 0.12, 0.18, "#333", [-0.05, 0.32, 0]);
        break;
      default: {
        if (code.startsWith("LAB-")) { // a bench outside the lab with the instrument on it
          k.box(1.2, 0.05, 0.6, "#d8d3c6", [0, 0.85, 0]);
          for (const [x, z] of [[-0.55, -0.25], [0.55, -0.25], [-0.55, 0.25], [0.55, 0.25]]) k.post(x, z, 0.85, "#999", 0.025);
          if (code === "LAB-MIXER") k.cyl(0.35, 0.35, 0.8, "#4a7a5a", [0, 1.3, 0], [0, 0, Math.PI / 2 - 0.3], 12).box(0.4, 0.3, 0.3, paint, [0.45, 1.05, 0]);
          else if (code === "LAB-SCALE") k.box(0.3, 0.1, 0.3, "#eee", [0, 0.93, 0]).cyl(0.1, 0.1, 0.01, "#ccc", [0, 0.99, 0], [0, 0, 0], 12).glass(new THREE.BoxGeometry(0.26, 0.2, 0.26), "#e8f4ff", [0, 1.1, 0]);
          else if (code === "LAB-MOIST") k.box(0.25, 0.15, 0.2, "#2c3e50", [0, 0.95, 0]).box(0.15, 0.06, 0.01, "#7cf08a", [0, 0.98, 0.1]);
          else k.box(0.45, 0.2, 0.32, "#2f6f9f", [0, 0.98, 0]).box(0.4, 0.02, 0.28, "#ddd", [0, 1.09, 0]);
        } else {
          k.box(0.8, 0.8, 0.8, "#d9822b", [0, 0.4, 0]); // anything not modelled yet
        }
      }
    }
    return k.build();
  });
}

// --- buildings ----------------------------------------------------------------------------

function gableRoof(k, w, d, y, rise, colour, overhang = 0.6) {
  const sh = new THREE.Shape([new THREE.Vector2(-d / 2 - overhang, 0), new THREE.Vector2(d / 2 + overhang, 0), new THREE.Vector2(0, rise)]);
  const g = new THREE.ExtrudeGeometry(sh, { depth: w + 2 * overhang, bevelEnabled: false });
  g.translate(0, 0, -(w + 2 * overhang) / 2);
  g.rotateY(Math.PI / 2); // ridge along X
  k.add(g, colour, [0, y, 0]);
}
function windows(k, w, h, d, n, y, colour = "#2c3e50") {
  for (let i = 0; i < n; i++) k.box(1.0, 0.9, 0.06, colour, [(i - (n - 1) / 2) * (w / n), y, d / 2 + 0.02]);
}

export function building(b) {
  return memo(`building:${b.code}`, () => {
    const k = new Kit(), { w, d, h } = b;
    const tile = "#a0442c", conc = "#c9c3b5", sheet = "#8c969c";
    switch (b.code) {
      case "PROC": { // open-sided processing shed: posts, roof, concrete floor
        k.box(w, 0.25, d, conc, [0, 0.12, 0]);
        for (let x = -w / 2 + 0.4; x <= w / 2; x += w / 5) for (const z of [-d / 2 + 0.4, d / 2 - 0.4]) k.post(x, z, h, "#7b8288", 0.18);
        k.box(w, 0.2, 0.2, "#7b8288", [0, h, -d / 2 + 0.4]).box(w, 0.2, 0.2, "#7b8288", [0, h, d / 2 - 0.4]);
        gableRoof(k, w, d, h, 3.2, sheet, 1.0);
        break;
      }
      case "DRY": // concrete drying yard (beds and the polyhouse stand on it)
        k.box(w, 0.3, d, "#d8d3c6", [0, 0.15, 0]);
        for (let x = -w / 2; x <= w / 2; x += 4) k.box(0.05, 0.02, d, "#bdb7a8", [x, 0.31, 0]);
        k.box(w * 0.3, 0.03, d * 0.25, "#7a3b1e", [w * 0.3, 0.32, -d * 0.3]); // coffee spread out to dry
        break;
      case "STORE":
        k.box(w, h, d, "#b98a5e", [0, h / 2, 0]);
        k.box(5, 4, 0.1, "#6d757b", [0, 2, d / 2 + 0.05]); // roller door
        windows(k, w, h, d, 4, h - 1.6, "#3b3b3b");
        gableRoof(k, w, d, h, 2.6, sheet);
        break;
      case "LAB": // estate lab: white, flat roof with parapet
        k.box(w, h, d, "#f1eee6", [0, h / 2, 0]);
        k.box(w + 0.3, 0.5, d + 0.3, "#dcd7cc", [0, h + 0.25, 0]);
        k.box(1.2, 2.2, 0.08, "#2f6f9f", [-w / 4, 1.1, d / 2 + 0.04]);
        windows(k, w, h, d, 3, 2.2, "#5d8fb3");
        k.box(w * 0.5, 0.15, 2.2, "#bbb", [w / 4, 2.9, d / 2 + 1.1]); // veranda
        break;
      case "COMPOST": // three open compost bays
        for (let i = 0; i < 3; i++) {
          const x = (i - 1) * (w / 3);
          for (const dx of [-w / 6, w / 6]) k.box(0.25, 1.1, d * 0.7, conc, [x + dx, 0.55, 0]);
          k.box(w / 3 - 0.5, 0.25, d * 0.7, conc, [x, 0.12, 0]).box(w / 3 - 0.6, 0.8, d * 0.6, "#5a4030", [x, 0.6, 0], [0, 0, 0], [1, 1, 1]);
        }
        k.box(w, 1.1, 0.25, conc, [0, 0.55, -d * 0.35]);
        break;
      case "NURSERY": // shade-net house over seedling beds
        for (let x = -w / 2; x <= w / 2 + 0.01; x += w / 5) for (const z of [-d / 2, d / 2]) k.post(x, z, h, "#777", 0.05);
        k.glass(new THREE.BoxGeometry(w, h, d), "#2f6b3a", [0, h / 2, 0]);
        for (let r = 0; r < 4; r++) k.box(w - 3, 0.25, 1.6, "#4f8a32", [0, 0.2, (r - 1.5) * (d / 4.2)]);
        break;
      case "COWSHED": { // open-fronted cow shed with a tiled roof and feeding trough
        k.box(w, 0.2, d, conc, [0, 0.1, 0]);
        k.box(w, h * 0.75, 0.3, "#d9cbb0", [0, h * 0.37, -d / 2]); // back wall
        for (const x of [-w / 2, w / 2]) k.box(0.3, h * 0.75, d, "#d9cbb0", [x, h * 0.37, 0]);
        for (let x = -w / 2 + 2; x < w / 2; x += w / 4) k.post(x, d / 2 - 0.3, h, "#6b5a46", 0.15);
        k.box(w - 1, 0.5, 0.7, conc, [0, 0.45, -d / 2 + 1]); // trough
        gableRoof(k, w, d, h, 2.4, tile, 0.9);
        break;
      }
      case "COOP": // chicken coop with a wire-fenced run
        k.box(w * 0.45, h, d, "#c9a16e", [-w * 0.27, h / 2, 0]);
        gableRoof(k, w * 0.45, d, h, 1.2, tile, 0.3);
        k.glass(new THREE.BoxGeometry(w * 0.55, 1.5, d), "#d8dde0", [w * 0.22, 0.75, 0]);
        break;
      case "HOUSING": { // a row of four worker houses
        const cols = ["#e3c9a8", "#d8b48f", "#e9d7b9", "#cfa98a"];
        for (let i = 0; i < 4; i++) {
          const x = (i - 1.5) * (w / 4), hw = w / 4 - 1.2;
          k.box(hw, h, d, cols[i], [x, h / 2, 0]);
          k.box(1.0, 2.0, 0.06, "#5b3a22", [x - hw / 4, 1.0, d / 2 + 0.03]).box(0.9, 0.8, 0.06, "#2c3e50", [x + hw / 4, 2.0, d / 2 + 0.03]);
          const r = new Kit(); gableRoof(r, hw, d, 0, 1.8, tile, 0.5); k.s.push(...r.s.map((g) => g.translate(x, h, 0)));
        }
        break;
      }
      case "WORKSHOP":
        k.box(w, h, d, "#8e959c", [0, h / 2, 0]);
        k.box(6, 4.2, 0.1, "#5f666d", [-w / 5, 2.1, d / 2 + 0.05]);
        k.box(1, 2.1, 0.08, "#3b3b3b", [w / 4, 1.05, d / 2 + 0.04]);
        gableRoof(k, w, d, h, 2.2, sheet);
        break;
      default:
        k.box(w, h, d, "#bbb", [0, h / 2, 0]);
        gableRoof(k, w, d, h, 2, tile);
    }
    return k.build();
  });
}
