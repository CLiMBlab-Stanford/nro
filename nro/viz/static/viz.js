// Browser client for `nro viz`: draws cortical surfaces and composites map layers.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TrackballControls } from "three/addons/controls/TrackballControls.js";

const $ = (id) => document.getElementById(id);
const HEMISPHERES = ["L", "R"];
const KINDS = ["inflated", "midthickness", "pial", "white"];
const SPLIT_GAP_MM = 6;
// Native white and pial surfaces can overlap slightly at the medial wall.
// Larger overlaps mean the hemispheres share a center and must be moved apart.
const MAX_MIDLINE_OVERLAP_MM = 15;
const FIT_MARGIN = 0.06; // Fraction of the canvas left empty on each side.
const SEED_COLOR = 0x19d36b;
const OTHER_SEED_COLOR = 0xb8c4bd;

const COLORMAPS = {
  viridis: [[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]],
  hot: [[0.55, 0, 0], [1, 0, 0], [1, 0.55, 0], [1, 1, 0], [1, 1, 0.8]],
  cool: [[0, 0, 0.6], [0, 0.3, 1], [0, 0.8, 1], [0.6, 1, 1]],
  gray: [[0.1, 0.1, 0.1], [0.95, 0.95, 0.95]],
  // Signed maps use "hot" for positive values and this ramp for negative values.
  negative: [[0, 0, 0.6], [0, 0.3, 1], [0, 0.8, 1], [0.6, 1, 1]],
};
// Single-color schemes keep a fixed color and map the value to opacity instead.
const SOLID_COLORS = {
  red: [1, 0.1, 0.1],
  green: [0.1, 0.85, 0.2],
  blue: [0.15, 0.35, 1],
  yellow: [1, 0.9, 0.1],
  cyan: [0.1, 0.9, 0.95],
  magenta: [0.95, 0.2, 0.9],
};
const SOLID = Object.keys(SOLID_COLORS);
const CMAP_CHOICES = {
  metric: ["viridis", "hot", "signed", "cool", "gray", ...SOLID],
  connectivity: ["signed", "hot", "viridis", ...SOLID],
  label: ["labels"],
};

// ---------- status and requests

function setStatus(text, error = false) {
  const element = $("status");
  element.textContent = text || "";
  element.classList.toggle("error", error);
}

async function busy(message, task) {
  state.busy += 1;
  setStatus(message);
  try {
    return await task();
  } catch (error) {
    console.error(error);
    setStatus(error.message || String(error), true);
    throw error;
  } finally {
    state.busy -= 1;
    if (state.busy === 0 && !$("status").classList.contains("error")) setStatus("");
  }
}

function apiURL(path, params = {}) {
  const query = new URLSearchParams(params).toString();
  return query ? `${path}?${query}` : path;
}

async function failure(response) {
  try {
    return new Error((await response.json()).error || response.statusText);
  } catch {
    return new Error(response.statusText);
  }
}

async function getJSON(path, params) {
  const response = await fetch(apiURL(path, params), { credentials: "same-origin" });
  if (!response.ok) throw await failure(response);
  return response.json();
}

async function post(path) {
  const response = await fetch(path, { method: "POST", credentials: "same-origin" });
  if (!response.ok) throw await failure(response);
  return response.json();
}

async function getBinary(path, params) {
  const response = await fetch(apiURL(path, params), { credentials: "same-origin" });
  if (!response.ok) throw await failure(response);
  return { buffer: await response.arrayBuffer(), headers: response.headers };
}

async function getValues(path, params) {
  const { buffer, headers } = await getBinary(path, params);
  const counts = JSON.parse(headers.get("X-Counts"));
  const values = {};
  let offset = 0;
  for (const hemisphere of HEMISPHERES) {
    if (!(hemisphere in counts)) continue;
    values[hemisphere] = new Float32Array(buffer, offset * 4, counts[hemisphere]);
    offset += counts[hemisphere];
  }
  return values;
}

// Each displayed participant is a "brain": its own scene, meshes, and camera,
// drawn into one cell of a grid on the shared canvas.
const state = {
  participants: [],
  brains: [],
  unavailable: [],
  surface: null, // "module\u0000space" chosen in the panel
  kind: "inflated",
  layers: [],
  // One seed per brain, keyed by participant: { hemisphere, vertex }. Within-brain
  // seed maps use their own brain's seed. Intersubject (isc) maps use only the
  // latest seed, so it is drawn differently from the others.
  seeds: new Map(),
  latest: null, // participant whose seed was placed last
  only: null,
  busy: 0,
};

// ---------- rendering

const canvas = $("canvas");
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
} catch (error) {
  setStatus("This browser could not start WebGL, which the viewer requires.", true);
  throw error;
}
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
renderer.setPixelRatio(window.devicePixelRatio);
renderer.autoClear = false;
let background = new THREE.Color("#ffffff");
// Orthographic projection, as in Workbench: sizes do not change with depth.
const CAMERA_DISTANCE_MM = 1000;
// The controls move this camera. Each brain's camera copies its orientation,
// zoom, and pan, and is placed relative to its own brain's center.
const camera = new THREE.OrthographicCamera(-100, 100, 100, -100, 1, 2 * CAMERA_DISTANCE_MM);
let frustumHeight = 200;
// The brain center that the controls camera was fitted to; the controls'
// target minus this anchor is the shared pan.
const anchor = new THREE.Vector3();
let canvasSize = { width: 1, height: 1 };

function cellAspect() {
  const cell = state.brains[0]?.rect;
  return cell ? cell.width / Math.max(cell.height, 1) : canvasSize.width / Math.max(canvasSize.height, 1);
}

function setFrustum(target, aspect, scale = 1) {
  const height = frustumHeight * scale;
  target.left = (-height / 2) * aspect;
  target.right = (height / 2) * aspect;
  target.top = height / 2;
  target.bottom = -height / 2;
  target.updateProjectionMatrix();
}

function updateFrustum() {
  setFrustum(camera, cellAspect());
  invalidate();
}
camera.up.set(0, 0, 1);
// Turntable rotation keeps the superior axis vertical on screen. OrbitControls
// reads camera.up once, so camera.up must stay +z while it is active.
const turntable = new OrbitControls(camera, canvas);
turntable.rotateSpeed = 0.8;
turntable.zoomSpeed = 1.2;
turntable.screenSpacePanning = true;
const trackball = new TrackballControls(camera, canvas);
trackball.rotateSpeed = 3;
trackball.zoomSpeed = 1.2;
trackball.panSpeed = 0.6;
trackball.staticMoving = true;
trackball.enabled = false;
let controls = turntable;
const material = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide });
const seedGeometry = new THREE.SphereGeometry(1.6, 16, 12);
const latestSeedMaterial = new THREE.MeshBasicMaterial({ color: SEED_COLOR });
const otherSeedMaterial = new THREE.MeshBasicMaterial({ color: OTHER_SEED_COLOR });
const seedMarkers = new Map(); // participant -> marker mesh

// The latest seed, with its participant, or null.
function latestSeed() {
  const seed = state.latest !== null && state.seeds.get(state.latest);
  return seed ? { participant: state.latest, ...seed } : null;
}

function clearSeeds() {
  state.seeds.clear();
  state.latest = null;
  for (const marker of seedMarkers.values()) marker.removeFromParent();
  seedMarkers.clear();
}

function newBrain(participant, view) {
  const scene = new THREE.Scene();
  scene.background = background;
  scene.add(new THREE.AmbientLight(0xffffff, 0.4 * Math.PI));
  const light = new THREE.DirectionalLight(0xffffff, 0.75 * Math.PI);
  scene.add(light, light.target);
  return {
    participant,
    view,
    family: null,
    scene,
    light,
    camera: new THREE.OrthographicCamera(-100, 100, 100, -100, 1, 2 * CAMERA_DISTANCE_MM),
    meshes: {},
    geometries: new Map(),
    sulc: null,
    sulcScale: 1,
    center: new THREE.Vector3(),
    // Frustum size relative to the largest drawn brain, so each brain fills
    // its cell about equally and overall brain size is not shown.
    scale: 1,
    rect: { x: 0, y: 0, width: 1, height: 1 },
  };
}

function brainOf(participant) {
  return state.brains.find((brain) => brain.participant === participant);
}

function applyTheme() {
  const color = getComputedStyle(document.documentElement).getPropertyValue("--canvas").trim();
  background = new THREE.Color(color || "#ffffff");
  for (const brain of state.brains) brain.scene.background = background;
  invalidate();
}

// Choose the column count that gives the largest cells for brains about 1.6
// times as wide as they are tall (the splayed layout), then fill rows top down.
function layoutGrid() {
  const { width, height } = canvasSize;
  const count = state.brains.length;
  let columns = 1;
  let best = -1;
  for (let candidate = 1; candidate <= Math.max(count, 1); candidate += 1) {
    const rows = Math.ceil(count / candidate);
    const score = Math.min(width / candidate / 1.6, height / rows);
    if (score > best) [best, columns] = [score, candidate];
  }
  const rows = Math.max(Math.ceil(count / columns), 1);
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  const labels = state.brains.map((brain, index) => {
    const column = index % columns;
    const row = Math.floor(index / columns);
    brain.rect = { x: column * cellWidth, y: row * cellHeight, width: cellWidth, height: cellHeight };
    const label = document.createElement("div");
    label.className = "brain-label";
    label.textContent = `sub-${brain.participant}`;
    label.style.left = `${brain.rect.x + 8}px`;
    label.style.top = `${brain.rect.y + 6}px`;
    return label;
  });
  // A single brain needs no label; the panel names the participant.
  $("brain-labels").replaceChildren(...(count > 1 ? labels : []));
}

function resize() {
  const { clientWidth: width, clientHeight: height } = canvas.parentElement;
  renderer.setSize(width, height, false);
  canvasSize = { width: Math.max(width, 1), height: Math.max(height, 1) };
  layoutGrid();
  updateFrustum();
  trackball.handleResize();
  invalidate();
}

// Draw only after the camera, geometry, or colors change.
let stale = true;
function invalidate() {
  stale = true;
}
turntable.addEventListener("change", invalidate);
trackball.addEventListener("change", invalidate);

function useTrackball(enabled) {
  const target = controls.target.clone();
  controls.enabled = false;
  controls = enabled ? trackball : turntable;
  controls.target.copy(target);
  controls.enabled = true;
  resetView();
}

// Give a brain's camera the controls camera's orientation, zoom, and pan,
// centered on the brain's own center and sized by the brain's scale.
function syncCamera(brain) {
  const pan = controls.target.clone().sub(anchor).multiplyScalar(brain.scale);
  const target = brain.center.clone().add(pan);
  brain.camera.position.copy(target).add(camera.position.clone().sub(controls.target));
  brain.camera.quaternion.copy(camera.quaternion);
  brain.camera.up.copy(camera.up);
  brain.camera.zoom = camera.zoom;
  setFrustum(brain.camera, brain.rect.width / Math.max(brain.rect.height, 1), brain.scale);
  brain.camera.updateMatrixWorld();
  brain.light.position.copy(brain.camera.position);
  brain.light.target.position.copy(target);
}

function renderAll() {
  const { width, height } = canvasSize;
  renderer.setScissorTest(false);
  renderer.setClearColor(background);
  renderer.clear();
  renderer.setScissorTest(true);
  for (const brain of state.brains) {
    syncCamera(brain);
    const { x, y, width: w, height: h } = brain.rect;
    // WebGL viewports start at the bottom left.
    renderer.setViewport(x, height - y - h, w, h);
    renderer.setScissor(x, height - y - h, w, h);
    renderer.render(brain.scene, brain.camera);
  }
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, width, height);
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  if (!stale) return;
  stale = false;
  renderAll();
}

// Render one frame and save it immediately, before the browser clears the
// drawing buffer. Participant labels are drawn onto the saved image.
function downloadPNG() {
  renderAll();
  const output = document.createElement("canvas");
  output.width = canvas.width;
  output.height = canvas.height;
  const context = output.getContext("2d");
  context.drawImage(canvas, 0, 0);
  if (state.brains.length > 1) {
    const scale = canvas.width / canvasSize.width;
    context.font = `${13 * scale}px system-ui, sans-serif`;
    context.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#000";
    context.textBaseline = "top";
    for (const brain of state.brains) {
      context.fillText(`sub-${brain.participant}`, (brain.rect.x + 8) * scale, (brain.rect.y + 6) * scale);
    }
  }
  const link = document.createElement("a");
  const name = [$("project").value, ...state.brains.map((brain) => brain.participant)].filter(Boolean).join("_") || "render";
  link.download = `nro-viz_${name}.png`;
  link.href = output.toDataURL("image/png");
  link.click();
}

function visibleMeshes(brain) {
  return HEMISPHERES.map((hemisphere) => brain.meshes[hemisphere]).filter((mesh) => mesh && mesh.visible);
}

function drawnBrains() {
  return state.brains.filter((brain) => visibleMeshes(brain).length);
}

const VIEWS = {
  // Lateral and medial views show one hemisphere; with an orthographic camera
  // the far hemisphere would otherwise show around the near one's edges.
  left: { direction: [-1, 0, 0], up: [0, 0, 1], only: "L" },
  right: { direction: [1, 0, 0], up: [0, 0, 1], only: "R" },
  "left-medial": { direction: [1, 0, 0], up: [0, 0, 1], only: "L" },
  "right-medial": { direction: [-1, 0, 0], up: [0, 0, 1], only: "R" },
  // Polar views lean slightly posterior so turntable rotation keeps a defined up.
  dorsal: { direction: [0, -0.002, 1], up: [0, 1, 0] },
  ventral: { direction: [0, -0.002, -1], up: [0, 1, 0] },
  anterior: { direction: [0, 1, 0], up: [0, 0, 1] },
  posterior: { direction: [0, -1, 0], up: [0, 0, 1] },
};

function setView(name) {
  const view = VIEWS[name];
  state.only = view.only || null;
  for (const brain of state.brains) {
    for (const hemisphere of HEMISPHERES) {
      if (brain.meshes[hemisphere]) brain.meshes[hemisphere].visible = !state.only || state.only === hemisphere;
    }
  }
  // View directions are anatomical. A single-hemisphere view follows that
  // hemisphere's layout rotation, which is the same in every brain, so splayed
  // lateral and medial views still face the requested surface.
  const reference = state.brains.find((brain) => view.only && brain.meshes[view.only]);
  const rotation = reference ? reference.meshes[view.only].quaternion : new THREE.Quaternion();
  const direction = new THREE.Vector3(...view.direction).normalize().applyQuaternion(rotation);
  camera.position.copy(controls.target).addScaledVector(direction, 100);
  if (controls === trackball) camera.up.set(...view.up).applyQuaternion(rotation);
  else camera.up.set(0, 0, 1);
  camera.lookAt(controls.target);
  fitView();
}

// Keep the current viewing direction. Center each brain on the projected
// extent of its visible vertices. Scale each brain's frustum by the diagonal
// of its visible bounding box relative to the largest brain's, so brains of
// different sizes fill their cells alike whatever the viewing direction. Then
// choose one base frustum size, from the brain that needs the most room, so
// each brain fits its cell up to FIT_MARGIN.
function fitView() {
  const brains = drawnBrains();
  if (!brains.length) return;
  const back = camera.position.clone().sub(controls.target);
  if (back.lengthSq() === 0) back.set(-1, 0, 0);
  back.normalize();
  camera.position.copy(controls.target).add(back);
  camera.lookAt(controls.target);
  camera.updateMatrixWorld();
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
  const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
  const point = new THREE.Vector3();
  const usable = 1 - 2 * FIT_MARGIN;
  let height = 1;
  const boxes = new Map();
  for (const brain of brains) {
    const box = new THREE.Box3();
    for (const mesh of visibleMeshes(brain)) box.expandByObject(mesh);
    boxes.set(brain, box);
  }
  const sizes = brains.map((brain) => boxes.get(brain).getSize(point).length());
  const largest = Math.max(...sizes);
  brains.forEach((brain, index) => {
    brain.scale = largest > 0 && sizes[index] > 0 ? sizes[index] / largest : 1;
  });
  for (const brain of brains) {
    const meshes = visibleMeshes(brain);
    const box = boxes.get(brain);
    const center = box.getCenter(new THREE.Vector3());
    let [minRight, maxRight, minUp, maxUp] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const mesh of meshes) {
      const positions = mesh.geometry.getAttribute("position");
      for (let index = 0; index < positions.count; index += 2) {
        point.fromBufferAttribute(positions, index).applyMatrix4(mesh.matrixWorld).sub(center);
        const [r, u] = [point.dot(right), point.dot(up)];
        minRight = Math.min(minRight, r);
        maxRight = Math.max(maxRight, r);
        minUp = Math.min(minUp, u);
        maxUp = Math.max(maxUp, u);
      }
    }
    center.addScaledVector(right, (minRight + maxRight) / 2).addScaledVector(up, (minUp + maxUp) / 2);
    brain.center.copy(center);
    const aspect = brain.rect.width / Math.max(brain.rect.height, 1);
    const needed = Math.max((maxRight - minRight) / usable / aspect, (maxUp - minUp) / usable);
    height = Math.max(height, needed / brain.scale);
  }
  frustumHeight = height;
  anchor.copy(brains[0].center);
  camera.zoom = 1;
  updateFrustum();
  camera.position.copy(anchor).addScaledVector(back, CAMERA_DISTANCE_MM);
  controls.target.copy(anchor);
  controls.update();
  invalidate();
}

function resetView() {
  setView($("layout").value === "splayed" ? "posterior" : "left");
}

// "separated" moves the hemispheres apart along x. "splayed" rotates each one
// 90 degrees about the vertical axis so both lateral surfaces face posterior.
// From behind, the left hemisphere then appears in its usual lateral view on
// the left and the right hemisphere on the right, with the base still down.
function layoutHemispheres() {
  for (const brain of state.brains) layoutBrain(brain);
  invalidate();
}

function layoutBrain(brain) {
  const layout = $("layout").value;
  const boxes = {};
  for (const hemisphere of HEMISPHERES) {
    const geometry = brain.meshes[hemisphere]?.geometry;
    if (!geometry) continue;
    geometry.computeBoundingBox();
    boxes[hemisphere] = geometry.boundingBox;
  }
  const overlap = boxes.L && boxes.R ? boxes.L.max.x - boxes.R.min.x : 0;
  for (const hemisphere of HEMISPHERES) {
    const mesh = brain.meshes[hemisphere];
    if (!mesh) continue;
    const box = boxes[hemisphere];
    const sign = hemisphere === "L" ? -1 : 1;
    if (layout === "splayed") {
      const rotation = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), (-sign * Math.PI) / 2);
      const center = box.getCenter(new THREE.Vector3());
      const halfWidth = (box.max.y - box.min.y) / 2;
      const destination = new THREE.Vector3(sign * (SPLIT_GAP_MM / 2 + halfWidth), 0, center.z);
      mesh.quaternion.copy(rotation);
      mesh.position.copy(destination.sub(center.applyQuaternion(rotation)));
      mesh.updateMatrixWorld();
      continue;
    }
    mesh.quaternion.identity();
    let offset = 0;
    if (layout === "together" && overlap > MAX_MIDLINE_OVERLAP_MM) {
      // Surfaces centered on their own hemisphere, such as FreeSurfer inflated
      // surfaces, would coincide; place them so they meet at the midline.
      offset = sign < 0 ? -Math.max(box.max.x, 0) : -Math.min(box.min.x, 0);
    } else if (layout === "separated") {
      offset = sign < 0 ? -SPLIT_GAP_MM / 2 - Math.max(box.max.x, 0) : SPLIT_GAP_MM / 2 - Math.min(box.min.x, 0);
    }
    mesh.position.set(offset, 0, 0);
    mesh.updateMatrixWorld();
  }
}

async function surfaceGeometry(brain, kind, hemisphere) {
  const family = brain.family;
  const key = `${family.id}/${kind}/${hemisphere}`;
  if (brain.geometries.has(key)) return brain.geometries.get(key);
  const { buffer, headers } = await getBinary("/api/mesh", { surface: family.id, hemi: hemisphere, kind });
  const vertices = Number(headers.get("X-Vertices"));
  const triangles = Number(headers.get("X-Triangles"));
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer, 0, vertices * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, vertices * 12, triangles * 3), 1));
  geometry.computeVertexNormals();
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(vertices * 3), 3));
  brain.geometries.set(key, geometry);
  return geometry;
}

async function showSurfaces({ reframe }) {
  if (!state.brains.length) return;
  await busy(`Loading ${state.kind} surfaces...`, async () => {
    await Promise.all(
      state.brains.map(async (brain) => {
        const geometries = await Promise.all(HEMISPHERES.map((hemisphere) => surfaceGeometry(brain, state.kind, hemisphere)));
        HEMISPHERES.forEach((hemisphere, index) => {
          let mesh = brain.meshes[hemisphere];
          if (!mesh) {
            mesh = new THREE.Mesh(geometries[index], material);
            mesh.userData = { hemisphere, participant: brain.participant };
            brain.meshes[hemisphere] = mesh;
            brain.scene.add(mesh);
          }
          mesh.geometry = geometries[index];
          mesh.visible = !state.only || state.only === hemisphere;
        });
      }),
    );
    layoutHemispheres();
    placeSeedMarkers();
    recolor();
    if (reframe) resetView();
    else fitView();
  });
}

function clearSurfaces(brain) {
  for (const hemisphere of HEMISPHERES) {
    if (brain.meshes[hemisphere]) brain.scene.remove(brain.meshes[hemisphere]);
  }
  for (const geometry of brain.geometries.values()) geometry.dispose();
  brain.geometries.clear();
  brain.meshes = {};
}

// ---------- color

function sample(stops, t) {
  const position = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const index = Math.min(Math.floor(position), stops.length - 2);
  const fraction = position - index;
  const [a, b] = [stops[index], stops[index + 1]];
  return [a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction, a[2] + (b[2] - a[2]) * fraction];
}

function finite(value) {
  return value !== "" && value !== null && Number.isFinite(Number(value)) ? Number(value) : null;
}

// Return [r, g, b, alpha] for one value, or null when the vertex stays uncolored.
function colorFor(layer, value, labels = layer.labels) {
  if (!Number.isFinite(value)) return null;
  const opacity = layer.opacity;
  if (layer.cmap === "labels") {
    const entry = labels && labels[String(Math.round(value))];
    if (!entry || entry.rgba[3] === 0 || Math.round(value) === 0) return null;
    return [entry.rgba[0], entry.rgba[1], entry.rgba[2], entry.rgba[3] * opacity];
  }
  const threshold = finite(layer.threshold);
  const max = finite(layer.max) ?? 1;
  if (layer.cmap === "signed") {
    // Max saturates positive values and min saturates negative ones; an empty
    // min mirrors max. The threshold hides magnitudes below it on both sides.
    const magnitude = Math.abs(value);
    const floor = threshold ?? 0;
    if (magnitude < floor || magnitude === 0) return null;
    const limit = value > 0 ? Math.abs(max) : Math.abs(finite(layer.min) ?? -max);
    const t = (magnitude - floor) / Math.max(limit - floor, 1e-12);
    const rgb = sample(value > 0 ? COLORMAPS.hot : COLORMAPS.negative, t);
    return [...rgb, opacity];
  }
  if (threshold !== null && value < threshold) return null;
  const min = finite(layer.min) ?? 0;
  const t = Math.min(Math.max((value - min) / Math.max(max - min, 1e-12), 0), 1);
  if (layer.cmap in SOLID_COLORS) return t > 0 ? [...SOLID_COLORS[layer.cmap], t * opacity] : null;
  return [...sample(COLORMAPS[layer.cmap], t), opacity];
}

// FreeSurfer sulc is positive in sulci, which are drawn darker.
function sulcGray(value, shading, scale) {
  if (!Number.isFinite(value)) return 0.62;
  if (shading === "binary") return value > 0 ? 0.42 : 0.68;
  const t = Math.min(Math.max(value / scale, -1), 1);
  return 0.56 - 0.24 * t;
}

function recolor() {
  // Seed markers are shown only while a visible layer is a seed correlation.
  // Earlier seeds matter only to within-brain maps; isc maps use the latest.
  const visible = state.layers.filter((layer) => layer.visible && layer.meta.kind === "connectivity");
  const withinBrain = visible.some((layer) => !layer.meta.intersubject);
  for (const [participant, marker] of seedMarkers) {
    marker.visible = participant === state.latest ? visible.length > 0 : withinBrain;
  }
  const additive = $("additive").checked;
  const shading = $("shading").value;
  const drawn = state.layers.filter((layer) => layer.visible).slice().reverse();
  for (const brain of state.brains) {
    for (const hemisphere of HEMISPHERES) {
      const mesh = brain.meshes[hemisphere];
      if (!mesh) continue;
      const colors = mesh.geometry.getAttribute("color");
      const array = colors.array;
      const count = colors.count;
      const sulc = shading !== "none" && brain.sulc?.[hemisphere]?.length === count ? brain.sulc[hemisphere] : null;
      const sources = drawn
        .map((layer) => {
          const entry = layer.brains.get(brain.participant);
          return [layer, entry?.values?.[hemisphere], entry?.labels];
        })
        .filter(([layer, values]) => {
          const matches = values && values.length === count;
          if (values && !matches) layer.mismatch = true;
          return matches;
        });
      for (let vertex = 0; vertex < count; vertex += 1) {
        const gray = sulc ? sulcGray(sulc[vertex], shading, brain.sulcScale) : 0.62;
        let r = gray;
        let g = gray;
        let b = gray;
        if (additive) {
          // Sum the layers' weighted colors among themselves, then lay the sum over
          // the shading with their combined opacity. The shading never enters the sum.
          let [sumR, sumG, sumB, coverage] = [0, 0, 0, 0];
          for (const [layer, values, labels] of sources) {
            const color = colorFor(layer, values[vertex], labels);
            if (!color) continue;
            const alpha = color[3];
            sumR += color[0] * alpha;
            sumG += color[1] * alpha;
            sumB += color[2] * alpha;
            coverage += alpha;
          }
          const keep = 1 - Math.min(coverage, 1);
          r = gray * keep + sumR;
          g = gray * keep + sumG;
          b = gray * keep + sumB;
        } else {
          for (const [layer, values, labels] of sources) {
            const color = colorFor(layer, values[vertex], labels);
            if (!color) continue;
            const alpha = color[3];
            r = r * (1 - alpha) + color[0] * alpha;
            g = g * (1 - alpha) + color[1] * alpha;
            b = b * (1 - alpha) + color[2] * alpha;
          }
        }
        array[vertex * 3] = Math.min(r, 1);
        array[vertex * 3 + 1] = Math.min(g, 1);
        array[vertex * 3 + 2] = Math.min(b, 1);
      }
      colors.needsUpdate = true;
    }
  }
  invalidate();
  for (const layer of state.layers) {
    if (layer.mismatch) layer.hint.textContent = "Vertex counts differ from the displayed surfaces.";
  }
}

// Summarize a sample of finite values from one or more brains. Exact zeros are
// counted separately because surface metrics such as thickness use zero for
// the medial wall.
function summarize(...sets) {
  const sample = [];
  let zeros = 0;
  let total = 0;
  for (const values of sets) {
    for (const hemisphere of HEMISPHERES) {
      const array = values?.[hemisphere];
      if (!array) continue;
      for (let index = 0; index < array.length; index += 7) {
        const value = array[index];
        if (!Number.isFinite(value)) continue;
        total += 1;
        if (value === 0) zeros += 1;
        else sample.push(value);
      }
    }
  }
  sample.sort((a, b) => a - b);
  const quantile = (fraction) => (sample.length ? sample[Math.min(sample.length - 1, Math.floor(fraction * sample.length))] : 0);
  return { quantile, zeroFraction: total ? zeros / total : 0 };
}

// ---------- layers
//
// A layer card is chosen once, by a key that does not depend on the
// participant, and each brain draws its own file for that key.

function compatible(layer, family) {
  if (!family) return false;
  return Object.entries(layer.vertex_counts).every(([hemisphere, count]) => family.vertex_counts[hemisphere] === count);
}

// Layers that differ only by lineage share one menu entry; a separate lineage
// menu picks among them. Labels already omit the participant, space, and
// hemisphere entities, so the key matches across participants.
function entryKey(layer) {
  return [layer.module, layer.kind, layer.label, layer.space || ""].join("\u0000");
}

// Every displayable layer of every brain, paired with its brain.
function brainLayers() {
  return state.brains.flatMap((brain) =>
    (brain.view.layers || []).filter((layer) => compatible(layer, brain.family)).map((layer) => ({ brain, layer })),
  );
}

function layerFor(brain, key, lineage) {
  return (brain.view.layers || []).find(
    (layer) => entryKey(layer) === key && (layer.lineage || "") === lineage && compatible(layer, brain.family),
  );
}

function lineagesOf(key) {
  return [...new Set(brainLayers().filter(({ layer }) => entryKey(layer) === key).map(({ layer }) => layer.lineage || ""))];
}

function fillLineages(select, row, layers) {
  const lineages = [...new Set(layers.map((layer) => layer.lineage || ""))];
  refillSelect(select, lineages, (value) => value || "(unnamed)");
  row.hidden = lineages.length < 2;
}

function describe(layer) {
  const suffix = layer.kind === "connectivity" ? " (seed correlation)" : layer.maps.length > 1 ? ` (${layer.maps.length} maps)` : "";
  return `${layer.label}${suffix}`;
}

// Contrast statmaps are chosen through separate analysis, grain, instance, and
// statistic menus instead of one entry per file in the general layer list.
const GRAIN_ORDER = ["subject", "session", "run"];

function contrastLayers() {
  return brainLayers()
    .map(({ layer }) => layer)
    .filter((layer) => layer.contrast);
}

function refillSelect(select, values, label = (value) => value) {
  const previous = select.value;
  select.replaceChildren(...values.map((value) => new Option(label(value), value)));
  if (values.includes(previous)) select.value = previous;
}

function uniqueValues(layers, key, order) {
  const values = [...new Set(layers.map((layer) => layer.contrast[key]))];
  if (!order) return values;
  const rank = (value) => (order.includes(value) ? order.indexOf(value) : order.length);
  return values.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b, undefined, { numeric: true }));
}

function updateContrastMenus() {
  const all = contrastLayers();
  $("contrasts").hidden = !all.length;
  if (!all.length) return;
  refillSelect($("contrast-analysis"), uniqueValues(all, "analysis"));
  const inAnalysis = all.filter((layer) => layer.contrast.analysis === $("contrast-analysis").value);
  refillSelect($("contrast-grain"), uniqueValues(inAnalysis, "grain", GRAIN_ORDER));
  const grain = $("contrast-grain").value;
  const inGrain = inAnalysis.filter((layer) => layer.contrast.grain === grain);
  const instances = uniqueValues(inGrain, "instance", []);
  refillSelect($("contrast-instance"), instances, (value) => value || "(all)");
  $("contrast-instance-row").hidden = !instances.some(Boolean);
  $("contrast-instance-row").firstChild.textContent = `${grain === "run" ? "Run" : grain === "session" ? "Session" : "Instance"} `;
  const inInstance = inGrain.filter((layer) => layer.contrast.instance === $("contrast-instance").value);
  refillSelect($("contrast-stat"), uniqueValues(inInstance, "stat", ["t", "z", "p", "effect", "variance", "dof"]));
  const inStat = inInstance.filter((layer) => layer.contrast.stat === $("contrast-stat").value);
  fillLineages($("contrast-lineage"), $("contrast-lineage-row"), inStat);
}

function selectedContrast() {
  const choice = {
    analysis: $("contrast-analysis").value,
    grain: $("contrast-grain").value,
    instance: $("contrast-instance").value,
    stat: $("contrast-stat").value,
  };
  const lineage = $("contrast-lineage").value;
  return contrastLayers().find(
    (layer) =>
      Object.entries(choice).every(([key, value]) => layer.contrast[key] === value) && (layer.lineage || "") === lineage,
  );
}

function populateAvailable() {
  updateContrastMenus();
  const select = $("available");
  select.replaceChildren();
  const layers = brainLayers()
    .map(({ layer }) => layer)
    .filter((layer) => !layer.contrast);
  const groups = new Map();
  const seen = new Set();
  for (const layer of layers) {
    const key = entryKey(layer);
    if (seen.has(key)) continue;
    seen.add(key);
    if (!groups.has(layer.module)) {
      const group = document.createElement("optgroup");
      group.label = layer.module;
      groups.set(layer.module, group);
      select.append(group);
    }
    groups.get(layer.module).append(new Option(describe(layer), key));
  }
  if (!layers.length) {
    const text = contrastLayers().length ? "No other layers match these surfaces" : "No layers match these surfaces";
    select.append(new Option(text, ""));
  }
  $("add").disabled = !layers.length;
  updateAvailableLineages();
}

function availableChoices() {
  const key = $("available").value;
  return brainLayers()
    .map(({ layer }) => layer)
    .filter((layer) => !layer.contrast && entryKey(layer) === key);
}

function updateAvailableLineages() {
  fillLineages($("available-lineage"), $("available-lineage-row"), availableChoices());
}

function selectedAvailable() {
  const lineage = $("available-lineage").value;
  return availableChoices().find((layer) => (layer.lineage || "") === lineage);
}

// Each range field shows the user's value, or is blank with the current map's
// default as its placeholder. User values persist across map changes until
// the user edits or clears them.
const RANGE_FIELDS = ["min", "max", "threshold"];

function applyScale(layer) {
  const { user, auto } = layer;
  layer.cmap = user.cmap ?? auto.cmap ?? CMAP_CHOICES[layer.meta.kind][0];
  const signed = layer.cmap === "signed";
  // A signed scale with only one bound set by the user mirrors that bound.
  layer.min = user.min ?? (signed && user.max !== null ? -Math.abs(user.max) : auto.min ?? null);
  layer.max = user.max ?? (signed && user.min !== null ? Math.abs(user.min) : auto.max ?? null);
  layer.threshold = user.threshold ?? auto.threshold ?? null;
}

function syncInputs(layer) {
  const card = layer.card;
  card.querySelector(".cmap").value = layer.cmap;
  for (const field of RANGE_FIELDS) {
    const input = card.querySelector(`.${field}`);
    input.value = layer.user[field] ?? "";
    input.placeholder = layer[field] ?? "";
    input.disabled = layer.cmap === "labels";
  }
}

// Return the default colors and range for the layer's current values, taken
// over every brain so that one scale applies to all of them.
function defaultScale(layer) {
  if (layer.meta.kind === "label") return {};
  if (layer.meta.kind === "connectivity") return { cmap: "signed", max: 0.6, threshold: null, min: -0.6 };
  // Network maps are correlations with a network's time course. Show the
  // network's own side from r = 0.3, fully opaque by r = 0.6.
  if (layer.meta.module === "networks" && layer.meta.kind === "metric")
    return { cmap: "blue", min: 0.3, max: 0.6, threshold: 0.3 };
  const sets = [...layer.brains.values()].map((entry) => entry.values).filter(Boolean);
  if (!sets.length) return {};
  const { quantile, zeroFraction } = summarize(...sets);
  const low = quantile(0.02);
  const high = quantile(0.98);
  const round = (value) => Number(value.toPrecision(3));
  if (low < 0 && high > 0) {
    const magnitude = Math.max(Math.abs(low), Math.abs(high));
    return { cmap: "signed", min: -round(magnitude), max: round(magnitude), threshold: null };
  }
  // Hide a block of exact zeros, such as a medial wall, below the lowest real value.
  const threshold = zeroFraction > 0.01 && low > 0 ? round(quantile(0)) : null;
  return { min: round(low), max: round(high), threshold };
}

// ---------- maps
//
// With one brain the map menu lists the layer's maps by index. With several,
// it lists map names, and each brain draws its own map of that name. Network
// maps are named "Network 003 | lang001, md002"; their numbers do not
// correspond across participants, so with several brains the menu lists the
// candidate names instead.

function networkCandidates(name) {
  const [, candidates = ""] = String(name).split("|");
  return candidates
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
}

function byCandidate(layer) {
  return layer.meta.module === "networks" && state.brains.length > 1;
}

function mapChoices(layer) {
  const metas = [...layer.brains.values()].map((entry) => entry.meta).filter(Boolean);
  if (state.brains.length < 2) {
    return layer.meta.maps.map((name, index) => [`i:${index}`, name || `map ${index + 1}`]);
  }
  const names = [...new Set(metas.flatMap((meta) => meta.maps))];
  if (byCandidate(layer)) {
    const candidates = [...new Set(names.flatMap(networkCandidates))];
    candidates.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    return candidates.map((candidate) => [`c:${candidate}`, candidate]);
  }
  return names.map((name) => [`n:${name}`, name || "(unnamed)"]);
}

// Return the brain's map index for the chosen entry, or -1 when it has none.
function mapIndex(layer, meta) {
  const [type, ...rest] = layer.map.split(":");
  const value = rest.join(":");
  if (type === "i") return Number(value) < meta.maps.length ? Number(value) : -1;
  if (type === "c") return meta.maps.findIndex((name) => networkCandidates(name).includes(value));
  return meta.maps.indexOf(value);
}

function fillMapMenu(layer) {
  const select = layer.card.querySelector(".map");
  const choices = mapChoices(layer);
  const previous = layer.map;
  select.replaceChildren(...choices.map(([value, label]) => new Option(label, value)));
  if (!choices.length && byCandidate(layer)) select.append(new Option("(no candidate names)", ""));
  const values = choices.map(([value]) => value);
  layer.map = values.includes(previous) ? previous : values[0] || "";
  select.value = layer.map;
  layer.card.querySelector(".map-row").hidden = choices.length < 2 && !byCandidate(layer);
}

// ---------- intersubject factors

function iscLayer(brain, space, lineage) {
  return (brain.view.layers || []).find(
    (layer) =>
      layer.intersubject &&
      (layer.space || "") === (space || "") &&
      (layer.lineage || "") === lineage &&
      compatible(layer, brain.family),
  );
}

function pairingText(pairing) {
  if (!pairing.paired_runs) {
    const reasons = [...new Set(pairing.skipped.map((item) => item.reason))];
    return `no matching runs${reasons.length ? ` (${reasons.join("; ")})` : ""}`;
  }
  return `${pairing.paired_runs} paired run${pairing.paired_runs === 1 ? "" : "s"}, ${pairing.shared_frames} shared frames`;
}

async function intersubjectValues(layer, brain, seedBrain, seed) {
  const entry = layer.brains.get(brain.participant);
  const lineage = layer.meta.lineage || "";
  const source = iscLayer(seedBrain, layer.meta.space, lineage);
  const target = iscLayer(brain, layer.meta.space, lineage);
  entry.pairing = null;
  if (!source || !target) {
    entry.values = null;
    entry.note = `no isc factors for sub-${(source ? brain : seedBrain).participant}`;
    return;
  }
  const { buffer, headers } = await getBinary("/api/intersubject", {
    source: source.id,
    target: target.id,
    hemi: seed.hemisphere,
    vertex: seed.vertex,
  });
  entry.values = splitValues(buffer, JSON.parse(headers.get("X-Counts")));
  entry.pairing = JSON.parse(headers.get("X-Pairing"));
  entry.note = `intersubject: ${pairingText(entry.pairing)}`;
  if (!entry.pairing.paired_runs) entry.values = null;
}

function splitValues(buffer, counts) {
  const values = {};
  let offset = 0;
  for (const hemisphere of HEMISPHERES) {
    if (!(hemisphere in counts)) continue;
    values[hemisphere] = new Float32Array(buffer, offset * 4, counts[hemisphere]);
    offset += counts[hemisphere];
  }
  return values;
}

// ---------- loading

async function loadBrainLayer(layer, brain) {
  const entry = layer.brains.get(brain.participant);
  const meta = entry.meta;
  entry.note = "";
  entry.values = null;
  if (layer.meta.kind === "connectivity") {
    // An isc layer maps the latest seed onto every brain: within its own brain,
    // and intersubject elsewhere. Other seed layers map each brain's own seed.
    const seed = layer.meta.intersubject ? latestSeed() : state.seeds.get(brain.participant);
    const seedBrain = layer.meta.intersubject ? seed && brainOf(seed.participant) : brain;
    if (!seed || !seedBrain) {
      if (meta) await getJSON("/api/prepare", { layer: meta.id });
      if (!layer.meta.intersubject && state.seeds.size) entry.note = "click this brain to place its seed";
      return;
    }
    if (brain !== seedBrain) {
      await intersubjectValues(layer, brain, seedBrain, seed);
      return;
    }
    if (!meta) {
      entry.note = "no file for this layer";
      return;
    }
    entry.values = await getValues("/api/seed", { layer: meta.id, hemi: seed.hemisphere, vertex: seed.vertex });
    return;
  }
  if (!meta) {
    entry.note = "no file for this layer";
    return;
  }
  const index = mapIndex(layer, meta);
  if (index < 0) {
    entry.note = "no map with this name";
    return;
  }
  const params = { layer: meta.id, map: index };
  entry.values = await getValues("/api/layer", params);
  if (meta.kind === "label") entry.labels = await getJSON("/api/labels", params);
}

function layerHint(layer) {
  const notes = state.brains
    .map((brain) => [brain, layer.brains.get(brain.participant)?.note])
    .filter(([, note]) => note)
    .map(([brain, note]) => (state.brains.length > 1 ? `sub-${brain.participant}: ${note}` : note));
  if (layer.meta.kind === "connectivity") {
    const several = state.brains.length > 1;
    const describeSeed = (participant, seed) =>
      `${several ? `sub-${participant} ` : ""}${seed.hemisphere} vertex ${seed.vertex}`;
    const latest = latestSeed();
    if (!state.seeds.size) notes.unshift("Click the cortex to place a seed.");
    else if (layer.meta.intersubject) notes.unshift(`Seed (latest): ${describeSeed(latest.participant, latest)}`);
    else {
      const seeds = state.brains
        .filter((brain) => state.seeds.has(brain.participant))
        .map((brain) => {
          const mark = several && brain.participant === state.latest ? " (latest)" : "";
          return describeSeed(brain.participant, state.seeds.get(brain.participant)) + mark;
        });
      notes.unshift(`Seed${seeds.length > 1 ? "s" : ""}: ${seeds.join("; ")}`);
    }
  }
  layer.hint.textContent = notes.join("\n");
}

async function loadLayer(layer, { rescale, only = null }) {
  layer.card.classList.add("loading");
  layer.mismatch = false;
  const message =
    layer.meta.kind === "connectivity"
      ? state.seeds.size
        ? "Computing seed correlations..."
        : `Reading ${layer.meta.label} (${(layer.meta.size_bytes / 1e9).toFixed(1)} GB)...`
      : `Loading ${layer.meta.label}...`;
  try {
    const results = await busy(message, () =>
      Promise.allSettled(
        state.brains
          .filter((brain) => layer.brains.has(brain.participant) && (!only || only.includes(brain.participant)))
          .map((brain) => loadBrainLayer(layer, brain)),
      ),
    );
    const failed = results.find((result) => result.status === "rejected");
    if (failed) setStatus(failed.reason?.message || String(failed.reason), true);
    if (rescale) {
      layer.auto = defaultScale(layer);
      applyScale(layer);
      syncInputs(layer);
    }
  } finally {
    layerHint(layer);
    layer.card.classList.remove("loading");
    recolor();
  }
}

// Open any displayable file by its path relative to the project's BIDS
// directory. The file is drawn on every brain whose surfaces match its vertex
// counts.
async function openFileLayer() {
  const path = $("file-path").value.trim();
  if (!path) return;
  const meta = await busy(`Opening ${path}...`, () =>
    getJSON("/api/file", { project: $("project").value, path, branch: branch() }),
  );
  const matching = state.brains.filter((brain) => compatible(meta, brain.family));
  if (!matching.length) {
    const counts = Object.entries(meta.vertex_counts).map(([h, n]) => `${h} ${n}`).join(", ");
    setStatus(`${path} has ${counts} vertices, which do not match the displayed surfaces.`, true);
    return;
  }
  addLayer(meta, new Map(matching.map((brain) => [brain.participant, meta])));
}

// Return each brain's file for the layer key and lineage of ``meta``.
function brainMetas(meta) {
  const key = entryKey(meta);
  const lineage = meta.lineage || "";
  const metas = new Map();
  for (const brain of state.brains) {
    const found = layerFor(brain, key, lineage);
    if (found) metas.set(brain.participant, found);
  }
  return metas;
}

function addLayer(meta, metas = brainMetas(meta)) {
  const card = $("layer-template").content.firstElementChild.cloneNode(true);
  const layer = {
    meta,
    card,
    hint: card.querySelector(".hint"),
    map: "i:0",
    // Per brain: { meta, values, labels, note, pairing }. isc layers list every
    // brain, because a brain without the layer can still draw an intersubject
    // map.
    brains: new Map(),
    cmap: CMAP_CHOICES[meta.kind][0],
    min: null,
    max: null,
    threshold: null,
    // Values the user typed or chose; null means use the map's default.
    user: { cmap: null, min: null, max: null, threshold: null },
    auto: {},
    opacity: meta.kind === "label" ? 0.85 : 1,
    visible: true,
  };
  for (const brain of state.brains) {
    const found = metas.get(brain.participant) || null;
    if (found || meta.intersubject) layer.brains.set(brain.participant, { meta: found, values: null, labels: null, note: "" });
    else layer.brains.set(brain.participant, { meta: null, values: null, labels: null, note: "no file for this layer" });
  }
  const lineage = lineagesOf(entryKey(meta)).length > 1 && meta.lineage ? ` [${meta.lineage}]` : "";
  card.querySelector(".name").textContent = `${meta.module}${lineage}: ${describe(meta)}`;
  const mapSelect = card.querySelector(".map");
  fillMapMenu(layer);
  const cmapSelect = card.querySelector(".cmap");
  for (const name of CMAP_CHOICES[meta.kind]) cmapSelect.append(new Option(name, name));
  card.querySelector(".opacity").value = layer.opacity;

  mapSelect.addEventListener("change", () => {
    layer.map = mapSelect.value;
    loadLayer(layer, { rescale: true }).catch(() => {});
  });
  cmapSelect.addEventListener("change", () => {
    layer.user.cmap = cmapSelect.value;
    applyScale(layer);
    syncInputs(layer);
    recolor();
  });
  for (const field of RANGE_FIELDS) {
    card.querySelector(`.${field}`).addEventListener("change", (event) => {
      layer.user[field] = finite(event.target.value);
      applyScale(layer);
      syncInputs(layer);
      recolor();
    });
  }
  card.querySelector(".opacity").addEventListener("input", (event) => {
    layer.opacity = Number(event.target.value);
    recolor();
  });
  card.querySelector(".visible").addEventListener("change", (event) => {
    layer.visible = event.target.checked;
    recolor();
  });
  card.querySelector(".remove").addEventListener("click", () => {
    state.layers = state.layers.filter((item) => item !== layer);
    card.remove();
    recolor();
  });

  layer.auto = defaultScale(layer);
  applyScale(layer);
  state.layers.unshift(layer);
  $("layers").prepend(card);
  syncInputs(layer);
  loadLayer(layer, { rescale: true }).catch(() => {});
}

// ---------- picking

// Find the brain whose cell contains the pointer and raycast with its camera.
function pick(event) {
  const bounds = canvas.getBoundingClientRect();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  const brain = state.brains.find(
    ({ rect }) => x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height,
  );
  if (!brain) return;
  const pointer = new THREE.Vector2(
    ((x - brain.rect.x) / brain.rect.width) * 2 - 1,
    -((y - brain.rect.y) / brain.rect.height) * 2 + 1,
  );
  syncCamera(brain);
  const raycaster = new THREE.Raycaster();
  raycaster.setFromCamera(pointer, brain.camera);
  const [hit] = raycaster.intersectObjects(visibleMeshes(brain), false);
  if (!hit) return;
  const mesh = hit.object;
  const local = mesh.worldToLocal(hit.point.clone());
  const positions = mesh.geometry.getAttribute("position");
  let best = hit.face.a;
  let bestDistance = Infinity;
  for (const candidate of [hit.face.a, hit.face.b, hit.face.c]) {
    const distance = local.distanceToSquared(new THREE.Vector3().fromBufferAttribute(positions, candidate));
    if (distance < bestDistance) [best, bestDistance] = [candidate, distance];
  }
  selectVertex(brain.participant, mesh.userData.hemisphere, best);
}

// Draw every brain's seed. The latest is larger and in the seed color; earlier
// seeds are smaller and gray.
function placeSeedMarkers() {
  for (const marker of seedMarkers.values()) marker.removeFromParent();
  for (const [participant, seed] of state.seeds) {
    const mesh = brainOf(participant)?.meshes[seed.hemisphere];
    if (!mesh) continue;
    let marker = seedMarkers.get(participant);
    if (!marker) {
      marker = new THREE.Mesh(seedGeometry, otherSeedMaterial);
      seedMarkers.set(participant, marker);
    }
    const latest = participant === state.latest;
    marker.material = latest ? latestSeedMaterial : otherSeedMaterial;
    marker.scale.setScalar(state.seeds.size < 2 ? 1 : latest ? 1.4 : 0.8);
    marker.position.fromBufferAttribute(mesh.geometry.getAttribute("position"), seed.vertex);
    mesh.add(marker);
  }
  invalidate();
}

function formatValue(layer, entry, hemisphere, vertex) {
  const value = entry?.values?.[hemisphere]?.[vertex];
  if (value === undefined) return null;
  let text = Number.isFinite(value) ? Number(value.toPrecision(4)).toString() : "no data";
  if (entry.labels && Number.isFinite(value)) text = entry.labels[String(Math.round(value))]?.name ?? text;
  return text;
}

// List the seed brain's values at the selected vertex. Other brains add their
// value at the same vertex index when their mesh has the same vertex count, as
// on a shared template surface, and the intersubject pairing for seed maps.
function showReadout() {
  const seed = latestSeed();
  const seedBrain = seed && brainOf(seed.participant);
  const mesh = seedBrain?.meshes[seed.hemisphere];
  if (!mesh) {
    $("readout").hidden = true;
    return;
  }
  const { hemisphere, vertex, participant } = seed;
  const position = new THREE.Vector3().fromBufferAttribute(mesh.geometry.getAttribute("position"), vertex);
  const several = state.brains.length > 1;
  const rows = [
    ...(several ? [["Participant", `sub-${participant}`]] : []),
    ["Hemisphere", hemisphere],
    ["Vertex", vertex],
    [`${state.kind} (mm)`, position.toArray().map((value) => value.toFixed(1)).join(", ")],
  ];
  const count = mesh.geometry.getAttribute("position").count;
  for (const layer of state.layers) {
    const text = formatValue(layer, layer.brains.get(participant), hemisphere, vertex);
    if (text !== null) rows.push([layer.meta.label, text]);
    if (!several) continue;
    for (const brain of state.brains) {
      if (brain === seedBrain) continue;
      const entry = layer.brains.get(brain.participant);
      if (!entry) continue;
      const same = brain.meshes[hemisphere]?.geometry.getAttribute("position").count === count;
      const other = same ? formatValue(layer, entry, hemisphere, vertex) : null;
      const parts = [other, entry.pairing ? pairingText(entry.pairing) : entry.note].filter(Boolean);
      if (parts.length) rows.push([`  sub-${brain.participant}`, parts.join("; ")]);
    }
  }
  $("readout-values").replaceChildren(
    ...rows.flatMap(([term, value]) => {
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = term;
      dd.textContent = value;
      return [dt, dd];
    }),
  );
  $("readout").hidden = false;
}

// A click replaces the seed of its own brain only and becomes the latest seed.
// Within-brain seed maps reload on that brain; isc maps follow the latest seed
// on every brain.
async function selectVertex(participant, hemisphere, vertex) {
  state.seeds.set(participant, { hemisphere, vertex });
  state.latest = participant;
  placeSeedMarkers();
  showReadout();
  // The first seed reloads every brain, so brains still without a seed say so.
  const only = state.seeds.size > 1 ? [participant] : null;
  const seeded = state.layers.filter((layer) => layer.meta.kind === "connectivity");
  await Promise.allSettled(
    seeded.map((layer) => loadLayer(layer, { rescale: false, only: layer.meta.intersubject ? null : only })),
  );
  showReadout();
}

// ---------- selection flow

function fillSelect(select, values, selected) {
  select.replaceChildren(...values.map((value) => new Option(value, value)));
  if (selected && values.includes(selected)) select.value = selected;
}

function selectedParticipants() {
  return [...$("participant").selectedOptions].map((option) => option.value);
}

// Fill the participant list for the project and select the preferred
// participants that it contains, or the first participant.
function refreshParticipants(preferred = []) {
  const project = $("project").value;
  const participants = state.participants.filter((item) => item.project === project).map((item) => item.participant);
  const select = $("participant");
  select.replaceChildren(...participants.map((value) => new Option(value, value)));
  const wanted = preferred.filter((value) => participants.includes(value));
  for (const option of select.options) option.selected = wanted.includes(option.value);
  if (!wanted.length && select.options.length) select.options[0].selected = true;
}

const familyKey = (family) => `${family.module}\u0000${family.space}`;

// The panel chooses a surface module and space; each brain uses its own family
// with that module and space, and brains without one are not drawn.
function fillFamilies(preferred) {
  const keys = [];
  const labels = new Map();
  for (const brain of state.brains) {
    for (const family of brain.view.surfaces) {
      const key = familyKey(family);
      if (labels.has(key)) continue;
      keys.push(key);
      labels.set(key, `${family.module} ${family.space}`);
    }
  }
  $("family").replaceChildren(...keys.map((key) => new Option(labels.get(key), key)));
  const fallback = keys.find((key) => key === `anat\u0000fsnative`) || keys[0];
  $("family").value = keys.includes(preferred) ? preferred : fallback || "";
  return $("family").value;
}

function chooseSurface(key) {
  state.surface = key;
  const all = [...state.brains, ...state.unavailable.map((item) => item.brain)];
  state.brains = [];
  state.unavailable = [];
  for (const brain of all) {
    brain.family = brain.view.surfaces.find((family) => familyKey(family) === key) || null;
    if (brain.family) state.brains.push(brain);
    else state.unavailable.push({ brain, reason: `no ${key.replace("\u0000", " ")} surfaces` });
  }
  // Keep the participant order of the selection.
  const order = selectedParticipants();
  state.brains.sort((a, b) => order.indexOf(a.participant) - order.indexOf(b.participant));
  const notes = state.unavailable.map(({ brain, reason }) => `sub-${brain.participant}: ${reason}`);
  $("unavailable").textContent = notes.length ? `Not drawn: ${notes.join("; ")}` : "";
  layoutGrid();
  const kinds = KINDS.filter((kind) => state.brains.length && state.brains.every((brain) => brain.family.kinds.includes(kind)));
  if (!kinds.includes(state.kind)) state.kind = kinds[0];
  $("kind").replaceChildren(
    ...kinds.map((kind) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = kind;
      button.classList.toggle("active", kind === state.kind);
      button.addEventListener("click", () => {
        state.kind = kind;
        for (const item of $("kind").children) item.classList.toggle("active", item === button);
        showSurfaces({ reframe: false }).catch(() => {});
      });
      return button;
    }),
  );
  populateAvailable();
}

async function loadSulc(brain) {
  brain.sulc = null;
  const sulc = brain.view.layers.find((layer) => layer.module === "anat" && /\bsulc\b/.test(layer.label) && compatible(layer, brain.family));
  if (sulc) {
    brain.sulc = await getValues("/api/layer", { layer: sulc.id, map: 0 });
    const { quantile } = summarize(brain.sulc);
    brain.sulcScale = Math.max(Math.abs(quantile(0.02)), Math.abs(quantile(0.98))) || 1;
  }
}

function clearBrains() {
  for (const brain of [...state.brains, ...state.unavailable.map((item) => item.brain)]) clearSurfaces(brain);
  state.brains = [];
  state.unavailable = [];
}

async function loadParticipants() {
  const project = $("project").value;
  const participants = selectedParticipants();
  if (!project || !participants.length) return;
  const previous = state.surface;
  state.layers = [];
  clearSeeds();
  $("layers").replaceChildren();
  $("readout").hidden = true;
  clearBrains();
  layoutGrid();
  invalidate();
  const label = participants.map((participant) => `sub-${participant}`).join(", ");
  const views = await busy(`Indexing ${project} ${label}...`, () =>
    Promise.all(participants.map((participant) => getJSON("/api/view", { project, participant, branch: branch() }))),
  );
  state.brains = views.map((view, index) => newBrain(participants[index], view));
  const key = fillFamilies(previous);
  if (!key) {
    setStatus(`No complete display-surface family is available for ${label}.`, true);
    state.brains = [];
    layoutGrid();
    return;
  }
  chooseSurface(key);
  await Promise.all(state.brains.map(loadSulc));
  await showSurfaces({ reframe: true });
  const params = new URLSearchParams(window.location.search);
  params.set("branch", branch());
  params.set("project", project);
  params.delete("participant");
  for (const participant of participants) params.append("participant", participant);
  window.history.replaceState(null, "", `?${params}`);
}

async function changeSurface() {
  for (const brain of [...state.brains, ...state.unavailable.map((item) => item.brain)]) clearSurfaces(brain);
  chooseSurface($("family").value);
  // Layers are tied to the brains' previous surfaces.
  state.layers = [];
  clearSeeds();
  $("layers").replaceChildren();
  $("readout").hidden = true;
  await Promise.all(state.brains.map(loadSulc));
  await showSurfaces({ reframe: true });
}

function bindControls() {
  $("project").addEventListener("change", () => {
    refreshParticipants();
    loadParticipants().catch(() => {});
  });
  $("participant").addEventListener("change", () => loadParticipants().catch(() => {}));
  $("family").addEventListener("change", () => changeSurface().catch(() => {}));
  $("layout").addEventListener("change", () => {
    layoutHemispheres();
    resetView();
  });
  $("reset-view").addEventListener("click", resetView);
  $("trackball").addEventListener("change", (event) => useTrackball(event.target.checked));
  $("additive").addEventListener("change", recolor);
  $("shading").addEventListener("change", recolor);
  $("refresh").addEventListener("click", () => refreshData().catch(() => {}));
  $("restart").addEventListener("click", () => restartServer().catch(() => {}));
  const openFile = () => openFileLayer().catch(() => {});
  $("open-file").addEventListener("click", openFile);
  $("file-path").addEventListener("keydown", (event) => {
    if (event.key === "Enter") openFile();
  });
  for (const id of ["contrast-analysis", "contrast-grain", "contrast-instance", "contrast-stat"]) {
    $(id).addEventListener("change", updateContrastMenus);
  }
  $("add-contrast").addEventListener("click", () => {
    const meta = selectedContrast();
    if (meta) addLayer(meta);
  });
  $("download").addEventListener("click", downloadPNG);
  $("available").addEventListener("change", updateAvailableLineages);
  $("add").addEventListener("click", () => {
    const meta = selectedAvailable();
    if (meta) addLayer(meta);
  });
  for (const button of document.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => setView(button.dataset.view));
  }
  $("collapse").addEventListener("click", () => {
    $("panel").classList.add("collapsed");
    $("expand").hidden = false;
    resize();
  });
  $("expand").addEventListener("click", () => {
    $("panel").classList.remove("collapsed");
    $("expand").hidden = true;
    resize();
  });
  let down = null;
  canvas.addEventListener("pointerdown", (event) => {
    down = [event.clientX, event.clientY];
  });
  canvas.addEventListener("pointerup", (event) => {
    if (down && Math.hypot(event.clientX - down[0], event.clientY - down[1]) < 4 && event.button === 0) pick(event);
    down = null;
  });
  new ResizeObserver(resize).observe(canvas.parentElement);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
}

// Reread the registry, then reload the shown participants because the server
// issues new identifiers for their files.
async function refreshData() {
  await busy("Rereading the registry...", () => post(apiURL("/api/refresh", { branch: branch() })));
  await loadParticipantList();
  await loadParticipants();
}

async function restartServer() {
  await busy("Restarting the server...", async () => {
    await post("/api/restart");
    const deadline = Date.now() + 120000;
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 1000));
      try {
        const response = await fetch("/api/participants", { credentials: "same-origin" });
        if (response.ok) {
          window.location.reload();
          return;
        }
      } catch {
        // The server is still starting.
      }
    }
    throw new Error("The server did not come back within two minutes; check the nro viz terminal.");
  });
}

async function loadParticipantList() {
  const project = $("project").value;
  const participants = selectedParticipants();
  state.participants = await getJSON("/api/participants", { branch: branch() });
  const projects = [...new Set(state.participants.map((item) => item.project))];
  fillSelect($("project"), projects, project);
  refreshParticipants(participants);
}

function branch() {
  return $("branch").value || "";
}

// List the branch's participants and select the requested project and participants.
async function loadBranch(preferredProject, preferredParticipants = []) {
  state.participants = await busy("Reading registry...", () => getJSON("/api/participants", { branch: branch() }));
  const projects = [...new Set(state.participants.map((item) => item.project))];
  fillSelect($("project"), projects, preferredProject);
  refreshParticipants(preferredParticipants);
  if (!state.participants.length) {
    setStatus(`Branch ${branch()} has no derivatives to show.`, true);
    return;
  }
  await loadParticipants();
}

async function main() {
  applyTheme();
  bindControls();
  resize();
  animate();
  const params = new URLSearchParams(window.location.search);
  const { branches, current } = await busy("Listing branches...", () => getJSON("/api/branches"));
  fillSelect($("branch"), branches, params.get("branch") || current);
  // A development branch often has no derivatives yet; start on main instead.
  if (!params.get("branch") && branches.includes("main")) {
    const listed = await getJSON("/api/participants", { branch: branch() });
    if (!listed.length) $("branch").value = "main";
  }
  $("branch").addEventListener("change", () => loadBranch().catch(() => {}));
  // Repeated participant parameters select several participants; a single
  // one, as in older links, selects one.
  await loadBranch(params.get("project"), params.getAll("participant"));
}

main().catch(() => {});
