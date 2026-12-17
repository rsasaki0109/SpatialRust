// SpatialRust point-cloud playground: UI + software point renderer.
// All geometry processing happens in Rust (pkg/spatialrust_web.js); this file
// only parses local files, schedules stages, and draws points on a 2D canvas.
import init, { BrowserPointCloudPlayground } from "./pkg/spatialrust_web.js";
import { parsePointFile, MAX_POINTS } from "./parse.mjs";

const PLANE = -2;
const NOISE = -1;
const PALETTE = [
  [255, 112, 67], [102, 187, 255], [255, 213, 79], [186, 104, 200], [129, 199, 132],
  [255, 138, 199], [77, 208, 225], [255, 167, 38], [149, 117, 205], [174, 213, 129],
  [240, 98, 146], [100, 181, 246],
];
const PLANE_RGB = [70, 104, 140];
const NOISE_RGB = [120, 60, 60];

const $ = (id) => document.getElementById(id);
const canvas = $("view");
const ctx = canvas.getContext("2d", { alpha: false });
const overlay = $("overlay");
const controls = ["objects", "noise", "density", "leaf", "threshold", "iterations", "tolerance", "minsize"];
// Lowest stage each control invalidates: 0 scene, 1 voxel, 2 plane, 3 clusters.
const LEVEL = { objects: 0, noise: 0, density: 0, leaf: 1, threshold: 2, iterations: 2, tolerance: 3, minsize: 3 };

const state = {
  stage: "clusters",
  seed: 7,
  uploaded: null,
  dirty: 0,
  running: false,
  timings: {},
  counts: {},
  plane: null,
  clusterSizes: [],
  buffers: { raw: null, voxel: null, labeled: null, labels: null },
  bounds: null,
  cam: { yaw: -0.9, pitch: 0.55, zoom: 1.45 },
  spin: true,
  needsDraw: true,
};

let playground;

function value(id) {
  return Number($(id).value);
}

function formatValue(input) {
  const v = Number(input.value);
  const unit = input.dataset.unit || "";
  if (unit === "m") return v < 0.1 ? `${(v * 100).toFixed(1)} cm` : `${v.toFixed(2)} m`;
  return `${v.toLocaleString()}${unit ? " " + unit : ""}`;
}

function syncOutputs() {
  for (const id of controls) {
    const out = document.querySelector(`output[for="${id}"]`);
    if (out) out.textContent = formatValue($(id));
  }
}

function timed(name, fn) {
  const t0 = performance.now();
  const result = fn();
  state.timings[name] = performance.now() - t0;
  return result;
}

function computeBounds(xyz) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < xyz.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = xyz[i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
  const center = [0, 1, 2].map((k) => (min[k] + max[k]) / 2);
  const radius = Math.max(1e-3, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2);
  return { min, max, center, radius };
}

function runPipeline() {
  const level = state.dirty;
  state.dirty = 4;
  if (level <= 0) {
    if (state.uploaded) {
      state.counts.raw = timed("load", () => playground.load_xyz_copy(state.uploaded));
    } else {
      state.counts.raw = timed("load", () =>
        playground.load_tabletop(state.seed, value("objects"), value("noise"), value("density")));
    }
    state.buffers.raw = playground.input_positions();
    const bounds = computeBounds(state.buffers.raw);
    if (!state.bounds || state.uploaded || level < 0) state.bounds = bounds;
  }
  if (level <= 1) {
    state.counts.voxel = timed("voxel", () => playground.run_voxel(value("leaf")));
    state.buffers.voxel = playground.voxel_positions();
  }
  if (level <= 2) {
    state.plane = timed("plane", () =>
      playground.run_plane(value("threshold"), value("iterations"), 42));
  }
  if (level <= 3) {
    state.counts.clusters = timed("clusters", () =>
      playground.run_clusters(value("tolerance"), value("minsize")));
    state.buffers.labeled = playground.labeled_positions();
    state.buffers.labels = playground.labels();
    state.clusterSizes = Array.from(playground.cluster_sizes());
  }
}

function schedule(level) {
  state.dirty = Math.min(state.dirty, level);
  if (state.running) return;
  state.running = true;
  // Let the slider repaint before the (synchronous) Rust work starts.
  setTimeout(() => {
    try {
      while (state.dirty < 4) runPipeline();
      overlay.hidden = true;
      overlay.classList.remove("error");
    } catch (error) {
      state.dirty = 4;
      overlay.hidden = false;
      overlay.classList.add("error");
      overlay.textContent = `Pipeline error: ${error}`;
    }
    state.running = false;
    state.needsDraw = true;
    renderStats();
  }, 0);
}

function ms(v) {
  return v === undefined ? "–" : `${v.toFixed(v < 10 ? 1 : 0)} ms`;
}

function renderStats() {
  const c = state.counts;
  const t = state.timings;
  const n = (v) => (v === undefined ? "–" : v.toLocaleString());
  const plane = state.plane;
  const rows = [
    ["Input points", n(c.raw)],
    ["Voxel centroids", `${n(c.voxel)} · ${ms(t.voxel)}`],
    ["Plane inliers", plane ? `${n(plane[4])} · ${ms(t.plane)}` : "–"],
    ["Clusters", `${n(c.clusters)} · ${ms(t.clusters)}`],
    ["Plane normal", plane ? `(${plane[0].toFixed(2)}, ${plane[1].toFixed(2)}, ${plane[2].toFixed(2)})` : "–"],
    ["Source", state.uploaded ? "your file" : `tabletop · seed ${state.seed}`],
  ];
  $("stats").replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    return [dt, dd];
  }));

  const legend = [];
  if (state.stage === "plane" || state.stage === "clusters") legend.push(["plane", PLANE_RGB]);
  if (state.stage === "clusters") {
    state.clusterSizes.slice(0, 12).forEach((size, i) => legend.push([`#${i} · ${size}`, PALETTE[i % PALETTE.length]]));
    if (state.clusterSizes.length > 12) legend.push([`+${state.clusterSizes.length - 12} more`, PALETTE[0]]);
    legend.push(["noise", NOISE_RGB]);
  }
  if (state.stage === "plane") legend.push(["off-plane", [200, 205, 215]]);
  $("legend").replaceChildren(...legend.map(([label, rgb]) => {
    const li = document.createElement("li");
    li.textContent = label;
    li.style.setProperty("--swatch", `rgb(${rgb.join(",")})`);
    return li;
  }));
}

// ---------------------------------------------------------------- rendering

function heightColor(t) {
  // Compact blue → teal → yellow → orange ramp.
  const stops = [[38, 70, 160], [40, 170, 190], [120, 220, 140], [250, 220, 90], [250, 130, 60]];
  const x = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

let image = null;
let zbuf = null;
let pixels = null;

function resize() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    image = ctx.createImageData(w, h);
    pixels = new Uint32Array(image.data.buffer);
    zbuf = new Float32Array(w * h);
    state.needsDraw = true;
  }
  return dpr;
}

function draw() {
  const dpr = resize();
  const W = canvas.width;
  const H = canvas.height;
  pixels.fill(0xff150b05);
  zbuf.fill(Infinity);

  const stage = state.stage;
  const xyz = stage === "raw" ? state.buffers.raw : stage === "voxel" ? state.buffers.voxel : state.buffers.labeled;
  const labels = stage === "plane" || stage === "clusters" ? state.buffers.labels : null;
  if (!xyz || !state.bounds) {
    ctx.putImageData(image, 0, 0);
    return;
  }

  const { center, radius, min, max } = state.bounds;
  const { yaw, pitch, zoom } = state.cam;
  // Back off in portrait so the whole scene fits the narrower horizontal field of view.
  const dist = (radius * 2.6) / zoom / Math.min(1, (W / H) * 1.25);
  const cp = Math.cos(pitch);
  const eye = [center[0] + dist * cp * Math.cos(yaw), center[1] + dist * cp * Math.sin(yaw), center[2] + dist * Math.sin(pitch)];
  const f = [center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]];
  const fl = Math.hypot(...f);
  f[0] /= fl; f[1] /= fl; f[2] /= fl;
  // right = f × up(0,0,1)
  let r = [f[1], -f[0], 0];
  const rl = Math.hypot(r[0], r[1]) || 1;
  r = [r[0] / rl, r[1] / rl, 0];
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  const focal = H / (2 * Math.tan((45 * Math.PI) / 360));
  const near = radius * 0.02;

  const count = xyz.length / 3;
  // Larger splats for sparse clouds so voxel centroids stay visible.
  const density = count / (W * H);
  const size = Math.max(1, Math.round(dpr * (density > 0.08 ? 1 : density > 0.02 ? 1.5 : 2.2)));
  const zSpan = Math.max(1e-6, max[2] - min[2]);
  const depthMin = dist - radius;
  const depthSpan = 2 * radius;

  for (let i = 0; i < count; i++) {
    const px = xyz[3 * i] - eye[0];
    const py = xyz[3 * i + 1] - eye[1];
    const pz = xyz[3 * i + 2] - eye[2];
    const zc = px * f[0] + py * f[1] + pz * f[2];
    if (zc < near) continue;
    const sx = Math.round(W / 2 + (focal * (px * r[0] + py * r[1] + pz * r[2])) / zc);
    const sy = Math.round(H / 2 - (focal * (px * u[0] + py * u[1] + pz * u[2])) / zc);
    if (sx < -size || sy < -size || sx >= W + size || sy >= H + size) continue;

    let rgb;
    if (labels) {
      const label = labels[i];
      if (label === PLANE) rgb = PLANE_RGB;
      else if (stage === "plane") rgb = [200, 205, 215];
      else if (label === NOISE) rgb = NOISE_RGB;
      else rgb = PALETTE[label % PALETTE.length];
    } else {
      rgb = heightColor((xyz[3 * i + 2] - min[2]) / zSpan);
    }
    const shade = 1.15 - 0.55 * Math.min(1, Math.max(0, (zc - depthMin) / depthSpan));
    const cr = Math.min(255, rgb[0] * shade) | 0;
    const cg = Math.min(255, rgb[1] * shade) | 0;
    const cb = Math.min(255, rgb[2] * shade) | 0;
    const color = 0xff000000 | (cb << 16) | (cg << 8) | cr;

    const s = Math.max(1, Math.min(size * 3, Math.round((size * dist) / zc)));
    const half = s >> 1;
    for (let dy = -half; dy < s - half; dy++) {
      const y = sy + dy;
      if (y < 0 || y >= H) continue;
      const row = y * W;
      for (let dx = -half; dx < s - half; dx++) {
        const x = sx + dx;
        if (x < 0 || x >= W) continue;
        const idx = row + x;
        if (zc < zbuf[idx]) {
          zbuf[idx] = zc;
          pixels[idx] = color;
        }
      }
    }
  }
  ctx.putImageData(image, 0, 0);
}

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.spin && !drag) {
    state.cam.yaw += dt * 0.25;
    state.needsDraw = true;
  }
  if (state.needsDraw) {
    state.needsDraw = false;
    draw();
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- input

let drag = null;
const pointers = new Map();

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, [event.clientX, event.clientY]);
  drag = { x: event.clientX, y: event.clientY, pinch: null };
});
canvas.addEventListener("pointermove", (event) => {
  if (!pointers.has(event.pointerId)) return;
  pointers.set(event.pointerId, [event.clientX, event.clientY]);
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (drag.pinch) state.cam.zoom = clampZoom(state.cam.zoom * (d / drag.pinch));
    drag.pinch = d;
  } else if (drag) {
    state.cam.yaw -= (event.clientX - drag.x) * 0.008;
    state.cam.pitch = Math.max(-1.45, Math.min(1.45, state.cam.pitch + (event.clientY - drag.y) * 0.008));
    drag.x = event.clientX;
    drag.y = event.clientY;
  }
  state.needsDraw = true;
});
const release = (event) => {
  pointers.delete(event.pointerId);
  if (pointers.size === 0) drag = null;
  else if (drag) drag.pinch = null;
};
canvas.addEventListener("pointerup", release);
canvas.addEventListener("pointercancel", release);
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  state.cam.zoom = clampZoom(state.cam.zoom * Math.exp(-event.deltaY * 0.0015));
  state.needsDraw = true;
}, { passive: false });
canvas.addEventListener("dblclick", () => {
  state.cam = { yaw: -0.9, pitch: 0.55, zoom: 1.45 };
  state.needsDraw = true;
});
function clampZoom(z) {
  return Math.max(0.3, Math.min(12, z));
}

$("spin").addEventListener("change", (event) => {
  state.spin = event.target.checked;
});

for (const id of controls) {
  $(id).addEventListener("input", () => {
    syncOutputs();
    if (LEVEL[id] === 0 && state.uploaded) return; // scene sliders only affect the generated scene
    schedule(LEVEL[id]);
  });
}

for (const button of document.querySelectorAll(".stage-tabs button")) {
  button.addEventListener("click", () => {
    state.stage = button.dataset.stage;
    for (const other of document.querySelectorAll(".stage-tabs button")) {
      other.setAttribute("aria-selected", String(other === button));
    }
    state.needsDraw = true;
    renderStats();
  });
}

$("shuffle").addEventListener("click", () => {
  state.seed = (Math.random() * 0xffffffff) >>> 0;
  state.uploaded = null;
  schedule(0);
});

$("file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  overlay.hidden = false;
  overlay.classList.remove("error");
  overlay.textContent = `Parsing ${file.name}…`;
  try {
    const { positions, note } = parsePointFile(await file.arrayBuffer());
    state.uploaded = positions;
    state.bounds = null;
    schedule(-1);
    if (note) console.info(note);
  } catch (error) {
    overlay.classList.add("error");
    overlay.textContent = `Could not load ${file.name}: ${error.message} (max ${MAX_POINTS.toLocaleString()} points)`;
  }
});

new ResizeObserver(() => {
  state.needsDraw = true;
}).observe(canvas);

// ---------------------------------------------------------------- boot

syncOutputs();
try {
  await init();
  playground = new BrowserPointCloudPlayground();
  overlay.textContent = "Running pipeline…";
  schedule(-1);
  requestAnimationFrame(frame);
} catch (error) {
  overlay.classList.add("error");
  overlay.textContent = `Could not start Rust/WASM: ${error}`;
}
