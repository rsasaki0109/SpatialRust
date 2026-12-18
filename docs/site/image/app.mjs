// EasyImageProcessing (SpatialRust): mobile-first image processing; camera frames and photos stay on the device and are
// processed by the Rust/WASM build of spatialrust-vision inside a Web Worker.

const OPS = [
  { group: "基本・色" },
  { id: "grayscale", label: "グレースケール", desc: "BT.601 輝度に変換します。", params: [] },
  { id: "invert", label: "色反転", desc: "ネガフィルムのように色を反転します。", params: [] },
  { id: "hue", label: "色相マップ", desc: "各画素の色相を鮮やかに表示します。色の少ない所は灰色のままです。", params: [] },
  { id: "whitebalance", label: "ホワイトバランス", desc: "グレーワールド仮定で色かぶりを補正します。", params: [] },
  { id: "equalize", label: "ヒストグラム平坦化", desc: "輝度ヒストグラムを平坦化してコントラストを上げます。", params: [] },
  { id: "clahe", label: "CLAHE", desc: "タイルごとに制限付きで平坦化します。暗い写真に効果的です。", params: [
    { name: "クリップ上限", min: 0.5, max: 16, step: 0.5, value: 3 },
    { name: "タイル数", min: 2, max: 16, step: 1, value: 8 },
  ] },
  { group: "ぼかし・鮮鋭化" },
  { id: "gaussian", label: "ガウシアン", desc: "ガウス関数で平滑化します（Reflect101 境界）。", params: [
    { name: "σ", min: 0.3, max: 20, step: 0.1, value: 3 },
  ] },
  { id: "box", label: "平均化", desc: "ボックスフィルタ（移動平均）でぼかします。", params: [
    { name: "サイズ", min: 3, max: 31, step: 2, value: 9 },
  ] },
  { id: "bilateral", label: "バイラテラル", desc: "エッジを保ったまま肌や空を滑らかにします。", params: [
    { name: "直径", min: 3, max: 15, step: 2, value: 5 },
    { name: "色 σ", min: 1, max: 150, step: 1, value: 40 },
  ] },
  { id: "median", label: "メディアン", desc: "ごま塩ノイズに強い中央値フィルタです。", params: [
    { name: "カーネル", min: 3, max: 9, step: 2, value: 5 },
  ] },
  { id: "sharpen", label: "シャープ化", desc: "ラプラシアンを足して輪郭をくっきりさせます。", params: [
    { name: "強さ", min: 0.1, max: 5, step: 0.1, value: 1 },
  ] },
  { group: "エフェクト" },
  { id: "cartoon", label: "イラスト風", desc: "色を段階化し、適応的二値化の輪郭線を重ねます。", params: [
    { name: "色の段数", min: 2, max: 16, step: 1, value: 6 },
    { name: "線の感度", min: 1, max: 30, step: 1, value: 6 },
  ] },
  { id: "pixelate", label: "モザイク", desc: "ブロックごとの平均色で塗りつぶします。", params: [
    { name: "ブロック", min: 2, max: 64, step: 1, value: 12 },
  ] },
  { id: "emboss", label: "エンボス", desc: "斜め方向の微分で浮き彫りのように見せます。", params: [] },
  { group: "エッジ" },
  { id: "canny", label: "Canny", desc: "ヒステリシスしきい値つきのエッジ検出です。", params: [
    { name: "下限", min: 0, max: 500, step: 5, value: 60 },
    { name: "上限", min: 0, max: 1000, step: 5, value: 150 },
  ] },
  { id: "sobel", label: "Sobel", desc: "|∂x| + |∂y| の勾配強度を表示します。", params: [] },
  { id: "scharr", label: "Scharr", desc: "回転に強い 3×3 Scharr 微分の勾配強度です。", params: [] },
  { id: "laplacian", label: "ラプラシアン", desc: "二次微分の大きさを表示します。", params: [] },
  { group: "二値化・解析" },
  { id: "otsu", label: "大津の二値化", desc: "しきい値を自動で選んで白黒にします。", params: [] },
  { id: "adaptive", label: "適応的二値化", desc: "局所平均との差で二値化します。書類の撮影に向いています。", params: [
    { name: "ブロック", min: 3, max: 51, step: 2, value: 15 },
    { name: "C", min: -50, max: 50, step: 1, value: 10 },
  ] },
  { id: "contours", label: "輪郭抽出", desc: "大津の二値化で明るい領域を取り出し、その輪郭を描きます。", params: [] },
  { id: "components", label: "ラベリング", desc: "つながった明るい領域ごとに色を塗り分けます（8 近傍）。", params: [] },
  { id: "distance", label: "距離変換", desc: "明るい領域の各画素から背景までの距離を色で表します。", params: [] },
  { group: "モルフォロジー" },
  ...["erode:収縮", "dilate:膨張", "open:オープニング", "close:クロージング", "gradient:勾配", "tophat:トップハット", "blackhat:ブラックハット"].map((entry) => {
    const [id, label] = entry.split(":");
    return { id, label, desc: "楕円の構造要素でグレースケールのモルフォロジー演算をします。", params: [
      { name: "サイズ", min: 3, max: 31, step: 2, value: 7 },
    ] };
  }),
  { group: "特徴点" },
  { id: "orb", label: "ORB", desc: "FAST コーナー + 方向つき BRIEF 記述子。円は大きさと向きを表します。", params: [
    { name: "最大数", min: 10, max: 2000, step: 10, value: 500 },
    { name: "FAST しきい値", min: 5, max: 80, step: 1, value: 20 },
  ] },
  { id: "fast", label: "FAST", desc: "FAST-9 コーナー検出（非最大抑制あり）。", params: [
    { name: "しきい値", min: 5, max: 80, step: 1, value: 20 },
  ] },
  { id: "harris", label: "Harris", desc: "Harris のコーナー検出です。", params: [
    { name: "最大数", min: 10, max: 1000, step: 10, value: 200 },
  ] },
  { id: "shitomasi", label: "Shi-Tomasi", desc: "最小固有値によるコーナー検出（Good Features to Track）です。", params: [
    { name: "最大数", min: 10, max: 1000, step: 10, value: 200 },
  ] },
  { group: "動き（リアルタイム）" },
  { id: "motion", label: "動き検出", desc: "前のフレームとの差分で動いた所を赤く表示します。リアルタイムで使ってください。", params: [
    { name: "しきい値", min: 5, max: 100, step: 1, value: 25 },
  ] },
  { id: "flow", label: "オプティカルフロー", desc: "ブロックマッチングで動きの向きを色と矢印で表示します。リアルタイムで使ってください。", params: [
    { name: "探索範囲", min: 2, max: 8, step: 1, value: 4 },
  ] },
];

const GROUP_ICONS = {
  "基本・色": "🎨", "ぼかし・鮮鋭化": "💧", "エフェクト": "✨", "エッジ": "📐",
  "二値化・解析": "🔬", "モルフォロジー": "🧱", "特徴点": "🎯", "動き（リアルタイム）": "🏃",
};
// Group the flat OPS list into categories for the tab bar.
const GROUPS = [];
for (const entry of OPS) {
  if (entry.group) GROUPS.push({ name: entry.group, icon: GROUP_ICONS[entry.group] ?? "•", ops: [] });
  else GROUPS.at(-1).ops.push(entry);
}
const groupOf = (op) => GROUPS.find((group) => group.ops.includes(op));

const $ = (id) => document.getElementById(id);
const view = $("view");
const ctx = view.getContext("2d");
const chips = $("chips");
const paramsBox = $("params");
const stats = $("stats");
const busy = $("busy");
const errorBox = $("error");

const state = {
  op: OPS.find((op) => op.id === "canny"),
  values: new Map(),
  source: null, // { canvas, name }
  input: null, // { rgba: Uint8ClampedArray, width, height }
  output: null, // canvas
  keypoints: new Float32Array(0),
  split: 0.5,
  pending: false,
  queued: false,
  requestId: 0,
  live: null, // { stream, facing, last, fps }
};
const video = $("video");
const liveButton = $("live");
const flipButton = $("flip");

const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
worker.onerror = (event) => showError(`Worker を起動できませんでした: ${event.message ?? "unknown error"}`);

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function valuesFor(op) {
  if (!state.values.has(op.id)) state.values.set(op.id, op.params.map((p) => p.value));
  return state.values.get(op.id);
}

function renderGroups() {
  const tabs = $("groups");
  tabs.replaceChildren();
  for (const group of GROUPS) {
    const button = document.createElement("button");
    button.type = "button";
    button.role = "tab";
    button.dataset.group = group.name;
    button.setAttribute("aria-selected", String(group === state.group));
    const count = document.createElement("span");
    count.className = "count";
    count.textContent = group.ops.length;
    button.append(`${group.icon} ${group.name}`, count);
    button.addEventListener("click", () => {
      state.group = group;
      for (const tab of tabs.querySelectorAll("button")) tab.setAttribute("aria-selected", String(tab === button));
      renderChips();
    });
    tabs.append(button);
  }
}

function renderChips() {
  chips.replaceChildren();
  for (const op of state.group.ops) {
    const button = document.createElement("button");
    button.type = "button";
    button.role = "tab";
    button.dataset.op = op.id;
    button.textContent = op.label;
    button.setAttribute("aria-selected", String(op === state.op));
    button.addEventListener("click", () => selectOp(op));
    chips.append(button);
  }
}

function renderParams() {
  const op = state.op;
  const values = valuesFor(op);
  paramsBox.replaceChildren();
  const desc = document.createElement("p");
  desc.className = "desc";
  desc.textContent = op.desc;
  paramsBox.append(desc);
  op.params.forEach((param, index) => {
    const label = document.createElement("label");
    const output = document.createElement("output");
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min: param.min, max: param.max, step: param.step, value: values[index] });
    output.textContent = format(values[index]);
    label.append(param.name, output, input);
    const fill = () => input.style.setProperty("--fill", `${((input.value - param.min) / (param.max - param.min)) * 100}%`);
    fill();
    input.addEventListener("input", () => {
      values[index] = Number(input.value);
      output.textContent = format(values[index]);
      fill();
      schedule();
    });
    paramsBox.append(label);
  });
}

function format(value) {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

function selectOp(op) {
  state.op = op;
  $("hud-op").textContent = `${groupOf(op).icon} ${op.label}`;
  for (const button of chips.querySelectorAll("button")) {
    button.setAttribute("aria-selected", String(button.dataset.op === op.id));
  }
  renderParams();
  schedule();
}

function maxSide() {
  return Number($("size").value);
}

function prepareInput() {
  if (state.live) return; // the next live frame picks up the new size
  if (!state.source) return;
  const src = state.source.canvas;
  const scale = Math.min(1, maxSide() / Math.max(src.width, src.height));
  const width = Math.max(1, Math.round(src.width * scale));
  const height = Math.max(1, Math.round(src.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const c = canvas.getContext("2d", { willReadFrequently: true });
  c.imageSmoothingQuality = "high";
  c.drawImage(src, 0, 0, width, height);
  state.input = { rgba: c.getImageData(0, 0, width, height).data, width, height, canvas };
  state.output = null;
  state.keypoints = new Float32Array(0);
  view.width = width;
  view.height = height;
  draw();
  schedule();
}

function schedule() {
  if (!state.input || state.live) return; // live mode re-runs on every frame

  if (state.pending) {
    state.queued = true;
    return;
  }
  run();
}

function run() {
  const { rgba, width, height } = state.input;
  const op = state.op;
  const params = valuesFor(op).slice();
  if (op.id === "canny" && params[0] > params[1]) params.reverse();
  const copy = rgba.slice().buffer;
  state.pending = true;
  state.queued = false;
  busy.hidden = Boolean(state.live);
  const id = ++state.requestId;
  worker.postMessage({ id, rgba: copy, width, height, operation: op.id, params }, [copy]);
}

worker.onmessage = ({ data }) => {
  // A newer request (camera switch, new photo) supersedes this result.
  if (data.id !== state.requestId) return;
  state.pending = false;
  busy.hidden = true;
  const { width, height } = state.input ?? {};
  if (data.ok && state.input && data.rgba.byteLength === width * height * 4) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(data.rgba), width, height), 0, 0);
    state.output = canvas;
    state.keypoints = new Float32Array(data.keypoints);
    showError("");
    renderStats(data);
    draw();
  } else if (!data.ok) {
    showError(data.error.replace(/^Error:\s*/, ""));
  }
  if (state.live) {
    const now = performance.now();
    const dt = now - state.live.last;
    state.live.last = now;
    if (dt > 0) state.live.fps = state.live.fps ? state.live.fps * 0.8 + (1000 / dt) * 0.2 : 1000 / dt;
    requestAnimationFrame(captureLiveFrame);
  } else if (state.queued) run();
};

// ---- Real-time camera mode -------------------------------------------------

const liveCanvas = document.createElement("canvas");
const liveContext = liveCanvas.getContext("2d", { willReadFrequently: true });

async function startLive(facing = "environment") {
  if (!navigator.mediaDevices?.getUserMedia) {
    showError("このブラウザではカメラ映像を取得できません（HTTPS が必要です）。");
    return;
  }
  stopLive({ keepFrame: false });
  worker.postMessage({ reset: true }); // motion/flow must not compare against an unrelated frame
  showError("");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    video.srcObject = stream;
    await video.play();
    state.live = { stream, facing, last: performance.now(), fps: 0 };
    if (maxSide() > 640) $("size").value = "480";
    setLiveUi(true);
    state.pending = false;
    captureLiveFrame();
  } catch (error) {
    showError(`カメラを起動できませんでした（${error.name === "NotAllowedError" ? "カメラの使用が許可されていません" : error.message ?? error}）。`);
  }
}

function stopLive({ keepFrame = true } = {}) {
  if (!state.live) return;
  for (const track of state.live.stream.getTracks()) track.stop();
  video.srcObject = null;
  state.live = null;
  setLiveUi(false);
  if (keepFrame && state.input) {
    // Keep the last frame so sliders and save still work on a still image.
    const canvas = document.createElement("canvas");
    canvas.width = state.input.width;
    canvas.height = state.input.height;
    canvas.getContext("2d").drawImage(state.input.canvas, 0, 0);
    state.source = { canvas, name: "camera" };
    state.input = { ...state.input, canvas };
  }
}

function setLiveUi(on) {
  liveButton.classList.toggle("on", on);
  liveButton.setAttribute("aria-pressed", String(on));
  $("live-label").textContent = on ? "STOP" : "LIVE";
  flipButton.disabled = !on;
  $("hud-live").hidden = !on;
  $("viewer").classList.toggle("live", on);
}

function captureLiveFrame() {
  if (!state.live || state.pending || !video.videoWidth) {
    if (state.live && !video.videoWidth) requestAnimationFrame(captureLiveFrame);
    return;
  }
  const scale = Math.min(1, maxSide() / Math.max(video.videoWidth, video.videoHeight));
  const width = Math.max(1, Math.round(video.videoWidth * scale));
  const height = Math.max(1, Math.round(video.videoHeight * scale));
  if (liveCanvas.width !== width || liveCanvas.height !== height) {
    liveCanvas.width = width;
    liveCanvas.height = height;
  }
  if (view.width !== width || view.height !== height) {
    view.width = width;
    view.height = height;
    state.output = null;
  }
  liveContext.drawImage(video, 0, 0, width, height);
  state.input = { rgba: liveContext.getImageData(0, 0, width, height).data, width, height, canvas: liveCanvas };
  run();
}

liveButton.addEventListener("click", () => (state.live ? stopLive() : startLive()));
flipButton.addEventListener("click", () => startLive(state.live?.facing === "user" ? "environment" : "user"));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopLive();
});

function renderStats(data) {
  const rows = [
    ...(state.live ? [["フレームレート", `${state.live.fps.toFixed(1)} fps`]] : []),
    ["処理時間", `${data.ms.toFixed(1)} ms`],
    ["サイズ", `${state.input.width} × ${state.input.height}`],
  ];
  if (state.op.id === "otsu") rows.push(["しきい値", String(Math.round(data.scalar))]);
  const count = String(Math.round(data.scalar));
  const extra = {
    orb: "特徴点", fast: "特徴点", harris: "コーナー", shitomasi: "コーナー",
    contours: "輪郭の数", components: "領域の数",
  }[state.op.id];
  if (extra) rows.push([extra, count]);
  if (state.op.id === "motion") rows.push(["動いた面積", `${data.scalar.toFixed(1)} %`]);
  if (state.op.id === "flow") rows.push(["動きのある格子", `${data.scalar.toFixed(0)} %`]);
  stats.replaceChildren(...rows.map(([k, v]) => {
    const cell = document.createElement("div");
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = k;
    dd.textContent = v;
    cell.append(dt, dd);
    return cell;
  }));
  $("hud-perf").textContent = state.live
    ? `${state.live.fps.toFixed(0)} fps · ${data.ms.toFixed(0)} ms`
    : `${data.ms.toFixed(0)} ms`;
}

function drawKeypoints(target) {
  const kp = state.keypoints;
  if (!kp.length) return;
  const lineWidth = Math.max(1, view.width / 600);
  target.lineWidth = lineWidth;
  for (let i = 0; i + 3 < kp.length; i += 4) {
    const [x, y, size, angle] = [kp[i], kp[i + 1], kp[i + 2], kp[i + 3]];
    const radius = Math.max(3 * lineWidth, Number.isFinite(size) ? size / 2 : 3);
    const hue = (i * 37) % 360;
    target.strokeStyle = `hsl(${hue} 90% 60%)`;
    target.beginPath();
    target.arc(x, y, radius, 0, Math.PI * 2);
    if (Number.isFinite(angle)) {
      const rad = (angle * Math.PI) / 180;
      target.moveTo(x, y);
      target.lineTo(x + radius * Math.cos(rad), y + radius * Math.sin(rad));
    }
    target.stroke();
  }
}

function draw() {
  if (!state.input) return;
  const { width, height, canvas: input } = state.input;
  const splitX = Math.round(width * state.split);
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(input, 0, 0);
  if (state.output) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, width - splitX, height);
    ctx.clip();
    ctx.drawImage(state.output, 0, 0);
    drawKeypoints(ctx);
    ctx.restore();
  }
  // Divider: thin white line with a glow and a round handle with chevrons.
  const lineWidth = Math.max(1.5, width / 420);
  ctx.save();
  ctx.shadowColor = "rgba(106, 168, 255, .9)";
  ctx.shadowBlur = Math.max(6, width / 80);
  ctx.fillStyle = "#fff";
  ctx.fillRect(splitX - lineWidth / 2, 0, lineWidth, height);
  const knob = Math.max(11, width / 36);
  ctx.beginPath();
  ctx.arc(splitX, height / 2, knob, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  ctx.strokeStyle = "#1b2740";
  ctx.lineWidth = Math.max(2, knob / 6);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const c = knob * 0.32;
  ctx.beginPath();
  ctx.moveTo(splitX - c * 0.4, height / 2 - c);
  ctx.lineTo(splitX - c * 1.4, height / 2);
  ctx.lineTo(splitX - c * 0.4, height / 2 + c);
  ctx.moveTo(splitX + c * 0.4, height / 2 - c);
  ctx.lineTo(splitX + c * 1.4, height / 2);
  ctx.lineTo(splitX + c * 0.4, height / 2 + c);
  ctx.stroke();
}

// Before/after slider: drag anywhere on the image. Horizontal drags move the split,
// vertical gestures keep scrolling the page (touch-action: pan-y).
function setSplitFromEvent(event) {
  const rect = view.getBoundingClientRect();
  // The canvas keeps its aspect ratio inside the box (object-fit: contain).
  const scale = Math.min(rect.width / view.width, rect.height / view.height);
  const drawnWidth = view.width * scale;
  const left = rect.left + (rect.width - drawnWidth) / 2;
  state.split = Math.min(1, Math.max(0, (event.clientX - left) / drawnWidth));
  draw();
}
view.addEventListener("pointerdown", (event) => {
  $("hint").classList.add("gone");
  view.setPointerCapture(event.pointerId);
  setSplitFromEvent(event);
});
view.addEventListener("pointermove", (event) => {
  if (view.hasPointerCapture(event.pointerId)) setSplitFromEvent(event);
});

async function loadFile(file) {
  if (!file) return;
  stopLive({ keepFrame: false });
  worker.postMessage({ reset: true }); // motion/flow must not compare against an unrelated frame
  showError("");
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    // Keep a capped full-resolution copy so the resolution selector can re-downscale.
    const cap = Math.min(1, 2048 / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * cap);
    canvas.height = Math.round(bitmap.height * cap);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close?.();
    state.source = { canvas, name: file.name.replace(/\.[^.]+$/, "") || "photo" };
    prepareInput();
  } catch (error) {
    showError(`画像を読み込めませんでした（${error.message ?? error}）。JPEG / PNG / WebP をお試しください。`);
  }
}

function sampleImage() {
  stopLive({ keepFrame: false });
  worker.postMessage({ reset: true }); // motion/flow must not compare against an unrelated frame
  // Procedural scene with edges, gradients, texture, and a little noise.
  const width = 960;
  const height = 720;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const c = canvas.getContext("2d");
  const sky = c.createLinearGradient(0, 0, 0, height * 0.6);
  sky.addColorStop(0, "#1d3b6b");
  sky.addColorStop(1, "#f2a65a");
  c.fillStyle = sky;
  c.fillRect(0, 0, width, height);
  c.fillStyle = "#ffe8a3";
  c.beginPath();
  c.arc(width * 0.72, height * 0.32, 70, 0, Math.PI * 2);
  c.fill();
  c.fillStyle = "#24324a";
  c.beginPath();
  c.moveTo(0, height * 0.62);
  c.lineTo(width * 0.22, height * 0.38);
  c.lineTo(width * 0.42, height * 0.6);
  c.lineTo(width * 0.6, height * 0.44);
  c.lineTo(width, height * 0.66);
  c.lineTo(width, height);
  c.lineTo(0, height);
  c.fill();
  // Buildings with lit windows give ORB/FAST plenty of corners.
  let x = 30;
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  while (x < width - 40) {
    const w = 60 + rand() * 70;
    const h = 120 + rand() * 200;
    c.fillStyle = `hsl(${210 + rand() * 30} 25% ${14 + rand() * 10}%)`;
    c.fillRect(x, height - h, w, h);
    for (let wy = height - h + 12; wy < height - 16; wy += 22) {
      for (let wx = x + 8; wx < x + w - 12; wx += 18) {
        if (rand() > 0.45) {
          c.fillStyle = rand() > 0.5 ? "#ffd479" : "#9fd3ff";
          c.fillRect(wx, wy, 9, 12);
        }
      }
    }
    x += w + 8;
  }
  c.fillStyle = "#ffffff";
  c.font = "bold 64px system-ui, sans-serif";
  c.fillText("SpatialRust", 40, 90);
  const img = c.getImageData(0, 0, width, height);
  for (let i = 0; i < img.data.length; i += 4) {
    const n = (rand() - 0.5) * 18;
    img.data[i] += n;
    img.data[i + 1] += n;
    img.data[i + 2] += n;
  }
  c.putImageData(img, 0, 0);
  state.source = { canvas, name: "sample" };
  prepareInput();
}

async function saveResult() {
  if (!state.output) return;
  const canvas = document.createElement("canvas");
  canvas.width = state.output.width;
  canvas.height = state.output.height;
  const c = canvas.getContext("2d");
  c.drawImage(state.output, 0, 0);
  drawKeypoints(c);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  const name = `${state.source?.name ?? "image"}-${state.op.id}.png`;
  const file = new File([blob], name, { type: "image/png" });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: "SpatialRust" });
      return;
    } catch (error) {
      if (error.name === "AbortError") return;
    }
  }
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$("camera").addEventListener("change", (e) => loadFile(e.target.files[0]));
$("photo").addEventListener("change", (e) => loadFile(e.target.files[0]));
$("sample").addEventListener("click", sampleImage);
$("size").addEventListener("change", prepareInput);
$("save").addEventListener("click", saveResult);

// Default to 768 px on small screens to keep blurs snappy on phones.
if (window.matchMedia("(max-width: 700px)").matches) $("size").value = "768";
state.group = groupOf(state.op);
renderGroups();
renderChips();
selectOp(state.op);
{
  // Bring the selected category tab into view.
  const tabs = $("groups");
  const selected = tabs.querySelector('[aria-selected="true"]');
  tabs.scrollLeft = selected.offsetLeft - (tabs.clientWidth - selected.offsetWidth) / 2;
}
sampleImage();

// `?live` opens straight into the real-time camera demo (shareable link / QR code).
if (new URLSearchParams(location.search).has("live")) {
  document.querySelector(".stage").scrollIntoView({ block: "start" });
  startLive();
}
