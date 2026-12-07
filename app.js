/* Concrete defect recognition - live demo (runs fully in the browser with ONNX Runtime Web).

   What happens when a photo is chosen:
   1. prepare(): the photo is made into the same 224 x 224 input as in training
      (whole photo squeezed to 256 x 256 with bicubic resizing like Pillow, then the centre 224 x 224,
       RGB values / 255; the ImageNet normalisation is inside the .onnx file).
   2. Both networks of the chosen tab run on it (own CNN and ResNet-18).
   3. The probabilities are shown as bars (the tick on a bar = decision threshold tuned on validation photos).
   Three tabs: networks trained on dacl10k bridge photos, on CODEBRIM close-ups, and on synthetic images.
   Live camera (7 Dec 2026): the same steps run on every camera frame, see the "live camera" part below.
*/
"use strict";

ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;   // the WebAssembly engine is in ort/ (works offline)
ort.env.wasm.numThreads = 1;       // one thread: works on every simple web server

// ---------------------------------------------------------------- the models (numbers from the model cards)
const MODES = {
  real: {                          // dacl10k: whole bridge inspection photos
    classes: ["crack", "rust", "spalling"],
    kind: "sigmoid",               // one independent probability per label
    examples: "examples/examples.json",
    none: "No defect detected",
    models: [
      // real test mAP 0.746; thresholds tuned on real_val (crack, rust, spalling)
      { name: "ResNet-18", file: "models/resnet18_real.onnx", thresholds: [0.35, 0.45, 0.30] },
      // real test mAP 0.704
      { name: "Own CNN", file: "models/own_cnn_real.onnx", thresholds: [0.25, 0.35, 0.30] },
    ],
  },
  codebrim: {                      // CODEBRIM: close-up patches of bridge defects, 6 labels
    classes: ["background", "crack", "spallation", "efflorescence", "exposed bars", "corrosion stain"],
    kind: "sigmoid",
    examples: "examples/closeups.json",
    none: "No label detected",
    wide: true,                    // longer label names
    models: [
      // ImageNet start, fine-tuned on all CODEBRIM training patches: test mAP 0.943 (seed 0);
      // thresholds tuned on the CODEBRIM validation patches
      { name: "ResNet-18", file: "models/codebrim_resnet18_imagenet.onnx",
        thresholds: [0.95, 0.60, 0.85, 0.05, 0.55, 0.25] },
      // synthetic pre-training, then all CODEBRIM training patches: test mAP 0.906 (seed 0)
      { name: "Own CNN", file: "models/codebrim_own_cnn_synthetic.onnx",
        thresholds: [0.75, 0.65, 0.45, 0.25, 0.25, 0.20] },
    ],
  },
  synthetic: {
    classes: ["pristine", "crack", "rust", "spalling"],
    kind: "softmax",               // exactly one class, probabilities add up to 1
    examples: "examples/examples.json",
    models: [
      { name: "ResNet-18", file: "models/resnet18_finetuned_synthetic.onnx" },   // synthetic test accuracy 0.866
      { name: "Own CNN", file: "models/own_cnn_synthetic.onnx" },                // synthetic test accuracy 0.853
    ],
  },
};

const $ = (id) => document.getElementById(id);
const sessions = {};               // loaded networks, so each file is loaded only once
let mode = "real";
let current = null;                // { tensor, truth }

// ---------------------------------------------------------------- 1. image preparation (as in training)
function cubic(x) {                // Pillow's bicubic filter (a = -0.5)
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

function resizeWeights(inSize, outSize) {   // same coefficients as Pillow (antialiased when shrinking)
  const scale = inSize / outSize, filterScale = Math.max(scale, 1), support = 2 * filterScale;
  const starts = [], weights = [];
  for (let o = 0; o < outSize; o++) {
    const centre = (o + 0.5) * scale;
    const lo = Math.max(Math.trunc(centre - support + 0.5), 0);
    const hi = Math.min(Math.trunc(centre + support + 0.5), inSize);
    const w = [];
    let sum = 0;
    for (let i = lo; i < hi; i++) { const v = cubic((i - centre + 0.5) / filterScale); w.push(v); sum += v; }
    starts.push(lo);
    weights.push(w.map((v) => v / sum));
  }
  return { starts, weights };
}

function resizeBicubic(rgba, w, h, outW, outH) {   // RGBA bytes -> RGB bytes, horizontal then vertical pass
  const hw = resizeWeights(w, outW), vw = resizeWeights(h, outH);
  const tmp = new Uint8ClampedArray(outW * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < outW; x++) {
      const s = hw.starts[x], k = hw.weights[x];
      let r = 0, g = 0, b = 0;
      for (let i = 0; i < k.length; i++) {
        const p = (y * w + s + i) * 4;
        r += rgba[p] * k[i]; g += rgba[p + 1] * k[i]; b += rgba[p + 2] * k[i];
      }
      const q = (y * outW + x) * 3;
      tmp[q] = Math.round(r); tmp[q + 1] = Math.round(g); tmp[q + 2] = Math.round(b);   // clamped to 0..255
    }
  }
  const out = new Uint8ClampedArray(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    const s = vw.starts[y], k = vw.weights[y];
    for (let x = 0; x < outW; x++) {
      let r = 0, g = 0, b = 0;
      for (let i = 0; i < k.length; i++) {
        const p = ((s + i) * outW + x) * 3;
        r += tmp[p] * k[i]; g += tmp[p + 1] * k[i]; b += tmp[p + 2] * k[i];
      }
      const q = (y * outW + x) * 3;
      out[q] = Math.round(r); out[q + 1] = Math.round(g); out[q + 2] = Math.round(b);
    }
  }
  return out;
}

function draftFactor(w, h) {       // Pillow's JPEG draft mode: decode 2x, 4x or 8x smaller, but still >= 256 px
  const fit = Math.min(Math.floor(w / 256), Math.floor(h / 256));
  for (const c of [8, 4, 2]) { if (fit >= c) return c; }
  return 1;
}

// Draws a picture (photo or camera frame) f times smaller on a canvas and turns it into the network input.
function toTensor(source, w, h, f, canvas = document.createElement("canvas")) {
  const dw = Math.ceil(w / f), dh = Math.ceil(h / f);
  if (canvas.width !== dw) canvas.width = dw;
  if (canvas.height !== dh) canvas.height = dh;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, dw, dh);
  const rgb256 = resizeBicubic(ctx.getImageData(0, 0, dw, dh).data, dw, dh, 256, 256);

  // centre 224 x 224 crop -> float32, channels first, values 0..1
  const S = 224, off = 16, data = new Float32Array(3 * S * S);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const p = ((y + off) * 256 + (x + off)) * 3, i = y * S + x;
      data[i] = rgb256[p] / 255; data[S * S + i] = rgb256[p + 1] / 255; data[2 * S * S + i] = rgb256[p + 2] / 255;
    }
  }
  return new ort.Tensor("float32", data, [1, 3, S, S]);
}

async function prepare(blob) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
  const w = bitmap.width, h = bitmap.height;
  // Training read JPEGs with Pillow's draft mode. Do the same; also shrink very large PNGs first so the page stays fast.
  let f = 1;
  if (blob.type === "image/jpeg") f = draftFactor(w, h);
  else if (Math.min(w, h) > 2048) f = Math.min(w, h) / 1024;   // only to keep very large PNG files fast
  const tensor = toTensor(bitmap, w, h, f);
  bitmap.close();
  return tensor;
}

// ---------------------------------------------------------------- 2. running the networks
// The networks are big (ResNet-18 45 MB, own CNN 6.5 MB). On a phone connection the download can take
// a minute, so it is done here with a progress read-out instead of silently inside ONNX Runtime.
const progress = {};               // file -> { loaded, total } in bytes
const MB = (b) => (b / 1e6).toFixed(0);

async function download(file) {
  const resp = await fetch(file);
  if (!resp.ok) throw new Error(`${file}: HTTP ${resp.status}`);
  const total = Number(resp.headers.get("content-length")) || 0;
  progress[file] = { loaded: 0, total };
  if (!resp.body) {                // very old browsers: no streaming, no progress
    const buf = new Uint8Array(await resp.arrayBuffer());
    progress[file].loaded = buf.length;
    return buf;
  }
  const reader = resp.body.getReader(), chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    progress[file].loaded = loaded;
    showProgress();
  }
  const buf = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

function getSession(file) {
  if (!sessions[file]) {
    sessions[file] = download(file)
      .then((buf) => ort.InferenceSession.create(buf, { executionProviders: ["wasm"] }))
      .catch((err) => { delete sessions[file]; throw err; });   // a failed download can be retried
  }
  return sessions[file];
}

let engine = Promise.resolve();    // one network at a time in the single-threaded engine
function exclusive(fn) {
  const p = engine.then(fn, fn);
  engine = p.catch(() => {});
  return p;
}

async function predict(model, tensor) {
  const session = await getSession(model.file);
  const out = await exclusive(() => session.run({ [session.inputNames[0]]: tensor }));
  return { probs: Array.from(out[session.outputNames[0]].data) };   // the .onnx already outputs probabilities
}

function progressText(files) {     // e.g. "12 / 51 MB", or "" when everything is downloaded
  let loaded = 0, total = 0;
  for (const f of files) {
    const p = progress[f];
    if (!p) return null;           // not started yet
    loaded += p.loaded; total += p.total || p.loaded;
  }
  return loaded < total ? `${MB(loaded)} / ${MB(total)} MB` : "";
}

function showProgress() {
  document.querySelectorAll(".card.pending").forEach((el) => {
    const t = progressText([el.dataset.file]);
    el.querySelector(".wait").textContent = t ? `Downloading network … ${t}` : "Analysing …";
  });
  const s = $("status");
  if (s.dataset.loading) {
    const t = progressText(MODES[mode].models.map((m) => m.file));
    if (t) s.textContent = `Loading the networks … ${t}`;
  }
}

// ---------------------------------------------------------------- 3. showing the result
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);

function card(model, cfg, res) {
  const el = document.createElement("article");
  el.className = cfg.wide ? "card wide" : "card";
  const top = res.probs.indexOf(Math.max(...res.probs));
  let verdict;
  if (cfg.kind === "sigmoid") {
    const hits = cfg.classes.filter((c, k) => res.probs[k] >= model.thresholds[k]);
    verdict = hits.length ? `<p class="verdict">${cap(hits.join(" + "))}</p>`
                          : `<p class="verdict none">${cfg.none}</p>`;
  } else {
    verdict = `<p class="verdict">${cap(cfg.classes[top])}</p>`;
  }
  const rows = cfg.classes.map((c, k) => {
    const p = Math.min(1, Math.max(0, res.probs[k]));   // the fast sigmoid can give -0.0000001: show it as 0 %
    const hit = cfg.kind === "sigmoid" ? p >= model.thresholds[k] : k === top;
    const tick = cfg.kind === "sigmoid" ? `<span class="tick" style="left:${model.thresholds[k] * 100}%"></span>` : "";
    return `<div class="row${hit ? " hit" : ""}"><span class="name">${c}</span>` +
      `<span class="bar"><span class="fill" style="width:${(p * 100).toFixed(1)}%"></span>${tick}</span>` +
      `<span class="pct">${(p * 100).toFixed(0)} %</span></div>`;
  }).join("");
  el.innerHTML = `<h2>${model.name}</h2>${verdict}${rows}`;
  return el;
}

function placeholder(model) {     // shown until this network's result is ready
  const el = document.createElement("article");
  el.className = "card pending";
  el.dataset.file = model.file;
  el.innerHTML = `<h2>${model.name}</h2><p class="wait">Analysing …</p>`;
  return el;
}

let runId = 0;                     // a newer photo or tab replaces an older, still running analysis

async function run() {
  if (!current) return;
  const id = ++runId, cfg = MODES[mode], tensor = current.tensor;
  const cards = $("cards");
  cards.innerHTML = "";
  const slots = cfg.models.map((m) => cards.appendChild(placeholder(m)));
  setStatus("");
  showProgress();
  // each network shows its result as soon as it is ready (the small own CNN usually first)
  const results = await Promise.allSettled(cfg.models.map(async (model, k) => {
    const res = await predict(model, tensor);
    if (id === runId) slots[k].replaceWith(card(model, cfg, res));
  }));
  if (id !== runId) return;
  const failed = results.find((r) => r.status === "rejected");
  if (failed) {
    slots.forEach((el) => el.classList.contains("pending") && el.querySelector(".wait").replaceChildren("—"));
    setStatus("Something went wrong: " + failed.reason.message + ". Choose the photo again to retry.", true);
  }
}

async function useImage(blob, truth) {
  stopCamera();
  $("result").hidden = false;
  $("photo").src = URL.createObjectURL(blob);
  const t = $("truth");
  if (truth) {
    t.textContent = "Expert label: " + (truth.labels.length ? truth.labels.join(" + ") : "no defect");   // dacl10k annotation = correct answer
    t.hidden = false;
  } else {
    t.hidden = true;
  }
  setStatus("");
  $("cards").innerHTML = "";
  current = { tensor: await prepare(blob), truth };
  await run();
}

function setStatus(text, error = false) {
  const s = $("status");
  s.textContent = text;
  s.classList.toggle("error", error);
  delete s.dataset.loading;        // only the start-up message shows the download progress
}

function setMode(m) {
  mode = m;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === m)));
  MODES[m].models.forEach((model) => getSession(model.file));   // start loading in the background
  run();                           // the photo on screen stays; it is analysed by this tab's networks
  return showExamples(MODES[m].examples);
}

// ---------------------------------------------------------------- live camera (added 7 Dec 2026)
// The camera picture is analysed over and over. Each frame is prepared exactly like a photo (a camera frame
// is treated like a JPEG, so it is first drawn 2x, 4x or 8x smaller), then both networks of the tab run on it.
// The bars show the mean of the last few frames, so they do not jump with every small hand movement.
// The camera needs a secure page: the Netlify site (https://) or http://localhost both work.
const AVERAGE_OF = 5;              // frames
const live = { stream: null, id: 0, facing: "environment", mode: null, history: [], done: [] };
const frameCanvas = document.createElement("canvas");
const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));

function cameraError(err) {
  if (err.name === "NotAllowedError" || err.name === "SecurityError")
    return "The camera was blocked. Allow it in the browser (the icon next to the address) and try again.";
  if (err.name === "NotFoundError" || err.name === "OverconstrainedError") return "No camera was found on this device.";
  if (err.name === "NotReadableError") return "The camera is in use by another program. Close it and try again.";
  return "The camera could not be started (" + err.message + ").";
}

async function startCamera(facing = live.facing) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("This browser cannot use the camera here. The camera works only on https:// pages or on localhost.", true);
    return;
  }
  stopCamera();
  const id = ++live.id;
  runId++;                         // a photo that is still being analysed is not shown any more
  current = null;
  clearActive();
  setStatus("Starting the camera …");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
  } catch (err) {
    if (id === live.id) setStatus(cameraError(err), true);
    return;
  }
  if (id !== live.id) { stream.getTracks().forEach((t) => t.stop()); return; }   // stopped while the browser asked
  live.stream = stream; live.facing = facing; live.mode = null; live.done = [];
  const video = $("video");
  video.srcObject = stream;
  video.play().catch(() => {});    // a muted video may always play; the loop waits for the first frame anyway
  $("result").hidden = false;
  $("photo").hidden = true; $("truth").hidden = true;
  $("live").hidden = false; $("cameraBar").hidden = false; $("liveInfo").hidden = false;
  $("liveInfo").textContent = "Live …";
  $("camera").setAttribute("aria-pressed", "true");
  setStatus("");
  // "Switch camera" only if there is more than one (phones: back and front)
  navigator.mediaDevices.enumerateDevices()
    .then((d) => { if (id === live.id) $("flip").hidden = d.filter((x) => x.kind === "videoinput").length < 2; })
    .catch(() => {});
  liveLoop(id);
}

function stopCamera() {
  live.id++;                       // ends the loop and any start that is still waiting for the browser
  if (live.stream) live.stream.getTracks().forEach((t) => t.stop());
  const wasLive = live.stream !== null;
  live.stream = null;
  $("video").srcObject = null;
  $("live").hidden = true; $("cameraBar").hidden = true; $("liveInfo").hidden = true;
  $("photo").hidden = false;
  $("camera").setAttribute("aria-pressed", "false");
  if (wasLive && !current) { $("result").hidden = true; $("cards").replaceChildren(); }
}

function meanOf(list) {            // element-wise mean of several probability lists
  return list[0].map((_, j) => list.reduce((s, p) => s + p[j], 0) / list.length);
}

async function liveLoop(id) {
  const video = $("video");
  while (id === live.id) {
    if (video.readyState < 2 || !video.videoWidth) { await nextFrame(); continue; }
    const m = mode, cfg = MODES[m];
    if (live.mode !== m) {         // new tab: start the mean again and show "Analysing …" / download progress
      live.mode = m;
      live.history = cfg.models.map(() => []);
      $("cards").replaceChildren(...cfg.models.map(placeholder));
      showProgress();
    }
    const w = video.videoWidth, h = video.videoHeight;
    const tensor = toTensor(video, w, h, draftFactor(w, h), frameCanvas);
    const probs = [];
    try {
      for (const model of cfg.models) probs.push((await predict(model, tensor)).probs);
    } catch (err) {
      if (id === live.id) {
        stopCamera();
        setStatus("Something went wrong: " + err.message + ". Start the camera again to retry.", true);
      }
      return;
    }
    if (id !== live.id) return;
    if (m !== mode) continue;      // the tab was changed during this frame
    cfg.models.forEach((_, k) => {
      const hist = live.history[k];
      hist.push(probs[k]);
      if (hist.length > AVERAGE_OF) hist.shift();
    });
    $("cards").replaceChildren(...cfg.models.map((model, k) => card(model, cfg, { probs: meanOf(live.history[k]) })));

    live.done.push(performance.now());
    if (live.done.length > 10) live.done.shift();
    const n = live.done.length;
    const fps = n > 1 ? ((n - 1) * 1000) / (live.done[n - 1] - live.done[0]) : 0;
    $("liveInfo").textContent = (fps ? `Live · ${fps.toFixed(1)} frames per second · ` : "Live · ") +
      `bars = mean of the last ${AVERAGE_OF} frames · the networks look at the area inside the white frame`;
    await nextFrame();
  }
}

function capture() {               // "Take photo": keep this frame and analyse it like an uploaded photo
  const video = $("video");
  if (!video.videoWidth) return;
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  c.toBlob((blob) => { if (blob) useImage(blob, null); }, "image/jpeg", 0.92);
}

// ---------------------------------------------------------------- example pictures (each tab has its own set)
const exampleSets = {};            // file -> promise of the list of examples (each list is loaded once)
let shownExamples = null;          // the set on screen now

function loadExamples(file) {
  if (!exampleSets[file]) exampleSets[file] = fetch(file).then((r) => r.json());
  return exampleSets[file];
}

async function showExamples(file) {
  if (shownExamples === file) return;
  shownExamples = file;
  const examples = await loadExamples(file);
  if (shownExamples !== file) return;            // the tab was changed again while loading
  const box = $("examples");
  box.replaceChildren();
  examples.forEach((ex) => {
    const b = document.createElement("button");
    b.type = "button";
    const label = ex.labels.length ? ex.labels.join(" + ") : "none";
    b.innerHTML = `<img src="${ex.file}" alt="Example: ${label}">`;
    b.title = "Example: " + label;
    b.addEventListener("click", async () => {
      clearActive(); b.classList.add("active");
      useImage(await (await fetch(ex.file)).blob(), ex);
    });
    box.appendChild(b);
  });
}

// ---------------------------------------------------------------- page set-up
async function init() {
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  const fileInput = $("file"), drop = $("drop");
  fileInput.addEventListener("change", () => { if (fileInput.files[0]) { clearActive(); useImage(fileInput.files[0], null); } });
  drop.tabIndex = 0;
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/"));
    if (f) { clearActive(); useImage(f, null); }
  });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData || {}).items || []].find((x) => x.type.startsWith("image/"));
    if (item) { clearActive(); useImage(item.getAsFile(), null); }
  });
  $("camera").addEventListener("click", () => (live.stream ? stopCamera() : startCamera()));
  $("capture").addEventListener("click", capture);
  $("flip").addEventListener("click", () => startCamera(live.facing === "user" ? "environment" : "user"));
  $("stopCam").addEventListener("click", stopCamera);
  document.addEventListener("visibilitychange", () => { if (document.hidden && live.stream) stopCamera(); });   // save battery

  // first tab: ?mode=codebrim or ?mode=synthetic in the address, otherwise the dacl10k tab
  const params = new URLSearchParams(location.search);
  const start = MODES[params.get("mode")] ? params.get("mode") : "real";
  $("status").dataset.loading = "1";
  await setMode(start);
  if (params.has("example")) $("examples").children[Number(params.get("example")) - 1]?.click();   // e.g. ?example=6
  else if (params.has("camera")) startCamera();   // ?camera opens the live camera directly (e.g. from a QR code)
  try {
    await Promise.all(MODES[start].models.map((m) => getSession(m.file)));
    if ($("status").dataset.loading) setStatus("");    // do not wipe a message that came later
  } catch (err) {
    if (!current) setStatus("The networks could not be loaded (" + err.message + "). Offline: start the page with start_demo.bat.", true);
  }
  if (params.has("selftest")) selfTest();
}

function clearActive() { document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active")); }

// ---------------------------------------------------------------- self-test (index.html?selftest): used to check browser = Python
async function selfTest() {
  // every network of every tab on every example picture (photos and close-ups)
  const results = [];
  const allModels = Object.values(MODES).flatMap((cfg) => cfg.models);
  for (const set of ["examples/examples.json", "examples/closeups.json"]) {
    for (const ex of await loadExamples(set)) {
      const tensor = await prepare(await (await fetch(ex.file)).blob());
      const row = { file: ex.file };
      for (const m of allModels) row[m.file] = (await predict(m, tensor)).probs;
      results.push(row);
    }
  }
  const pre = document.createElement("pre");
  pre.id = "selftest";
  pre.textContent = JSON.stringify(results);
  document.body.appendChild(pre);
  document.title = "SELFTEST DONE";
  fetch("selftest-result", { method: "POST", body: pre.textContent }).catch(() => {});   // only the test server listens
}

init();
