"use strict";
// "Error measures" page: two small interactive plots, drawn on <canvas>, no libraries.
// Part 1 uses only the formulas of the three measures. Part 2 shows the saved validation measures of the
// project (measures/history.json, exported from the training history; nothing is trained here).

const INK = "#000000", GRID = "#c8c8c8", RED = "#cc0000", BLUE = "#0000cc", GREEN = "#008000";   // classic plot colours
const FONT = "14px 'Times New Roman', Times, serif";
const NETS = [
  { key: "own_cnn", name: "Own CNN", color: RED },
  { key: "resnet18", name: "ResNet-18", color: BLUE },
];
const MEASURES = [
  { key: "val_error", name: "Error rate", best: "min" },
  { key: "val_balanced_error", name: "Balanced error", best: "min" },
  { key: "val_MCC", name: "MCC", best: "max" },
  { key: "val_NLL", name: "Cross-entropy", best: "min" },
  { key: "val_Brier", name: "Brier score", best: "min" },
  { key: "val_ECE", name: "Calibration error (ECE)", best: "min" },
];

const $ = (id) => document.getElementById(id);
const NBSP = " ", MINUS = "−";
const fmt = (v, d = 3) => (v < 0 ? MINUS : "") + Math.abs(v).toFixed(d);

// ------------------------------------------------------------------------------------------------- canvas helper
function setupCanvas(cv, cssHeight) {
  const w = cv.clientWidth, dpr = window.devicePixelRatio || 1;
  cv.style.height = cssHeight + "px";
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(cssHeight * dpr);
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = FONT;
  ctx.lineJoin = "round";
  return { ctx, w, h: cssHeight };
}

function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / (n - 1), mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw);
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) ticks.push(+t.toFixed(10));
  return { ticks, step };
}

function decimalsFor(step) {
  return Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
}

function frame(ctx, x0, y0, x1, y1) {   // black box around the plot area, dotted grid inside
  ctx.setLineDash([]); ctx.strokeStyle = INK; ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0, y1 - y0);
}

// ------------------------------------------------------------------------------------------------- part 1
// slider 0..1000 -> confidence p in the wrong answer from 50 % to 99.99 %, evenly spaced in -log10(1 - p)
const U0 = Math.log10(2), U1 = 4;
const uOf = (s) => U0 + (s / 1000) * (U1 - U0);
const pOf = (u) => 1 - Math.pow(10, -u);

function pctText(p) {
  const d = p < 0.99 ? 0 : p < 0.999 ? 1 : 2;
  return (p * 100).toFixed(d) + NBSP + "%";
}

function drawCost() {
  const u = uOf(+$("conf").value), p = pOf(u);
  $("confOut").textContent = pctText(p);

  const { ctx, w, h } = setupCanvas($("costPlot"), 320);
  const L = 44, R = 30, T = 22, B = 46, Y1 = 10;
  const xs = (uu) => L + ((uu - U0) / (U1 - U0)) * (w - L - R);
  const ys = (v) => T + (1 - Math.min(v, Y1) / Y1) * (h - T - B);
  ctx.clearRect(0, 0, w, h);
  // grid and axes
  ctx.strokeStyle = GRID; ctx.lineWidth = 1; ctx.fillStyle = INK; ctx.setLineDash([1, 3]);
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let v = 0; v <= Y1; v += 2) {
    ctx.beginPath(); ctx.moveTo(L, ys(v)); ctx.lineTo(w - R, ys(v)); ctx.stroke();
    ctx.fillText(String(v), L - 8, ys(v));
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  [[U0, "50 %"], [1, "90 %"], [2, "99 %"], [3, "99.9 %"], [4, "99.99 %"]].forEach(([uu, lab]) => {
    ctx.beginPath(); ctx.moveTo(xs(uu), T); ctx.lineTo(xs(uu), h - B); ctx.stroke();
    ctx.fillText(lab.replace(" ", NBSP), xs(uu), h - B + 8);
  });
  ctx.fillText("confidence in the wrong answer", L + (w - L - R) / 2, h - B + 26);
  ctx.textAlign = "left";
  ctx.fillText("cost", L, 2);
  frame(ctx, L, T, w - R, h - B);
  // the three curves
  const curves = [
    { name: "Error", color: INK, f: () => 1 },
    { name: "Brier score", color: GREEN, f: (pp) => 2 * pp * pp },
    { name: "Cross-entropy", color: BLUE, f: (pp) => -Math.log(1 - pp) },
  ];
  curves.forEach((c) => {
    ctx.strokeStyle = c.color; ctx.lineWidth = 1.8; ctx.beginPath();
    for (let k = 0; k <= 200; k++) {
      const uu = U0 + (k / 200) * (U1 - U0), x = xs(uu), y = ys(c.f(pOf(uu)));
      k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  });
  // current confidence
  ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(xs(u), T); ctx.lineTo(xs(u), h - B); ctx.stroke(); ctx.setLineDash([]);
  curves.forEach((c) => {
    ctx.fillStyle = c.color;
    ctx.beginPath(); ctx.arc(xs(u), ys(c.f(p)), 4, 0, 2 * Math.PI); ctx.fill();
  });
  // legend box, top left inside the plot, with the cost at the chosen confidence
  const lx = L + 12, ly = T + 10, lh = 20, lw = 190;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(lx, ly, lw, lh * curves.length + 8);
  ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.strokeRect(lx + 0.5, ly + 0.5, lw, lh * curves.length + 8);
  ctx.textBaseline = "middle";
  curves.forEach((c, k) => {
    const y = ly + 4 + lh * k + lh / 2;
    ctx.strokeStyle = c.color; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(lx + 8, y); ctx.lineTo(lx + 30, y); ctx.stroke();
    ctx.fillStyle = INK; ctx.textAlign = "left"; ctx.fillText(c.name, lx + 38, y);
    ctx.textAlign = "right"; ctx.fillText(c.f(p).toFixed(2), lx + lw - 8, y);
  });
}

// ------------------------------------------------------------------------------------------------- part 2
let HIST = null, measure = "val_NLL";
const EPOCH_TICKS = [1, 5, 10, 20, 50, 100, 150];

function bestIndex(values, best) {
  let k = 0;
  values.forEach((v, i) => { if (best === "min" ? v < values[k] : v > values[k]) k = i; });
  return k;
}

function chartGeometry(w, h) {
  const L = 58, R = 16, T = 12, B = 44;
  const lx0 = Math.log(1), lx1 = Math.log(150);
  return {
    L, R, T, B,
    xs: (e) => L + ((Math.log(e) - lx0) / (lx1 - lx0)) * (w - L - R),
    ex: (x) => Math.exp(lx0 + ((x - L) / (w - L - R)) * (lx1 - lx0)),
  };
}

function drawChart() {
  if (!HIST) return;
  const m = MEASURES.find((mm) => mm.key === measure);
  const epoch = +$("epoch").value, i = epoch - 1;
  const { ctx, w, h } = setupCanvas($("chart"), 320);
  const g = chartGeometry(w, h);
  const all = NETS.flatMap((n) => HIST.networks[n.key][measure]);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const { ticks, step } = niceTicks(lo, hi, 5);
  const ys = (v) => g.T + (1 - (v - lo) / (hi - lo)) * (h - g.T - g.B);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = GRID; ctx.lineWidth = 1; ctx.fillStyle = INK; ctx.setLineDash([1, 3]);
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const d = decimalsFor(step);
  ticks.forEach((t) => {
    ctx.beginPath(); ctx.moveTo(g.L, ys(t)); ctx.lineTo(w - g.R, ys(t)); ctx.stroke();
    ctx.fillText(fmt(t, d), g.L - 8, ys(t));
  });
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  EPOCH_TICKS.forEach((e) => {
    ctx.beginPath(); ctx.moveTo(g.xs(e), g.T); ctx.lineTo(g.xs(e), h - g.B); ctx.stroke();
    ctx.fillText(String(e), g.xs(e), h - g.B + 6);
  });
  ctx.fillText("epoch (log scale)", g.L + (w - g.L - g.R) / 2, h - g.B + 24);
  frame(ctx, g.L, g.T, w - g.R, h - g.B);
  // lines, best epochs, selected epoch
  NETS.forEach((n) => {
    const v = HIST.networks[n.key][measure];
    ctx.strokeStyle = n.color; ctx.lineWidth = 1.5; ctx.beginPath();
    v.forEach((val, k) => { const x = g.xs(k + 1), y = ys(val); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
    const kb = bestIndex(v, m.best);
    ctx.fillStyle = n.color;
    ctx.beginPath(); ctx.arc(g.xs(kb + 1), ys(v[kb]), 5, 0, 2 * Math.PI); ctx.fill();
  });
  ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(g.xs(epoch), g.T); ctx.lineTo(g.xs(epoch), h - g.B); ctx.stroke(); ctx.setLineDash([]);
  NETS.forEach((n) => {
    const v = HIST.networks[n.key][measure][i];
    ctx.fillStyle = "#ffffff"; ctx.strokeStyle = n.color; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(g.xs(epoch), ys(v), 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  });
  $("epochOut").textContent = String(epoch);
}

function buildTabs() {
  const nav = $("measureTabs");
  MEASURES.forEach((m) => {
    const b = document.createElement("button");
    b.type = "button"; b.setAttribute("role", "tab"); b.textContent = m.name; b.dataset.key = m.key;
    b.setAttribute("aria-selected", String(m.key === measure));
    b.addEventListener("click", () => {
      measure = m.key;
      nav.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", String(x.dataset.key === measure)));
      drawChart();
    });
    nav.appendChild(b);
  });
}

// drag on the chart to move the epoch
function chartPointer(ev) {
  const cv = $("chart"), r = cv.getBoundingClientRect();
  const g = chartGeometry(r.width, r.height);
  const e = Math.max(1, Math.min(150, Math.round(g.ex(ev.clientX - r.left))));
  $("epoch").value = e;
  drawChart();
}

async function init() {
  const q = new URLSearchParams(location.search);
  if (q.has("measure") && MEASURES.some((m) => m.key === q.get("measure"))) measure = q.get("measure");
  if (q.has("epoch")) $("epoch").value = Math.max(1, Math.min(150, +q.get("epoch") || 150));
  buildTabs();
  drawCost();
  $("conf").addEventListener("input", drawCost);
  $("epoch").addEventListener("input", drawChart);
  const cv = $("chart");
  cv.addEventListener("pointerdown", (ev) => { cv.setPointerCapture(ev.pointerId); chartPointer(ev); });
  cv.addEventListener("pointermove", (ev) => { if (ev.buttons) chartPointer(ev); });
  window.addEventListener("resize", () => { drawCost(); drawChart(); });
  try {
    const res = await fetch("measures/history.json");
    if (!res.ok) throw new Error("HTTP " + res.status);
    HIST = await res.json();
    drawChart();
  } catch (err) {
    $("status").textContent = "Could not load the saved measures (" + err.message + ").";
    $("status").classList.add("error");
  }
}

init();
