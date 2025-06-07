const visitorsEl = document.getElementById("visitors");
const baseRateEl = document.getElementById("baseRate");
const liftEl = document.getElementById("lift");
const noiseEl = document.getElementById("noise");

const convAEl = document.getElementById("convA");
const convBEl = document.getElementById("convB");
const probEl = document.getElementById("prob");
const runsEl = document.getElementById("runs");
const decisionEl = document.getElementById("decision");

const canvas = document.getElementById("posterior");
const ctx = canvas.getContext("2d");

let A = { success: 0, total: 0 };
let B = { success: 0, total: 0 };
let runCount = 0;

function randn() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function clamp(n, min, max) {
  return Math.max(min, Math.min(max, n));
}

function simulateBatch() {
  const visitors = Number(visitorsEl.value);
  const base = Number(baseRateEl.value) / 100;
  const lift = Number(liftEl.value) / 100;
  const noise = Number(noiseEl.value) / 100;

  const rateA = clamp(base + randn() * 0.01 * noise, 0.001, 0.8);
  const rateB = clamp(base * (1 + lift) + randn() * 0.01 * noise, 0.001, 0.8);

  let convA = 0;
  let convB = 0;
  for (let i = 0; i < visitors; i += 1) {
    if (Math.random() < rateA) convA += 1;
    if (Math.random() < rateB) convB += 1;
  }

  A.success += convA;
  A.total += visitors;
  B.success += convB;
  B.total += visitors;
  runCount += 1;

  const li = document.createElement("li");
  const diff = ((convB / visitors - convA / visitors) * 100).toFixed(2);
  const cls = Number(diff) >= 0 ? "good" : "bad";
  li.innerHTML = `Run ${runCount}: A=${convA}/${visitors}, B=${convB}/${visitors}, <span class="${cls}">delta ${diff}%</span>`;
  runsEl.prepend(li);
  if (runsEl.children.length > 28) runsEl.removeChild(runsEl.lastChild);

  refresh();
}

function sampleBeta(alpha, beta) {
  const x = sampleGamma(alpha);
  const y = sampleGamma(beta);
  return x / (x + y);
}

function sampleGamma(shape) {
  if (shape < 1) {
    return sampleGamma(1 + shape) * Math.pow(Math.random(), 1 / shape);
  }

  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);

  while (true) {
    const z = randn();
    const v = (1 + c * z) ** 3;
    if (v <= 0) continue;
    const u = Math.random();
    if (u < 1 - 0.0331 * (z ** 4)) return d * v;
    if (Math.log(u) < 0.5 * z * z + d * (1 - v + Math.log(v))) return d * v;
  }
}

function posteriorProbability(samples = 2600) {
  const alphaA = 1 + A.success;
  const betaA = 1 + (A.total - A.success);
  const alphaB = 1 + B.success;
  const betaB = 1 + (B.total - B.success);

  let wins = 0;
  const drawsA = [];
  const drawsB = [];

  for (let i = 0; i < samples; i += 1) {
    const a = sampleBeta(alphaA, betaA);
    const b = sampleBeta(alphaB, betaB);
    if (b > a) wins += 1;
    if (i < 800) {
      drawsA.push(a);
      drawsB.push(b);
    }
  }

  return { prob: wins / samples, drawsA, drawsB };
}

function refresh() {
  convAEl.textContent = `${A.success} / ${A.total}`;
  convBEl.textContent = `${B.success} / ${B.total}`;

  if (A.total === 0 || B.total === 0) {
    probEl.textContent = "0%";
    decisionEl.textContent = "Run simulation to begin.";
    draw([], []);
    return;
  }

  const { prob, drawsA, drawsB } = posteriorProbability();
  probEl.textContent = `${(prob * 100).toFixed(1)}%`;

  if (prob > 0.95) {
    decisionEl.textContent = "Recommendation: ship B. Posterior confidence exceeds 95%.";
    decisionEl.className = "decision good";
  } else if (prob < 0.35) {
    decisionEl.textContent = "Recommendation: keep A. Variant B underperforms in current posterior.";
    decisionEl.className = "decision bad";
  } else {
    decisionEl.textContent = "Recommendation: continue testing. Signal is inconclusive.";
    decisionEl.className = "decision";
  }

  draw(drawsA, drawsB);
}

function draw(drawsA, drawsB) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#111722";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const pad = 24;
  const w = canvas.width - pad * 2;
  const h = canvas.height - pad * 2;

  ctx.strokeStyle = "#2d3a51";
  ctx.strokeRect(pad, pad, w, h);

  if (!drawsA.length || !drawsB.length) return;

  const minX = Math.min(...drawsA, ...drawsB);
  const maxX = Math.max(...drawsA, ...drawsB);
  const bins = 35;

  const histA = histogram(drawsA, bins, minX, maxX);
  const histB = histogram(drawsB, bins, minX, maxX);
  const maxY = Math.max(...histA, ...histB, 1);

  plot(histA, "#6cb3ff");
  plot(histB, "#ffad66");

  function plot(hist, color) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    hist.forEach((yVal, i) => {
      const x = pad + (w * i) / (hist.length - 1);
      const y = pad + h * (1 - yVal / maxY);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
}

function histogram(data, bins, minX, maxX) {
  const arr = Array(bins).fill(0);
  data.forEach((v) => {
    const norm = (v - minX) / Math.max(maxX - minX, 1e-9);
    const idx = Math.min(bins - 1, Math.max(0, Math.floor(norm * bins)));
    arr[idx] += 1;
  });
  return arr;
}

function reset() {
  A = { success: 0, total: 0 };
  B = { success: 0, total: 0 };
  runCount = 0;
  runsEl.innerHTML = "";
  refresh();
}

document.getElementById("step").addEventListener("click", simulateBatch);
document.getElementById("run10").addEventListener("click", () => {
  for (let i = 0; i < 10; i += 1) simulateBatch();
});
document.getElementById("reset").addEventListener("click", reset);

reset();
