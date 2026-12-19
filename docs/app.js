/* Budget planner for criteo-exposure-uplift. Reads data/curves.json (aggregates only).
 *
 * The computation (computeRows) is a pure function of the data and the inputs, so the
 * tests can run it under Node and compare it with a Python recomputation. */
"use strict";

// One colour per policy, in a fixed order; a policy keeps its colour in every view.
const POLICY_COLORS = {
  P8: "#257de0",
  P4: "#f47230",
  P4b: "#00b894",
  P1: "#f2a600",
  "P9_f0.1": "#ee7fac",
  P3: "#008a17",
  P11: "#6a4ce2",
  P0: "#191919",
};
const MODE_WORDS = {
  user: "users targeted",
  exposure: "planned exposures",
  mixed: "planned mixed cost",
};

function colorOf(pid) {
  return POLICY_COLORS[pid.startsWith("P11") ? "P11" : pid] || "#666666";
}

function modeKey(inp) {
  if (inp.pricing === "user") return "u";
  if (inp.pricing === "exposure") return "b";
  return "m" + String(inp.lambda);
}

function budgetIndex(grid, pct) {
  let best = 0;
  for (let i = 1; i < grid.length; i++) {
    if (Math.abs(grid[i] * 100 - pct) < Math.abs(grid[best] * 100 - pct)) best = i;
  }
  return best;
}

function estimatorOf(data, inp) {
  return inp.estimator && data.meta.estimators[inp.estimator]
    ? inp.estimator
    : data.meta.primary_estimator;
}

// Every policy's numbers at the chosen budget, sorted by net value (highest first).
function computeRows(data, inp) {
  const mk = modeKey(inp);
  const est = estimatorOf(data, inp);
  const byPolicy = data.curves[mk][String(inp.r)];
  const i = budgetIndex(data.meta.grid, inp.budgetPct);
  const costPerExposure = inp.cpm / 1000;
  const costPerUser = inp.pricing === "mixed" ? inp.lambda * costPerExposure : inp.costPerUser;
  const rows = [];
  for (const pid of Object.keys(byPolicy)) {
    const c = byPolicy[pid];
    const e = c[est];
    const users = c.users[i];
    const exp = e.exp[i];
    const visits = e.visits[i];
    let cost;
    if (inp.pricing === "user") cost = costPerUser * users;
    else if (inp.pricing === "exposure") cost = costPerExposure * exp;
    else cost = costPerUser * users + costPerExposure * exp;
    const value = inp.valuePerVisit * visits;
    const vpe = [e.vpe[i], e.vpe_lo[i], e.vpe_hi[i]];
    rows.push({
      pid: pid,
      name: data.policies[pid],
      users: users,
      exp: [exp, e.exp_lo[i], e.exp_hi[i]],
      visits: [visits, e.visits_lo[i], e.visits_hi[i]],
      vpe: vpe,
      breakEvenCpm: vpe.map((v) => (v === null ? null : inp.valuePerVisit * v)),
      cost: cost,
      value: value,
      net: value - cost,
    });
  }
  rows.sort((a, b) => b.net - a.net);
  return {
    mode: mk,
    estimator: est,
    index: i,
    budget: data.meta.grid[i],
    rows: rows,
    best: rows[0],
  };
}

// Is the recommendation estimator-sensitive? Every ranking spends the same planned budget,
// so rankings are compared on incremental visits per 1,000 users: the recommendation is
// flagged when, under another estimator, its 95% upper bound lies below another ranking's
// point estimate (the runner-up's, random's or any other's) at the chosen budget.
function estimatorCheck(data, inp) {
  const res = computeRows(data, inp);
  const best = res.best.pid;
  const flags = [];
  for (const est of Object.keys(data.meta.estimators)) {
    if (est === res.estimator) continue;
    const rows = computeRows(data, Object.assign({}, inp, { estimator: est })).rows;
    const hi = rows.find((row) => row.pid === best).visits[2];
    let above = null;
    for (const row of rows) {
      if (row.pid === best || hi === null || row.visits[0] === null) continue;
      if (row.visits[0] > hi && (above === null || row.visits[0] > above.visits[0])) above = row;
    }
    if (above !== null) {
      flags.push({ estimator: est, other: above.pid, bestHi: hi, otherPoint: above.visits[0] });
    }
  }
  return { best: best, estimator: res.estimator, sensitive: flags.length > 0, flags: flags };
}

function fmt(v, nd) {
  if (v === null || v === undefined || !isFinite(v)) return "n/a";
  return v.toLocaleString("en-US", { minimumFractionDigits: nd, maximumFractionDigits: nd });
}

function fmtCi(t, nd) {
  return `${fmt(t[0], nd)} <span class="note">[${fmt(t[1], nd)}, ${fmt(t[2], nd)}]</span>`;
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------
let DATA = null;
let CHART = null;

function readInputs() {
  const num = (id) => {
    const v = parseFloat(document.getElementById(id).value);
    return isFinite(v) ? v : 0;
  };
  return {
    pricing: document.getElementById("pricing").value,
    lambda: parseFloat(document.getElementById("lambda").value),
    budgetPct: num("budget"),
    valuePerVisit: num("value"),
    cpm: num("cpm"),
    costPerUser: num("cpu"),
    r: parseInt(document.getElementById("r").value, 10),
    estimator: document.getElementById("estimator").value,
  };
}

const budgetLine = {
  id: "budgetLine",
  afterDatasetsDraw(chart, _args, opts) {
    const x = chart.scales.x.getPixelForValue(opts.value);
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = "#666666";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.restore();
  },
};

function datasets(inp) {
  const byPolicy = DATA.curves[modeKey(inp)][String(inp.r)];
  const est = estimatorOf(DATA, inp);
  const xs = DATA.meta.grid.map((g) => g * 100);
  const out = [];
  for (const pid of Object.keys(byPolicy)) {
    const c = byPolicy[pid][est];
    const col = colorOf(pid);
    const pts = (arr) => xs.map((x, j) => ({ x: x, y: arr[j] }));
    out.push({ role: "band", data: pts(c.visits_hi), borderWidth: 0, pointRadius: 0, fill: false });
    out.push({
      role: "band",
      data: pts(c.visits_lo),
      borderWidth: 0,
      pointRadius: 0,
      fill: "-1",
      backgroundColor: col + "29",
    });
    out.push({
      role: "point",
      label: DATA.policies[pid],
      data: pts(c.visits),
      borderColor: col,
      backgroundColor: col,
      borderWidth: pid === DATA.meta.itt_star ? 2.4 : 1.6,
      borderDash: pid === "P0" ? [5, 4] : [],
      pointRadius: 0,
      fill: false,
    });
  }
  return out;
}

function drawChart(inp) {
  const sets = datasets(inp);
  const xTitle = `Budget, % of ${MODE_WORDS[inp.pricing]}`;
  const yTitle = "Incremental visits per 1,000 users";
  if (CHART) {
    CHART.data.datasets = sets;
    CHART.options.scales.x.title.text = xTitle;
    CHART.options.scales.y.title.text = yTitle;
    CHART.options.plugins.budgetLine.value = inp.budgetPct;
    CHART.update("none");
    return;
  }
  CHART = new Chart(document.getElementById("chart"), {
    type: "line",
    data: { datasets: sets },
    options: {
      animation: false,
      parsing: false,
      maintainAspectRatio: false,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      scales: {
        x: { type: "linear", min: 0, max: 50, title: { display: true, text: xTitle } },
        y: {
          beginAtZero: true,
          title: { display: true, text: yTitle },
        },
      },
      plugins: {
        legend: {
          labels: {
            usePointStyle: true,
            pointStyle: "line",
            filter: (item, d) => d.datasets[item.datasetIndex].role === "point",
          },
        },
        tooltip: {
          filter: (item) => item.dataset.role === "point",
          callbacks: {
            title: (items) => (items.length ? `Budget ${fmt(items[0].parsed.x, 2)}%` : ""),
            label: (item) => `${item.dataset.label}: ${fmt(item.parsed.y, 2)}`,
          },
        },
        budgetLine: { value: inp.budgetPct },
      },
    },
    plugins: [budgetLine],
  });
}

function render() {
  const inp = readInputs();
  document.getElementById("lambda-box").classList.toggle("hidden", inp.pricing !== "mixed");
  document.getElementById("cpu-box").classList.toggle("hidden", inp.pricing !== "user");
  const res = computeRows(DATA, inp);
  document.getElementById("budget-out").textContent = `${fmt(res.budget * 100, 2)}%`;
  document.getElementById("budget-hint").textContent = `Share of ${MODE_WORDS[inp.pricing]}.`;
  const b = res.best;
  const under = `under ${DATA.meta.estimators[res.estimator]}`;
  const rec = document.getElementById("recommendation");
  rec.innerHTML =
    b.net > 0
      ? `Highest net value at this budget ${under}: <strong>${b.name}</strong>, ` +
        `$${fmt(b.net, 3)} per 1,000 users (point estimate).`
      : `No policy covers its cost at this budget ${under}. The least negative is ` +
        `<strong>${b.name}</strong>, $${fmt(b.net, 3)} per 1,000 users.`;
  const chk = estimatorCheck(DATA, inp);
  document.getElementById("sensitivity").innerHTML = chk.sensitive
    ? "<strong>Estimator-sensitive.</strong> " +
      chk.flags
        .map(
          (f) =>
            `Under ${DATA.meta.estimators[f.estimator]}, its 95% upper bound ` +
            `(${fmt(f.bestHi, 2)} incremental visits per 1,000 users) lies below ` +
            `${DATA.policies[f.other]} (${fmt(f.otherPoint, 2)}).`
        )
        .join(" ")
    : "Not estimator-sensitive at this budget: under every other estimator, its 95% upper " +
      "bound for incremental visits per 1,000 users is at or above every other ranking's " +
      "estimate.";
  const tbody = document.querySelector("#table tbody");
  tbody.innerHTML = res.rows
    .map(
      (row) =>
        `<tr class="${row === b ? "best" : ""}">` +
        `<td><span class="swatch" style="background:${colorOf(row.pid)}"></span>${row.name}</td>` +
        `<td>${fmt(row.users, 1)}</td>` +
        `<td>${fmtCi(row.exp, 2)}</td>` +
        `<td>${fmtCi(row.visits, 2)}</td>` +
        `<td>${fmtCi(row.vpe, 0)}</td>` +
        `<td>${fmtCi(row.breakEvenCpm, 0)}</td>` +
        `<td>${fmt(row.net, 3)}</td></tr>`
    )
    .join("");
  document.getElementById("chart-note").textContent =
    `Bands: 95% intervals under ${DATA.meta.estimators[res.estimator]}. ` +
    `Dashed line: the chosen budget. Non-visitor weight r = ${inp.r}. ` +
    `${DATA.meta.replicates} bootstrap replicates; ${DATA.meta.evaluation_users.toLocaleString("en-US")} evaluation users.`;
  drawChart(inp);
}

function init() {
  fetch("data/curves.json")
    .then((resp) => resp.json())
    .then((data) => {
      DATA = data;
      document.getElementById("lambda").innerHTML = data.meta.lambdas
        .map((l) => `<option value="${l}">${l}</option>`)
        .join("");
      document.getElementById("estimator").innerHTML = Object.entries(data.meta.estimators)
        .map(([k, name]) => `<option value="${k}"${k === data.meta.primary_estimator ? " selected" : ""}>${name}</option>`)
        .join("");
      document.getElementById("r").innerHTML = data.meta.r
        .map((r) => `<option value="${r}">r = ${r}${r === 1 ? " (none dropped)" : ` (1 in ${r} kept)`}</option>`)
        .join("");
      document.getElementById("controls").addEventListener("input", render);
      render();
    })
    .catch((err) => {
      document.getElementById("recommendation").textContent = `Could not load the data: ${err}`;
    });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { computeRows, estimatorCheck, budgetIndex, modeKey };
}
if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", init);
}
