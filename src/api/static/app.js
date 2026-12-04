// PitwallOS page (Phase 6.2 piece 2): reads the API on the same address and draws one race.
// Every value from the data is written with textContent or as an SVG attribute, never as HTML.
// The arithmetic (colour slots, ranges, ticks, label spreading) is in chart_math.js, tested with Node.
"use strict";

const M = window.ChartMath;
const SLOTS = ["--series-1", "--series-2", "--series-3", "--series-4"];   // colour by driver, kept while picked
const SVG = "http://www.w3.org/2000/svg";
const state = { laps: [], picked: new Map(), request: 0 };              // driver -> slot; request = the latest race asked

const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const svg = (tag, attrs) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
const colour = (slot) => getComputedStyle(document.documentElement).getPropertyValue(SLOTS[slot]).trim();
const clock = (sec) => `${Math.floor(sec / 60)}:${(sec % 60).toFixed(3).padStart(6, "0")}`;
const dot = (slot) => { const d = el("span", null, "dot"); d.style.background = colour(slot); return d; };

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `${url}: ${response.status}`);
  }
  return response.json();
}

async function start() {
  try {
    const races = await get("/races");
    const select = $("race");
    let group = null;
    for (const r of races) {
      if (!group || group.label !== String(r.season)) { group = el("optgroup"); group.label = String(r.season); select.append(group); }
      const option = el("option", `${r.round}. ${r.event_name || "Round " + r.round}`);
      option.value = `${r.season}/${r.round}`;
      group.append(option);
    }
    select.addEventListener("change", () => showRace(select.value));
    $("with-pit").addEventListener("change", () => { if (state.laps.length) draw(); });
    const wanted = new URLSearchParams(location.search).get("race");
    if (wanted && races.some((r) => `${r.season}/${r.round}` === wanted)) select.value = wanted;
    else if (races.length) select.value = `${races[races.length - 1].season}/${races[races.length - 1].round}`;
    if (races.length) await showRace(select.value); else $("status").textContent = "The lake holds no races yet.";
  } catch (err) { $("status").textContent = `Could not load the races: ${err.message}`; }
}

async function showRace(key) {
  const request = ++state.request;
  $("status").textContent = "Loading ...";
  history.replaceState(null, "", `?race=${key}`);
  try {
    const [race, laps] = await Promise.all([get(`/races/${key}`), get(`/races/${key}/laps`)]);
    if (request !== state.request) return;                            // a later race was picked: this answer is stale
    state.laps = laps;
    state.picked = new Map();
    race.classification.slice(0, 3).forEach((r) => pick(r.driver_code));   // the podium by default
    $("race-title").textContent = `${race.season} ${race.event_name || "round " + race.round}`;
    $("race-facts").textContent = [race.location, race.country, race.date, race.total_laps && `${race.total_laps} laps`]
      .filter(Boolean).join(" · ");
    drawTable(race);
    draw();
    $("race-view").hidden = false;
    $("status").textContent = "";
  } catch (err) {
    if (request !== state.request) return;
    $("race-view").hidden = true;                                     // never the previous race under this one's name
    $("status").textContent = `Could not load this race: ${err.message}`;
  }
}

function pick(driver) {
  if (state.picked.has(driver)) { state.picked.delete(driver); return; }
  const slot = M.freeSlot(new Set(state.picked.values()));
  if (slot !== null) state.picked.set(driver, slot);                  // four lines at most
}

function drawTable(race) {
  const strategy = new Map(race.strategies.map((s) => [s.driver_code, s.strategy]));
  const body = $("result").querySelector("tbody");
  body.replaceChildren();
  for (const r of race.classification) {
    const row = el("tr");
    row.append(el("td", r.position ?? "", "num"), el("td", r.driver_code), el("td", r.team ?? ""), el("td", r.grid ?? "", "num"),
               el("td", strategy.get(r.driver_code) ?? ""), el("td", r.result ?? ""), el("td", r.points ?? "", "num"));
    const cell = el("td", null, "swatch-cell");
    const button = el("button", "", "pick");
    button.dataset.driver = r.driver_code;
    button.addEventListener("click", () => { pick(r.driver_code); refreshButtons(); draw(); });
    cell.append(button);
    row.append(cell);
    body.append(row);
  }
  refreshButtons();
}

function refreshButtons() {
  const full = state.picked.size >= M.SLOT_COUNT;
  for (const button of document.querySelectorAll("button.pick")) {
    const driver = button.dataset.driver, slot = state.picked.get(driver), on = slot !== undefined;
    button.setAttribute("aria-pressed", String(on));
    button.setAttribute("aria-label", on ? `Hide ${driver} from the chart` : `Show ${driver} on the chart`);
    button.closest("tr").classList.toggle("picked", on);
    button.replaceChildren();
    if (on) button.append(dot(slot), " shown"); else button.append(full ? "4 already shown" : "show");
    button.disabled = !on && full;
  }
}

function draw() {
  const box = $("chart"), legend = $("legend"), table = $("lap-table"), withPit = $("with-pit").checked;
  box.replaceChildren(); legend.replaceChildren(); table.replaceChildren();
  const series = [...state.picked].map(([driver, slot]) => {
    const rows = state.laps.filter((l) => l.driver_code === driver);
    return { driver, slot, rows: new Map(rows.map((l) => [l.lap_number, l])),
             points: rows.filter((l) => (l.is_clean_lap && l.lap_time_sec != null) || (withPit && M.isPitLap(l)))
                         .map((l) => [l.lap_number, l.lap_time_sec, !l.is_clean_lap && M.isPitLap(l)]) };   // [lap, time, a pit lap]
  });
  const all = series.flatMap((s) => s.points);
  if (!all.length) { box.append(el("p", "No clean laps for the drivers picked.", "dim")); return; }
  for (const s of series) { const item = el("span"); item.append(dot(s.slot), s.driver); legend.append(item); }

  const W = 1000, H = 380, pad = { l: 72, r: 56, t: 12, b: 32 };
  const laps = all.map((p) => p[0]), times = all.filter((p) => !p[2]).map((p) => p[1]).sort((a, b) => a - b);
  const x0 = Math.min(...laps), x1 = Math.max(...laps);
  const [y0, y1] = M.yRange(times, all.filter((p) => p[2]).map((p) => p[1]));
  const X = (lap) => pad.l + (lap - x0) / Math.max(1, x1 - x0) * (W - pad.l - pad.r);
  const Y = (t) => pad.t + (Math.min(t, y1) - y0) / (y1 - y0) * (H - pad.t - pad.b);   // clipped laps on the bottom edge
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Lap times of ${series.map((s) => s.driver).join(", ")}; the same laps are in the table below the chart` });

  for (const t of M.ticks(y0, y1, M.timeStep(y1 - y0))) {
    chart.append(svg("line", { x1: pad.l, x2: W - pad.r, y1: Y(t), y2: Y(t), class: "grid" }));
    const label = svg("text", { x: pad.l - 8, y: Y(t) + 4, "text-anchor": "end", class: "axis-label" }); label.textContent = clock(t); chart.append(label);
  }
  for (const lap of M.ticks(x0, x1, x1 - x0 > 40 ? 10 : 5)) {
    const label = svg("text", { x: X(lap), y: H - 10, "text-anchor": "middle", class: "axis-label" }); label.textContent = `lap ${lap}`; chart.append(label);
  }
  const title = svg("text", { x: 12, y: pad.t + 4, class: "axis-label", transform: `rotate(-90 12 ${pad.t + 4})`, "text-anchor": "end" });
  title.textContent = "lap time (faster is higher)";
  chart.append(title);

  const ends = [];
  for (const s of series) {
    const runList = M.runs(s.points);
    for (const [a, b] of M.bridges(runList))                          // dashed across laps left out (pit stops ...)
      chart.append(svg("line", { x1: X(a[0]), y1: Y(a[1]), x2: X(b[0]), y2: Y(b[1]), class: "bridge", stroke: colour(s.slot) }));
    for (const run of runList) {
      if (run.length === 1) chart.append(svg("circle", { cx: X(run[0][0]), cy: Y(run[0][1]), r: 4, fill: colour(s.slot) }));
      else chart.append(svg("path", { d: run.map(([lap, t], i) => `${i ? "L" : "M"}${X(lap).toFixed(1)},${Y(t).toFixed(1)}`).join(" "),
                                      class: "line", stroke: colour(s.slot) }));
    }
    for (const [lap, t, pit] of s.points)                              // pit-stop laps marked, ringed by the surface
      if (pit) chart.append(svg("circle", { cx: X(lap), cy: Y(t), r: 4, fill: colour(s.slot), class: "pit-mark" }));
    const last = s.points[s.points.length - 1];
    if (last) ends.push({ driver: s.driver, x: X(last[0]) + 8, y: Y(last[1]) + 4 });
  }
  const spread = M.spreadLabels(ends.map((e) => e.y), pad.t + 10, H - pad.b - 4, 14);
  ends.forEach((e, i) => { const label = svg("text", { x: e.x, y: spread[i], class: "end-label" }); label.textContent = e.driver; chart.append(label); });

  const cross = svg("line", { y1: pad.t, y2: H - pad.b, class: "crosshair", visibility: "hidden" });
  chart.append(cross);
  const tip = el("div", null, "tooltip"); tip.hidden = true;
  const hit = svg("rect", { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" });
  hit.addEventListener("mousemove", (event) => {
    const r = chart.getBoundingClientRect(), b = box.getBoundingClientRect();
    const lap = M.lapAt(((event.clientX - r.left) * W / r.width - pad.l) / (W - pad.l - pad.r), x0, x1);
    cross.setAttribute("x1", X(lap)); cross.setAttribute("x2", X(lap)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", `Lap ${lap}`));
    for (const s of series) {
      const point = s.points.find((p) => p[0] === lap);
      const line = el("div");
      line.append(dot(s.slot), ` ${s.driver} ${point ? clock(point[1]) + (point[2] ? ` (${M.whyLeftOut(s.rows.get(lap))})` : "") : M.whyLeftOut(s.rows.get(lap))}`);
      tip.append(line);
    }
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX - b.left + 12, box.clientWidth - tip.offsetWidth - 4)}px`;
    tip.style.top = `${Math.min(event.clientY - b.top + 12, box.clientHeight - tip.offsetHeight - 4)}px`;
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; });
  chart.append(hit);
  box.append(chart, tip);
  const clipped = all.filter((p) => p[1] > y1).length;                // clean and pit laps alike
  if (clipped) box.append(el("p", `${clipped} slow ${clipped === 1 ? "lap" : "laps"} drawn at the bottom edge (beyond ${clock(y1)}).`, "dim"));

  // the same laps as a table: readable without a mouse or without colour
  const head = el("tr"); head.append(el("th", "Lap"), ...series.map((s) => el("th", s.driver)));
  const rows = el("tbody");
  for (let lap = x0; lap <= x1; lap++) {
    const row = el("tr"); row.append(el("td", lap, "num"));
    for (const s of series) { const p = s.points.find((q) => q[0] === lap); row.append(el("td", p ? clock(p[1]) + (p[2] ? " (pit)" : "") : M.whyLeftOut(s.rows.get(lap)), p ? "num" : "dim")); }
    rows.append(row);
  }
  const thead = el("thead"); thead.append(head);
  table.append(thead, rows);
}

start();
