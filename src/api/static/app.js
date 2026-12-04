// PitwallOS page (Phase 6.2 piece 2): reads the API on the same address and draws one race.
// Every value from the data is written with textContent or as an SVG attribute, never as HTML.
"use strict";

const SLOTS = ["--series-1", "--series-2", "--series-3", "--series-4"];   // at most four lines: colour by driver
const SVG = "http://www.w3.org/2000/svg";
const state = { laps: [], picked: new Map() };                          // driver -> slot (kept while picked)

const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const svg = (tag, attrs) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
const colour = (slot) => getComputedStyle(document.documentElement).getPropertyValue(SLOTS[slot]).trim();
const clock = (sec) => `${Math.floor(sec / 60)}:${(sec % 60).toFixed(3).padStart(6, "0")}`;

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `${url}: ${response.status}`);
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
    const wanted = new URLSearchParams(location.search).get("race");
    if (wanted && races.some((r) => `${r.season}/${r.round}` === wanted)) select.value = wanted;
    else if (races.length) select.value = `${races[races.length - 1].season}/${races[races.length - 1].round}`;
    if (races.length) await showRace(select.value); else $("status").textContent = "The lake holds no races yet.";
  } catch (err) { $("status").textContent = `Could not load the races: ${err.message}`; }
}

async function showRace(key) {
  $("status").textContent = "Loading ...";
  history.replaceState(null, "", `?race=${key}`);
  try {
    const [race, laps] = await Promise.all([get(`/races/${key}`), get(`/races/${key}/laps`)]);
    state.laps = laps;
    state.picked = new Map();
    race.classification.slice(0, 3).forEach((r) => pick(r.driver_code));   // the podium by default
    $("race-title").textContent = `${race.season} ${race.event_name}`;
    $("race-facts").textContent = [race.location, race.country, race.date, race.total_laps && `${race.total_laps} laps`]
      .filter(Boolean).join(" · ");
    drawTable(race);
    draw();
    $("race-view").hidden = false;
    $("status").textContent = "";
  } catch (err) { $("status").textContent = `Could not load this race: ${err.message}`; }
}

function pick(driver) {
  if (state.picked.has(driver)) { state.picked.delete(driver); return; }
  if (state.picked.size >= SLOTS.length) return;                      // four lines at most
  const used = new Set(state.picked.values());
  state.picked.set(driver, [0, 1, 2, 3].find((s) => !used.has(s)));   // the first free colour: others keep theirs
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
  for (const button of document.querySelectorAll("button.pick")) {
    const slot = state.picked.get(button.dataset.driver);
    const on = slot !== undefined;
    button.setAttribute("aria-pressed", String(on));
    button.closest("tr").classList.toggle("picked", on);
    button.replaceChildren();
    if (on) { const dot = el("span", null, "dot"); dot.style.background = colour(slot); button.append(dot, " shown"); }
    else button.append(state.picked.size >= SLOTS.length ? "4 shown" : "show");
    button.disabled = !on && state.picked.size >= SLOTS.length;
  }
}

function draw() {
  const box = $("chart"), legend = $("legend");
  box.replaceChildren(); legend.replaceChildren();
  const series = [...state.picked].map(([driver, slot]) => ({
    driver, slot,
    points: state.laps.filter((l) => l.driver_code === driver && l.is_clean_lap && l.lap_time_sec != null)
                      .map((l) => [l.lap_number, l.lap_time_sec]),
  }));
  const all = series.flatMap((s) => s.points);
  if (!all.length) { box.append(el("p", "No clean laps for the drivers picked.", "dim")); return; }
  for (const s of series) { const item = el("span"); const dot = el("span", null, "dot"); dot.style.background = colour(s.slot); item.append(dot, s.driver); legend.append(item); }

  const W = 1000, H = 380, pad = { l: 72, r: 56, t: 12, b: 32 };
  const laps = all.map((p) => p[0]), times = all.map((p) => p[1]).sort((a, b) => a - b);
  const x0 = Math.min(...laps), x1 = Math.max(...laps);
  const y0 = times[0] - 0.3, y1 = times[Math.floor(0.98 * (times.length - 1))] + 0.5;   // the slowest 2 % clipped, said below
  const X = (lap) => pad.l + (lap - x0) / Math.max(1, x1 - x0) * (W - pad.l - pad.r);
  const Y = (t) => pad.t + (Math.min(t, y1) - y0) / (y1 - y0) * (H - pad.t - pad.b);
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Lap times of ${series.map((s) => s.driver).join(", ")}` });

  const step = (y1 - y0) > 6 ? 2 : (y1 - y0) > 3 ? 1 : 0.5;
  for (let t = Math.ceil(y0 / step) * step; t <= y1; t += step) {
    chart.append(svg("line", { x1: pad.l, x2: W - pad.r, y1: Y(t), y2: Y(t), class: "grid" }));
    const label = svg("text", { x: pad.l - 8, y: Y(t) + 4, "text-anchor": "end", class: "axis-label" }); label.textContent = clock(t); chart.append(label);
  }
  const lapStep = x1 - x0 > 40 ? 10 : 5;
  for (let lap = Math.ceil(x0 / lapStep) * lapStep; lap <= x1; lap += lapStep) {
    const label = svg("text", { x: X(lap), y: H - 10, "text-anchor": "middle", class: "axis-label" }); label.textContent = `lap ${lap}`; chart.append(label);
  }

  const ends = [];
  for (const s of series) {
    let d = "", previous = null;
    for (const [lap, t] of s.points) { d += `${previous !== null && lap === previous + 1 ? "L" : "M"}${X(lap).toFixed(1)},${Y(t).toFixed(1)} `; previous = lap; }
    chart.append(svg("path", { d, class: "line", stroke: colour(s.slot) }));         // a gap where laps were not clean
    const last = s.points[s.points.length - 1];
    if (last) ends.push({ driver: s.driver, x: X(last[0]) + 6, y: Y(last[1]) + 4 });
  }
  ends.sort((a, b) => a.y - b.y);                                                    // labels at least 14 px apart
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 14);
  for (const e of ends) { const label = svg("text", { x: e.x, y: e.y, class: "end-label" }); label.textContent = e.driver; chart.append(label); }
  const title = svg("text", { x: 12, y: pad.t + 4, class: "axis-label", transform: `rotate(-90 12 ${pad.t + 4})`, "text-anchor": "end" });
  title.textContent = "lap time (faster is higher)";
  chart.append(title);

  const cross = svg("line", { y1: pad.t, y2: H - pad.b, class: "crosshair", visibility: "hidden" });
  chart.append(cross);
  const tip = el("div", null, "tooltip"); tip.hidden = true;
  const hit = svg("rect", { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" });
  hit.addEventListener("mousemove", (event) => {
    const r = chart.getBoundingClientRect();
    const lap = Math.round(x0 + ((event.clientX - r.left) * W / r.width - pad.l) / (W - pad.l - pad.r) * (x1 - x0));
    cross.setAttribute("x1", X(lap)); cross.setAttribute("x2", X(lap)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", `Lap ${lap}`));
    for (const s of series) {
      const point = s.points.find((p) => p[0] === lap);
      const line = el("div"); const dot = el("span", null, "dot"); dot.style.background = colour(s.slot);
      line.append(dot, ` ${s.driver} ${point ? clock(point[1]) : "not a clean lap"}`); tip.append(line);
    }
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX - box.getBoundingClientRect().left + 12, box.clientWidth - 180)}px`;
    tip.style.top = `${event.clientY - box.getBoundingClientRect().top + 12}px`;
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; });
  chart.append(hit);
  box.append(chart, tip);
  const clipped = times.filter((t) => t > y1).length;
  if (clipped) box.append(el("p", `${clipped} slow laps drawn at the bottom edge (beyond ${clock(y1)}).`, "dim"));
}

start();
