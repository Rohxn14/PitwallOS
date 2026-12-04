// The chart's arithmetic, with no page and no drawing: colour slots, the time range, ticks, runs of laps, label
// spreading, the lap under the mouse. Loaded by the page before app.js (window.ChartMath) and tested with Node
// (tests/api/test_app.py: test_chart_math).
"use strict";
(function (root) {
  const SLOT_COUNT = 4;                       // four lines at most: the validated palette has four colours

  // The first colour no picked driver uses, or null when all four are taken. Others keep theirs.
  function freeSlot(used) {
    for (let slot = 0; slot < SLOT_COUNT; slot++) if (!used.has(slot)) return slot;
    return null;
  }

  // [low, high] of the time axis from clean lap times sorted fastest first: 0.3 s above the fastest lap, 0.5 s past
  // the 98th percentile, so one odd slow lap does not squeeze every race lap into a flat line (slower clean laps are
  // clipped). `pit` = pit-stop lap times on the chart: the axis always reaches the slowest of them, never clips one.
  function yRange(sorted, pit = []) {
    const low = Math.min(sorted.length ? sorted[0] : Infinity, ...pit) - 0.3;
    const high = Math.max(sorted.length ? sorted[Math.floor(0.98 * (sorted.length - 1))] : -Infinity, ...pit) + 0.5;
    return [low, high];
  }

  // A pit-stop lap the chart may draw: into or out of the pit lane, with a time, not lap 1.
  function isPitLap(lap) {
    return Boolean(lap && (lap.is_in_lap || lap.is_out_lap) && lap.lap_time_sec != null && lap.lap_number !== 1);
  }

  // Seconds between gridlines: about 4-12 lines whatever the range.
  function timeStep(range) { return range > 20 ? 5 : range > 6 ? 2 : range > 3 ? 1 : 0.5; }

  function ticks(low, high, step) {
    const out = [];
    for (let t = Math.ceil(low / step) * step; t <= high + 1e-9; t += step) out.push(Number(t.toFixed(3)));
    return out;
  }

  // Points [lap, time] cut into runs of consecutive laps: a line inside a run, a gap between runs (laps that were not
  // clean). A run of one lap is a dot: a path of one point draws nothing.
  function runs(points) {
    const out = [];
    for (const point of points) {
      const last = out[out.length - 1];
      if (last && point[0] === last[last.length - 1][0] + 1) last.push(point); else out.push([point]);
    }
    return out;
  }

  // The gaps between runs, as [last point before, first point after]: drawn dashed, so a line reads across a pit
  // stop without inventing the laps in between.
  function bridges(runList) {
    const out = [];
    for (let k = 1; k < runList.length; k++) out.push([runList[k - 1][runList[k - 1].length - 1], runList[k][0]]);
    return out;
  }

  // Why a lap is not on the chart, in plain words, from its Silver flags (track status codes: 4 safety car,
  // 5 red flag, 6 / 7 virtual safety car, 2 yellow).
  function whyLeftOut(lap) {
    if (!lap) return "no lap";
    if (lap.lap_time_sec == null) return "no lap time";
    if (lap.is_in_lap) return "pit in-lap";
    if (lap.is_out_lap) return "pit out-lap";
    if (lap.lap_number === 1) return "first lap";
    const status = String(lap.track_status ?? "");
    if (status.includes("5")) return "red flag";
    if (status.includes("4")) return "safety car";
    if (status.includes("6") || status.includes("7")) return "virtual safety car";
    if (status.includes("2")) return "yellow flag";
    return "not a clean lap";
  }

  // Label heights (same order as given) at least `gap` apart and inside [top, bottom]: pushed down first, then up
  // from the bottom edge, so none falls below the plot.
  function spreadLabels(ys, top, bottom, gap) {
    const order = ys.map((_, i) => i).sort((a, b) => ys[a] - ys[b]);
    const out = ys.slice();
    order.forEach((i, k) => { out[i] = Math.max(out[i], top, k ? out[order[k - 1]] + gap : top); });
    for (let k = order.length - 1; k >= 0; k--) {
      const i = order[k];
      out[i] = Math.min(out[i], k < order.length - 1 ? out[order[k + 1]] - gap : bottom);
    }
    return out;
  }

  // The lap under the mouse: `share` = 0 at the left edge of the plot, 1 at the right; always a lap on the axis.
  function lapAt(share, first, last) {
    return Math.min(last, Math.max(first, Math.round(first + share * (last - first))));
  }

  const api = { SLOT_COUNT, freeSlot, yRange, isPitLap, timeStep, ticks, runs, bridges, whyLeftOut, spreadLabels, lapAt };
  root.ChartMath = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
