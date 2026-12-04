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
  // clipped). `pit` = pit-stop lap times on the chart: the axis reaches them up to PIT_CAP x the fastest lap. A lap
  // through the pits under a red flag carries the whole stoppage (2,625 s: VER, Dutch GP 2023, lap 65) and would
  // squeeze the race into a line; those are clipped onto the bottom edge like any other slow lap.
  const PIT_CAP = 2;
  function yRange(sorted, pit = []) {
    const fastest = Math.min(sorted.length ? sorted[0] : Infinity, ...pit);
    const slowPit = Math.min(Math.max(-Infinity, ...pit), PIT_CAP * fastest);
    const high = Math.max(sorted.length ? sorted[Math.floor(0.98 * (sorted.length - 1))] : -Infinity, slowPit) + 0.5;
    return [fastest - 0.3, high];
  }

  // A pit-stop lap the chart may draw: into or out of the pit lane, with a time, not lap 1.
  function isPitLap(lap) {
    return Boolean(lap && (lap.is_in_lap || lap.is_out_lap) && lap.lap_time_sec != null && lap.lap_number !== 1);
  }

  // Seconds between gridlines: about 4-12 lines whatever the range.
  function timeStep(range) { return range > 100 ? 20 : range > 50 ? 10 : range > 20 ? 5 : range > 6 ? 2 : range > 3 ? 1 : 0.5; }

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
  // A lap both into and out of the pits went through the lane (a drive-through, or the red-flag hold). The pit reason
  // and the flag reason are both given: "pit out-lap, red flag".
  function whyLeftOut(lap) {
    if (!lap) return "no lap";
    if (lap.lap_time_sec == null) return "no lap time";
    const pit = lap.is_in_lap && lap.is_out_lap ? "through the pit lane" : lap.is_in_lap ? "pit in-lap" : lap.is_out_lap ? "pit out-lap" : null;
    const status = String(lap.track_status ?? "");
    const flag = status.includes("5") ? "red flag" : status.includes("4") ? "safety car"
      : status.includes("6") || status.includes("7") ? "virtual safety car" : status.includes("2") ? "yellow flag" : null;
    const reasons = [pit, lap.lap_number === 1 ? "first lap" : null, flag].filter(Boolean);
    return reasons.length ? reasons.join(", ") : "not a clean lap";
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

  const api = { SLOT_COUNT, PIT_CAP, freeSlot, yRange, isPitLap, timeStep, ticks, runs, bridges, whyLeftOut, spreadLabels, lapAt };
  root.ChartMath = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
