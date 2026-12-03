"""
Racing situations from telemetry (Phase 5, step 5.5).

Piece 1, where following a car costs time. Phase 2 found that a car less than 1.5 s behind another on the road at the
start of a lap is about 0.33 s slower over the lap. Here the lap is split into its corner segments (step 5.2: each
segment runs from halfway after the previous corner to halfway after this one, and the segments add up to the lap):

- the laps are Phase 2's own (step 4's dirty_air_laps): pace laps (clean, not an outlier) that step 2.3 trusts for a
  tyre-wear line: slicks with a compound and a tyre age, not on a wet or drying track (the WHOLE slick stint goes if it
  rained or any car was on inters or wets during it), the driver's tyre record consistent. Step 2.3's "stint too short
  for a slope" is NOT applied: the line here has its own minimum (MIN_CLEAR_LAPS clear laps);
- a lap starting within 3 s of a car on ANOTHER lap (a backmarker ahead, or a leader lapping this car) is left out:
  the time lost there is blue flags and letting cars by, not dirty air (Phase 2's rule);
- for each car, stint and corner, a straight line of segment time against tyre age is fitted on CLEAR laps only (3 s
  or more behind on the road). The line absorbs tyre wear and fuel burn and keeps the car's own level in that corner;
- the cost of a FOLLOWING lap (under 1.5 s) in that corner is how far its segment time sits above the line;
- because the segments add up to the lap and the line is fitted the same way for every corner, the corners' costs add
  up to the lap's cost (the same arithmetic as step 5.4's tyre wear);
- corners are typed by their median speed on the race's clean laps: slow < 150 km/h, medium < 220, fast;
- a race where any car ran on inters or wets (step 2.3's mixed_conditions) is left out whole, as in Phase 2's season
  figures and step 5.4: the dry stints of a wet race still carry a drying track the line cannot follow.

Laps 1.5-3 s behind are neither following nor clear (Phase 2: they still lose 0.09-0.18 s a lap) and are left out.
Every left-out lap is counted, by reason (`ledger`).

THE RACE TRACE (pieces 2 and 3). Every car's telemetry is placed on the race's reference line (step 5.2's lap_on_line)
and laid end to end: race distance = (lap - 1) x line length + distance along the line. Two cars at the SAME race
distance are at the same place on the same lap, so the order in which they reach it IS the race order on the road
(a car being lapped is at a different race distance: lapping is not a pass). `crossing_times` gives the moment each car
reached each point; a point a car passed inside a telemetry hole (more than MAX_BRACKET_SEC between samples) is unknown.

Piece 2, DRS gain per zone (2023-2025: no DRS in 2026). The zones are found from the cars themselves: every run of
ticks with the flap open is a use of DRS; the zone is where those runs start and end (the median of each). Each car's
pass through a zone is timed from its start to its end, with its top speed. At the zone's start the gap to the car ahead
ON THE ROAD is measured there (not at the line):
- 'drs': under DRS_GAP_SEC (1 s) behind, flap open for most of the zone: DRS and the tow together;
- 'tow': under 1 s behind, flap shut (DRS not given: the first laps, or the gap at the detection point was over 1 s);
- 'clear': CLEAR_SEC (3 s) or more behind, flap shut.
The gain is measured against the car's own clear-air line in that stint and zone (as piece 1), so the tyres and the
fuel are taken out. DRS alone = the 'drs' gain minus the 'tow' gain at the same gaps (0-0.5 s and 0.5-1 s, weighted by
the DRS passes): the tow at 0.7 s is stronger than at 0.9 s, so both must be compared at the same distance.

Piece 3, overtakes and defending. A pass is a change in the order in which two cars reach the same race distance, with
the old order held for HOLD_M before it and the new one HOLD_M after it (two cars side by side swap back and forth by
centimetres: that is not a pass). Where: the first point of the new order, on the lap, in a corner's segment (step 5.2)
and in or just after a DRS zone (POST_ZONE_M: a move finished under braking). With DRS: the passing car's flap was
open in the DRS_LOOKBACK_M before the pass. A pass is left out if either car is on an in-lap or out-lap (a pit stop
swaps the order without a pass), the lap is neutralised (safety car, VSC, red flag), or the passed car never finished
the lap (it was stopping); passes on lap 1 are counted apart.
Defending: an ATTACK is a run of laps where a car starts the lap under ATTACK_SEC (1 s) behind the car ahead on the road
on the same lap, both on green racing laps (not pit laps, not lap 1). It ends PASSED if the attacker passes that car
during the run or on the lap after it, otherwise HELD; a run ended by either car pitting is counted apart (STOP).

    python -m src.telemetry.situations --season 2023 2024 2025 2026      # following_corners.csv, drs_zones.csv,
                                                                          # overtakes.csv, attacks.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.analytics import degradation as deg
from src.analytics import dirty_air as air
from src.analytics.laps import classify_laps
from src.pipeline import lake
from src.pipeline.feature_store import car_ahead_on_track
from src.telemetry import corner_features as cf
from src.telemetry import track_model as tm

FOLLOWING_SEC = air.FOLLOW_THRESHOLD_SEC   # 1.5 s, Phase 2's following rule: gap on the road at the lap's start
CLEAR_SEC = air.CLEAR_AIR_SEC              # 3.0 s, clear air: far enough that Phase 2 sees no cost
SLOW_KMH, FAST_KMH = 150.0, 220.0
MIN_CLEAR_LAPS = 3           # a line needs at least three clear laps in the stint
TYPES = ("slow", "medium", "fast")
REPORT = "following_corners"

FOLLOWING, CLEAR = "following", "clear"
BETWEEN = f"between {FOLLOWING_SEC:g} and {CLEAR_SEC:g} s behind"
STEP3_REASONS = tuple(r for r in deg.LEDGER_ORDER if r != deg.EXCLUDED_SHORT_STINT)   # the lap itself is not usable
# step 2.3's reasons (except the short stint), then step 4's, then this step's own
LEDGER_ORDER = STEP3_REASONS + air.AIR_LEDGER_ORDER + (BETWEEN,)


def corner_type(speed_kmh: float) -> str:
    if speed_kmh < SLOW_KMH:
        return "slow"
    return "medium" if speed_kmh < FAST_KMH else "fast"


def traffic(classified: pd.DataFrame) -> pd.DataFrame:
    """
    The race's pace laps (classify_laps' output) with stint (Phase 2's: driver | tyre run | compound), tyre_age and
    `traffic`: 'following', 'clear', or the first reason the lap is left out (LEDGER_ORDER). Pure.
    """
    a = air.dirty_air_laps(classified)
    status = a["deg_status"].astype("object").copy()
    status[status == deg.EXCLUDED_SHORT_STINT] = deg.USED          # this step's line has its own minimum
    gap = a["gap_start_sec"]
    near = gap < CLEAR_SEC
    checks = [
        (gap.isna(), air.EXCLUDED_NO_GAP),
        (near & (a["car_ahead_laps_up"] < 0), air.EXCLUDED_BACKMARKER),
        (near & (a["car_ahead_laps_up"] > 0), air.EXCLUDED_BEING_LAPPED),
        (gap < FOLLOWING_SEC, FOLLOWING),
        (gap >= CLEAR_SEC, CLEAR),
    ]
    for mask, label in checks:
        status[(status == deg.USED) & mask.to_numpy()] = label
    status[status == deg.USED] = BETWEEN
    out = a[["driver_code", "lap_number", "stint", "age"]].rename(columns={"age": "tyre_age"})
    out["lap_number"] = out["lap_number"].astype("int64")
    return out.assign(traffic=status.to_numpy())


def ledger(laps: pd.DataFrame) -> pd.DataFrame:
    """Pace laps -> following and clear laps, one row per reason (listed even at 0)."""
    counts = laps["traffic"].value_counts()
    rows = [{"reason": "pace laps", "laps": int(len(laps))}]
    rows += [{"reason": r, "laps": int(counts.get(r, 0))} for r in LEDGER_ORDER]
    rows += [{"reason": f"used: {r}", "laps": int(counts.get(r, 0))} for r in (FOLLOWING, CLEAR)]
    return pd.DataFrame(rows, columns=["reason", "laps"])


def segments(laps: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """
    The complete corner segments (step 5.2's corner_features) of the following and clear laps (`traffic`), with the
    corner type. A lap counts only if every corner of it is complete, so the corners add up to the lap. Pure.
    """
    used = laps[laps["traffic"].isin([FOLLOWING, CLEAR])]
    features = features[features["is_complete"].astype(bool)]
    seg = features.merge(used, on=["driver_code", "lap_number"], how="inner")
    if seg.empty:
        return seg
    speed = seg.groupby("corner_order")["corner_speed_kmh"].median()
    seg["corner_type"] = seg["corner_order"].map(speed.map(corner_type))
    corners = seg.groupby(["driver_code", "lap_number"])["corner_order"].transform("size")
    return seg[corners == seg["corner_order"].nunique()]


def race_segments(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
    """(segments of one race, its ledger, mixed conditions), from Silver laps and Gold corner features."""
    classified = classify_laps(lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root)))
    laps = traffic(classified)
    features = lake.read_table(lake.table_path(lake.GOLD, cf.CORNER_TABLE, year, round_number, "R", root))
    return (segments(laps, features).assign(season=year, round=round_number), ledger(laps),
            deg.mixed_conditions(classified))


def following_cost(seg: pd.DataFrame) -> pd.DataFrame:
    """Per following segment: seconds above the car's own clear-air line in that stint and corner (NaN if no line)."""
    out = []
    for _, g in seg.groupby(["driver_code", "stint", "corner_order"], sort=False):
        g = g[np.isfinite(g["tyre_age"].to_numpy(float))]        # a lap without an age has no place on the line
        clear, follow = g[g["traffic"] == CLEAR], g[g["traffic"] == FOLLOWING]
        if follow.empty:
            continue
        if len(clear) < MIN_CLEAR_LAPS:
            out.append(follow.assign(cost_sec=np.nan))
            continue
        age, t = clear["tyre_age"].to_numpy(float), clear["segment_time_sec"].to_numpy(float)
        if np.ptp(age) > 0:
            slope, intercept = np.polyfit(age, t, 1)
        else:
            slope, intercept = 0.0, float(t.mean())
        out.append(follow.assign(cost_sec=follow["segment_time_sec"] - (intercept + slope * follow["tyre_age"])))
    if not out:
        return seg.iloc[0:0].assign(cost_sec=pd.Series(dtype=float))
    cost = pd.concat(out, ignore_index=True)
    # a lap's cost is the sum of its corners: keep only laps where every corner has a line
    corners = seg["corner_order"].nunique()
    per_lap = cost.groupby(["driver_code", "lap_number"])["cost_sec"]
    known = per_lap.transform(lambda c: c.notna().all()) & (per_lap.transform("size") == corners)
    return cost[known]


def by_type(cost: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """Per corner type: mean cost per following lap, its share of the lap's cost, and the type's share of lap time."""
    laps = cost.groupby(["driver_code", "lap_number"]).ngroups
    if laps == 0:
        return pd.DataFrame()
    rows = []
    total = cost["cost_sec"].sum() / laps
    clear = seg[seg["traffic"] == CLEAR]
    for kind in TYPES:
        c = cost[cost["corner_type"] == kind]
        per_lap = c["cost_sec"].sum() / laps
        rows.append({"corner_type": kind, "corners": c["corner_order"].nunique(), "following_laps": laps,
                     "cost_per_lap_sec": per_lap, "share_of_cost": per_lap / total if total else np.nan,
                     "share_of_time": clear.loc[clear["corner_type"] == kind, "segment_time_sec"].sum()
                     / clear["segment_time_sec"].sum(),
                     "lap_cost_sec": total})
    return pd.DataFrame(rows)


# --- the race trace (pieces 2 and 3) -------------------------------------------------------------------------------

GRID_M = 25.0                # piece 3 compares the cars every 25 m of race distance
MAX_BRACKET_SEC = 1.0        # a point between two samples further apart than this (a telemetry hole) has no time
PIT_SPEED_KMH = 100.0        # slower than this where a DRS zone starts: in the pit lane, not a car on the road
TRACE_COLUMNS = ["driver_code", "lap_number", "session_time_sec", "x", "y", "speed_kmh", "lap_distance_m",
                 "drs_open", "is_data_gap"]


@dataclass
class Trace:
    """One car through the race, per telemetry sample: race distance (m, never going backwards), session time (s),
    speed (km/h), DRS flap open."""
    race_m: np.ndarray
    time: np.ndarray
    speed: np.ndarray
    drs: np.ndarray
    dropped_laps: int = 0     # laps left out because they do not measure a lap (off_length)


def off_length(own_m: float, line_m: float, length: float) -> bool:
    """A lap that does not measure one lap: its own distance (speed added up) or its distance along the line more than
    step 5.1's LENGTH_TOLERANCE (2 %) off the line's length. Bahrain 2025: from lap 45 Russell's speed sensor read low
    (own distance 4,043-4,549 m of 5,356) and his place on the line swung by 2 km a lap: 310 'passes'."""
    tol = tm.LENGTH_TOLERANCE * length
    return abs(own_m - length) > tol or abs(line_m - length) > tol


def car_trace(telemetry: pd.DataFrame, line: pd.DataFrame, length: float) -> Trace:
    """One car's Silver telemetry laid end to end on the reference line. Samples in a hole are dropped, so the points
    between the samples around a hole have no crossing time; a lap the car has no positions for is skipped whole, and
    so is a lap that does not measure a lap (off_length; not checked on the first lap, which starts on the grid, nor
    the last, which may end where the car stopped)."""
    parts, dropped = [], 0
    numbers = sorted(telemetry["lap_number"].unique())
    for lap_number, lap in telemetry.groupby("lap_number", sort=True):
        if len(lap) < 10 * cf.MIN_TICKS or lap["x"].isna().all() or not lap["lap_distance_m"].max() > 0:
            continue
        lap = lap.sort_values("session_time_sec")
        hole = (lap["is_data_gap"].astype(bool) | lap["x"].isna() | lap["speed_kmh"].isna()).to_numpy()
        lap = lap.assign(x=lap["x"].interpolate(limit_direction="both"), y=lap["y"].interpolate(limit_direction="both"))
        on_line = cf.lap_on_line(line, lap, length)
        if lap_number not in (numbers[0], numbers[-1]) and off_length(float(lap["lap_distance_m"].max()),
                                                                      float(on_line[-1] - on_line[0]), length):
            dropped += 1
            continue
        d = on_line + (int(lap_number) - 1) * length
        keep = ~hole
        parts.append((d[keep], lap["session_time_sec"].to_numpy(float)[keep], lap["speed_kmh"].to_numpy(float)[keep],
                      lap["drs_open"].fillna(False).to_numpy(bool)[keep]))
    if not parts:
        return Trace(*(np.array([], dtype=float) for _ in range(3)), np.array([], dtype=bool), dropped)
    race_m, time, speed, drs = (np.concatenate(p) for p in zip(*parts))
    order = np.argsort(time, kind="stable")
    return Trace(np.maximum.accumulate(race_m[order]), time[order], speed[order], drs[order], dropped)


def crossing_times(trace: Trace, points: np.ndarray) -> np.ndarray:
    """When the car reached each race distance in `points` (linear between samples); NaN outside its trace or where
    the two samples around the point are more than MAX_BRACKET_SEC apart."""
    points = np.asarray(points, dtype=float)
    out = np.full(len(points), np.nan)
    if len(trace.race_m) < 2:
        return out
    ok = (points >= trace.race_m[0]) & (points <= trace.race_m[-1])        # a point ON the first sample counts
    hi = np.clip(np.searchsorted(trace.race_m, points[ok], side="left"), 1, len(trace.race_m) - 1)
    lo = hi - 1
    span = trace.time[hi] - trace.time[lo]
    dm = trace.race_m[hi] - trace.race_m[lo]
    frac = np.where(dm > 0, (points[ok] - trace.race_m[lo]) / np.where(dm > 0, dm, 1.0), 0.0)
    out[np.flatnonzero(ok)] = np.where(span <= MAX_BRACKET_SEC, trace.time[lo] + frac * span, np.nan)
    return out


def speed_at(trace: Trace, points: np.ndarray) -> np.ndarray:
    if len(trace.race_m) < 2:
        return np.full(len(points), np.nan)
    return np.interp(points, trace.race_m, trace.speed, left=np.nan, right=np.nan)


def race_traces(telemetry: pd.DataFrame, line: pd.DataFrame, length: float) -> Dict[str, Trace]:
    traces = {str(d): car_trace(g, line, length) for d, g in telemetry.groupby("driver_code", sort=True)}
    return {d: t for d, t in traces.items() if len(t.race_m) >= 2}


# --- piece 2: DRS gain per zone ------------------------------------------------------------------------------------

DRS_GAP_SEC = 1.0            # DRS is given to a car under 1 s behind at the detection point
ZONE_MIN_USES = 20           # a zone is where at least this many uses of DRS start
ZONE_JOIN_M = 200.0          # uses starting closer than this to each other (along the lap) are the same zone
MIN_OPEN_TICKS = 3           # a use of DRS: the flap open for 3 samples (0.3 s) or more ...
MIN_USE_M = 50.0             # ... over 50 m or more (Miami 2025: 330 'uses' 0 m long where positions stood still)
OPEN_SHARE = 0.5             # 'drs': the flap open on at least half of the zone's samples
GAP_BINS = ((0.0, 0.5), (0.5, DRS_GAP_SEC))
DRS, TOW = "drs", "tow"


def drs_uses(trace: Trace, length: float) -> pd.DataFrame:
    """Each run of samples with the flap open: where it opened and closed, on the lap (m from the line)."""
    open_ = trace.drs.astype(int)
    edges = np.diff(np.concatenate([[0], open_, [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    long = (ends - starts + 1 >= MIN_OPEN_TICKS) & (trace.race_m[ends] - trace.race_m[starts] >= MIN_USE_M)
    return pd.DataFrame({"start_m": trace.race_m[starts[long]] % length, "end_m": trace.race_m[ends[long]] % length})


def _wrap(values: np.ndarray, ref: float, length: float) -> np.ndarray:
    """Values on the loop, moved by whole laps to within half a lap of ref."""
    return ref + (np.asarray(values, dtype=float) - ref + length / 2) % length - length / 2


def find_zones(uses: pd.DataFrame, length: float, min_uses: int = ZONE_MIN_USES) -> pd.DataFrame:
    """The DRS zones: uses whose starts lie within ZONE_JOIN_M of the next one (round the loop) form a group; a group
    of min_uses or more is a zone, from the median start to the median start + the median length (it may cross the
    line). Numbered from the line, in driving order."""
    cols = ["zone", "start_m", "length_m", "uses"]
    if len(uses) < min_uses:
        return pd.DataFrame(columns=cols)
    order = np.argsort(uses["start_m"].to_numpy())
    starts, ends = uses["start_m"].to_numpy()[order], uses["end_m"].to_numpy()[order]
    gaps = np.diff(np.concatenate([starts, [starts[0] + length]]))      # the last gap wraps round the line
    if not (gaps > ZONE_JOIN_M).any():
        return pd.DataFrame(columns=cols)
    first = (int(np.argmax(gaps > ZONE_JOIN_M)) + 1) % len(starts)     # begin just after a big gap
    starts, ends, gaps = np.roll(starts, -first), np.roll(ends, -first), np.roll(gaps, -first)
    group = np.concatenate([[0], np.cumsum(gaps[:-1] > ZONE_JOIN_M)])
    rows = []
    for g in np.unique(group):
        s, e = starts[group == g], ends[group == g]
        if len(s) < min_uses:
            continue
        start = float(np.median(_wrap(s, s[0], length))) % length
        rows.append({"start_m": start, "length_m": float(np.median((e - _wrap(s, s[0], length)) % length)),
                     "uses": int(len(s))})
    zones = pd.DataFrame(rows, columns=cols[1:]).sort_values("start_m").reset_index(drop=True)
    return zones.assign(zone=np.arange(1, len(zones) + 1))[cols]


def zone_passes(traces: Dict[str, Trace], zones: pd.DataFrame, length: float, laps: int) -> pd.DataFrame:
    """Every car through every zone on every lap (the lap the zone starts on): entry time, time through, top speed,
    share of samples with the flap open, and the gap to the car ahead ON THE ROAD at the zone's start (and that car's
    laps up: 0 same lap, negative a backmarker, positive a car lapping this one)."""
    rows = []
    for _, z in zones.iterrows():
        starts = (np.arange(1, laps + 1) - 1) * length + z["start_m"]
        ends = starts + z["length_m"]
        for driver, tr in traces.items():
            t0, t1, v0 = crossing_times(tr, starts), crossing_times(tr, ends), speed_at(tr, starts)
            i0, i1 = np.searchsorted(tr.race_m, starts), np.searchsorted(tr.race_m, ends)
            for k in np.flatnonzero(np.isfinite(t0) & np.isfinite(t1) & (i1 - i0 >= cf.MIN_TICKS)):
                rows.append({"driver_code": driver, "zone": int(z["zone"]), "lap_number": int(k + 1),
                             "entry_sec": t0[k], "zone_time_sec": t1[k] - t0[k], "entry_speed_kmh": v0[k],
                             "top_speed_kmh": float(tr.speed[i0[k]:i1[k]].max()),
                             "open_share": float(tr.drs[i0[k]:i1[k]].mean())})
    p = pd.DataFrame(rows, columns=["driver_code", "zone", "lap_number", "entry_sec", "zone_time_sec",
                                    "entry_speed_kmh", "top_speed_kmh", "open_share"])
    if p.empty:
        return p.assign(gap_sec=pd.Series(dtype=float), car_ahead_laps_up=pd.Series(dtype=float))
    gaps = []
    for _, g in p.groupby("zone", sort=False):
        frame = g.rename(columns={"entry_sec": "lap_end_sec"}).assign(is_in_lap=g["entry_speed_kmh"] < PIT_SPEED_KMH)
        ahead = car_ahead_on_track(frame)
        gaps.append(pd.DataFrame({"gap_sec": ahead["gap_sec"], "car_ahead_laps_up": ahead["car_ahead_lap"] - g["lap_number"]},
                                 index=g.index))
    return p.join(pd.concat(gaps))


def zone_traffic(passes: pd.DataFrame, laps: pd.DataFrame, zones: pd.DataFrame, length: float) -> pd.DataFrame:
    """Each zone pass with `kind`: 'drs', 'tow', 'clear', or None (left out), stint and tyre age. Only laps piece 1
    would use (dry pace laps step 2.3 trusts; the lap-start gap does not matter here) and, for a zone that crosses
    the line, the next lap too."""
    racing = laps[~laps["traffic"].isin(STEP3_REASONS)]
    ok = set(zip(racing["driver_code"], racing["lap_number"]))
    p = passes.merge(laps[["driver_code", "lap_number", "stint", "tyre_age"]], on=["driver_code", "lap_number"], how="inner")
    wraps = p["zone"].map(zones.set_index("zone").eval("start_m + length_m > @length", local_dict={"length": length}))
    usable = np.array([(d, n) in ok and (not w or (d, n + 1) in ok)
                       for d, n, w in zip(p["driver_code"], p["lap_number"], wraps)], dtype=bool)
    gap, other_lap = p["gap_sec"], p["car_ahead_laps_up"].fillna(0) != 0
    kind = np.full(len(p), None, dtype=object)
    near = (gap < DRS_GAP_SEC) & ~other_lap
    kind[near & (p["open_share"] >= OPEN_SHARE)] = DRS
    kind[near & (p["open_share"] == 0)] = TOW
    kind[(gap >= CLEAR_SEC) & (p["open_share"] == 0)] = CLEAR       # (a car on another lap within 3 s: neither)
    kind[~usable] = None
    return p.assign(kind=kind)


def _against_clear_line(g: pd.DataFrame, column: str) -> np.ndarray:
    """g's `column` minus the line fitted on its clear rows against tyre age (NaN without MIN_CLEAR_LAPS clear rows)."""
    clear = g[g["kind"] == CLEAR]
    age, y = clear["tyre_age"].to_numpy(float), clear[column].to_numpy(float)
    keep = np.isfinite(age) & np.isfinite(y)
    if keep.sum() < MIN_CLEAR_LAPS:
        return np.full(len(g), np.nan)
    if np.ptp(age[keep]) > 0:
        slope, intercept = np.polyfit(age[keep], y[keep], 1)
    else:
        slope, intercept = 0.0, float(y[keep].mean())
    return g[column].to_numpy(float) - (intercept + slope * g["tyre_age"].to_numpy(float))


def zone_gains(kinds: pd.DataFrame) -> pd.DataFrame:
    """The 'drs' and 'tow' passes with gain_sec (time saved against the car's clear-air line in that stint and zone:
    positive = faster) and speed_gain_kmh (top speed above the line)."""
    out = []
    for _, g in kinds[kinds["kind"].notna()].groupby(["driver_code", "stint", "zone"], sort=False):
        if not g["kind"].isin([DRS, TOW]).any():
            continue
        g = g.assign(gain_sec=-_against_clear_line(g, "zone_time_sec"),
                     speed_gain_kmh=_against_clear_line(g, "top_speed_kmh"))
        out.append(g[g["kind"].isin([DRS, TOW]) & g["gain_sec"].notna()])
    cols = list(kinds.columns) + ["gain_sec", "speed_gain_kmh"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def drs_alone(gains: pd.DataFrame) -> float:
    """DRS minus the tow at the same gap: per gap bin with both kinds, mean 'drs' gain minus mean 'tow' gain,
    weighted by the bin's 'drs' passes. NaN if no bin has both."""
    diffs, weights = [], []
    for lo, hi in GAP_BINS:
        b = gains[(gains["gap_sec"] >= lo) & (gains["gap_sec"] < hi)]
        d, t = b.loc[b["kind"] == DRS, "gain_sec"], b.loc[b["kind"] == TOW, "gain_sec"]
        if len(d) and len(t):
            diffs.append(d.mean() - t.mean())
            weights.append(len(d))
    return float(np.average(diffs, weights=weights)) if diffs else np.nan


def zone_table(zones: pd.DataFrame, kinds: pd.DataFrame, gains: pd.DataFrame) -> pd.DataFrame:
    """Per zone: where, how long, and the gains (mean over passes; DRS alone matched by gap)."""
    rows = []
    for _, z in zones.iterrows():
        k, g = kinds[kinds["zone"] == z["zone"]], gains[gains["zone"] == z["zone"]]
        d, t = g[g["kind"] == DRS], g[g["kind"] == TOW]
        rows.append({"zone": int(z["zone"]), "start_m": z["start_m"], "length_m": z["length_m"], "uses": int(z["uses"]),
                     "clear": int((k["kind"] == CLEAR).sum()), "drs": int(len(d)), "tow": int(len(t)),
                     "drs_gain_sec": d["gain_sec"].mean(), "drs_speed_kmh": d["speed_gain_kmh"].mean(),
                     "tow_gain_sec": t["gain_sec"].mean(), "tow_speed_kmh": t["speed_gain_kmh"].mean(),
                     "drs_alone_sec": drs_alone(g)})
    return pd.DataFrame(rows)


# --- piece 3: overtakes and defending ------------------------------------------------------------------------------

HOLD_M = 400.0               # an order counts once it has held this far (side by side, cars swap by centimetres)
LOCATE_M = 300.0             # a pass seen across more than this (a hole) has no place on the lap
POST_ZONE_M = 300.0          # a pass up to this far after a DRS zone's end is 'in the zone' (done under braking)
DRS_LOOKBACK_M = 300.0       # 'with DRS': the passing car's flap open in this stretch before the pass
ATTACK_SEC = 1.0             # an attack: the lap starts under 1 s behind the car ahead on the road, same lap
NEUTRAL = set("4567")        # safety car, red flag, VSC: no racing
RACING, LAP1, PIT, NEUTRALISED, STOPPING, UNKNOWN_LAP = (
    "racing", "lap 1", "pit stop", "neutralised", "passed car stopping", "lap not timed")
PASSED, HELD, STOP = "passed", "held", "ended by a pit stop"


def crossing_matrix(traces: Dict[str, Trace], length: float, laps: int) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """(drivers, points every GRID_M of race distance, time each driver reached each point: NaN unknown)."""
    drivers = sorted(traces)
    points = np.arange(0.0, laps * length, GRID_M)
    return drivers, points, np.vstack([crossing_times(traces[d], points) for d in drivers]) if drivers else np.empty((0, len(points)))


def order_changes(a: np.ndarray, b: np.ndarray, hold: int) -> List[Tuple[int, int, int]]:
    """Where the order of two cars changes for good: (index of the first point of the new order, index of the last
    point of the old one, +1 if `a` is ahead after, -1 if `b` is). An order counts only after `hold` points in a row
    (points where either time is unknown are skipped); a shorter run is noise and is ignored."""
    diff = a - b
    idx = np.flatnonzero(np.isfinite(diff) & (diff != 0))
    if len(idx) < 2 * hold:
        return []
    sign = np.sign(diff[idx]).astype(int)
    change = np.flatnonzero(np.diff(sign) != 0) + 1
    starts, ends = np.concatenate([[0], change]), np.concatenate([change, [len(sign)]])
    long = [(s, e) for s, e in zip(starts, ends) if e - s >= hold]
    out = []
    for (s0, e0), (s1, e1) in zip(long[:-1], long[1:]):
        if sign[s1] != sign[s0]:
            out.append((int(idx[s1]), int(idx[e0 - 1]), -int(sign[s1])))   # diff < 0: a reached the point first
    return out


def find_passes(drivers: List[str], points: np.ndarray, times: np.ndarray, hold_m: float = HOLD_M) -> pd.DataFrame:
    """Every lasting change of order between two cars: passer, passed, race distance of the pass (first point of the
    new order) and of the last point of the old order, and the passer's time there."""
    hold = max(1, int(round(hold_m / GRID_M)))
    rows = []
    for i in range(len(drivers)):
        for j in range(i + 1, len(drivers)):
            for new, old, a_ahead in order_changes(times[i], times[j], hold):
                passer, passed = (i, j) if a_ahead > 0 else (j, i)
                rows.append({"passer": drivers[passer], "passed": drivers[passed], "at_m": points[new],
                             "old_order_m": points[old], "time_sec": times[passer, new]})
    return pd.DataFrame(rows, columns=["passer", "passed", "at_m", "old_order_m", "time_sec"])


def describe_passes(passes: pd.DataFrame, laps: pd.DataFrame, traces: Dict[str, Trace], zones: pd.DataFrame,
                    corners: pd.DataFrame, length: float) -> pd.DataFrame:
    """Each pass with its lap, status (RACING or why it is not a racing pass), place on the lap (null if seen across
    a hole), the corner whose segment it is in, in a DRS zone or not, and the passing car's DRS."""
    cols = ["passer", "passed", "lap_number", "status", "lap_m", "corner", "in_drs_zone", "with_drs", "time_sec"]
    if passes.empty:
        return pd.DataFrame(columns=cols)
    info = laps.set_index(["driver_code", "lap_number"])
    edges = cf.segment_edges(corners["distance_m"], length)
    rows = []
    for p in passes.itertuples():
        lap = int(p.at_m // length) + 1
        lap_old = int(p.old_order_m // length) + 1
        keys = [(c, n) for c in (p.passer, p.passed) for n in {lap, lap_old}]
        if not all(k in info.index for k in keys):
            status = UNKNOWN_LAP
        else:
            rows_ = info.loc[keys]
            if (rows_["is_in_lap"].astype(bool) | rows_["is_out_lap"].astype(bool)).any():
                status = PIT
            elif any(set(str(s)) & NEUTRAL for s in rows_["track_status"]):
                status = NEUTRALISED
            elif pd.isna(info.loc[(p.passed, lap), "lap_time_sec"]):
                status = STOPPING
            else:
                status = LAP1 if lap == 1 else RACING
        located = p.at_m - p.old_order_m <= LOCATE_M
        lap_m = p.at_m - (lap - 1) * length
        segment = int(np.clip(np.searchsorted(edges, lap_m, side="right") - 1, 0, len(corners) - 1))
        in_zone = bool(len(zones)) and bool((((lap_m - zones["start_m"]) % length) <= zones["length_m"] + POST_ZONE_M).any())
        tr = traces[p.passer]
        before = (tr.race_m >= p.at_m - DRS_LOOKBACK_M) & (tr.race_m <= p.at_m)
        rows.append({"passer": p.passer, "passed": p.passed, "lap_number": lap, "status": status,
                     "lap_m": lap_m if located else np.nan,
                     "corner": str(corners["label"].iloc[segment]) if located else None,
                     "in_drs_zone": in_zone if located else None,
                     "with_drs": bool(tr.drs[before].any()) if before.any() else None, "time_sec": p.time_sec})
    return pd.DataFrame(rows, columns=cols)


def attacks(classified: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    """Runs of laps where a car starts the lap under ATTACK_SEC behind the car ahead on the road, on the same lap,
    both on racing laps (green, not a pit lap, not lap 1); each with its outcome: PASSED (a racing pass of that car
    during the run or on the lap after), STOP (either car's next lap is a pit lap), else HELD."""
    cols = ["attacker", "defender", "first_lap", "last_lap", "laps", "outcome", "tyre_age_gap"]
    start = air.start_of_lap(classified)
    laps = classified.join(start)
    racing = ~(laps["is_in_lap"].astype(bool) | laps["is_out_lap"].astype(bool) | (laps["lap_number"] <= 1)
               | laps["track_status"].astype(str).map(lambda s: bool(set(s) & NEUTRAL)))
    status = dict(zip(zip(laps["driver_code"], laps["lap_number"]), racing))
    pit = dict(zip(zip(laps["driver_code"], laps["lap_number"]), laps["is_pit_lap"].astype(bool)))
    age = dict(zip(zip(laps["driver_code"], laps["lap_number"]), laps["tyre_life"].astype("float64")))
    a = laps[racing & (laps["gap_start_sec"] < ATTACK_SEC) & (laps["car_ahead_laps_up"] == 0)]
    a = a[[status.get((d, n), False) for d, n in zip(a["car_ahead"], a["lap_number"])]]
    rows = []
    won = passes[passes["status"] == RACING] if len(passes) else passes
    for (attacker, defender), g in a.groupby(["driver_code", "car_ahead"], sort=False):
        n = g["lap_number"].astype(int).sort_values().to_numpy()
        for run in np.split(n, np.flatnonzero(np.diff(n) != 1) + 1):
            first, last = int(run[0]), int(run[-1])
            hit = won[(won["passer"] == attacker) & (won["passed"] == defender)
                      & won["lap_number"].between(first, last + 1)] if len(won) else won
            if len(hit):
                outcome = PASSED
            elif pit.get((attacker, last + 1), False) or pit.get((defender, last + 1), False):
                outcome = STOP
            else:
                outcome = HELD
            rows.append({"attacker": attacker, "defender": defender, "first_lap": first, "last_lap": last,
                         "laps": last - first + 1, "outcome": outcome,
                         "tyre_age_gap": age.get((attacker, first), np.nan) - age.get((defender, first), np.nan)})
    return pd.DataFrame(rows, columns=cols)


# --- one race, pieces 2 and 3 ---------------------------------------------------------------------------------------

def race_situations(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> Dict[str, pd.DataFrame]:
    """Pieces 2 and 3 for one race: 'zones' (per zone: DRS gains), 'gains' (each 'drs' / 'tow' zone pass), 'passes',
    'attacks', and 'cars' (how many cars have a trace, of how many in the race)."""
    silver = lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))
    classified = classify_laps(silver)
    line = lake.read_table(lake.table_path(lake.GOLD, tm.LINE_TABLE, year, round_number, "R", root))
    corners = cf.corner_list(lake.read_table(lake.table_path(lake.GOLD, tm.CORNERS_TABLE, year, round_number, "R", root)))
    length = tm.lap_length(line)
    telemetry = lake.read_table(lake.table_path(lake.SILVER, "telemetry", year, round_number, "R", root),
                                columns=TRACE_COLUMNS)
    traces = race_traces(telemetry, line, length)
    n_laps = int(silver["lap_number"].max())

    uses = pd.concat([drs_uses(t, length) for t in traces.values()], ignore_index=True) if traces else pd.DataFrame()
    zones = find_zones(uses, length) if len(uses) else find_zones(pd.DataFrame(columns=["start_m", "end_m"]), length)
    kinds = zone_traffic(zone_passes(traces, zones, length, n_laps), traffic(classified), zones, length)
    gains = zone_gains(kinds)

    drivers, points, times = crossing_matrix(traces, length, n_laps)
    passes = describe_passes(find_passes(drivers, points, times), silver, traces, zones, corners, length)
    tag = {"season": year, "round": round_number}
    return {"zones": zone_table(zones, kinds, gains).assign(**tag), "gains": gains.assign(**tag),
            "passes": passes.assign(**tag), "attacks": attacks(classified, passes).assign(**tag),
            "cars": pd.DataFrame([{**tag, "with_trace": len(traces), "in_race": silver["driver_code"].nunique(),
                                   "laps_dropped": sum(t.dropped_laps for t in traces.values())}])}


def season(seasons: Sequence[int], root: lake.PathLike = lake.DEFAULT_LAKE_ROOT
           ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """(per race and corner type: the report; the ledger summed over the races used; races left out with why)."""
    rows, ledgers, skipped = [], [], []
    for year, round_number in lake.list_races(lake.GOLD, cf.CORNER_TABLE, root):
        if year not in seasons:
            continue
        try:
            seg, race_ledger, mixed = race_segments(year, round_number, root)
        except Exception as err:                     # one broken race must not cost the others
            skipped.append(f"{year} round {round_number}: {type(err).__name__}: {str(err)[:120]}")
            continue
        if mixed:
            skipped.append(f"{year} round {round_number}: mixed conditions (a car on inters or wets)")
            continue
        ledgers.append(race_ledger)
        table = by_type(following_cost(seg), seg) if not seg.empty else pd.DataFrame()
        if table.empty:
            skipped.append(f"{year} round {round_number}: no following lap with a clear-air line")
            continue
        rows.append(table.assign(season=year, round=round_number))
    total = (pd.concat(ledgers).groupby("reason", sort=False)["laps"].sum().reset_index()
             if ledgers else pd.DataFrame(columns=["reason", "laps"]))
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), total, skipped


def summary(report: pd.DataFrame) -> pd.DataFrame:
    """Over races, weighted by following laps: cost per lap and shares by corner type."""
    w = report.assign(cost=report["cost_per_lap_sec"] * report["following_laps"],
                      time=report["share_of_time"] * report["following_laps"])
    g = w.groupby("corner_type")[["cost", "time", "following_laps"]].sum()
    g["cost_per_lap_sec"] = g["cost"] / g["following_laps"]
    g["share_of_cost"] = g["cost_per_lap_sec"] / g["cost_per_lap_sec"].sum()
    g["share_of_time"] = g["time"] / g["following_laps"]
    return g.loc[list(TYPES), ["following_laps", "cost_per_lap_sec", "share_of_cost", "share_of_time"]]


DRS_REPORT, PASS_REPORT, ATTACK_REPORT = "drs_zones", "overtakes", "attacks"
PERIODS = (("2023-2024", (2023, 2024)), ("2025-2026", (2025, 2026)))


def season_situations(seasons: Sequence[int], root: lake.PathLike = lake.DEFAULT_LAKE_ROOT
                      ) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """Pieces 2 and 3 over races: ('zones', 'gains', 'passes', 'attacks', 'cars' concatenated; races left out with
    why). A mixed-conditions race gives no DRS gains (its zones are listed, its gains are not) but keeps its passes
    and attacks, flagged `mixed`."""
    parts: Dict[str, List[pd.DataFrame]] = {k: [] for k in ("zones", "gains", "passes", "attacks", "cars")}
    skipped = []
    for year, round_number in lake.list_races(lake.GOLD, cf.CORNER_TABLE, root):
        if year not in seasons:
            continue
        try:
            out = race_situations(year, round_number, root)
            mixed = deg.mixed_conditions(classify_laps(
                lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))))
        except Exception as err:                     # one broken race must not cost the others
            skipped.append(f"{year} round {round_number}: {type(err).__name__}: {str(err)[:120]}")
            continue
        if mixed:
            out["gains"] = out["gains"].iloc[0:0]
            for column in ("drs", "tow", "drs_gain_sec", "drs_speed_kmh", "tow_gain_sec", "tow_speed_kmh", "drs_alone_sec"):
                out["zones"][column] = np.nan
        for key, frame in out.items():
            parts[key].append(frame.assign(mixed=mixed))
    return {k: (pd.concat([f for f in v if len(f)], ignore_index=True) if any(len(f) for f in v) else pd.DataFrame())
            for k, v in parts.items()}, skipped


def drs_summary(zones: pd.DataFrame) -> pd.Series:
    """Over zones with DRS passes, weighted by them: the gains of DRS + tow, tow alone, DRS alone."""
    z = zones[zones["drs"].fillna(0) > 0]
    w = z["drs"]
    def mean(c):
        k = z[c].notna()
        return float(np.average(z.loc[k, c], weights=w[k])) if k.any() else np.nan
    return pd.Series({"races": z[["season", "round"]].drop_duplicates().shape[0], "zones": len(z),
                      "drs_passes": int(w.sum()), "tow_passes": int(z["tow"].sum()),
                      "drs_gain_sec": mean("drs_gain_sec"), "drs_speed_kmh": mean("drs_speed_kmh"),
                      "tow_gain_sec": mean("tow_gain_sec"), "tow_speed_kmh": mean("tow_speed_kmh"),
                      "drs_alone_sec": mean("drs_alone_sec")})


def pass_summary(passes: pd.DataFrame) -> pd.Series:
    """Racing passes (dry races): per race, share placed in or just after a DRS zone, share with DRS."""
    races = passes[["season", "round"]].drop_duplicates().shape[0]
    r = passes[(passes["status"] == RACING) & ~passes["mixed"].astype(bool)]
    located = r[r["lap_m"].notna()]
    return pd.Series({"races": races, "racing_passes": len(r),
                      "per_dry_race": len(r) / max(1, passes.loc[~passes["mixed"].astype(bool), ["season", "round"]]
                                                   .drop_duplicates().shape[0]),
                      "lap_1_passes": int((passes["status"] == LAP1).sum()),
                      "located_share": len(located) / len(r) if len(r) else np.nan,
                      "in_drs_zone_share": located["in_drs_zone"].astype(bool).mean() if len(located) else np.nan,
                      "with_drs_share": r["with_drs"].dropna().astype(bool).mean() if len(r) else np.nan})


def attack_summary(attacks_: pd.DataFrame) -> pd.DataFrame:
    """Attacks by outcome, overall and by the attacker's tyre age against the defender's (fresher by 5+ laps,
    within 5, older by 5+)."""
    a = attacks_.copy()
    a["tyres"] = np.select([a["tyre_age_gap"] <= -5, a["tyre_age_gap"] >= 5], ["attacker 5+ laps fresher", "attacker 5+ laps older"],
                           "within 5 laps")
    a.loc[a["tyre_age_gap"].isna(), "tyres"] = "unknown"
    rows = []
    for name, g in [("all", a)] + list(a.groupby("tyres")):
        decided = g[g["outcome"] != STOP]
        rows.append({"attacks": name, "n": len(g), "stopped": int((g["outcome"] == STOP).sum()),
                     "held_share": (decided["outcome"] == HELD).mean() if len(decided) else np.nan,
                     "median_laps": float(g["laps"].median()) if len(g) else np.nan})
    return pd.DataFrame(rows).set_index("attacks")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Racing situations: following cost by corner type, DRS gain per "
                                                 "zone, overtakes and defending.")
    parser.add_argument("--season", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args(argv)
    report, total, skipped = season(args.season, args.lake)
    print("piece 1, following cost by corner type")
    if not total.empty:
        print("laps:\n" + total.to_string(index=False))
    for line in skipped:
        print(f"left out: {line}")
    if report.empty:
        print(f"\nno race of {' '.join(map(str, args.season))} has a following lap with a clear-air line: no report")
        return 1
    path = lake.write_report(report, REPORT, args.lake)
    for name, years in PERIODS:
        part = report[report["season"].isin(years)]
        if not part.empty:
            print(f"\n{name}, {part[['season', 'round']].drop_duplicates().shape[0]} races")
            print(summary(part).round(3).to_string())
    print(f"\nreport: {path}")

    print("\npieces 2 and 3, DRS zones, overtakes, attacks")
    out, skipped = season_situations(args.season, args.lake)
    for line in skipped:
        print(f"left out: {line}")
    if out["passes"].empty:
        print("no race with telemetry traces: no reports")
        return 1
    cars = out["cars"]
    print(f"cars with telemetry: {int(cars['with_trace'].sum())} of {int(cars['in_race'].sum())} car-races "
          f"(passes with a car without telemetry are not seen); {int(cars['laps_dropped'].sum())} laps left out "
          f"of the traces for not measuring a lap (off by > {tm.LENGTH_TOLERANCE:.0%})")
    paths = [lake.write_report(out["zones"], DRS_REPORT, args.lake), lake.write_report(out["passes"], PASS_REPORT, args.lake),
             lake.write_report(out["attacks"], ATTACK_REPORT, args.lake)]
    zones = out["zones"]
    if len(zones):
        print("\nDRS, per zone, against the car's own clear-air line (s saved, km/h of top speed); dry races")
        print(pd.DataFrame({y: drs_summary(g) for y, g in zones.groupby("season") if (g["drs"].fillna(0) > 0).any()})
              .round(3).to_string())
    print("\novertakes")
    print(pd.DataFrame({y: pass_summary(g) for y, g in out["passes"].groupby("season")}).round(3).to_string())
    print("\nattacks (a lap started under 1 s behind), held share of those not ended by a pit stop")
    for y, g in out["attacks"].groupby("season"):
        print(f"\n{y}\n" + attack_summary(g).round(3).to_string())
    for path in paths:
        print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
