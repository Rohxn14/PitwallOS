"""
Racing situations from telemetry (Phase 5, step 5.5).

Piece 1, where following a car costs time. Phase 2 found that a car less than 1.5 s behind another on the road at the
start of a lap is about 0.33 s slower over the lap. Here the lap is split into its corner segments (step 5.2: each
segment runs from halfway after the previous corner to halfway after this one, and the segments add up to the lap):

- only Phase 2's pace laps (clean, not an outlier), dry;
- for each car, stint and corner, a straight line of segment time against tyre age is fitted on CLEAR laps only (3 s
  or more behind on the road). The line absorbs tyre wear and fuel burn and keeps the car's own level in that corner;
- the cost of a FOLLOWING lap (under 1.5 s) in that corner is how far its segment time sits above the line;
- because the segments add up to the lap and the line is fitted the same way for every corner, the corners' costs add
  up to the lap's cost (the same arithmetic as step 5.4's tyre wear);
- corners are typed by their median speed on the race's clean laps: slow < 150 km/h, medium < 220, fast.

Laps 1.5-3 s behind are neither following nor clear (Phase 2: they still lose 0.09-0.18 s a lap) and are left out.

    python -m src.telemetry.situations --season 2023 2024 2025 2026      # data/reports/following_corners.csv
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.analytics.laps import classify_laps
from src.pipeline import lake
from src.telemetry import corner_features as cf

FOLLOWING_SEC = 1.5          # Phase 2's following rule: gap on the road at the lap's start
CLEAR_SEC = 3.0              # clear air: far enough that Phase 2 sees no cost
SLOW_KMH, FAST_KMH = 150.0, 220.0
MIN_CLEAR_LAPS = 3           # a line needs at least three clear laps in the stint
TYPES = ("slow", "medium", "fast")
REPORT = "following_corners"


def corner_type(speed_kmh: float) -> str:
    if speed_kmh < SLOW_KMH:
        return "slow"
    return "medium" if speed_kmh < FAST_KMH else "fast"


def race_segments(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    """Complete corner segments of dry PACE laps (Phase 2 step 1: clean and not an outlier), with the lap's traffic
    state, stint, tyre age and corner type. Pace, not just clean: a few laps around red-flag restarts are flagged
    clean although they are a minute slow (Mexico 2023, Japan 2024), and would bend a car's clear-air line."""
    silver = lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))
    pace = classify_laps(silver)
    pace = pace.loc[pace["is_pace_lap"].astype(bool), ["driver_code", "lap_number"]]
    laps = lake.read_table(lake.gold_features_path(year, round_number, root=root),
                           columns=["driver_code", "lap_number", "stint_number", "tyre_age",
                                    "is_wet_tyre", "gap_on_track_start_sec"])
    laps = laps[~laps["is_wet_tyre"].astype(bool)].merge(pace, on=["driver_code", "lap_number"])
    features = lake.read_table(lake.table_path(lake.GOLD, cf.CORNER_TABLE, year, round_number, "R", root))
    features = features[features["is_complete"].astype(bool)]
    seg = features.merge(laps, on=["driver_code", "lap_number"], how="inner")
    if seg.empty:
        return seg
    speed = seg.groupby("corner_order")["corner_speed_kmh"].median()
    seg["corner_type"] = seg["corner_order"].map(speed.map(corner_type))
    gap = seg["gap_on_track_start_sec"]
    seg["traffic"] = np.where(gap < FOLLOWING_SEC, "following", np.where(gap >= CLEAR_SEC, "clear", "between"))
    seg = seg[seg["traffic"] != "between"]
    # a lap counts only if every corner of it is complete, so the corners add up to the lap
    corners = seg.groupby(["driver_code", "lap_number"])["corner_order"].transform("size")
    seg = seg[corners == seg["corner_order"].nunique()]
    return seg.assign(season=year, round=round_number)


def following_cost(seg: pd.DataFrame) -> pd.DataFrame:
    """Per following segment: seconds above the car's own clear-air line in that stint and corner (NaN if no line)."""
    out = []
    for _, g in seg.groupby(["driver_code", "stint_number", "corner_order"], sort=False):
        clear, follow = g[g["traffic"] == "clear"], g[g["traffic"] == "following"]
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
    known = cost.groupby(["driver_code", "lap_number"])["cost_sec"].transform(lambda c: c.notna().all())
    return cost[known]


def by_type(cost: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """Per corner type: mean cost per following lap, its share of the lap's cost, and the type's share of lap time."""
    laps = cost.groupby(["driver_code", "lap_number"]).ngroups
    if laps == 0:
        return pd.DataFrame()
    rows = []
    total = cost["cost_sec"].sum() / laps
    clear = seg[seg["traffic"] == "clear"]
    for kind in TYPES:
        c = cost[cost["corner_type"] == kind]
        per_lap = c["cost_sec"].sum() / laps
        rows.append({"corner_type": kind, "corners": c["corner_order"].nunique(), "following_laps": laps,
                     "cost_per_lap_sec": per_lap, "share_of_cost": per_lap / total if total else np.nan,
                     "share_of_time": clear.loc[clear["corner_type"] == kind, "segment_time_sec"].sum()
                     / clear["segment_time_sec"].sum(),
                     "lap_cost_sec": total})
    return pd.DataFrame(rows)


def season(seasons: Sequence[int], root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    rows = []
    for year, round_number in lake.list_races(lake.GOLD, cf.CORNER_TABLE, root):
        if year not in seasons:
            continue
        seg = race_segments(year, round_number, root)
        if seg.empty:
            continue
        table = by_type(following_cost(seg), seg)
        if not table.empty:
            rows.append(table.assign(season=year, round=round_number))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summary(report: pd.DataFrame) -> pd.DataFrame:
    """Over races, weighted by following laps: cost per lap and shares by corner type."""
    w = report.assign(cost=report["cost_per_lap_sec"] * report["following_laps"],
                      time=report["share_of_time"] * report["following_laps"])
    g = w.groupby("corner_type")[["cost", "time", "following_laps"]].sum()
    g["cost_per_lap_sec"] = g["cost"] / g["following_laps"]
    g["share_of_cost"] = g["cost_per_lap_sec"] / g["cost_per_lap_sec"].sum()
    g["share_of_time"] = g["time"] / g["following_laps"]
    return g.loc[list(TYPES), ["following_laps", "cost_per_lap_sec", "share_of_cost", "share_of_time"]]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Where following a car costs time, by corner type.")
    parser.add_argument("--season", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args(argv)
    report = season(args.season, args.lake)
    path = lake.write_report(report, REPORT, args.lake)
    for name, years in (("2023-2024", (2023, 2024)), ("2025-2026", (2025, 2026))):
        part = report[report["season"].isin(years)]
        if not part.empty:
            print(f"\n{name}, {part[['season', 'round']].drop_duplicates().shape[0]} races")
            print(summary(part).round(3).to_string())
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
