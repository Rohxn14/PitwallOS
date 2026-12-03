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

    python -m src.telemetry.situations --season 2023 2024 2025 2026      # data/reports/following_corners.csv
"""

from __future__ import annotations

import argparse
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.analytics import degradation as deg
from src.analytics import dirty_air as air
from src.analytics.laps import classify_laps
from src.pipeline import lake
from src.telemetry import corner_features as cf

FOLLOWING_SEC = air.FOLLOW_THRESHOLD_SEC   # 1.5 s, Phase 2's following rule: gap on the road at the lap's start
CLEAR_SEC = air.CLEAR_AIR_SEC              # 3.0 s, clear air: far enough that Phase 2 sees no cost
SLOW_KMH, FAST_KMH = 150.0, 220.0
MIN_CLEAR_LAPS = 3           # a line needs at least three clear laps in the stint
TYPES = ("slow", "medium", "fast")
REPORT = "following_corners"

FOLLOWING, CLEAR = "following", "clear"
BETWEEN = f"between {FOLLOWING_SEC:g} and {CLEAR_SEC:g} s behind"
# step 2.3's reasons (except the short stint), then step 4's, then this step's own
LEDGER_ORDER = tuple(r for r in deg.LEDGER_ORDER if r != deg.EXCLUDED_SHORT_STINT) + air.AIR_LEDGER_ORDER + (BETWEEN,)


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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Where following a car costs time, by corner type.")
    parser.add_argument("--season", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args(argv)
    report, total, skipped = season(args.season, args.lake)
    if not total.empty:
        print("laps:\n" + total.to_string(index=False))
    for line in skipped:
        print(f"left out: {line}")
    if report.empty:
        print(f"\nno race of {' '.join(map(str, args.season))} has a following lap with a clear-air line: no report")
        return 1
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
