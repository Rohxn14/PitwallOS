"""
Events (src/telemetry/events.py) - Phase 5 step 5.6

Three kinds of event, each checked against what officials recorded where they recorded it:

    piece 1  pit stops: how long each car stood still, from its own speed, for every stop of every race
             (OpenF1 has the official time for 50 of 90 races only)
    piece 2  track limits (from Race Control's deleted laps: the positions cannot see them, see below)
    piece 3  corner mistakes

WHY NOT OFF-TRACKS FROM POSITIONS (measured 2026-12-04): OpenF1's positions put every car on one path round the track.
Cars sit a median of 4-6 cm from the reference line, 90 % within 25 cm (Monza, Monaco 2024, Abu Dhabi 2023): they say
how far along the lap a car is, never where across the track. Norris's lap deleted at Austria 2024 turn 3 is 0.4 m
from the line there, as the field's median lap.

PIECE 1, THE STOP. Around the end of the in-lap (the timing line crosses the pit lane) the car stands still at its
box: the stop is looked for within WINDOW_SEC of it. (The first version used OpenF1's pit entry and exit times; in
Australia 2026 they are several seconds late against the race clock, and the window missed the stop.) Speed comes about 3.7 times a second (Silver interpolates it to 10 Hz), so
the moment it stops lies somewhere between two readings. And on the jacks the wheel guns spin the hubs: the speed,
read at the wheels, flickers above zero in the middle of a stop (2 runs of zero or more in 16 % of stops).

    stationary = (last reading <= STOP_KMH) - (first reading <= STOP_KMH) + STOP_OFFSET_SEC

STOP_KMH and the offset were chosen on 2024-25 (30 races, 842 official times; 2026 untouched), from five thresholds:

    threshold      0      2      5     10     20 km/h
    offset     +0.40  +0.10  -0.20  -0.60  -1.30 s     (official - span, median)
    > 0.5 s off   49     23     13     21     45       (after the offset)

The longest run of zero speed (the first idea) was 0.40 s short at the median and > 1 s off in 133 of 845 stops: the
wheel guns split a stop in two.

    python -m src.telemetry.events --season 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import warnings
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.pipeline import lake

STOP_KMH = 5.0                 # a car at or below this speed is at its box (chosen on 2024-25, see above)
STOP_OFFSET_SEC = -0.2         # official - span, median over 2024-25's 842 official times
WINDOW_SEC = 30.0              # the stop is looked for within this of the in-lap's end (the line is in the pit lane)
DEV_SEASONS, CHECK_SEASONS = (2024, 2025), (2026,)
SLOW_STOP_SEC = 4.0            # a stop this long or longer: a problem or a penalty served (named, not removed)

# status of a pit passage
STOPPED = "stopped"            # the car stood at its box: stationary_sec known
NO_STOP = "no stop"            # never at or below STOP_KMH: a drive-through or a pass-through
HOLE = "telemetry hole"        # a reading missing in the window: unknown, never guessed
NO_EXIT = "no exit"            # the in-lap is the driver's last lap (retired in the pits, or the race ended): unknown
RED_FLAG = "red flag"          # in- or out-lap under a red flag: parked in the pit lane, not a crew's stop: unknown
HELD = "held in the lane"      # pit-lane time HELD_EXTRA_SEC over the race's usual: queued or parked (red flags the
                               # lap flags miss: Monaco, Mexico 2026), not a crew's stop: unknown
HELD_EXTRA_SEC = 30.0
DISAGREE_SEC = 0.5             # telemetry and official this far apart: the referee decides which one the lane backs
TELEMETRY_COLUMNS = ["driver_code", "session_time_sec", "speed_kmh"]


# --- one stop --------------------------------------------------------------------------------------------------

def stop_span(times: np.ndarray, speeds: np.ndarray) -> Tuple[float, str]:
    """(stationary seconds, status) from one car's readings between pit entry and exit, in time order. A missing
    speed anywhere in the window -> HOLE (the stop might be inside it)."""
    times, speeds = np.asarray(times, dtype=float), np.asarray(speeds, dtype=float)
    if len(speeds) == 0 or np.isnan(speeds).any():
        return np.nan, HOLE
    slow = np.flatnonzero(speeds <= STOP_KMH)
    if len(slow) == 0:
        return np.nan, NO_STOP
    return float(times[slow[-1]] - times[slow[0]] + STOP_OFFSET_SEC), STOPPED


def pit_passages(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per pit passage (an in-lap: Silver `is_in_lap`): driver, team, lap, pit_kind, the official stop and
    lane times, the in-lap's end on the race clock, whether a next lap exists, and whether the in- or out-lap was
    under a red flag."""
    ordered = laps.sort_values(["driver_code", "lap_number"])
    by_driver = ordered.groupby("driver_code")
    has_next = by_driver["lap_number"].shift(-1).notna()
    red = ordered["is_red"].astype("boolean").fillna(False).astype(bool)
    red_next = red.groupby(ordered["driver_code"]).shift(-1, fill_value=False).astype(bool)
    passages = ordered.assign(has_next_lap=has_next, red_flag=red | red_next)
    passages = passages[passages["is_in_lap"].fillna(False).astype(bool)]
    columns = ["driver_code", "team", "lap_number", "pit_kind", "lap_end_sec", "has_next_lap", "red_flag",
               "pit_stop_time_sec", "pit_lane_time_sec"]
    return passages[columns].rename(columns={"pit_stop_time_sec": "official_stop_sec"}).reset_index(drop=True)


def stops(laps: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    """Every pit passage of one race with stationary_sec and its status (STOPPED, NO_STOP, HOLE, NO_EXIT, RED_FLAG).
    The stop is looked for within WINDOW_SEC of the in-lap's end: lap times and telemetry share one clock (step
    5.2's sector check, median 20 ms); OpenF1's pit timestamps do not always (Australia 2026: several seconds late)."""
    passages = pit_passages(laps)
    lanes = passages["pit_lane_time_sec"].dropna()
    usual_lane = lanes.median() if len(lanes) else np.nan              # 2023 rounds 1-6: no pit table, no lane times
    passages["held"] = passages["pit_lane_time_sec"] > usual_lane + HELD_EXTRA_SEC     # NaN lane time: not held
    by_driver = {d: t.sort_values("session_time_sec") for d, t in telemetry[TELEMETRY_COLUMNS].groupby("driver_code")}
    stationary, status = [], []
    for p in passages.itertuples(index=False):
        if not p.has_next_lap or p.red_flag or p.held or np.isnan(p.lap_end_sec):
            stationary.append(np.nan)
            status.append(RED_FLAG if p.red_flag else HELD if p.held else NO_EXIT if not p.has_next_lap else HOLE)
            continue
        t = by_driver.get(p.driver_code, pd.DataFrame(columns=TELEMETRY_COLUMNS))
        window = t[t["session_time_sec"].between(p.lap_end_sec - WINDOW_SEC, p.lap_end_sec + WINDOW_SEC)]
        seconds, state = stop_span(window["session_time_sec"].to_numpy(), window["speed_kmh"].to_numpy())
        stationary.append(seconds)
        status.append(state)
    return passages.assign(stationary_sec=stationary, status=status)


# --- many races ------------------------------------------------------------------------------------------------

def race_stops(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    laps = lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))
    telemetry = pd.read_parquet(lake.table_path(lake.SILVER, "telemetry", year, round_number, "R", root),
                                columns=TELEMETRY_COLUMNS)
    return stops(laps, telemetry).assign(season=year, round=round_number)


def season_stops(seasons: Iterable[int], root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    seasons = set(seasons)
    parts = []
    for year, round_number in lake.list_races(lake.SILVER, "telemetry", root):
        if year in seasons:
            parts.append(race_stops(year, round_number, root))
    table = pd.concat(parts, ignore_index=True)
    first = ["season", "round"]
    return table[first + [c for c in table.columns if c not in first]]


def check(table: pd.DataFrame) -> pd.Series:
    """Telemetry against the official stationary times, where both exist (passages under a red flag or held in the
    lane left out: not crew stops)."""
    table = table[~table["status"].isin([RED_FLAG, HELD])]
    both = table[table["official_stop_sec"].notna() & table["stationary_sec"].notna()]
    error = (both["stationary_sec"] - both["official_stop_sec"]).abs()
    official = table["official_stop_sec"].notna()
    return pd.Series({"official stops": int(official.sum()),
                      "found by telemetry %": 100 * table.loc[official, "stationary_sec"].notna().mean(),
                      "error median s": error.median(), "error p90 s": error.quantile(0.9),
                      "within 0.2 s %": 100 * (error <= 0.2 + 1e-9).mean(),
                      "over 0.5 s": int((error > 0.5 + 1e-9).sum()),
                      "bias s (telemetry - official)": (both["stationary_sec"] - both["official_stop_sec"]).median()})


def referee(table: pd.DataFrame) -> pd.DataFrame:
    """For every stop where telemetry and official disagree by more than DISAGREE_SEC: which one the pit-lane time
    backs. Lane time minus the stop = the drive through the lane, nearly the same for every car in a race; its usual
    value is the median over the race's stops where the two agree. 'closer' = the stop time leaving the drive nearer
    to it. (Mexico and Sao Paulo 2026: telemetry within 0.2-0.4 s, official 2.5-2.9 s off.)"""
    stopped = table[(table["status"] == STOPPED) & table["official_stop_sec"].notna()
                    & table["pit_lane_time_sec"].notna()].copy()
    stopped["disagree"] = (stopped["stationary_sec"] - stopped["official_stop_sec"]).abs() > DISAGREE_SEC
    agree = stopped[~stopped["disagree"]]
    usual = (agree["pit_lane_time_sec"] - agree["official_stop_sec"]).groupby([agree["season"], agree["round"]]).median()
    out = stopped[stopped["disagree"]].copy()
    drive = usual.reindex(pd.MultiIndex.from_frame(out[["season", "round"]])).to_numpy()
    out["off_official_sec"] = (out["pit_lane_time_sec"] - out["official_stop_sec"] - drive).abs()
    out["off_telemetry_sec"] = (out["pit_lane_time_sec"] - out["stationary_sec"] - drive).abs()
    out["closer"] = np.where(out["off_telemetry_sec"] < out["off_official_sec"], "telemetry",
                             np.where(out["off_official_sec"] < out["off_telemetry_sec"], "official", "neither"))
    out.loc[np.isnan(drive), "closer"] = "no referee"
    return out.drop(columns="disagree")


def best_stop(table: pd.DataFrame) -> pd.Series:
    """The telemetry's stationary time where there is one (one instrument for all seasons), else the official."""
    return table["stationary_sec"].fillna(table["official_stop_sec"])


def crews(table: pd.DataFrame) -> pd.DataFrame:
    """Per season and team, over tyre changes with a known stop (best_stop; not under a red flag or held in the
    lane): median, quartiles, slow share (>= SLOW_STOP_SEC: problems and penalties served alike, so the median is the
    crew's number), and how many were timed by the telemetry."""
    changes = table[(table["pit_kind"] == "tyre_change") & ~table["status"].isin([RED_FLAG, HELD])]
    changes = changes.assign(stop_sec=best_stop(changes))
    changes = changes[changes["stop_sec"].notna()]
    grouped = changes.groupby(["season", "team"])
    out = grouped["stop_sec"].agg(stops="size", median="median",
                                  p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
    out["slow %"] = 100 * grouped["stop_sec"].apply(lambda s: (s >= SLOW_STOP_SEC).mean())
    out["from telemetry %"] = 100 * grouped["stationary_sec"].apply(lambda s: s.notna().mean())
    return out.reset_index().sort_values(["season", "median"]).round(2)


def report_pits(seasons: Sequence[int], root: lake.PathLike) -> None:
    """Piece 1's command: every stop timed, checked, judged; crews; reports pit_stops, pit_crews."""
    table = season_stops(seasons, root)
    print(f"{len(table):,} pit passages in {table.groupby(['season', 'round']).ngroups} races")
    print(pd.crosstab(table["pit_kind"], table["status"]).to_string())
    for label, seasons in (("chosen on 2024-25", DEV_SEASONS), ("checked on 2026", CHECK_SEASONS)):
        part = table[table["season"].isin(seasons)]
        if part["official_stop_sec"].notna().any():
            print(f"\ntelemetry vs official, {label}:\n" + check(part).round(3).to_string())
    judged = referee(table[table["season"].isin(CHECK_SEASONS + DEV_SEASONS)])
    print(f"\ndisagreements over {DISAGREE_SEC} s judged by the pit-lane time: "
          f"{judged['closer'].value_counts().to_dict()}")
    print("  by race (telemetry closer / official closer): "
          + ", ".join(f"{y}-{r} {int((g['closer'] == 'telemetry').sum())}/{int((g['closer'] == 'official').sum())}"
                      for (y, r), g in judged.groupby(["season", "round"]) if len(g) >= 3))
    changes = table[table["pit_kind"] == "tyre_change"]
    unseen = changes.groupby(["season", "round"])["status"].apply(lambda s: (s == NO_STOP).mean())
    for (y, r), share in unseen[unseen > 0.5].items():
        print(f"  {y}-{r}: {100 * share:.0f} % of tyre changes show no stop: the telemetry is off this race's clock")
    filled = table["official_stop_sec"].isna() & table["stationary_sec"].notna() & (table["pit_kind"] == "tyre_change")
    print(f"\ntyre changes timed by telemetry alone (no official time): {int(filled.sum())}")
    crew = crews(table)
    with pd.option_context("display.width", 200):
        print("\npit crews (tyre changes; telemetry's time where there is one, else the official):\n" + crew.to_string(index=False))
    print(f"\nreports: {lake.write_report(table, 'pit_stops', root)}, {lake.write_report(crew, 'pit_crews', root)}")



# --- piece 2: track limits, from Race Control -------------------------------------------------------------------

NEIGHBOUR_LAPS = 3            # a lap's neighbours: the same driver's laps up to this far either side ...
MIN_NEIGHBOURS = 3            # ... clean, not deleted, same stint; at least this many, else no gain measured
TIME_MATCH_SEC = 0.0015       # the deleted TIME in the message equals the lap's official time (ms rounding)
AGE_BINS = [0, 5, 10, 20, 100]
AGE_LABELS = ["1-5", "6-10", "11-20", "21+"]
LAP_INFO = ["lap_number", "stint", "tyre_life", "compound", "lap_time_sec", "is_clean_lap", "is_deleted", "team"]


def offence_laps(offences: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Each offence with the lap whose time was deleted: the driver's lap whose official time equals the deleted
    TIME (how = 'time'); else the lap named in the message ('message'); else unknown (lap nan). With NEXT LAP the
    message's lap is already the deleted one: Albon, Britain 2024, 'TIME 1:43.075 ... LAP 36 (NEXT LAP)' is lap 36's
    time."""
    lap_numbers, how = [], []
    for o in offences.itertuples(index=False):
        mine = laps[laps["driver_code"] == o.driver_code]
        hit = mine[(mine["lap_time_sec"] - o.deleted_time_sec).abs() <= TIME_MATCH_SEC] if np.isfinite(
            o.deleted_time_sec) else mine.iloc[0:0]
        if len(hit) == 1:
            lap_numbers.append(float(hit["lap_number"].iloc[0]))
            how.append("time")
        elif np.isfinite(o.message_lap):
            lap_numbers.append(o.message_lap)
            how.append("message")
        else:
            lap_numbers.append(np.nan)
            how.append("unknown")
    out = offences.assign(lap_number=lap_numbers, matched_by=how)
    info = laps[["driver_code"] + LAP_INFO].astype({"lap_number": float})
    return out.merge(info, on=["driver_code", "lap_number"], how="left")


def neighbour_gain(laps: pd.DataFrame) -> pd.Series:
    """Per lap: the median time of the same driver's clean, not-deleted laps up to NEIGHBOUR_LAPS either side in the
    same stint (MIN_NEIGHBOURS or more, the lap itself never among them) minus the lap's own time. Positive = faster
    than its neighbours. Laps on both sides cancel the steady fuel and tyre trends."""
    ok = laps["is_clean_lap"].astype(bool) & ~laps["is_deleted"].astype("boolean").fillna(False).astype(bool)
    gain = pd.Series(np.nan, index=laps.index)
    for _, run in laps.groupby(["driver_code", "stint"]):
        numbers = run["lap_number"].to_numpy(dtype=float)
        times = run["lap_time_sec"].to_numpy(dtype=float)
        usable = ok[run.index].to_numpy()
        for i, (n, t) in enumerate(zip(numbers, times)):
            near = usable & (np.abs(numbers - n) <= NEIGHBOUR_LAPS) & (numbers != n)
            if near.sum() >= MIN_NEIGHBOURS and np.isfinite(t):
                gain[run.index[i]] = np.median(times[near]) - t
    return gain


def race_limits(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT
                ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(offences with their lap and gain, the race's clean laps with their gain and tyre age: the baseline)."""
    from src.pipeline.openf1_translate import track_limit_offences     # the only module that knows OpenF1's wording
    race_control = lake.read_table(lake.table_path(lake.BRONZE, lake.openf1_table("race_control"), year, round_number,
                                                   "R", root))
    sessions = lake.read_table(lake.table_path(lake.BRONZE, lake.openf1_table("sessions"), year, round_number, "R", root))
    circuit = str(sessions["circuit_short_name"].iloc[0]) if "circuit_short_name" in sessions else ""
    laps = lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))
    laps = laps.assign(gain_sec=neighbour_gain(laps))
    offences = offence_laps(track_limit_offences(race_control), laps)
    offences = offences.merge(laps[["driver_code", "lap_number", "gain_sec"]].astype({"lap_number": float}),
                              on=["driver_code", "lap_number"], how="left")
    clean = laps[laps["is_clean_lap"].astype(bool)][["driver_code", "team", "lap_number", "tyre_life", "gain_sec",
                                                      "is_deleted"]]
    tag = {"season": year, "round": round_number, "circuit": circuit}
    return offences.assign(**tag), clean.assign(**tag)


def season_limits(seasons: Iterable[int], root: lake.PathLike = lake.DEFAULT_LAKE_ROOT
                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    seasons = set(seasons)
    parts = [race_limits(y, r, root) for y, r in lake.list_races(lake.SILVER, "laps", root) if y in seasons]
    offences = [p[0] for p in parts if len(p[0])] or [parts[0][0]]      # a race without offences adds no rows
    return pd.concat(offences, ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)


def standing(offences: pd.DataFrame) -> pd.DataFrame:
    """The offences Race Control did not give back (the counts, rates and gains leave the reinstated out)."""
    return offences[~offences["reinstated"].astype(bool)]


def age_rates(offences: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Offences on clean laps per 100 clean laps, by tyre age: when in a stint drivers run wide."""
    on_clean = offences[offences["is_clean_lap"].astype("boolean").fillna(False).astype(bool)]
    bins = dict(bins=AGE_BINS, labels=AGE_LABELS)
    count = pd.cut(on_clean["tyre_life"], **bins).value_counts().sort_index()
    laps = pd.cut(clean["tyre_life"], **bins).value_counts().sort_index()
    return pd.DataFrame({"offences": count, "clean laps": laps, "per 100 laps": (100 * count / laps).round(2)})


def report_limits(seasons: Sequence[int], root: lake.PathLike) -> None:
    """Piece 2's command: reports track_limits (every offence) and track_limit_corners."""
    offences, clean = season_limits(seasons, root)
    races = clean.groupby(["season", "round"]).ngroups
    print(f"{len(offences):,} laps deleted for track limits in {races} races "
          f"(matched by time {int((offences['matched_by'] == 'time').sum())}, by the message's lap "
          f"{int((offences['matched_by'] == 'message').sum())}, unknown {int((offences['matched_by'] == 'unknown').sum())}; "
          f"given back {int(offences['reinstated'].sum())}: left out of everything below; kept in the report)")
    report = offences
    offences = standing(offences)
    missed = offences["lap_number"].notna() & ~offences["is_deleted"].astype("boolean").fillna(False).astype(bool)
    print(f"  not flagged is_deleted in Silver: {int(missed.sum())} (the translation reads only the main shape)")
    per_race = offences.groupby(["season", "round", "circuit"]).size()
    print("per race: median %.0f; most: %s" % (per_race.reindex(clean.groupby(["season", "round", "circuit"]).size().index,
                                                                fill_value=0).median(),
          ", ".join(f"{y}-{r} {c} {n}" for (y, r, c), n in per_race.sort_values(ascending=False).head(5).items())))
    corners = offences.groupby(["circuit", "turn"]).agg(offences=("driver_code", "size"),
                                                         races=("round", lambda s: offences.loc[s.index, ["season", "round"]].drop_duplicates().shape[0]))
    corners = corners.reset_index().sort_values("offences", ascending=False)
    print("\nthe corners (all seasons):\n" + corners.head(10).to_string(index=False))
    laps_raced = clean.groupby(["season", "driver_code"]).size()
    on_clean = offences[offences["is_clean_lap"].astype("boolean").fillna(False).astype(bool)]
    drivers = on_clean.groupby(["season", "driver_code"]).size().reindex(laps_raced.index, fill_value=0)
    rate = (100 * drivers / laps_raced).rename("per 100 clean laps")
    table = pd.DataFrame({"offences": drivers, "clean laps": laps_raced, "per 100 clean laps": rate.round(2)})
    table = table[table["clean laps"] >= 300]
    print("\nmost and fewest offences on clean laps per 100 clean laps (300+ clean laps in the season):")
    for season, g in table.groupby(level="season"):
        g = g.sort_values("per 100 clean laps")
        print(f"  {season}: most " + ", ".join(f"{d} {v:.2f}" for (_, d), v in g["per 100 clean laps"].tail(3)[::-1].items())
              + "; fewest " + ", ".join(f"{d} {v:.2f}" for (_, d), v in g["per 100 clean laps"].head(3).items()))
    print("\nwhen in a stint (offences on clean laps, by tyre age):\n" + age_rates(offences, clean).to_string())
    deleted_gain = offences.loc[offences["is_clean_lap"].astype("boolean").fillna(False).astype(bool), "gain_sec"].dropna()
    ordinary = clean.loc[~clean["is_deleted"].astype("boolean").fillna(False).astype(bool), "gain_sec"].dropna()
    print(f"\nthe deleted lap against its neighbours (positive = faster), {len(deleted_gain)} laps: median "
          f"{deleted_gain.median():+.3f} s, quartiles {deleted_gain.quantile(0.25):+.3f} / {deleted_gain.quantile(0.75):+.3f}; "
          f"faster than its neighbours {100 * (deleted_gain > 0).mean():.0f} %")
    print(f"an ordinary clean lap, {len(ordinary):,} laps: median {ordinary.median():+.3f} s, quartiles "
          f"{ordinary.quantile(0.25):+.3f} / {ordinary.quantile(0.75):+.3f}; faster {100 * (ordinary > 0).mean():.0f} %")
    print(f"\nreports: {lake.write_report(report.drop(columns='message'), 'track_limits', root)}, "
          f"{lake.write_report(corners, 'track_limit_corners', root)}")


# --- piece 3: corner mistakes -----------------------------------------------------------------------------------

MISTAKE_SEC = 0.3             # a corner costing this much more than the driver's usual there: a mistake
CLEAR_GAP_SEC = 1.5           # a lap starting within this of a car ahead on the road is in traffic (Phase 2's line)
OFFSETS = (-3, -2, -1, 1, 2, 3)


def corner_losses(features: pd.DataFrame, laps: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """Every complete corner of one race with loss_sec (segment time minus the median of the same driver at the
    same corner on his usable laps up to 3 either side, same stint, at least MIN_NEIGHBOURS; never the lap itself),
    min_speed_drop_kmh (the same for the minimum speed: negative = slower), and `usable` (the lap itself is clean
    and starts clear of a car ahead on the road; no gap known = no car ahead). Vectorised: a lap x (driver, corner)
    grid shifted by each offset."""
    info = laps[["driver_code", "lap_number", "stint", "is_clean_lap"]].merge(
        gaps[["driver_code", "lap_number", "gap_on_track_start_sec"]], on=["driver_code", "lap_number"], how="left")
    info["usable"] = info["is_clean_lap"].astype(bool) & ~(info["gap_on_track_start_sec"] < CLEAR_GAP_SEC)
    rows = features[features["is_complete"].astype(bool)].merge(
        info[["driver_code", "lap_number", "stint", "usable"]], on=["driver_code", "lap_number"], how="left")
    rows["usable"] = rows["usable"].astype("boolean").fillna(False).astype(bool)
    if rows.empty:
        return rows.assign(loss_sec=np.nan, min_speed_drop_kmh=np.nan)
    first, last = int(rows["lap_number"].min()), int(rows["lap_number"].max())
    lap_index = pd.RangeIndex(first - 3, last + 4)
    keys = ["driver_code", "corner_order"]

    def grid(column, only_usable=True):
        values = rows[column].astype(float).where(rows["usable"]) if only_usable else rows[column].astype(float)
        return rows.assign(v=values).pivot_table(index="lap_number", columns=keys, values="v", aggfunc="first",
                                                 dropna=False).reindex(lap_index)

    times = grid("segment_time_sec")
    speeds = grid("min_speed_kmh").reindex(columns=times.columns)
    stints = grid("stint", only_usable=False).reindex(columns=times.columns)
    out = {}
    for name, values in (("time", times), ("speed", speeds)):
        stack = []
        for k in OFFSETS:
            shifted = values.shift(-k)
            same = stints.shift(-k).to_numpy() == stints.to_numpy()
            stack.append(np.where(same, shifted.to_numpy(), np.nan))
        stack = np.stack(stack)
        enough = np.sum(np.isfinite(stack), axis=0) >= MIN_NEIGHBOURS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns: no neighbours, NaN, as meant
            median = np.where(enough, np.nanmedian(stack, axis=0), np.nan)
        out[name] = pd.DataFrame(median, index=lap_index, columns=values.columns).stack(
            level=list(range(len(keys))), future_stack=True).rename(f"{name}_base")
    base = pd.concat(out.values(), axis=1).reset_index()
    base = base.rename(columns={base.columns[0]: "lap_number"})
    rows = rows.merge(base, on=["lap_number"] + keys, how="left")
    rows["loss_sec"] = rows["segment_time_sec"] - rows["time_base"]
    rows["min_speed_drop_kmh"] = rows["min_speed_kmh"] - rows["speed_base"]
    return rows.drop(columns=["time_base", "speed_base"])


def race_mistakes(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    """One race's usable corners with their loss (corner_losses), the corner's kind (slow / fast) and `mistake`.
    Empty if the race has no corner table (Hungary 2026)."""
    from src.telemetry import corner_features as cf, tyres
    path = lake.table_path(lake.GOLD, cf.CORNER_TABLE, year, round_number, "R", root)
    if not path.exists():
        return pd.DataFrame()
    features = lake.read_table(path)
    laps = lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))
    gaps = lake.read_table(lake.gold_features_path(year, round_number, "R", root))
    rows = corner_losses(features, laps, gaps)
    clean_keys = laps.loc[laps["is_clean_lap"].astype(bool), ["driver_code", "lap_number"]]
    rows["slow_corner"] = rows["corner_order"].isin(tyres.slow_corners(features, clean_keys))     # as step 5.4
    rows = rows[rows["usable"] & rows["loss_sec"].notna()]
    rows["mistake"] = rows["loss_sec"] >= MISTAKE_SEC
    columns = ["driver_code", "lap_number", "corner_order", "corner", "corner_distance_m", "slow_corner",
               "segment_time_sec", "loss_sec", "min_speed_kmh", "min_speed_drop_kmh", "mistake"]
    return rows[columns].assign(season=year, round=round_number)


def with_offences(corners: pd.DataFrame, offences: pd.DataFrame) -> pd.DataFrame:
    """Piece 2 against piece 3: each offence still standing with the loss at that corner on the lap the car ran wide,
    and whether it was a mistake. With NEXT LAP the deleted lap is the one after the excursion (a run-wide at the
    last corner: 37 of 54 are Spielberg's turn 10), so the corner is measured on the lap before."""
    o = standing(offences)
    o = o[o["lap_number"].notna()].copy()
    o["corner"] = o["turn"].astype(str)
    o["lap_number"] = o["lap_number"] - o["next_lap"].astype(bool).astype(int)
    c = corners.assign(corner=corners["corner"].astype(str), lap_number=corners["lap_number"].astype(float))
    return o.merge(c[["season", "round", "driver_code", "lap_number", "corner", "loss_sec", "mistake"]],
                   on=["season", "round", "driver_code", "lap_number", "corner"], how="inner")


def attack_laps(attacks: pd.DataFrame, overtakes: pd.DataFrame) -> pd.DataFrame:
    """One row per defender lap under attack (5.5's report `attacks`, dry races): passed by that attacker on this lap
    or on the next, from 5.5's racing passes (`overtakes`). Not from the attack's last lap: an attack ends PASSED for
    a pass anywhere up to the lap after it, and some hold two passes (one given back and taken again)."""
    racing = overtakes[overtakes["status"] == "racing"]
    pass_laps = set(zip(racing["season"], racing["round"], racing["passer"], racing["passed"],
                        racing["lap_number"].astype(int)))
    rows = []
    for a in attacks[~attacks["mixed"].astype(bool)].itertuples(index=False):
        pair = (a.season, getattr(a, "round"), a.attacker, a.defender)
        for lap in range(int(a.first_lap), int(a.last_lap) + 1):
            rows.append({"season": a.season, "round": getattr(a, "round"), "driver_code": a.defender,
                         "lap_number": lap, "passed_same_lap": pair + (lap,) in pass_laps,
                         "passed_next_lap": pair + (lap + 1,) in pass_laps})
    return pd.DataFrame(rows, columns=["season", "round", "driver_code", "lap_number", "passed_same_lap",
                                       "passed_next_lap"])


def mistakes_and_passes(corners: pd.DataFrame, attacks: pd.DataFrame, overtakes: pd.DataFrame) -> pd.DataFrame:
    """Defender laps under attack whose corners were measured, with and without a mistake: passed on the SAME lap,
    and on the NEXT lap (the mistake then came a whole lap before the pass: the only order that can make it a
    cause)."""
    per_lap = corners.groupby(["season", "round", "driver_code", "lap_number"])["mistake"].any().rename("mistake")
    laps = attack_laps(attacks, overtakes).merge(per_lap.reset_index(), on=["season", "round", "driver_code", "lap_number"],
                                      how="inner")
    table = laps.groupby("mistake").agg(laps=("passed_same_lap", "size"), passed_same=("passed_same_lap", "sum"),
                                        passed_next=("passed_next_lap", "sum"))
    table["same lap %"] = (100 * table["passed_same"] / table["laps"]).round(1)
    table["next lap %"] = (100 * table["passed_next"] / table["laps"]).round(1)
    return table


def mistake_against_pass(mistakes: pd.DataFrame, overtakes: pd.DataFrame) -> pd.Series:
    """For every racing pass (5.5's report `overtakes`) where the passed car made a mistake on that lap: the pass
    point minus its biggest mistake's corner (m, along the lap). Positive = the mistake came BEFORE the pass (it may
    have caused it); near 0 or negative = at or after (the pass caused the loss: a defensive line, then dirty air)."""
    passes = overtakes[(overtakes["status"] == "racing") & ~overtakes["mixed"].astype(bool)]
    m = mistakes.rename(columns={"corner": "mistake_corner"})
    joined = passes.merge(m, left_on=["season", "round", "passed", "lap_number"],
                          right_on=["season", "round", "driver_code", "lap_number"])
    biggest = joined.sort_values("loss_sec", ascending=False).drop_duplicates(
        ["season", "round", "passer", "passed", "lap_number"])
    return (biggest["lap_m"] - biggest["corner_distance_m"]).dropna().rename("pass_minus_mistake_m")


def passed_laps(overtakes: pd.DataFrame) -> pd.DataFrame:
    """(season, round, driver, lap) for every lap a car lost a place in a racing pass."""
    passes = overtakes[overtakes["status"] == "racing"]
    return passes[["season", "round", "passed", "lap_number"]].rename(columns={"passed": "driver_code"}).drop_duplicates()


def report_mistakes(seasons: Sequence[int], root: lake.PathLike) -> None:
    """Piece 3's command: reports corner_mistakes (every mistake) and corner_mistake_corners."""
    seasons = set(seasons)
    races = [(y, r) for y, r in lake.list_races(lake.SILVER, "laps", root) if y in seasons]
    parts = [race_mistakes(y, r, root) for y, r in races]
    corners = pd.concat([p for p in parts if len(p)], ignore_index=True)
    mistakes = corners[corners["mistake"]]
    drivers = corners.groupby(["season", "round"])["driver_code"].nunique().sum()
    print(f"{len(corners):,} corners measured (clean laps out of traffic) in {corners.groupby(['season', 'round']).ngroups} "
          f"races: {len(mistakes):,} mistakes ({1000 * len(mistakes) / len(corners):.1f} per 1,000 corners; "
          f"{len(mistakes) / drivers:.2f} per driver per race)")
    noise = corners["loss_sec"]
    print(f"  the loss at an ordinary corner: median {noise.median():+.3f} s, 95 % of corners under {noise.quantile(0.95):.3f} s")
    by_kind = corners.groupby("slow_corner")["mistake"].agg(["size", "sum", "mean"])
    print("  slow corners (< 150 km/h): %.1f per 1,000; fast: %.1f per 1,000" % (
        1000 * by_kind.loc[True, "mean"], 1000 * by_kind.loc[False, "mean"]))
    print(f"  a mistake's minimum speed against the driver's usual there: median {mistakes['min_speed_drop_kmh'].median():+.1f} km/h "
          f"(ordinary corners {corners.loc[~corners['mistake'], 'min_speed_drop_kmh'].median():+.1f}); median loss "
          f"{mistakes['loss_sec'].median():.2f} s")
    offences, _ = season_limits(seasons, root)
    joined = with_offences(corners, offences)
    rate = corners.assign(corner=corners["corner"].astype(str)).groupby(["season", "round", "corner"])["mistake"].mean()
    chance = rate.reindex(pd.MultiIndex.from_frame(joined[["season", "round", "corner"]])).mean()
    print(f"\ntrack-limits offences measured at their corner ({len(joined)}): a mistake there on that lap "
          f"{100 * joined['mistake'].mean():.0f} % (chance at those corners {100 * chance:.1f} %); median loss "
          f"{joined['loss_sec'].median():+.3f} s")
    circuit = offences[["season", "round", "circuit"]].drop_duplicates()
    joined = joined.drop(columns="circuit").merge(circuit, on=["season", "round"], how="left")
    top = joined.groupby(["circuit", "corner"]).agg(offences=("mistake", "size"), with_mistake_pct=("mistake", "mean"),
                                                   loss_median=("loss_sec", "median"))
    top = top[top["offences"] >= 15].sort_values("offences", ascending=False)
    top["with_mistake_pct"] = (100 * top["with_mistake_pct"]).round(0)
    print(top.round(3).to_string())
    if lake.report_path("attacks", root).exists() and lake.report_path("overtakes", root).exists():
        attacks = lake.read_report("attacks", root)
        overtakes = lake.read_report("overtakes", root)
        attacks, overtakes = attacks[attacks["season"].isin(seasons)], overtakes[overtakes["season"].isin(seasons)]
        print("\ndefender laps under attack (5.5), passed on the same lap / the next:\n"
              + mistakes_and_passes(corners, attacks, overtakes).to_string())
        where = mistake_against_pass(mistakes, overtakes)
        print(f"racing passes where the passed car made a mistake that lap ({len(where)}): the mistake more than 100 m "
              f"BEFORE the pass {100 * (where > 100).mean():.0f} %, within 100 m {100 * (where.abs() <= 100).mean():.0f} %, "
              f"more than 100 m AFTER {100 * (where < -100).mean():.0f} %")
        lost = passed_laps(overtakes).assign(was_passed=True)
        flagged = mistakes.merge(lost, on=["season", "round", "driver_code", "lap_number"], how="left")
        own = int(flagged["was_passed"].isna().sum())
        print(f"mistakes on a lap the car was NOT passed: {own:,} of {len(mistakes):,} "
              f"({own / drivers:.2f} per driver per race)")
    places = mistakes.merge(circuit, on=["season", "round"], how="left").groupby(["circuit", "corner"]).size()
    passes = corners.merge(circuit, on=["season", "round"], how="left").groupby(["circuit", "corner"]).size()
    table = pd.DataFrame({"mistakes": places, "corners": passes}).fillna(0)
    table["per 1,000"] = (1000 * table["mistakes"] / table["corners"]).round(1)
    table = table[table["corners"] >= 500].sort_values("per 1,000", ascending=False).reset_index()
    print("\nthe corners with the most mistakes per 1,000 times taken (500+ measured):\n" + table.head(10).to_string(index=False))
    print(f"\nreports: {lake.write_report(mistakes, 'corner_mistakes', root)}, "
          f"{lake.write_report(table, 'corner_mistake_corners', root)}")


PIECES = ("pits", "limits", "mistakes")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5.6: events (pit stops, track limits, corner mistakes)")
    parser.add_argument("--season", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--piece", choices=PIECES + ("all",), default="all")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args(argv)
    for piece, run in (("pits", report_pits), ("limits", report_limits), ("mistakes", report_mistakes)):
        if args.piece in (piece, "all"):
            print(f"\n=== {piece} ===")
            run(args.season, args.lake)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
