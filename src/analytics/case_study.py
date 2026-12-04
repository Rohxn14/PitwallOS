"""
Phase 6.3: one race through the whole project (the case study, docs/case_study_hungary_2024.md).

Every number in the write-up comes from here: read from the lake and the reports, never typed in by hand, so the
write-up cannot drift from what the analytics say. Any development race works; Hungary 2024 is the default.

    python -m src.analytics.case_study                                   # Hungary 2024, PIA and NOR (~45 s)
    python -m src.analytics.case_study --season 2024 --round 13 --pair PIA NOR [--no-model] [--lake data]

Writes the report case_study_<season>_<round>.csv: one row per fact (section, quantity, value, source).

The pace models are fitted on every OTHER race of the development seasons and then predict this race, so the race is
never seen in training (2025 and 2026 are locked: evaluate.LOCKED_SEASONS).
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.analytics import race_overview
from src.models import evaluate
from src.models.boosted import Boosted
from src.models.persistence import Persistence
from src.pipeline import lake
from src.telemetry import compare

CASE = (2024, 13)
PAIR = ("PIA", "NOR")
SESSION = "R"
GIVE_AWAY_SEC = 2.0          # a clean lap this much slower than the driver's recent clean laps: time given away
RECENT_LAPS = 5              # ... the median of the previous 5 clean laps (at least 3)
MODELS: Tuple[Tuple[str, Callable[[], evaluate.Rung]], ...] = (("persistence", Persistence), ("boosted", Boosted))


# --- the race from its laps ---------------------------------------------------------------------

def silver_laps(season: int, round_number: int, root: str = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    return lake.read_table(lake.table_path(lake.SILVER, "laps", season, round_number, SESSION, root))


def order_changes(laps: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Who of a and b was ahead at the line, from the first lap both finished, and every lap after which that changed.
    Columns lap_number, ahead. Laps where either has no position are skipped."""
    pair = laps[laps["driver_code"].isin([a, b])]
    pos = pair.pivot_table(index="lap_number", columns="driver_code", values="position", aggfunc="first").astype(float)
    pos = pos.dropna(subset=[a, b]) if {a, b} <= set(pos.columns) else pos.iloc[0:0]
    if pos.empty:
        return pd.DataFrame({"lap_number": pd.Series(dtype=int), "ahead": pd.Series(dtype=object)})
    ahead = pd.Series(np.where(pos[a] < pos[b], a, b), index=pos.index)
    changed = ahead.ne(ahead.shift())
    return pd.DataFrame({"lap_number": ahead.index[changed].astype(int), "ahead": ahead[changed].to_numpy()})


def gap_at_line(laps: pd.DataFrame, a: str, b: str, without_pit_laps: bool = True) -> pd.Series:
    """Per lap, how long after a the car b crossed the line, in seconds: positive = a ahead on the road. Only laps both
    have an end for. without_pit_laps drops the laps where either car is in or out of the pits: between two cars' stops
    the gap at the line holds a ~20 s pit stop that one has made and the other has not yet (Hungary 2024: PIA "21 s
    ahead" at the end of lap 17, NOR's out-lap), which is real but says nothing about who is quicker."""
    pair = laps[laps["driver_code"].isin([a, b])]
    end = pair.pivot_table(index="lap_number", columns="driver_code", values="lap_end_sec", aggfunc="first")
    if not {a, b} <= set(end.columns):
        return pd.Series(dtype=float, name="gap_sec")
    gap = (end[b] - end[a]).dropna()
    if without_pit_laps:
        pit = pair[pair["is_in_lap"].astype(bool) | pair["is_out_lap"].astype(bool)]["lap_number"].unique()
        gap = gap[~gap.index.isin(pit)]
    return gap.rename("gap_sec")


def margin_at_flag(laps: pd.DataFrame, a: str, b: str, finished: Dict[str, int]) -> Union[float, str, None]:
    """How far a finished ahead of b. `finished`: laps completed by each car that took the flag (the official
    classification; a retired car is not in it). Same number of laps: the gap at the line on that lap, in seconds
    (negative: b ahead), pit laps included (a red-flag finish ends on in- and out-laps: Australia 2023). Different:
    '+N lap(s)' for the car with more laps, as a's lead ('-N lap(s)' if b had more). Either retired or disqualified,
    or the last lap has no end in Silver (Monza 2023: 7 finishers): None. Where Silver and the classification disagree
    on a car's laps (2026 round 9, SAI), the classification is the official word. Each car's
    OWN last lap: two lapped cars finish on lap 69 while the winner finishes lap 70 (Hungary 2024, SAR and BOT)."""
    if a not in finished or b not in finished:
        return None
    down = finished[a] - finished[b]
    if down:
        return f"{'+' if down > 0 else '-'}{abs(down)} lap{'s' if abs(down) > 1 else ''}"
    gap = gap_at_line(laps, a, b, without_pit_laps=False)
    return float(gap[finished[a]]) if finished[a] in gap.index else None


def laps_given_away(laps: pd.DataFrame, driver: str, threshold: float = GIVE_AWAY_SEC,
                    recent: int = RECENT_LAPS) -> pd.DataFrame:
    """The driver's clean laps at least `threshold` s slower than the median of his previous `recent` clean laps (at
    least 3): time lost for a reason other than the pits, a flag or the first lap. Columns lap_number, lap_time_sec,
    recent_sec, lost_sec."""
    own = laps[(laps["driver_code"] == driver) & laps["is_clean_lap"].astype(bool) & laps["lap_time_sec"].notna()]
    own = own.sort_values("lap_number")
    recent_sec = own["lap_time_sec"].rolling(recent, min_periods=3).median().shift(1)
    lost = own["lap_time_sec"] - recent_sec
    slow = lost >= threshold
    return pd.DataFrame({"lap_number": own.loc[slow, "lap_number"].astype(int), "lap_time_sec": own.loc[slow, "lap_time_sec"],
                         "recent_sec": recent_sec[slow].round(3), "lost_sec": lost[slow].round(3)}).reset_index(drop=True)


# --- the pace models on this race, never seen in training ------------------------------------------

def held_out_scores(season: int, round_number: int, root: str = lake.DEFAULT_LAKE_ROOT,
                    models: Sequence[Tuple[str, Callable[[], evaluate.Rung]]] = MODELS,
                    laps_ahead: int = 1) -> pd.DataFrame:
    """Each model fitted on every other development race, scored on this race's dry laps. Columns model, laps_ahead,
    laps, mae, median, p90, rmse, bias (seconds)."""
    if season not in evaluate.DEVELOPMENT_SEASONS:
        raise evaluate.SeasonLocked(f"{season} is not a development season: the case study's model check uses "
                                    f"{list(evaluate.DEVELOPMENT_SEASONS)} only.")
    laps = evaluate.load_laps(evaluate.DEVELOPMENT_SEASONS, root)
    test = evaluate.in_races(laps, [(season, round_number)])
    if not test.any():
        raise FileNotFoundError(f"No Gold lap features for {season} round {round_number} in '{root}'.")
    rows = []
    for name, make in models:
        predicted = evaluate.fit_and_predict(make, laps[~test], laps[test], laps_ahead)
        errors = evaluate.scored_errors(laps[test], predicted, laps_ahead)
        dry = errors.loc[errors["conditions"] == evaluate.DRY, "error_sec"]
        rows.append({"model": name, "laps_ahead": laps_ahead, **evaluate.error_summary(dry)})
    return pd.DataFrame(rows)


# --- the facts ------------------------------------------------------------------------------------

def _report(name: str, season: int, round_number: int, root: str) -> Optional[pd.DataFrame]:
    """This race's rows of a report, or None when the report is not in the lake (never a made-up value)."""
    try:
        table = lake.read_report(name, root)
    except FileNotFoundError:
        return None
    return table[(table["season"] == season) & (table["round"] == round_number)]


def facts(season: int = CASE[0], round_number: int = CASE[1], pair: Tuple[str, str] = PAIR,
          root: str = lake.DEFAULT_LAKE_ROOT, model: bool = True) -> pd.DataFrame:
    """Every number of the case study, one row each: section, quantity, value, source."""
    a, b = pair
    out: List[Dict] = []

    def add(section: str, quantity: str, value, source: str) -> None:
        if isinstance(value, (float, np.floating)):
            value = "unknown" if pd.isna(value) else int(value) if float(value).is_integer() else round(float(value), 3)
        out.append({"section": section, "quantity": quantity, "value": value, "source": source})

    def missing(section: str, report: str, command: str) -> None:
        add(section, f"{report}: not in this lake", f"run python -m {command}", "-")

    overview = race_overview.load_overview(season, round_number, SESSION, root)
    status, top = overview.status, overview.classification
    add("race", "event", f"{season} {status.event_name}", "Bronze manifest")
    add("race", "laps", status.total_laps, "Silver laps")
    for _, row in top.head(3).iterrows():
        add("race", f"P{int(row['position'])}", f"{row['driver_code']} ({row['team']}, from grid {row['grid']})", "Silver results")

    strategies = overview.strategies
    for _, row in strategies[strategies["driver_code"].isin(pair)].iterrows():
        add("race", f"{row['driver_code']}'s tyres (S soft, M medium, H hard)", row["strategy"], "Silver laps (overview)")

    laps = silver_laps(season, round_number, root)
    add("race", "laps driven, all cars", len(laps), "Silver laps")
    add("race", "clean laps", int(laps["is_clean_lap"].astype(bool).sum()), "Silver laps")
    status_known = laps["track_status"].dropna().astype(str)
    status_known = status_known[status_known != ""]
    add("race", "laps not green for the whole lap (a flag, safety car ...)",
        int((status_known.str.replace("1", "") != "").sum()), f"Silver laps ({len(status_known)} with a status)")

    for _, change in order_changes(laps, a, b).iterrows():
        add("pair", f"{change['ahead']} ahead of the other from lap", int(change["lap_number"]), "Silver positions")
    gap = gap_at_line(laps, a, b)
    for lead, who, other in ((gap.max() if len(gap) else np.nan, a, b), (-gap.min() if len(gap) else np.nan, b, a)):
        if lead > 0:                                   # only a driver who led at some point has a largest lead
            add("pair", f"largest lead of {who} over {other} at the line (pit laps left out), s", float(lead), "Silver lap ends")
    took_flag = top[top["finished"].astype(bool) & top["laps"].notna()]            # a finisher with no lap count: unknown
    finished = dict(zip(took_flag["driver_code"], took_flag["laps"].astype(int)))
    margin = margin_at_flag(laps, a, b, finished)
    if margin is not None:
        add("pair", f"{a}'s margin over {b} at the flag, s (or laps)", margin, "Silver lap ends, results")
    mistakes = _report("corner_mistakes", season, round_number, root)
    for driver in pair:
        for _, lap in laps_given_away(laps, driver).iterrows():
            n = int(lap["lap_number"])
            add("pair", f"{driver} lap {n} slower than his recent laps by, s", lap["lost_sec"], "Silver laps")
            if mistakes is not None:
                for _, m in mistakes[(mistakes["driver_code"] == driver) & (mistakes["lap_number"] == n)].iterrows():
                    add("pair", f"  {driver} lap {n}: time lost at turn {m['corner']}, s", float(m["loss_sec"]),
                        "corner_mistakes (telemetry)")

    report = _report("race_report", season, round_number, root)
    if report is None:
        missing("analytics", "race_report", "src.analytics.report")
    else:
        for _, row in report.iterrows():
            value = pd.to_numeric(row["value"], errors="coerce")
            spread = f", {row['uncertainty']}" if isinstance(row["uncertainty"], str) else ""
            text = row["value"] if isinstance(row["value"], str) else np.nan       # e.g. "none"; NaN stays unknown
            add("analytics", row["quantity"], float(value) if pd.notna(value) else text,
                f"race_report (step {row['step']}{spread})")

    undercuts = _report("undercuts", season, round_number, root)
    if undercuts is None:
        missing("strategy", "undercuts", "src.analytics.undercuts")
    else:
        for _, row in undercuts[undercuts["status"] == "attempt"].iterrows():
            add("strategy", f"undercut: {row['driver_code']} (in lap {row['in_lap']}) on {row['car_ahead']} "
                f"(in lap {int(row['car_ahead_in_lap'])}), {row['gap_before_sec']:.2f} s behind",
                f"worked {bool(row['worked'])}: gained {row['gain_sec']:.3f} s (stop {row['stop_gain_sec']:.2f}, "
                f"between {row['between_gain_sec']:.2f}, track {row['track_gain_sec']:.2f})", "undercuts")
            in_lap = int(row["in_lap"])
            ages = laps[(laps["lap_number"] == in_lap) & laps["driver_code"].isin([row["driver_code"], row["car_ahead"]])]
            ages = dict(zip(ages["driver_code"], ages["tyre_life"]))
            age = lambda d: "unknown" if pd.isna(ages.get(d, np.nan)) else f"{int(ages[d])} laps old"
            add("strategy", f"  tyres on lap {in_lap}, when {row['driver_code']} stopped",
                f"{row['driver_code']} {row['compound_before']} {age(row['driver_code'])} -> {row['compound_after']}; "
                f"{row['car_ahead']} {row['car_ahead_compound_before']} {age(row['car_ahead'])} "
                f"(-> {row['car_ahead_compound_after']} on lap {int(row['car_ahead_in_lap'])})", "Silver laps, undercuts")

    stops = _report("pit_stops", season, round_number, root)
    if stops is not None:
        for _, row in stops[stops["driver_code"].isin(pair)].iterrows():
            seconds = lambda x: "unknown" if pd.isna(x) else f"{float(x):.1f}"        # 2023 rounds 1-6: no pit table
            add("strategy", f"{row['driver_code']} stop on lap {row['lap_number']}: pit lane / stationary, s",
                f"{seconds(row['pit_lane_time_sec'])} / {seconds(row['stationary_sec'])}", "pit_stops (stationary from telemetry)")

    try:
        race = compare.load_race(season, round_number, SESSION, root)
    except compare.NotComparable:
        missing("pace", "corner telemetry (Gold corner_features)", "src.pipeline.runner --year Y --round R")
    else:
        deleted = set(laps.loc[laps["driver_code"].isin(pair) & laps["is_deleted"].fillna(False).astype(bool),
                               "lap_number"].astype(int))
        limits = _report("track_limits", season, round_number, root)     # fuller: Silver misses some deletions
        if limits is not None:
            standing = limits[limits["driver_code"].isin(pair) & ~limits["reinstated"].fillna(False).astype(bool)]
            deleted |= set(standing["lap_number"].dropna().astype(int))
        full = compare.compare(race.features, race.lap_table, a, b)
        deleted &= set(full.laps)                                         # only deleted laps that were paired
        kept = (race.features[~race.features["lap_number"].isin(deleted)],
                race.lap_table[~race.lap_table["lap_number"].isin(deleted)])
        versions = [("paired laps", (race.features, race.lap_table))]
        if deleted:
            versions.append(("paired laps without deleted ones", kept))
        for label, (features, lap_table) in versions:
            result = full if label == "paired laps" else compare.compare(features, lap_table, a, b)
            slow = -result.slow_gap_sec()
            add("pace", f"{a}'s lead per lap over {b}, {label} ({len(result.laps)}): mean / median, s",
                f"{-result.lap_gap_mean_sec:+.3f} / {-result.lap_gap_median_sec:+.3f}", "corner telemetry (compare)")
            add("pace", f"  of which corners under {compare.SLOW_KMH:.0f} km/h / faster corners, s",
                f"{slow:+.3f} / {-result.lap_gap_mean_sec - slow:+.3f}", "corner telemetry (compare)")
            add("pace", f"  corners {a} won (of {len(result.corners)})", result.corners_won_by_a, "corner telemetry (compare)")
        if deleted:
            add("pace", f"deleted paired laps of {a} or {b} (left out above)", ", ".join(map(str, sorted(deleted))),
                "Silver laps, track_limits")

    passes = _report("overtakes", season, round_number, root)
    if passes is not None:
        racing = passes[passes["status"] == "racing"]
        add("racing", "racing passes (not pit stops, not lap 1)", len(racing), "overtakes")
        add("racing", "racing passes at a DRS zone", int(racing["in_drs_zone"].astype(bool).sum()), "overtakes")
        for _, row in passes[passes["passer"].isin(pair) & passes["passed"].isin(pair)].iterrows():
            add("racing", f"{row['passer']} passes {row['passed']}", f"lap {row['lap_number']}, turn {row['corner']}, "
                f"{row['status']}, DRS {'open' if row['with_drs'] else 'closed'}", "overtakes")
    for name, label in (("corner_mistakes", "corner mistakes (0.3 s+ lost at one corner)"),
                        ("track_limits", "laps deleted for track limits")):
        table = _report(name, season, round_number, root)
        if table is not None:
            add("events", label, len(table), name)

    try:
        air = lake.read_report("dirty_air", root)
    except FileNotFoundError:
        air = None
    everything = None
    try:
        everything = lake.read_report("overtakes", root)
    except FileNotFoundError:
        pass
    if air is not None and everything is not None:
        dry_races = air.loc[~air["mixed"].astype(bool) & (air["season"] == season), ["season", "round"]]
        counts = (everything[everything["status"] == "racing"].groupby(["season", "round"]).size()
                  .reindex(pd.MultiIndex.from_frame(dry_races), fill_value=0))
        add("racing", f"racing passes in the median dry race of {season}",
            f"{counts.median():.0f} ({len(counts)} dry races)", "overtakes, dirty_air (wet races out)")
    if air is not None:
        dry = air[~air["mixed"].astype(bool)]
        this = dry[(dry["season"] == season) & (dry["round"] == round_number)]
        if len(this):
            beta = float(this["beta"].iloc[0])
            add("analytics", "cost of following: rank among dry races (1 = costliest)",
                f"{int((dry['beta'] > beta).sum()) + 1} of {len(dry)} (median race {dry['beta'].median():.3f} s per lap)",
                "dirty_air")

    if model:
        for _, row in held_out_scores(season, round_number, root).iterrows():
            add("model", f"{row['model']}: next-lap error on this race's dry laps (mean / median), s",
                f"{row['mae']:.3f} / {row['median']:.3f} on {int(row['laps'])} laps",
                "fitted on every other 2023-24 race")
        try:
            kit = lake.read_report(f"reproduce_{season}", root)
        except FileNotFoundError:
            kit = None
        if kit is not None:
            for _, row in kit[(kit["laps_ahead"] == 1) & kit["rung"].isin([name for name, _ in MODELS])].iterrows():
                add("model", f"{row['rung']}: the same over the whole {season} season (5-fold), s",
                    f"{row['dry_mae']:.3f} on {int(row['laps'])} laps", f"reproduce_{season}")
    return pd.DataFrame(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="One race through the whole project: every number of the case study.")
    parser.add_argument("--season", type=int, default=CASE[0])
    parser.add_argument("--round", type=int, default=CASE[1], dest="round_number")
    parser.add_argument("--pair", nargs=2, default=list(PAIR), metavar=("A", "B"))
    parser.add_argument("--no-model", action="store_true", help="skip fitting the pace models (~40 s)")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args(argv)
    table = facts(args.season, args.round_number, tuple(args.pair), args.lake, model=not args.no_model)
    path = lake.write_report(table, f"case_study_{args.season}_{args.round_number}", args.lake)
    with pd.option_context("display.max_colwidth", 120, "display.width", 250):
        for section, rows in table.groupby("section", sort=False):
            print(f"\n{section}")
            print(rows[["quantity", "value"]].to_string(index=False, header=False))
    print(f"\nWritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
