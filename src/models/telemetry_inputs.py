"""
Telemetry in the lap-time model (src/models/telemetry_inputs.py) - Phase 5 step 5.7

Phase 5's "done when": a telemetry feature improves the pace model, or it is dropped. This module gives the boosted rung
(Phase 3's rung 4) what the telemetry says about HOW LAP N WAS DRIVEN, and measures whether it helps.

THE INPUTS (Rohan's pick, 2026-12-03), each a CHANGE against the driver's own recent laps in this race:
    driven        lift-and-coast share, full-throttle share, brake share, top speed (Gold lap_telemetry, step 5.2)
    slow corners  the mean of corner and exit speed over the race's slow corners (step 5.4's slow_speed)

WHY A CHANGE AND NOT THE VALUE. A lap at Monza is ~80 % full throttle, at Monaco ~40 %. Given the raw share the trees
would learn which circuit it is, as they did with the weather in Phase 3 (in the trees, out of sample worse: 0.403 ->
0.411). The change against the driver's own last laps ("this lap he coasted 5 % more than his recent laps") means the
same thing everywhere.

    change on lap N = value on lap N - median of the value over the driver's previous RECENT_LAPS clean laps
                      (at least MIN_RECENT of them; else unknown)

Every change uses lap N and earlier laps only (known when lap N ends: the pipeline's rule 5). evaluate.future_leaks,
which rebuilds predictions from races cut short and requires them identical, checks it. One input is NOT built from
lap N and earlier alone: WHICH corners are slow (step 5.4: the median speed at each corner over the race's clean laps
under 150 km/h). That is a property of the circuit, the same every year, and the leak check passes, but it is computed
from the race itself: a weak point, named.

The raw values are joined to the laps when they are loaded (load_laps): Gold lap features + these columns. The
CHANGES are computed inside the model (BoostedTelemetry.features) from the laps it is given, so a race cut short
gives the same changes for the laps it still has.

    python -m src.models.telemetry_inputs            # 2023-24, cross-validated: each input group added, scored
"""

from __future__ import annotations

import argparse
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.analytics.laps import classify_laps
from src.models import boosted, evaluate
from src.models.linear import driver_race
from src.pipeline import lake
from src.telemetry import corner_features as cf
from src.telemetry import tyres

DRIVEN = ("coast_share", "full_throttle_share", "brake_share", "top_speed_kmh")
SLOW = ("slow_speed_kmh",)
RAW_COLUMNS = DRIVEN + SLOW
RECENT_LAPS = 5              # the driver's baseline: his last 5 clean laps ...
MIN_RECENT = 3               # ... at least 3 of them, else the change is unknown
GROUPS = {"driven": DRIVEN, "slow corners": SLOW, "both": RAW_COLUMNS}
REPORT = "pace_model_telemetry"


def change_name(column: str) -> str:
    return f"{column}_change"


# --- the raw values, per lap ---------------------------------------------------------------------------------------

def race_telemetry(year: int, round_number: int, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    """Per driver and lap: the RAW_COLUMNS of one race (NaN where the lap's telemetry is not whole). Empty if the race
    has no corner tables."""
    lap_path = lake.table_path(lake.GOLD, cf.LAP_TABLE, year, round_number, "R", root)
    corner_path = lake.table_path(lake.GOLD, cf.CORNER_TABLE, year, round_number, "R", root)
    if not lap_path.exists() or not corner_path.exists():
        return pd.DataFrame(columns=["driver_code", "lap_number", *RAW_COLUMNS])
    laps = lake.read_table(lap_path)
    for column in DRIVEN:
        laps.loc[~laps["is_complete"].astype(bool), column] = np.nan    # a lap that is not whole has no shares
    features = lake.read_table(corner_path)
    silver = lake.read_table(lake.table_path(lake.SILVER, "laps", year, round_number, "R", root))
    classified = classify_laps(silver)
    clean = classified.loc[classified["is_clean_lap"].astype(bool), ["driver_code", "lap_number"]]
    slow = tyres.slow_speed(features, tyres.slow_corners(features, clean))
    out = laps[["driver_code", "lap_number", *DRIVEN]].merge(slow, on=["driver_code", "lap_number"], how="left")
    out["lap_number"] = out["lap_number"].astype(int)
    return out[["driver_code", "lap_number", *RAW_COLUMNS]]


def with_telemetry(laps: pd.DataFrame, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    """The laps (evaluate.load_laps) with RAW_COLUMNS joined on (season, round, driver, lap); NaN where unknown."""
    parts = []
    for year, round_number in evaluate.races_of(laps):
        t = race_telemetry(year, round_number, root)
        if len(t):                                  # a race without corner tables adds nothing (all unknown)
            parts.append(t.assign(season=year, round=round_number))
    tel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["season", "round", "driver_code",
                                                                                  "lap_number", *RAW_COLUMNS])
    tel = tel.astype({"season": int, "round": int, "lap_number": int})
    out = laps.merge(tel, on=["season", "round", "driver_code", "lap_number"], how="left")
    out.index = laps.index
    return out


def load_laps(seasons: Iterable[int] = evaluate.DEVELOPMENT_SEASONS, root: lake.PathLike = lake.DEFAULT_LAKE_ROOT,
              open_test_set: bool = False) -> pd.DataFrame:
    """evaluate.load_laps (the same lock on the test seasons) with the telemetry columns."""
    return with_telemetry(evaluate.load_laps(seasons, root, open_test_set), root)


# --- the changes, inside the model ---------------------------------------------------------------------------------

def changes(laps: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """For each column: lap N's value minus the median over the driver's previous RECENT_LAPS clean laps in this race
    (MIN_RECENT or more with a value, else NaN). "Previous" means before lap N: lap N's own value is never in its
    baseline, whether lap N is clean or not. Uses lap N and earlier laps only."""
    order = laps.sort_values(["season", "round", "driver_code", "lap_number"], kind="stable").index
    ordered = laps.loc[order]
    key = driver_race(ordered)
    clean = ordered["is_clean_lap"].astype(bool)
    out = pd.DataFrame(index=order)
    for column in columns:
        values = ordered.loc[clean, column].astype(float)
        groups = key[clean]
        # at each clean lap: the median of the clean laps up to and including it ...
        upto = values.groupby(groups).transform(lambda s: s.rolling(RECENT_LAPS, min_periods=MIN_RECENT).median())
        # ... and of the clean laps before it
        before = values.groupby(groups).transform(
            lambda s: s.shift(1).rolling(RECENT_LAPS, min_periods=MIN_RECENT).median())
        # a lap that is not clean takes the "up to" median of the latest clean lap before it; where that clean lap
        # had too few values (NaN), so does the lap: inf marks it through the fill, then turns back into NaN
        carried = pd.Series(np.nan, index=order)
        carried[clean] = upto.fillna(np.inf)
        carried = carried.groupby(key).ffill().replace(np.inf, np.nan)
        base = carried.copy()
        base[clean] = before
        out[change_name(column)] = ordered[column].astype(float) - base
    return out.reindex(laps.index)


class BoostedTelemetry(boosted.Boosted):
    """Rung 4 with the changes of some telemetry columns as extra inputs (both of its models)."""

    def __init__(self, columns: Sequence[str] = RAW_COLUMNS, name: Optional[str] = None) -> None:
        super().__init__()
        self.columns = tuple(columns)
        self.name = name or "boosted + " + ", ".join(self.columns)
        self.extra = [change_name(c) for c in self.columns]

    def _features(self, laps: pd.DataFrame, inputs: pd.DataFrame, laps_ahead: int) -> pd.DataFrame:
        f = boosted.features(laps, inputs, laps_ahead)
        return f.join(changes(laps, self.columns).astype(float))

    def fit(self, train_laps: pd.DataFrame) -> "BoostedTelemetry":
        self.rung3 = boosted.StateSpace().fit(train_laps)
        inputs = boosted.rung3_inputs(self.rung3, train_laps)
        for model, horizons, columns, params in (
                ("next_lap", [1], boosted.NEXT_LAP_FEATURES, boosted.NEXT_LAP_PARAMS),
                ("ahead", range(2, boosted.AHEAD_TRAINED_LAPS + 1), boosted.AHEAD_FEATURES, boosted.AHEAD_PARAMS)):
            X, y, where = self._training_table(train_laps, inputs, horizons)
            fitted, trees = boosted.fit_correction(X[list(columns) + self.extra], y, where, params)
            setattr(self, model, fitted)
            self.trees["next lap" if model == "next_lap" else "ahead"] = trees
        return self

    def _training_table(self, laps: pd.DataFrame, inputs: pd.DataFrame, horizons: Sequence[int]):
        X, y, where = [], [], []
        for k in horizons:
            rows, error = boosted.rung3_errors(self.rung3, laps, k)
            X.append(self._features(laps, inputs, k)[rows])
            y.append(error[rows])
            where.append(laps.loc[rows, ["season", "round"]])
        return (pd.concat(X, ignore_index=True), pd.concat(y, ignore_index=True),
                pd.concat(where, ignore_index=True))

    def correction(self, laps: pd.DataFrame, laps_ahead: int = 1) -> pd.Series:
        model, columns = ((self.next_lap, boosted.NEXT_LAP_FEATURES) if laps_ahead == 1
                          else (self.ahead, boosted.AHEAD_FEATURES))
        correction = pd.Series(0.0, index=laps.index, name="correction_sec")
        slick = ~laps["is_wet_tyre"].astype(bool)
        if model is None or not slick.any():
            return correction
        X = self._features(laps, boosted.rung3_inputs(self.rung3, laps), laps_ahead)
        correction[slick] = model.predict(X.loc[slick, list(columns) + self.extra])
        return correction

    def importance(self) -> pd.DataFrame:
        table = pd.DataFrame(index=pd.Index(boosted.AHEAD_FEATURES + self.extra, name="input"))
        for label, model in (("next lap %", self.next_lap), ("2-10 laps ahead %", self.ahead)):
            gain = pd.Series(np.nan, index=table.index) if model is None else \
                pd.Series(model.feature_importance("gain"), index=model.feature_name())
            table[label] = 100 * gain / gain.sum() if gain.sum() > 0 else 0.0
        return table.fillna(0.0).sort_values(list(table.columns), ascending=False).round(1)


# --- command line --------------------------------------------------------------------------------------------------

HORIZONS = (1, 10)


def known_share(laps: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Of the scored dry laps, the share whose lap N has each change known."""
    c = changes(laps, columns)
    scored = laps["scored"].astype(bool) & ~laps["is_wet_tyre"].astype(bool)
    return c[scored].notna().mean()


def makers():
    """Boosted, then boosted with each input group (the order of every table)."""
    return [boosted.Boosted] + [lambda g=g, c=c: BoostedTelemetry(c, f"boosted + {g}") for g, c in GROUPS.items()]


def steadiness(laps: pd.DataFrame) -> float:
    """How much two clean dry laps in a row by the same driver differ (mean absolute, s): how predictable a season
    is before any model. Compare models within a season, not across seasons (Phase 3's lesson)."""
    ordered = laps.sort_values(["season", "round", "driver_code", "lap_number"])
    key = driver_race(ordered)
    ok = ordered["is_clean_lap"].astype(bool) & ~ordered["is_wet_tyre"].astype(bool)
    previous = ordered.groupby(key)[["lap_time_sec", "lap_number"]].shift(1)
    prev_ok = ok.groupby(key).shift(1, fill_value=False).astype(bool)
    pair = ok & prev_ok & (ordered["lap_number"] - previous["lap_number"] == 1)
    return float((ordered["lap_time_sec"] - previous["lap_time_sec"])[pair].abs().mean())


def open_new_era(root: lake.PathLike = lake.DEFAULT_LAKE_ROOT) -> pd.DataFrame:
    """THE ONE-TIME TEST: every model fitted once on 2023-24, scored on 2026 (opens it). The decision: boosted + both
    against boosted, one lap ahead; "better" keeps the inputs, anything else drops them."""
    from src.models.holdout import race_table

    train = load_laps(evaluate.DEVELOPMENT_SEASONS, root)
    test = load_laps(evaluate.NEW_ERA_SEASONS, root, open_test_set=True)
    print(f"2026: {len(evaluate.races_of(test))} races, {len(test):,} laps. Fitted once on the "
          f"{len(evaluate.races_of(train))} races of 2023-24.")
    print(f"two clean dry laps in a row differ by {steadiness(test):.3f} s in 2026 "
          f"({steadiness(train):.3f} in 2023-24)")
    print("changes known on scored dry laps:\n" + known_share(test, RAW_COLUMNS).round(3).to_string())
    cards = evaluate.held_out_scorecards(makers(), train, test)
    base = boosted.Boosted.name
    rows = []
    for name, by_k in cards.items():
        for k, card in by_k.items():
            row = {"model": name, "laps_ahead": k, "dry_laps": len(card.dry_errors()), "dry_mae": card.dry_mae,
                   "low": card.dry_interval[0], "high": card.dry_interval[1]}
            if name != base:
                c = evaluate.compare(cards[base][k], card)
                row.update({"vs_boosted": c["difference"], "vs_low": c["low"], "vs_high": c["high"],
                            "verdict": c["verdict"]})
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["laps_ahead", "model"], kind="stable")
    print("\n" + table.round(4).to_string(index=False))
    races = race_table(cards)
    races["both - boosted"] = races["boosted + both"] - races[base]
    with pd.option_context("display.width", 200):
        print("\nDry MAE one lap ahead, race by race:\n" + races.round(3).to_string(index=False))
    better = int((races["both - boosted"] < 0).sum())
    decision = evaluate.compare(cards[base][1], cards["boosted + both"][1])
    kept = decision["verdict"] == "better"
    print(f"\nboosted + both better in {better} of {len(races)} races.")
    print(f"THE DECISION (fixed before opening): boosted + both vs boosted, 1 lap ahead: "
          f"{decision['old_mae']:.4f} -> {decision['new_mae']:.4f} s, {decision['difference']:+.4f} "
          f"({decision['low']:+.4f} to {decision['high']:+.4f}): {decision['verdict']} -> "
          f"telemetry inputs {'KEPT' if kept else 'DROPPED'}")
    print(f"\nreports: {lake.write_report(table, REPORT + '_2026', root)}, "
          f"{lake.write_report(races, REPORT + '_2026_races', root)}")
    return table


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5.7: does telemetry improve the boosted lap-time model?")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    parser.add_argument("--open-2026", action="store_true",
                        help="THE ONE-TIME TEST: fit on 2023-24, score on 2026 (opens the locked season)")
    args = parser.parse_args(argv)
    if args.open_2026:
        open_new_era(args.lake)
        return 0
    laps = load_laps(evaluate.DEVELOPMENT_SEASONS, args.lake)
    print(f"{len(laps):,} laps, {len(evaluate.races_of(laps))} races (2023-24, cross-validated by race)")
    print("changes known on scored dry laps:\n" + known_share(laps, RAW_COLUMNS).round(3).to_string())
    cards = evaluate.horizon_scorecards(makers(), laps, HORIZONS)
    rows = []
    for name, by_k in cards.items():
        for k, card in by_k.items():
            row = {"model": name, "laps_ahead": k, "dry_mae": card.dry_mae, "low": card.dry_interval[0],
                   "high": card.dry_interval[1]}
            if name != boosted.Boosted.name:
                c = evaluate.compare(cards[boosted.Boosted.name][k], card)
                row.update({"vs_boosted": c["difference"], "vs_low": c["low"], "vs_high": c["high"],
                            "verdict": c["verdict"]})
            rows.append(row)
    table = pd.DataFrame(rows)
    print("\n" + table.round(4).to_string(index=False))
    path = lake.write_report(table, REPORT, args.lake)
    rung = BoostedTelemetry(RAW_COLUMNS, "boosted + both").fit(laps)
    print("\nwhat the trees use, fitted on all 2023-24 races (% of the gain):")
    print(rung.importance().head(12).to_string())
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
