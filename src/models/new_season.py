"""
A new season (Phase 6.4): do the terms a model learns from last season still hold in the next one, and does adding
the new season's races as they finish help?

Why this question, and not "who is fast in a new season": the next-lap models never carry a driver's pace from one
race to another (linear.py: the base pace "is this car and driver on this day"; it is read from the driver's own
clean laps; boosted has no driver or team input). What training learns is the shared physics, tyre wear, compounds,
fuel, traffic, and boosted's corrections. Those could change between seasons (new cars, new tyres): this module
measures whether that costs accuracy. Development seasons only (2023 and 2024; 2025 and 2026 are locked).

Each race of the new season is predicted four times, from four trainings:

    last season only    every race of last season (one fit, the same for every race)
    same season only    every other race of the new season
    walk forward        last season + the new season's races BEFORE this one (real use)
    every other race    every other race of both seasons (leave one race out)

Same laps, different trainings: each difference is the training alone. Two contrasts, each with a 95 % interval
from resampling whole races (the same races for both sides):

    season transfer     last season only - same season only: other season against this season, about the same
                        number of races (22 against 23). The clean test of "does it carry over".
    walk forward        walk forward - every other race: what real use costs. It also mixes in "less data" (22-45
                        races against 45) and fades to nothing by the last race (the two trainings become the
                        same), so it is an upper bound on the cost early in a season, not a clean test.

history_curve: every race of the new season, trained on the last n races of last season: does more data help.
Persistence learns nothing; it is the control (every training gives it the same error).

    python -m src.models.new_season                                         # ~40 min; writes the three reports
    python -m src.models.new_season --rungs persistence linear --no-curve   # ~20 s, prints only
Reports (only from a full run, so a quick look never overwrites the full numbers): new_season_races.csv (one row per
rung, race, training), new_season_summary.csv, new_season_curve.csv.
"""

from __future__ import annotations

import argparse
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.models import evaluate
from src.models.boosted import Boosted
from src.models.linear import LinearDecomposition
from src.models.persistence import Persistence
from src.pipeline import lake

NEW_SEASON, LAST_SEASON = 2024, 2023
RUNGS: Dict[str, Callable[[], evaluate.Rung]] = {"persistence": Persistence, "linear": LinearDecomposition,
                                                  "boosted": Boosted}
CURVE_SIZES = (1, 2, 4, 8, 16, 22)          # races of last season, the most recent ones
LAST_ONLY, SAME_ONLY = "last season only", "same season only"
WALK_FORWARD, EVERY_OTHER = "walk forward", "every other race"
CONTRASTS = (("season transfer", LAST_ONLY, SAME_ONLY), ("walk forward", WALK_FORWARD, EVERY_OTHER))
PHASES = ((1, 5), (6, 12), (13, 99))        # races of the new season, for the summary
MIN_RACES_FOR_INTERVAL = 5                  # fewer races: no interval (a bootstrap of 1-4 races is no evidence)


def check_seasons(*seasons: int) -> None:
    """Only development seasons: a design question is never answered on a locked season."""
    for season in seasons:
        if season not in evaluate.DEVELOPMENT_SEASONS:
            raise evaluate.SeasonLocked(f"{season} is not a development season: this study uses "
                                        f"{list(evaluate.DEVELOPMENT_SEASONS)} only.")


def dry_errors(make: Callable[[], evaluate.Rung], train: pd.DataFrame, test: pd.DataFrame,
               laps_ahead: int = 1) -> pd.DataFrame:
    """The test laps' dry scored errors (season, round, abs_error) from a fresh rung fitted on `train`."""
    predicted = evaluate.fit_and_predict(make, train, test, laps_ahead)
    errors = evaluate.scored_errors(test, predicted, laps_ahead)
    dry = errors[errors["conditions"] == evaluate.DRY]
    return pd.DataFrame({"season": dry["season"], "round": dry["round"], "abs_error": dry["error_sec"].abs()})


def _row(rung: str, race: Tuple[int, int], index: int, training: str, trained_races: int,
         errors: pd.Series) -> Dict:
    return {"rung": rung, "season": race[0], "round": race[1], "race_index": index, "training": training,
            "trained_races": trained_races, "dry_laps": len(errors), "abs_error_sum": float(errors.sum()),
            "mae": float(errors.mean()) if len(errors) else np.nan}


def race_errors(laps: pd.DataFrame, rungs: Dict[str, Callable[[], evaluate.Rung]] = RUNGS,
                new_season: int = NEW_SEASON, last_season: int = LAST_SEASON, laps_ahead: int = 1,
                progress: Optional[Callable[[str], None]] = None) -> pd.DataFrame:
    """One row per rung, race of the new season and training (the four in the module's docstring): race_index (1 =
    the season's first race), trained_races, dry_laps, abs_error_sum, mae (NaN for a race with no dry laps)."""
    check_seasons(new_season, last_season)
    laps = laps[laps["season"].isin([new_season, last_season])]
    all_races = evaluate.races_of(laps)
    new_races = sorted(r for r in all_races if r[0] == new_season)
    history = evaluate.in_races(laps, [r for r in all_races if r[0] == last_season])
    new_mask = evaluate.in_races(laps, new_races)
    rows: List[Dict] = []
    for name, make in rungs.items():                         # last season only: one fit predicts every new race
        errors = dry_errors(make, laps[history], laps[new_mask], laps_ahead)
        for index, race in enumerate(new_races, start=1):
            mine = errors.loc[(errors["season"] == race[0]) & (errors["round"] == race[1]), "abs_error"]
            rows.append(_row(name, race, index, LAST_ONLY, len(all_races) - len(new_races), mine))
    for index, race in enumerate(new_races, start=1):
        test_mask = evaluate.in_races(laps, [race])
        earlier = evaluate.in_races(laps, new_races[:index - 1])
        trainings = {WALK_FORWARD: history | earlier, EVERY_OTHER: ~test_mask, SAME_ONLY: new_mask & ~test_mask}
        for name, make in rungs.items():
            for training, mask in trainings.items():
                errors = dry_errors(make, laps[mask], laps[test_mask], laps_ahead)["abs_error"]
                rows.append(_row(name, race, index, training, len(evaluate.races_of(laps[mask])), errors))
        if progress:
            progress(f"race {index} of {len(new_races)} ({race[0]} round {race[1]})")
    return pd.DataFrame(rows)


def history_curve(laps: pd.DataFrame, rungs: Dict[str, Callable[[], evaluate.Rung]] = RUNGS,
                  new_season: int = NEW_SEASON, last_season: int = LAST_SEASON, sizes: Sequence[int] = CURVE_SIZES,
                  laps_ahead: int = 1) -> pd.DataFrame:
    """Every race of the new season, trained on the last n races of last season (the latest first). One row per rung
    and n: history_races, first_round (the earliest race used), dry_laps, mae. Sizes beyond the season are left out
    (the caller can see which: they have no row)."""
    check_seasons(new_season, last_season)
    if any(n < 1 for n in sizes):
        raise ValueError(f"history sizes must be at least 1 race: {list(sizes)}")
    old = sorted(r for r in evaluate.races_of(laps) if r[0] == last_season)
    test_mask = evaluate.in_races(laps, [r for r in evaluate.races_of(laps) if r[0] == new_season])
    rows = []
    for n in sizes:
        if n > len(old):
            continue
        used = old[-n:]
        train = laps[evaluate.in_races(laps, used)]
        for name, make in rungs.items():
            errors = dry_errors(make, train, laps[test_mask], laps_ahead)["abs_error"]
            rows.append({"rung": name, "history_races": n, "first_round": used[0][1], "dry_laps": len(errors),
                         "mae": float(errors.mean())})
    return pd.DataFrame(rows, columns=["rung", "history_races", "first_round", "dry_laps", "mae"])


def pooled(rows: pd.DataFrame) -> float:
    """MAE over all the laps of these race rows (each lap counts once, as the harness's MAE does)."""
    return float(rows["abs_error_sum"].sum() / rows["dry_laps"].sum())


def penalty(races: pd.DataFrame, rung: str, a: str, b: str, first: int = 1, last: int = 99,
            samples: int = evaluate.BOOTSTRAP_SAMPLES, seed: int = evaluate.BOOTSTRAP_SEED,
            min_races: int = MIN_RACES_FOR_INTERVAL) -> Dict:
    """Training a minus training b, pooled MAE over the new season's races first..last that have dry laps, with a
    95 % interval from resampling whole races (the same draws for both: paired). Under min_races races: no interval,
    never 'clear'."""
    mine = races[(races["rung"] == rung) & races["race_index"].between(first, last) & (races["dry_laps"] > 0)]
    wide = mine.pivot_table(index="race_index", columns="training", values=["abs_error_sum", "dry_laps"])
    sums, counts = wide["abs_error_sum"], wide["dry_laps"]
    mae_a, mae_b = sums[a].sum() / counts[a].sum(), sums[b].sum() / counts[b].sum()
    low = high = np.nan
    if len(wide) >= min_races:
        draws = evaluate.draw_races(len(wide), samples, seed)
        diff = (sums[a].to_numpy()[draws].sum(1) / counts[a].to_numpy()[draws].sum(1)
                - sums[b].to_numpy()[draws].sum(1) / counts[b].to_numpy()[draws].sum(1))
        low, high = np.percentile(diff, [2.5, 97.5])
    return {"rung": rung, "contrast": f"{a} - {b}", "races": f"{first}-{min(last, int(wide.index.max()))}",
            "n_races": len(wide), "a": round(float(mae_a), 4), "b": round(float(mae_b), 4),
            "penalty": round(float(mae_a - mae_b), 4), "low": round(float(low), 4), "high": round(float(high), 4),
            "clear": bool(low > 0 or high < 0)}


def summary(races: pd.DataFrame, phases: Sequence[Tuple[int, int]] = PHASES,
            contrasts: Sequence[Tuple[str, str, str]] = CONTRASTS) -> pd.DataFrame:
    """Each contrast per rung, over the whole new season and over its phases (early, middle, late)."""
    rows = []
    for rung in races["rung"].unique():
        for _, a, b in contrasts:
            rows.append(penalty(races, rung, a, b))
            rows.extend(penalty(races, rung, a, b, first, last) for first, last in phases
                        if races["race_index"].between(first, last).any())    # a short season has no late phase
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Do the learned terms carry over into a new season?")
    parser.add_argument("--rungs", nargs="+", choices=list(RUNGS), default=list(RUNGS))
    parser.add_argument("--new-season", type=int, default=NEW_SEASON)
    parser.add_argument("--last-season", type=int, default=LAST_SEASON)
    parser.add_argument("--laps-ahead", type=int, default=1)
    parser.add_argument("--no-curve", action="store_true", help="skip the history curve")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args(argv)
    check_seasons(args.new_season, args.last_season)
    start = time.time()
    rungs = {name: RUNGS[name] for name in args.rungs}
    laps = evaluate.load_laps((args.last_season, args.new_season), args.lake)
    full = (set(args.rungs) == set(RUNGS) and not args.no_curve and args.laps_ahead == 1
            and (args.new_season, args.last_season) == (NEW_SEASON, LAST_SEASON))
    races = race_errors(laps, rungs, args.new_season, args.last_season, args.laps_ahead,
                        progress=lambda text: print(f"  {text}  ({time.time() - start:.0f} s)", flush=True))
    table = summary(races)
    print(f"\nNew season {args.new_season} after {args.last_season}, dry MAE {args.laps_ahead} lap(s) ahead "
          "(penalty = a - b; 95 % interval over races, none under 5 races):")
    print(table.to_string(index=False))
    curve = None
    if not args.no_curve:
        curve = history_curve(laps, rungs, args.new_season, args.last_season, laps_ahead=args.laps_ahead)
        if curve.empty:
            print(f"\nNo history curve: {args.last_season} has fewer races than every size asked for.")
        else:
            print(f"\nAll of {args.new_season}, trained on the last n races of {args.last_season} only:")
            print(curve.pivot_table(index="history_races", columns="rung", values="mae").round(4).to_string())
    if full and curve is not None:
        for frame, name in ((races, "new_season_races"), (table, "new_season_summary"), (curve, "new_season_curve")):
            lake.write_report(frame, name, args.lake)
        print(f"\n{time.time() - start:.0f} s. Reports: new_season_races, new_season_summary, new_season_curve.")
    else:
        print(f"\n{time.time() - start:.0f} s. A partial run: printed only, no report written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
