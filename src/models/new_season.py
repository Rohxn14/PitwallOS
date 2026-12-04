"""
A new season (Phase 6.4): do the terms a model learns from last season still hold in the next one, and does adding
the new season's races as they finish help?

Why this question, and not "who is fast in a new season": the next-lap models never carry a driver's pace from one
race to another (linear.py: the base pace "is this car and driver on this day"; it is read from the driver's own
clean laps). What training learns is the shared physics, tyre wear, compounds, fuel, traffic, and boosted's
corrections. Those could change between seasons (new cars, new tyres): this module measures whether they do.

Two measurements, development seasons only (2023 and 2024; 2025 and 2026 are locked):

    walk_forward     each race of the new season predicted twice:
                       walk forward       trained on last season + the new season's races BEFORE it (real use)
                       every other race   trained on every other development race (leave one race out)
                     same laps, two training sets: the difference is the training alone.
    history_curve    every race of the new season, trained on the last n races of last season only (n = 1 ... all):
                     whether more data of the old season helps.

Persistence learns nothing; it is the control (its two columns must be equal).

    python -m src.models.new_season                 # ~30-40 min: 24 races x 2 trainings x 2 rungs, + the curve
    python -m src.models.new_season --rungs persistence linear --no-curve   # ~15 s, prints only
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
WALK_FORWARD, EVERY_OTHER = "walk forward", "every other race"
PHASES = ((1, 5), (6, 12), (13, 99))        # races of the new season, for the summary


def check_seasons(*seasons: int) -> None:
    """Only development seasons: a design question is never answered on a locked season."""
    for season in seasons:
        if season not in evaluate.DEVELOPMENT_SEASONS:
            raise evaluate.SeasonLocked(f"{season} is not a development season: this study uses "
                                        f"{list(evaluate.DEVELOPMENT_SEASONS)} only.")


def dry_errors(make: Callable[[], evaluate.Rung], train: pd.DataFrame, test: pd.DataFrame,
               laps_ahead: int = 1) -> pd.Series:
    """Absolute errors of the test race's dry scored laps, from a rung fitted on `train`."""
    predicted = evaluate.fit_and_predict(make, train, test, laps_ahead)
    errors = evaluate.scored_errors(test, predicted, laps_ahead)
    return errors.loc[errors["conditions"] == evaluate.DRY, "error_sec"].abs()


def walk_forward(laps: pd.DataFrame, rungs: Dict[str, Callable[[], evaluate.Rung]] = RUNGS,
                 new_season: int = NEW_SEASON, last_season: int = LAST_SEASON, laps_ahead: int = 1,
                 progress: Optional[Callable[[str], None]] = None) -> pd.DataFrame:
    """One row per rung, race of the new season and training: race_index (1 = the season's first race), trained_races,
    dry_laps, abs_error_sum, mae. Walk forward trains on last season + the new season's earlier races; every other race
    trains on every other race of both seasons."""
    check_seasons(new_season, last_season)
    laps = laps[laps["season"].isin([new_season, last_season])]
    new_races = sorted(r for r in evaluate.races_of(laps) if r[0] == new_season)
    history = evaluate.in_races(laps, [r for r in evaluate.races_of(laps) if r[0] == last_season])
    rows: List[Dict] = []
    for index, race in enumerate(new_races, start=1):
        test_mask = evaluate.in_races(laps, [race])
        earlier = evaluate.in_races(laps, new_races[:index - 1])
        trainings = {WALK_FORWARD: history | earlier, EVERY_OTHER: ~test_mask}
        for name, make in rungs.items():
            for training, mask in trainings.items():
                errors = dry_errors(make, laps[mask], laps[test_mask], laps_ahead)
                rows.append({"rung": name, "season": race[0], "round": race[1], "race_index": index,
                             "training": training, "trained_races": len(evaluate.races_of(laps[mask])),
                             "dry_laps": len(errors), "abs_error_sum": float(errors.sum()),
                             "mae": float(errors.mean()) if len(errors) else np.nan})
        if progress:
            progress(f"race {index} of {len(new_races)} ({race[0]} round {race[1]})")
    return pd.DataFrame(rows)


def history_curve(laps: pd.DataFrame, rungs: Dict[str, Callable[[], evaluate.Rung]] = RUNGS,
                  new_season: int = NEW_SEASON, last_season: int = LAST_SEASON, sizes: Sequence[int] = CURVE_SIZES,
                  laps_ahead: int = 1) -> pd.DataFrame:
    """Every race of the new season, trained on the last n races of last season (the latest first). One row per rung
    and n: history_races, first_round (the earliest race used), dry_laps, mae."""
    check_seasons(new_season, last_season)
    old = sorted(r for r in evaluate.races_of(laps) if r[0] == last_season)
    test_mask = evaluate.in_races(laps, [r for r in evaluate.races_of(laps) if r[0] == new_season])
    rows = []
    for n in sizes:
        used = old[-n:]
        if n > len(old):
            continue
        train = laps[evaluate.in_races(laps, used)]
        for name, make in rungs.items():
            errors = dry_errors(make, train, laps[test_mask], laps_ahead)
            rows.append({"rung": name, "history_races": n, "first_round": used[0][1], "dry_laps": len(errors),
                         "mae": float(errors.mean())})
    return pd.DataFrame(rows)


def pooled(rows: pd.DataFrame) -> float:
    """MAE over all the laps of these race rows (each lap counts once, as the harness's MAE does)."""
    return float(rows["abs_error_sum"].sum() / rows["dry_laps"].sum())


def penalty(races: pd.DataFrame, rung: str, first: int = 1, last: int = 99, samples: int = evaluate.BOOTSTRAP_SAMPLES,
            seed: int = evaluate.BOOTSTRAP_SEED) -> Dict[str, float]:
    """Walk forward minus every other race, pooled MAE over the new season's races first..last, with a 95 % interval
    from resampling whole races (laps of one race are not independent)."""
    mine = races[(races["rung"] == rung) & races["race_index"].between(first, last)]
    wide = mine.pivot_table(index="race_index", columns="training", values=["abs_error_sum", "dry_laps"])
    sums, counts = wide["abs_error_sum"], wide["dry_laps"]
    point = sums[WALK_FORWARD].sum() / counts[WALK_FORWARD].sum() - sums[EVERY_OTHER].sum() / counts[EVERY_OTHER].sum()
    draws = evaluate.draw_races(len(wide), samples, seed)
    a_sum, a_n = sums[WALK_FORWARD].to_numpy()[draws].sum(1), counts[WALK_FORWARD].to_numpy()[draws].sum(1)
    b_sum, b_n = sums[EVERY_OTHER].to_numpy()[draws].sum(1), counts[EVERY_OTHER].to_numpy()[draws].sum(1)
    low, high = np.percentile(a_sum / a_n - b_sum / b_n, [2.5, 97.5])
    return {"rung": rung, "races": f"{first}-{min(last, int(wide.index.max()))}", "n_races": len(wide),
            "walk_forward": round(pooled(mine[mine["training"] == WALK_FORWARD]), 4),
            "every_other": round(pooled(mine[mine["training"] == EVERY_OTHER]), 4),
            "penalty": round(float(point), 4), "low": round(float(low), 4), "high": round(float(high), 4),
            "clear": bool(low > 0 or high < 0)}


def summary(races: pd.DataFrame, phases: Sequence[Tuple[int, int]] = PHASES) -> pd.DataFrame:
    """The penalty per rung over the whole new season and over its phases (early, middle, late)."""
    rows = []
    for rung in races["rung"].unique():
        rows.append(penalty(races, rung))
        rows.extend(penalty(races, rung, first, last) for first, last in phases
                    if races["race_index"].between(first, last).any())      # a short season has no late phase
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
    races = walk_forward(laps, rungs, args.new_season, args.last_season, args.laps_ahead,
                         progress=lambda text: print(f"  {text}  ({time.time() - start:.0f} s)", flush=True))
    table = summary(races)
    print(f"\nNew season {args.new_season} after {args.last_season}, dry MAE {args.laps_ahead} lap(s) ahead "
          "(penalty = walk forward - every other race; 95 % interval over races):")
    print(table.to_string(index=False))
    if not args.no_curve:
        curve = history_curve(laps, rungs, args.new_season, args.last_season, laps_ahead=args.laps_ahead)
        print(f"\nAll of {args.new_season}, trained on the last n races of {args.last_season} only:")
        print(curve.pivot_table(index="history_races", columns="rung", values="mae").round(4).to_string())
    if full:
        for frame, name in ((races, "new_season_races"), (table, "new_season_summary"), (curve, "new_season_curve")):
            lake.write_report(frame, name, args.lake)
        print(f"\n{time.time() - start:.0f} s. Reports: new_season_races, new_season_summary, new_season_curve.")
    else:
        print(f"\n{time.time() - start:.0f} s. A partial run: printed only, no report written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
