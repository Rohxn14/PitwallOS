"""
Phase 6.1: reproduce the headline result on a fresh clone.

    python -m src.models.reproduce                    # 2023: download 22 races (laps only, ~11 min), score, compare
    python -m src.models.reproduce --skip-download    # the races already in the lake
    python -m src.models.reproduce --season 2024

The headline: each model on the ladder (persistence -> linear -> state-space -> boosted) predicts the next lap better
than the one before, on races it never saw. The full claim needs 2023-24 to train and 2025 to test (90 races, hours of
downloads). One season, cross-validated (each race predicted by models fitted on the other races of the season), is
what a stranger can check in a quarter of an hour, and it carries a narrower claim, measured on 2023 and 2024 alone:

    boosted beats persistence, 1 and 10 laps ahead; boosted beats linear 10 laps ahead;
    NOT separable on one season: boosted against linear 1 lap ahead (2024: -0.033 s, interval -0.054 to +0.004),
    state-space against linear (2024: no clear difference at either horizon).

So the kit checks the CLAIMS that held on every single season tried, and prints the numbers next to EXPECTED (this
lake, 2026-12-04). The pipeline and the boosted model are deterministic (fixed seed, fixed threads): the same OpenF1
data gives the same numbers to the fourth decimal. A difference beyond TOLERANCE_SEC means OpenF1's data or the code
changed; a failed claim means the result did not reproduce.

Everything here is reused: backfill (download and build), evaluate (cross-validation, paired bootstrap).
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.models import evaluate
from src.models.boosted import Boosted
from src.models.linear import LinearDecomposition
from src.models.persistence import Persistence
from src.models.state_space import StateSpace
from src.pipeline import lake

LADDER: Tuple[Callable[[], evaluate.Rung], ...] = (Persistence, LinearDecomposition, StateSpace, Boosted)
HORIZONS = (1, 10)
DEFAULT_SEASON = 2023
TOLERANCE_SEC = 0.005           # beyond this, the data or the code differs from the lake EXPECTED was measured on
REPORT = "reproduce_{season}"

# (older, newer, laps ahead): the newer model must be clearly better (paired bootstrap over races, the whole 95 %
# interval below zero) at each of these horizons. Each held on 2023 alone AND on 2024 alone (2026-12-04).
CLAIMS: Tuple[Tuple[str, str, Tuple[int, ...]], ...] = (("persistence", "boosted", (1, 10)), ("linear", "boosted", (10,)))

# Dry-lap mean absolute error (s), cross-validated within one season, laps only, every race of the season.
EXPECTED: Dict[int, Dict[Tuple[str, int], float]] = {
    2023: {("persistence", 1): 0.4872, ("linear", 1): 0.4218, ("state_space", 1): 0.4134, ("boosted", 1): 0.3799,
           ("persistence", 10): 0.8354, ("linear", 10): 0.7069, ("state_space", 10): 0.6906, ("boosted", 10): 0.6167},
    2024: {("persistence", 1): 0.5089, ("linear", 1): 0.4801, ("state_space", 1): 0.4869, ("boosted", 1): 0.4474,
           ("persistence", 10): 0.7945, ("linear", 10): 0.7811, ("state_space", 10): 0.7853, ("boosted", 10): 0.7011},
}
EXPECTED_RACES = {2023: 22, 2024: 24}

# The full result, for reference: fitted on 2023-24, tested once on 2025 (README, Phase 3 re-scored on the OpenF1 lake).
FULL_RESULT = {("persistence", 1): 0.421, ("linear", 1): 0.400, ("state_space", 1): 0.389, ("boosted", 1): 0.355,
               ("persistence", 10): 0.706, ("linear", 10): 0.652, ("state_space", 10): 0.643, ("boosted", 10): 0.582}


def download(season: int, rounds: Optional[Sequence[int]], root: str) -> pd.DataFrame:
    """Every race of the season (or these rounds) up to Gold, laps only: what is already built is skipped."""
    from src.pipeline import backfill
    return backfill.backfill(season, rounds, root=root, telemetry=False)


def score(laps: pd.DataFrame, horizons: Sequence[int] = HORIZONS,
          ladder: Sequence[Callable[[], evaluate.Rung]] = LADDER) -> Dict[str, Dict[int, evaluate.Scorecard]]:
    """Every rung cross-validated over the season's races (5 folds of whole races)."""
    return evaluate.horizon_scorecards(ladder, laps, horizons)


def numbers(cards: Dict[str, Dict[int, evaluate.Scorecard]], season: int) -> pd.DataFrame:
    """One row per rung and horizon: measured, expected (this season) and the full result (2025, for reference)."""
    expected = EXPECTED.get(season, {})
    rows = [{"laps_ahead": k, "rung": name, "laps": len(card.dry_errors()), "dry_mae": round(card.dry_mae, 4),
             "expected": expected.get((name, k), float("nan")), "full_result_2025": FULL_RESULT.get((name, k))}
            for name, by_horizon in cards.items() for k, card in by_horizon.items()]
    table = pd.DataFrame(rows).sort_values(["laps_ahead"], kind="stable").reset_index(drop=True)
    table["difference"] = (table["dry_mae"] - table["expected"]).round(4)
    return table


def claims(cards: Dict[str, Dict[int, evaluate.Scorecard]],
           pairs: Sequence[Tuple[str, str, Tuple[int, ...]]] = CLAIMS) -> pd.DataFrame:
    """Each claim at its horizons: the newer model's MAE minus the older's, its 95 % interval, the verdict, held."""
    rows = []
    for old, new, horizons in pairs:
        for k in horizons:
            result = evaluate.compare(cards[old][k], cards[new][k])
            rows.append({"claim": f"{new} beats {old}", "laps_ahead": k, "difference": round(result["difference"], 4),
                         "low": round(result["low"], 4), "high": round(result["high"], 4),
                         "verdict": result["verdict"], "held": result["verdict"] == "better"})
    return pd.DataFrame(rows)


def judge(table: pd.DataFrame, claim_table: pd.DataFrame, races: int, season: int,
          tolerance: float = TOLERANCE_SEC) -> List[str]:
    """What did not reproduce, in words (empty = everything did). The numbers are compared only when the whole
    season was scored: with fewer races the expected numbers do not apply, the claims still do."""
    problems = [f"claim failed: {r.claim}, {r.laps_ahead} laps ahead ({r.verdict}, {r.difference:+.4f} s)"
                for r in claim_table.itertuples() if not r.held]
    if season in EXPECTED and races == EXPECTED_RACES[season]:
        off = table[table["difference"].abs() > tolerance]
        problems += [f"number differs: {r.rung}, {r.laps_ahead} laps ahead: {r.dry_mae:.4f} s, expected "
                     f"{r.expected:.4f} (more than {tolerance} s apart)" for r in off.itertuples()]
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6.1: reproduce the pace-model ladder on one season")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON, help="2023 or 2024 (2025-26 are locked)")
    parser.add_argument("--rounds", type=int, nargs="+", help="only these rounds (the claims are checked, not the numbers)")
    parser.add_argument("--skip-download", action="store_true", help="use only what is already in the lake")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT, help="lake root folder (default: data)")
    args = parser.parse_args(argv)

    if args.season in evaluate.LOCKED_SEASONS:
        parser.error(f"{args.season} is locked (the test seasons): reproduce on {list(evaluate.DEVELOPMENT_SEASONS)}")
    if not args.skip_download:
        download(args.season, args.rounds, args.lake)
    laps = evaluate.load_laps([args.season], args.lake)
    if args.rounds:
        laps = laps[laps["round"].isin(args.rounds)]
    races = len(evaluate.races_of(laps))
    print(f"\nScoring the ladder on {args.season}: {races} races, {len(laps):,} laps, each race predicted by models "
          f"fitted on the other races (a few minutes) ...")
    cards = score(laps, HORIZONS, LADDER)
    table, claim_table = numbers(cards, args.season), claims(cards, CLAIMS)
    print("\nDry-lap error (s), measured against expected (this season) and the full result (2025, for reference):")
    print(table.to_string(index=False))
    print("\nThe claims one season carries:")
    print(claim_table.to_string(index=False))
    problems = judge(table, claim_table, races, args.season)
    report = lake.write_report(pd.concat([table.assign(kind="number"), claim_table.assign(kind="claim")]),
                               REPORT.format(season=args.season), args.lake)
    if problems:
        print("\nDID NOT REPRODUCE:\n  " + "\n  ".join(problems))
    else:
        checked = "the claims and the numbers" if args.season in EXPECTED and races == EXPECTED_RACES[args.season] \
            else "the claims (fewer races than the season: the numbers are not compared)"
        print(f"\nREPRODUCED: {checked}.")
    print(f"report: {report}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
