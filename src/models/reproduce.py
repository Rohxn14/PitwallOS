"""
Phase 6.1: reproduce the pace-model result, in its one-season form, on a fresh clone.

    python -m src.models.reproduce                    # 2023: download 22 races (laps only), score, compare (~13 min)
    python -m src.models.reproduce --skip-download    # the races already in the lake
    python -m src.models.reproduce --season 2024

The headline: each model on the ladder (persistence -> linear -> state-space -> boosted) predicts the next lap better
than the one before, on races it never saw. The full claim needs 2023-24 to train and 2025 to test (90 races, hours of
downloads). One season, cross-validated (the races split into 5 folds; each fold predicted by models fitted on the
other four), is what a stranger can check in a quarter of an hour, and it carries a narrower claim, measured on 2023
and 2024 alone:

    boosted beats persistence, 1 and 10 laps ahead; boosted beats linear 10 laps ahead;
    NOT separable on every season: boosted against linear 1 lap ahead (2024: -0.033 s, interval -0.054 to +0.004),
    state-space against linear (2024: no clear difference at either horizon; 2023: better only 10 laps ahead).

The verdicts, in order of what they say:
    INCOMPLETE (exit 1)                         a race did not download, or the season scored is not the whole season
    DID NOT REPRODUCE (exit 1)                  a claim failed
    CLAIMS REPRODUCED, NUMBERS DIFFER (exit 2)  every claim held; a number is more than TOLERANCE_SEC from EXPECTED
    REPRODUCED (exit 0)                         every claim held, every number within TOLERANCE_SEC

EXPECTED was measured on the author's lake with MEASURED_WITH's library versions. The pipeline and the boosted model
are deterministic (fixed seed, fixed threads): an empty folder on 2026-12-04 gave all 8 numbers to the fourth decimal.
Other library versions or operating systems may move the numbers a little (the trees, the solvers); OpenF1 revising a
race, or a lake built with older code, may too. That is why numbers differing is its own verdict: the claims are the
result, the numbers check that nothing else changed.

Everything is reused: backfill (download and build), evaluate (cross-validation, paired bootstrap).
"""

from __future__ import annotations

import argparse
import platform
import sys
from importlib import metadata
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
TOLERANCE_SEC = 0.005           # beyond this, the data, the code or the libraries differ from those EXPECTED came from
REPORT = "reproduce_{season}"
FAILED = "failed"               # backfill's status for a race it could not build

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
MEASURED_WITH = {"python": "3.11.8", "lightgbm": "4.7.0", "numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.17.1",
                 "system": "Windows"}

# The full result, for reference: fitted on 2023-24, tested once on 2025 (README, Phase 3 re-scored on the OpenF1 lake).
FULL_RESULT = {("persistence", 1): 0.421, ("linear", 1): 0.400, ("state_space", 1): 0.389, ("boosted", 1): 0.355,
               ("persistence", 10): 0.706, ("linear", 10): 0.652, ("state_space", 10): 0.643, ("boosted", 10): 0.582}


def download(season: int, rounds: Optional[Sequence[int]], root: str) -> pd.DataFrame:
    """Every race of the season (or these rounds) up to Gold, laps only: what is already built is skipped. Returns
    backfill's report: one row per race with its status (a race that fails is a row, never an exception)."""
    from src.pipeline import backfill
    return backfill.backfill(season, rounds, root=root, telemetry=False)


def failed_races(report: Optional[pd.DataFrame]) -> List[str]:
    """The races backfill could not build, in words."""
    if report is None or report.empty or "status" not in report:
        return []
    bad = report[report["status"] == FAILED]
    return [f"round {int(r['round'])} ({r.get('event_name') or '?'}) failed at {r.get('stage', '?')}: {r.get('error', '')}"
            for _, r in bad.iterrows()]


def versions() -> Dict[str, str]:
    """The library versions this run uses, keyed like MEASURED_WITH."""
    out = {"python": platform.python_version(), "system": platform.system()}
    for name in ("lightgbm", "numpy", "pandas", "scipy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def score(laps: pd.DataFrame, horizons: Sequence[int] = HORIZONS,
          ladder: Sequence[Callable[[], evaluate.Rung]] = LADDER) -> Dict[str, Dict[int, evaluate.Scorecard]]:
    """Every rung cross-validated over the season's races (5 folds of whole races)."""
    return evaluate.horizon_scorecards(ladder, laps, horizons)


def numbers(cards: Dict[str, Dict[int, evaluate.Scorecard]], season: int, compared: bool = True) -> pd.DataFrame:
    """One row per rung and horizon: measured, expected (this season; blank when not compared) and the full result
    (2025, for reference)."""
    expected = EXPECTED.get(season, {}) if compared else {}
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


def judge(table: pd.DataFrame, claim_table: pd.DataFrame, compared: bool,
          tolerance: float = TOLERANCE_SEC) -> Dict[str, List[str]]:
    """What did not reproduce, in words, by kind: 'claims' and 'numbers' (empty lists = everything did). Numbers are
    judged only when `compared` (the whole season scored): then a number without an expected value is a problem too
    (a renamed model or a new horizon must not pass silently)."""
    found: Dict[str, List[str]] = {"claims": [], "numbers": []}
    found["claims"] = [f"claim failed: {r.claim}, {r.laps_ahead} laps ahead ({r.verdict}, {r.difference:+.4f} s)"
                       for r in claim_table.itertuples() if not r.held]
    if compared:
        for r in table.itertuples():
            if pd.isna(r.expected):
                found["numbers"].append(f"no expected number for {r.rung}, {r.laps_ahead} laps ahead ({r.dry_mae:.4f} s)")
            elif abs(r.difference) > tolerance:
                found["numbers"].append(f"number differs: {r.rung}, {r.laps_ahead} laps ahead: {r.dry_mae:.4f} s, "
                                        f"expected {r.expected:.4f} (more than {tolerance} s apart)")
    return found


def verdict(incomplete: List[str], found: Dict[str, List[str]]) -> Tuple[str, int, List[str]]:
    """(the verdict, the exit code, the reasons)."""
    if incomplete:
        return "INCOMPLETE", 1, incomplete
    if found["claims"]:
        return "DID NOT REPRODUCE", 1, found["claims"] + found["numbers"]
    if found["numbers"]:
        return "CLAIMS REPRODUCED, NUMBERS DIFFER", 2, found["numbers"]
    return "REPRODUCED", 0, []


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6.1: reproduce the pace-model result on one season")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON, choices=evaluate.DEVELOPMENT_SEASONS,
                        help="a development season (2025-26 are the locked test seasons)")
    parser.add_argument("--rounds", type=int, nargs="+",
                        help="only these rounds: the claims are checked, the numbers are not compared")
    parser.add_argument("--skip-download", action="store_true", help="use only what is already in the lake")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT, help="lake root folder (default: data)")
    args = parser.parse_args(argv)

    incomplete = [] if args.skip_download else failed_races(download(args.season, args.rounds, args.lake))
    laps = evaluate.load_laps([args.season], args.lake)
    if args.rounds:
        laps = laps[laps["round"].isin(args.rounds)]
    races = len(evaluate.races_of(laps))
    whole = EXPECTED_RACES.get(args.season)
    if not args.rounds and races != whole:
        incomplete.append(f"scored {races} races; the season has {whole} (download the rest, or pass --rounds)")
    compared = not args.rounds and races == whole
    print(f"\nScoring the ladder on {args.season}: {races} races, {len(laps):,} laps, cross-validated in 5 folds of "
          f"whole races (a few minutes) ...")
    cards = score(laps, HORIZONS, LADDER)
    table, claim_table = numbers(cards, args.season, compared), claims(cards, CLAIMS)
    print("\nDry-lap error (s), measured against expected (this season) and the full result (2025, for reference):")
    print(table.to_string(index=False))
    print("\nThe claims one season carries:")
    print(claim_table.to_string(index=False))
    report = lake.write_report(pd.concat([table.assign(kind="number"), claim_table.assign(kind="claim")]),
                               REPORT.format(season=args.season), args.lake)
    name, code, reasons = verdict(incomplete, judge(table, claim_table, compared))
    detail = "" if compared or name != "REPRODUCED" else " (the claims; the numbers were not compared: --rounds)"
    print(f"\n{name}{detail}" + "".join(f"\n  {r}" for r in reasons))
    if code == 2:
        mine = versions()
        print("  the claims are the result; the numbers check that nothing else changed. Libraries, this run against "
              "the expected numbers':\n    " + ", ".join(f"{k} {mine.get(k)} / {v}" for k, v in MEASURED_WITH.items())
              + "\n  a lake built with older code: python -m src.pipeline.backfill --season "
              + f"{args.season} --rebuild")
    print(f"report: {report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
