"""
Phase 6.1: the reproduce kit (src/models/reproduce.py).

The claims on made-up races whose lap times follow the formula (linear knows it, persistence does not): "linear
beats persistence" holds, the reverse is worse, a model against itself is no clear difference. The judge by hand:
numbers within the tolerance pass, beyond it (either way) or without an expected value fail, and are judged only on the
whole season. The verdicts in order: incomplete, claims failed, numbers differ, reproduced. EXPECTED, LADDER and CLAIMS
agree. The command end to end (a two-rung ladder, the download faked at backfill itself): laps only into the given
lake; a race that failed to download makes it INCOMPLETE; REPRODUCED, NUMBERS DIFFER (with the library versions),
DID NOT REPRODUCE; --rounds compares no numbers; only the development seasons are accepted. The golden check (the real
2023 season downloaded into an empty lake: all 8 numbers identical) is in the build-along.
"""

import pandas as pd
import pytest

from src.models import evaluate
from src.models import reproduce as rp
from src.models.linear import LinearDecomposition
from src.models.persistence import Persistence
from src.pipeline import backfill, lake
from tests.models.simulated_race import formula_race

SHORT_LADDER = (Persistence, LinearDecomposition)
HOLDS = (("persistence", "linear", (1, 10)),)
FAILS = (("linear", "persistence", (10,)),)


@pytest.fixture(scope="module")
def season():
    """Six made-up races: the formula plus noise and a wandering base."""
    return pd.concat([formula_race(2023, r, step_sd=0.02, noise_sd=0.2, seed=r) for r in range(1, 7)],
                     ignore_index=True)


@pytest.fixture(scope="module")
def cards(season):
    return rp.score(season, rp.HORIZONS, SHORT_LADDER)


@pytest.fixture(scope="module")
def measured(cards):
    return {(r.rung, r.laps_ahead): r.dry_mae for r in rp.numbers(cards, 2023, compared=False).itertuples()}


def test_a_claim_that_holds_one_that_does_not_and_one_with_no_difference(cards):
    table = rp.claims(cards, HOLDS + (("linear", "persistence", (1, 10)),)).set_index(["claim", "laps_ahead"])
    assert table.loc[("linear beats persistence", 1), "held"] and table.loc[("linear beats persistence", 10), "held"]
    assert table.loc[("linear beats persistence", 1), "high"] < 0           # the whole interval below zero
    assert not table.loc[("persistence beats linear", 1), "held"]
    assert table.loc[("persistence beats linear", 1), "verdict"] == "worse"
    same = rp.claims(cards, [("linear", "linear", (1, 10))])                # a model against itself
    assert set(same["verdict"]) == {"no clear difference"} and not same["held"].any()
    assert list(rp.claims(cards, FAILS)["laps_ahead"]) == [10]             # only the claim's own horizons


def test_the_judge(cards, measured, monkeypatch):
    held = rp.claims(cards, HOLDS)
    monkeypatch.setitem(rp.EXPECTED, 2023, {k: v + 0.001 for k, v in measured.items()})      # within the tolerance
    assert rp.judge(rp.numbers(cards, 2023), held, compared=True) == {"claims": [], "numbers": []}
    off = dict(rp.EXPECTED[2023])
    off[("linear", 10)] -= 0.05                                                                # beyond it, measured higher
    del off[("persistence", 1)]                                                                # no expected value
    monkeypatch.setitem(rp.EXPECTED, 2023, off)
    found = rp.judge(rp.numbers(cards, 2023), held, compared=True)
    assert len(found["numbers"]) == 2 and found["claims"] == []
    assert any(p.startswith("number differs: linear, 10 laps ahead") for p in found["numbers"])
    assert any(p.startswith("no expected number for persistence, 1 laps ahead") for p in found["numbers"])
    assert rp.judge(rp.numbers(cards, 2023, compared=False), held, compared=False)["numbers"] == []
    failed = rp.judge(rp.numbers(cards, 2023), rp.claims(cards, FAILS), compared=False)
    assert len(failed["claims"]) == 1 and failed["claims"][0].startswith("claim failed: persistence beats linear")


def test_the_verdicts_in_order():
    claims_failed, numbers_off = {"claims": ["c"], "numbers": ["n"]}, {"claims": [], "numbers": ["n"]}
    assert rp.verdict(["round 4 failed"], claims_failed)[:2] == ("INCOMPLETE", 1)
    assert rp.verdict([], claims_failed)[:2] == ("DID NOT REPRODUCE", 1)
    assert rp.verdict([], numbers_off)[:2] == ("CLAIMS REPRODUCED, NUMBERS DIFFER", 2)
    assert rp.verdict([], {"claims": [], "numbers": []}) == ("REPRODUCED", 0, [])


def test_expected_ladder_and_claims_agree():
    names = {make().name for make in rp.LADDER}
    for season, expected in rp.EXPECTED.items():
        assert set(expected) == {(n, k) for n in names for k in rp.HORIZONS}, season
        assert season in rp.EXPECTED_RACES and season in evaluate.DEVELOPMENT_SEASONS
    for old, new, horizons in rp.CLAIMS:
        assert {old, new} <= names and set(horizons) <= set(rp.HORIZONS)


def run(monkeypatch, season, tmp_path, claims, argv=(), report=None):
    """The command on the made-up season, a two-rung ladder; the download faked at backfill itself."""
    asked = []

    def fake_backfill(year, rounds, root, telemetry):
        asked.append({"season": year, "rounds": rounds, "root": root, "telemetry": telemetry})
        return report if report is not None else pd.DataFrame({"round": [1], "status": ["ok"]})

    monkeypatch.setattr(backfill, "backfill", fake_backfill)
    monkeypatch.setattr(evaluate, "load_laps", lambda seasons, root: season)
    monkeypatch.setattr(rp, "LADDER", SHORT_LADDER)
    monkeypatch.setattr(rp, "CLAIMS", claims)
    return rp.main(["--lake", str(tmp_path), *argv]), asked


@pytest.fixture
def whole_season_of_six(measured, monkeypatch):
    monkeypatch.setitem(rp.EXPECTED_RACES, 2023, 6)
    monkeypatch.setitem(rp.EXPECTED, 2023, dict(measured))


def test_the_command_reproduces(season, tmp_path, monkeypatch, capsys, whole_season_of_six):
    code, asked = run(monkeypatch, season, tmp_path, HOLDS)
    assert code == 0 and asked == [{"season": 2023, "rounds": None, "root": str(tmp_path), "telemetry": False}]
    assert "\nREPRODUCED\n" in capsys.readouterr().out
    report = lake.read_report("reproduce_2023", str(tmp_path))
    assert set(report["kind"]) == {"number", "claim"} and report.loc[report["kind"] == "claim", "held"].all()
    assert report.loc[report["kind"] == "number", "difference"].abs().max() == 0


def test_a_failed_download_is_incomplete(season, tmp_path, monkeypatch, capsys, whole_season_of_six):
    failed = pd.DataFrame({"round": [1, 4], "event_name": ["A", "Miami"], "status": ["ok", rp.FAILED],
                           "stage": ["", "bronze"], "error": ["", "HTTP 429"]})
    code, _ = run(monkeypatch, season, tmp_path, HOLDS, report=failed)
    out = capsys.readouterr().out
    assert code == 1 and "INCOMPLETE" in out and "round 4 (Miami) failed at bronze: HTTP 429" in out


def test_a_short_season_is_incomplete(season, tmp_path, monkeypatch, capsys, measured):
    monkeypatch.setitem(rp.EXPECTED_RACES, 2023, 7)                       # one race missing from the lake
    code, _ = run(monkeypatch, season, tmp_path, HOLDS, ["--skip-download"])
    assert code == 1 and "scored 6 races; the season has 7" in capsys.readouterr().out


def test_numbers_that_differ_with_claims_that_hold(season, tmp_path, monkeypatch, capsys, whole_season_of_six):
    rp.EXPECTED[2023][("linear", 10)] += 0.05
    code, _ = run(monkeypatch, season, tmp_path, HOLDS, ["--skip-download"])
    out = capsys.readouterr().out
    assert code == 2 and "CLAIMS REPRODUCED, NUMBERS DIFFER" in out
    assert "lightgbm" in out and "--rebuild" in out


def test_a_failed_claim(season, tmp_path, monkeypatch, capsys, whole_season_of_six):
    code, _ = run(monkeypatch, season, tmp_path, FAILS, ["--skip-download"])
    assert code == 1 and "DID NOT REPRODUCE" in capsys.readouterr().out


def test_rounds_check_the_claims_and_compare_no_numbers(season, tmp_path, monkeypatch, capsys, whole_season_of_six):
    rp.EXPECTED[2023][("linear", 10)] += 0.05                             # would differ, but is not compared
    code, asked = run(monkeypatch, season, tmp_path, HOLDS, ["--rounds", "1", "2", "3", "4", "5"])
    assert code == 0 and asked[0]["rounds"] == [1, 2, 3, 4, 5]
    assert "the numbers were not compared" in capsys.readouterr().out
    report = lake.read_report("reproduce_2023", str(tmp_path))
    assert report.loc[report["kind"] == "number", "expected"].isna().all()


@pytest.mark.parametrize("year", ["2025", "2026", "2022"])
def test_only_the_development_seasons(year, tmp_path):
    with pytest.raises(SystemExit):
        rp.main(["--season", year, "--lake", str(tmp_path), "--skip-download"])
