"""
Phase 6.1: the reproduce kit (src/models/reproduce.py).

The claims on made-up races whose lap times follow the formula (linear knows it, persistence does not): "linear
beats persistence" holds, the reverse fails. The judge by hand: numbers within the tolerance pass, beyond it fail,
fewer races than the season are not compared. The command end to end with the download faked and a two-rung ladder:
the download asked for the right season, the report written, exit 0 when everything reproduced and 1 when not. A
locked season is refused. The golden check (the real 2023 season downloaded into an empty lake) is in the build-along.
"""

import pandas as pd
import pytest

from src.models import evaluate
from src.models import reproduce as rp
from src.models.linear import LinearDecomposition
from src.models.persistence import Persistence
from src.pipeline import lake
from tests.models.simulated_race import formula_race

SHORT_LADDER = (Persistence, LinearDecomposition)


@pytest.fixture(scope="module")
def season():
    """Six made-up races: the formula plus noise and a wandering base."""
    return pd.concat([formula_race(2023, r, step_sd=0.02, noise_sd=0.2, seed=r) for r in range(1, 7)],
                     ignore_index=True)


@pytest.fixture(scope="module")
def cards(season):
    return rp.score(season, rp.HORIZONS, SHORT_LADDER)


def test_a_claim_that_holds_and_one_that_does_not(cards):
    table = rp.claims(cards, [("persistence", "linear", (1, 10)), ("linear", "persistence", (1, 10))]).set_index(["claim", "laps_ahead"])
    assert table.loc[("linear beats persistence", 1), "held"] and table.loc[("linear beats persistence", 10), "held"]
    assert table.loc[("linear beats persistence", 1), "high"] < 0           # the whole interval below zero
    assert not table.loc[("persistence beats linear", 1), "held"]
    assert table.loc[("persistence beats linear", 1), "verdict"] == "worse"
    same = rp.claims(cards, [("linear", "linear", (1, 10))])                       # no difference at all: not a claim that held
    assert set(same["verdict"]) == {"no clear difference"} and not same["held"].any()


def test_the_judge_compares_numbers_only_on_the_whole_season(cards, monkeypatch):
    table = rp.numbers(cards, 2023)
    measured = {(r.rung, r.laps_ahead): r.dry_mae for r in table.itertuples()}
    monkeypatch.setitem(rp.EXPECTED, 2023, {k: v + 0.001 for k, v in measured.items()})    # within the tolerance
    monkeypatch.setitem(rp.EXPECTED_RACES, 2023, 6)
    held = rp.claims(cards, [("persistence", "linear", (1, 10))])
    assert rp.judge(rp.numbers(cards, 2023), held, races=6, season=2023) == []
    off = dict(rp.EXPECTED[2023])
    off[("linear", 10)] += 0.05                                                               # beyond it
    monkeypatch.setitem(rp.EXPECTED, 2023, off)
    problems = rp.judge(rp.numbers(cards, 2023), held, races=6, season=2023)
    assert len(problems) == 1 and problems[0].startswith("number differs: linear, 10 laps ahead")
    assert rp.judge(rp.numbers(cards, 2023), held, races=5, season=2023) == []                # a few rounds: claims only
    failed = rp.claims(cards, [("linear", "persistence", (1,))])
    assert all(p.startswith("claim failed: persistence beats linear") for p in
               rp.judge(rp.numbers(cards, 2023), failed, races=5, season=2023))


def run(monkeypatch, season, tmp_path, claims, argv=()):
    asked = []
    monkeypatch.setattr(rp, "download", lambda s, rounds, root: asked.append((s, rounds, root)))
    monkeypatch.setattr(evaluate, "load_laps", lambda seasons, root: season)
    monkeypatch.setattr(rp, "LADDER", SHORT_LADDER)
    monkeypatch.setattr(rp, "CLAIMS", claims)
    return rp.main(["--lake", str(tmp_path), *argv]), asked


def test_the_command_reproduces_and_writes_its_report(season, tmp_path, monkeypatch, capsys):
    code, asked = run(monkeypatch, season, tmp_path, (("persistence", "linear", (1, 10)),))
    assert code == 0 and asked == [(2023, None, str(tmp_path))]
    out = capsys.readouterr().out
    assert "6 races" in out and "REPRODUCED: the claims (fewer races than the season" in out
    report = lake.read_report("reproduce_2023", str(tmp_path))
    assert set(report["kind"]) == {"number", "claim"} and report.loc[report["kind"] == "claim", "held"].all()


def test_the_command_says_what_did_not_reproduce(season, tmp_path, monkeypatch, capsys):
    code, _ = run(monkeypatch, season, tmp_path, (("linear", "persistence", (10,)),), ["--skip-download"])
    assert code == 1
    assert "DID NOT REPRODUCE" in capsys.readouterr().out


def test_a_locked_season_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        rp.main(["--season", "2025", "--lake", str(tmp_path), "--skip-download"])
