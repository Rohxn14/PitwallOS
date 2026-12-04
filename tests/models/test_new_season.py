"""The new-season study (Phase 6.4) on made-up races: who is trained on what, and the persistence control."""

import pandas as pd
import pytest

from src.models import evaluate
from src.models import new_season as ns
from src.models.linear import LinearDecomposition
from src.models.persistence import Persistence
from tests.models.simulated_race import formula_race

LAST, NEW = 2023, 2024


@pytest.fixture(scope="module")
def two_seasons():
    """Three races of last season, four of the new one, every lap following the formula (with a little noise)."""
    races = [formula_race(LAST, r, noise_sd=0.1, seed=r) for r in (1, 2, 3)]
    races += [formula_race(NEW, r, noise_sd=0.1, seed=10 + r) for r in (1, 2, 3, 4)]
    return pd.concat(races, ignore_index=True)


class Recorder(Persistence):
    """Persistence that writes down the races it was trained on, in the order of the fits."""
    seen = []

    def fit(self, train_laps):
        Recorder.seen.append(sorted(evaluate.races_of(train_laps)))
        return super().fit(train_laps)


def test_walk_forward_trains_only_on_the_past_and_every_other_on_all_but_the_race(two_seasons):
    Recorder.seen = []
    ns.walk_forward(two_seasons, {"rec": Recorder})
    old = [(LAST, r) for r in (1, 2, 3)]
    for k in range(4):                                       # fits come in pairs: walk forward, then every other race
        walk, other = Recorder.seen[2 * k], Recorder.seen[2 * k + 1]
        assert walk == old + [(NEW, r) for r in range(1, k + 1)]           # never the race itself, never a later one
        assert other == sorted(set(old + [(NEW, r) for r in (1, 2, 3, 4)]) - {(NEW, k + 1)})


def test_the_history_curve_uses_the_latest_races_of_last_season(two_seasons):
    Recorder.seen = []
    curve = ns.history_curve(two_seasons, {"rec": Recorder}, sizes=(1, 2, 3, 5))
    assert Recorder.seen == [[(LAST, 3)], [(LAST, 2), (LAST, 3)], [(LAST, 1), (LAST, 2), (LAST, 3)]]
    assert curve["history_races"].tolist() == [1, 2, 3]                    # 5 is more than the season has: skipped
    assert curve["first_round"].tolist() == [3, 2, 1]


def test_a_rung_that_learns_nothing_has_no_penalty_and_a_learning_one_is_scored_both_ways(two_seasons):
    races = ns.walk_forward(two_seasons, {"persistence": Persistence, "linear": LinearDecomposition})
    table = ns.summary(races, phases=((1, 2), (3, 4))).set_index(["rung", "races"])
    assert table.loc[("persistence", "1-4"), "penalty"] == 0 and not table.loc[("persistence", "1-4"), "clear"]
    assert table.loc[("persistence", "1-4"), "walk_forward"] == table.loc[("persistence", "1-4"), "every_other"]
    linear = table.loc[("linear", "1-4")]
    assert linear["low"] <= linear["penalty"] <= linear["high"]
    assert linear["every_other"] < table.loc[("persistence", "1-4"), "every_other"]   # the formula's terms help
    assert set(races["dry_laps"]) == {races["dry_laps"].iloc[0]}                     # same laps in every row


def test_the_pooled_mae_counts_every_lap_once():
    rows = pd.DataFrame({"abs_error_sum": [10.0, 1.0], "dry_laps": [100, 1]})
    assert ns.pooled(rows) == pytest.approx(11 / 101)                               # not the mean of 0.1 and 1.0


def test_locked_seasons_are_refused(two_seasons):
    with pytest.raises(evaluate.SeasonLocked):
        ns.walk_forward(two_seasons, new_season=2025, last_season=2024)
    with pytest.raises(evaluate.SeasonLocked):
        ns.history_curve(two_seasons, new_season=2024, last_season=2026)
    with pytest.raises(evaluate.SeasonLocked):
        ns.main(["--new-season", "2025", "--last-season", "2024"])


def test_a_partial_run_prints_but_never_overwrites_the_reports(two_seasons, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ns.evaluate, "load_laps", lambda seasons, root: two_seasons)
    assert ns.main(["--rungs", "persistence", "linear", "--no-curve", "--lake", str(tmp_path)]) == 0
    assert "printed only" in capsys.readouterr().out
    assert not (tmp_path / "reports").exists()
