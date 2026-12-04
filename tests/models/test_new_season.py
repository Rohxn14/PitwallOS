"""The new-season study (Phase 6.4) on made-up races: who is trained on what, the persistence control, the intervals."""

import numpy as np
import pandas as pd
import pytest

from src.models import evaluate
from src.models import new_season as ns
from src.models.linear import LinearDecomposition
from src.models.persistence import Persistence
from tests.models.simulated_race import formula_race

LAST, NEW = 2023, 2024
OLD = [(LAST, r) for r in (1, 2, 3)]
NEW_RACES = [(NEW, r) for r in (1, 2, 3, 4)]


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


def test_each_training_sees_only_what_it_should(two_seasons):
    """Last season only: one fit on last season. Then per race: walk forward (last season + earlier races of the new
    one, never the race itself or a later one), every other race (all but the race), same season only (the new
    season's other races)."""
    Recorder.seen = []
    races = ns.race_errors(two_seasons, {"rec": Recorder})
    assert Recorder.seen[0] == OLD and len(Recorder.seen) == 1 + 3 * 4
    for k in range(4):
        walk, other, same = Recorder.seen[1 + 3 * k: 4 + 3 * k]
        assert walk == OLD + NEW_RACES[:k]
        assert other == sorted(set(OLD + NEW_RACES) - {NEW_RACES[k]})
        assert same == [r for r in NEW_RACES if r != NEW_RACES[k]]
    assert set(races["training"]) == {ns.LAST_ONLY, ns.SAME_ONLY, ns.WALK_FORWARD, ns.EVERY_OTHER}
    assert (races.groupby("training").size() == 4).all()                     # every race under every training


def test_the_history_curve_uses_the_latest_races_of_last_season(two_seasons):
    Recorder.seen = []
    curve = ns.history_curve(two_seasons, {"rec": Recorder}, sizes=(1, 2, 3, 5))
    assert Recorder.seen == [[(LAST, 3)], [(LAST, 2), (LAST, 3)], OLD]
    assert curve["history_races"].tolist() == [1, 2, 3]                    # 5 is more than the season has: no row
    assert curve["first_round"].tolist() == [3, 2, 1]
    with pytest.raises(ValueError):
        ns.history_curve(two_seasons, {"rec": Recorder}, sizes=(0, 2))       # old[-0:] would be the whole season
    assert ns.history_curve(two_seasons, {"rec": Recorder}, sizes=(9,)).empty


def test_a_rung_that_learns_nothing_has_no_penalty_and_a_learning_one_is_scored_every_way(two_seasons):
    races = ns.race_errors(two_seasons, {"persistence": Persistence, "linear": LinearDecomposition})
    table = ns.summary(races, phases=((1, 2), (3, 4))).set_index(["rung", "contrast", "races"])
    for contrast in ("last season only - same season only", "walk forward - every other race"):
        control = table.loc[("persistence", contrast, "1-4")]
        assert control["penalty"] == 0 and control["a"] == control["b"]
    linear = races[races["rung"] == "linear"].groupby("training")["abs_error_sum"].sum()
    persistence = races[races["rung"] == "persistence"].groupby("training")["abs_error_sum"].sum()
    assert (linear < persistence).all()                                          # the formula's terms help, every way
    assert races["dry_laps"].nunique() == 1                                      # the same laps in every row


def _rows(maes_a, maes_b, laps):
    out = []
    for i, (a, b, n) in enumerate(zip(maes_a, maes_b, laps), start=1):
        for training, mae in (("A", a), ("B", b)):
            out.append({"rung": "r", "race_index": i, "training": training, "dry_laps": n,
                        "abs_error_sum": mae * n, "mae": mae if n else np.nan})
    return pd.DataFrame(out)


def test_few_races_give_no_interval_and_a_race_without_dry_laps_is_left_out():
    one = ns.penalty(_rows([0.5], [0.4], [100]), "r", "A", "B")
    assert one["penalty"] == pytest.approx(0.1) and np.isnan(one["low"]) and not one["clear"]
    six = _rows([0.5] * 6, [0.4] * 6, [100, 100, 0, 100, 100, 100])            # race 3: wet, no dry laps
    result = ns.penalty(six, "r", "A", "B")
    assert result["n_races"] == 5 and result["clear"] and result["low"] == pytest.approx(0.1)


def test_the_pooled_mae_counts_every_lap_once():
    rows = pd.DataFrame({"abs_error_sum": [10.0, 1.0], "dry_laps": [100, 1]})
    assert ns.pooled(rows) == pytest.approx(11 / 101)                               # not the mean of 0.1 and 1.0


def test_locked_seasons_are_refused(two_seasons):
    with pytest.raises(evaluate.SeasonLocked):
        ns.race_errors(two_seasons, new_season=2025, last_season=2024)
    with pytest.raises(evaluate.SeasonLocked):
        ns.history_curve(two_seasons, new_season=2024, last_season=2026)
    with pytest.raises(evaluate.SeasonLocked):
        ns.main(["--new-season", "2025", "--last-season", "2024"])


def test_only_a_full_run_writes_the_reports(two_seasons, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ns.evaluate, "load_laps", lambda seasons, root: two_seasons)
    monkeypatch.setattr(ns, "RUNGS", {"persistence": Persistence, "linear": LinearDecomposition})
    assert ns.main(["--rungs", "persistence", "--no-curve", "--lake", str(tmp_path)]) == 0
    assert "printed only" in capsys.readouterr().out and not (tmp_path / "reports").exists()
    assert ns.main(["--lake", str(tmp_path)]) == 0                              # every rung, the curve: a full run
    for name in ("new_season_races", "new_season_summary", "new_season_curve"):
        assert len(ns.lake.read_report(name, str(tmp_path)))
