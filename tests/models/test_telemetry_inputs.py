"""
Phase 5.7: telemetry in the lap-time model (src/models/telemetry_inputs.py).

The change against the driver's recent laps, worked by hand; it never uses a later lap (the race cut short gives the
same changes), and neither does the whole rung (evaluate.future_leaks on Qatar 2024 with made-up telemetry). A made-up
season where coasting on lap N makes lap N+1 0.3 s slower: the trees find it on races they never saw, and only with the
telemetry. The raw columns joined from a lake's corner tables; 2026 locked.
"""

import shutil

import numpy as np
import pandas as pd
import pytest

from src.models import evaluate
from src.models import telemetry_inputs as ti
from src.models.boosted import Boosted
from src.pipeline import lake
from src.telemetry import corner_features as cf
from tests.models.simulated_race import formula_race

QATAR = (2024, 23)
COAST_EFFECT = 0.3          # made up: the lap after a lift-and-coast lap is this much slower


def test_the_change_against_the_drivers_recent_clean_laps_by_hand():
    laps = pd.DataFrame({"season": 2024, "round": 1, "driver_code": "AAA", "lap_number": range(1, 10),
                         "is_clean_lap": [False, True, True, True, False, True, True, True, True],
                         "coast_share": np.arange(1, 10) / 100})
    change = ti.changes(laps, ["coast_share"])["coast_share_change"].round(4).tolist()
    assert np.isnan(change[:4]).all()                                 # under 3 clean laps before: unknown
    # lap 5 (not clean): laps 2-4 -> 0.03; lap 6: laps 2-4; lap 7: 2,3,4,6 -> 0.035; lap 9: 3,4,6,7,8 -> 0.06
    assert change[4:] == pytest.approx([0.02, 0.03, 0.035, 0.04, 0.03])
    # a lap that is not clean after only two clean laps: still unknown (the minimum holds for it too)
    early = laps.assign(is_clean_lap=[False, True, True, False, True, True, True, True, True])
    assert np.isnan(ti.changes(early, ["coast_share"])["coast_share_change"].iloc[3])


def test_a_lap_after_a_clean_lap_with_too_few_values_has_no_change():
    # clean laps 1-3 have values, 4-6 none: lap 6's window (2-6) holds two values, too few. Lap 7 is not clean: its
    # baseline is lap 6's window, so it has no change (not lap 3's median carried past laps 4-6)
    laps = pd.DataFrame({"season": 2024, "round": 1, "driver_code": "AAA", "lap_number": range(1, 8),
                         "is_clean_lap": [True] * 6 + [False],
                         "coast_share": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan, 10.0]})
    change = ti.changes(laps, ["coast_share"]).iloc[:, 0]
    assert np.isnan(change[6])


def test_a_change_never_uses_a_later_lap():
    rng = np.random.default_rng(3)
    rows = [{"season": 2024, "round": 1, "driver_code": d, "lap_number": n, "is_clean_lap": rng.random() > 0.2,
             "top_speed_kmh": 300 + rng.normal(0, 3)} for d in ("AAA", "BBB") for n in range(1, 41)]
    laps = pd.DataFrame(rows).sample(frac=1.0, random_state=1)           # any row order
    full = ti.changes(laps, ["top_speed_kmh"])
    cut = laps[laps["lap_number"] <= 25]
    assert ti.changes(cut, ["top_speed_kmh"]).equals(full.loc[cut.index])


def with_coasting(laps, seed):
    """Made-up telemetry on formula races: coast share 0.05, 0.15 on a random fifth of the clean laps; a clean lap
    after a 0.15 lap is COAST_EFFECT slower. The answers are recomputed as formula_race computes them."""
    rng = np.random.default_rng(seed)
    laps = laps.copy()
    coasted = laps["is_clean_lap"] & (rng.random(len(laps)) < 0.2)
    laps["coast_share"] = np.where(coasted, 0.15, 0.05)
    for column in ("full_throttle_share", "brake_share", "top_speed_kmh", "slow_speed_kmh"):
        laps[column] = rng.normal(0.5, 0.01, len(laps))
    by = laps.groupby(["season", "round", "driver_code"])
    after = by["coast_share"].shift(1).eq(0.15) & laps["is_clean_lap"]
    laps.loc[after, "lap_time_sec"] += COAST_EFFECT
    by = laps.groupby(["season", "round", "driver_code"])
    clean_time = laps["lap_time_sec"].where(laps["is_clean_lap"])
    laps["last_clean_lap_time_sec"] = clean_time.groupby([laps["season"], laps["round"], laps["driver_code"]]) \
        .transform(lambda s: s.shift(1).ffill())
    laps[evaluate.TARGET] = by["lap_time_sec"].shift(-1)
    return laps, coasted


@pytest.fixture(scope="module")
def coasting():
    races = pd.concat([formula_race(2023, r, seed=r, noise_sd=0.05, gap_cycle=[4.0]) for r in range(1, 101)],
                      ignore_index=True)
    laps, coasted = with_coasting(races, seed=7)
    held_out = laps["round"] > 75
    return laps[~held_out], laps[held_out], coasted[held_out]


def test_the_trees_find_a_coasting_effect_only_with_the_telemetry(coasting):
    train, test, coasted = coasting
    with_tel = ti.BoostedTelemetry(ti.DRIVEN).fit(train)
    without = Boosted().fit(train)
    scored = test["scored"]
    correction = with_tel.correction(test)
    assert correction[scored & coasted].median() == pytest.approx(COAST_EFFECT, abs=0.1)
    assert correction[scored & ~coasted].abs().median() < 0.05
    mae = {name: (rung.predict(test) - test[evaluate.TARGET])[scored].abs().mean()
           for name, rung in (("with", with_tel), ("without", without))}
    assert mae["with"] < mae["without"] - 0.02
    importance = with_tel.importance()
    assert importance.index[0] == "coast_share_change"                  # the input that carries the effect


@pytest.fixture(scope="module")
def qatar_with_made_up_telemetry(golden_gold_lake):
    laps = evaluate.load_laps([2024], root=golden_gold_lake)
    rng = np.random.default_rng(11)
    for column in ti.RAW_COLUMNS:
        laps[column] = rng.normal(0.5, 0.05, len(laps))
    return laps


def test_the_rung_never_uses_a_later_lap(qatar_with_made_up_telemetry):
    laps = qatar_with_made_up_telemetry
    rung = ti.BoostedTelemetry().fit(laps)
    assert evaluate.future_leaks(rung, laps, every=5) == 0
    assert evaluate.future_leaks(rung, laps, every=5, laps_ahead=3) == 0


def test_raw_columns_are_joined_from_the_corner_tables(golden_gold_lake, tmp_path):
    root = tmp_path / "lake"
    shutil.copytree(golden_gold_lake, root)
    silver = lake.read_table(lake.table_path(lake.SILVER, "laps", *QATAR, "R", root))
    clean = silver[silver["is_clean_lap"].astype(bool) & silver["driver_code"].isin(["VER", "NOR"])]
    keys = clean[["driver_code", "lap_number"]].head(12).reset_index(drop=True)
    lap_rows = keys.assign(is_complete=[False] + [True] * 11, coast_share=0.04, full_throttle_share=0.5,
                           brake_share=0.17, top_speed_kmh=np.arange(12) + 300.0)
    lake.write_table(lap_rows, lake.table_path(lake.GOLD, cf.LAP_TABLE, *QATAR, "R", root))
    corner_rows = pd.concat([keys.assign(corner_order=c, is_complete=True, corner_speed_kmh=s,
                                         exit_speed_kmh=s + 20.0) for c, s in ((1, 100.0), (2, 250.0))])
    lake.write_table(corner_rows, lake.table_path(lake.GOLD, cf.CORNER_TABLE, *QATAR, "R", root))
    laps = ti.load_laps([2024], root=str(root))
    q = laps[(laps["round"] == QATAR[1])].set_index(["driver_code", "lap_number"])
    first, second = tuple(keys.iloc[0]), tuple(keys.iloc[1])
    assert np.isnan(q.loc[first, "top_speed_kmh"])                     # not a whole lap: no shares, no top speed
    assert q.loc[second, "top_speed_kmh"] == 301.0
    assert q.loc[second, "slow_speed_kmh"] == pytest.approx(110.0)     # corner 1 only: (100 + 120) / 2
    assert len(laps) == len(evaluate.load_laps([2024], root=str(root)))   # a join, never a row more or less
    other = laps[laps["round"] != QATAR[1]]
    assert other[list(ti.RAW_COLUMNS)].isna().all().all()                # British: no corner tables, all unknown


def test_2026_is_locked_like_the_test_season(golden_gold_lake):
    with pytest.raises(evaluate.SeasonLocked):
        evaluate.load_laps([2026], root=golden_gold_lake)
    with pytest.raises(evaluate.SeasonLocked):
        ti.load_laps([2024, 2026], root=golden_gold_lake)


def test_the_one_time_test_fits_on_old_seasons_and_states_its_decision(coasting, monkeypatch, tmp_path, capsys):
    train, test, _ = coasting
    new_era = test.assign(season=2026)
    asked = []

    def fake_load(seasons, root, open_test_set=False):
        asked.append((tuple(seasons), open_test_set))
        return new_era if tuple(seasons) == evaluate.NEW_ERA_SEASONS else train

    monkeypatch.setattr(ti, "load_laps", fake_load)
    table = ti.open_new_era(root=str(tmp_path))
    assert asked == [(evaluate.DEVELOPMENT_SEASONS, False), (evaluate.NEW_ERA_SEASONS, True)]
    both = table[(table["model"] == "boosted + both") & (table["laps_ahead"] == 1)].iloc[0]
    assert both["verdict"] == "better"                                   # the made-up coasting effect is real
    out = capsys.readouterr().out
    assert "telemetry inputs KEPT" in out
    assert lake.report_path(ti.REPORT + "_2026", str(tmp_path)).exists()
