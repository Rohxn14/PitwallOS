"""
situations.py piece 1: where following costs time. Made-up stints where the answer is known: each corner has its own
level and tyre wear, following adds a fixed cost to some corners (and takes time off a fast one: the tow). The method
must give back exactly those costs, they must add up to the lap's, and a stint without enough clear laps says nothing.

Which laps (the ultrareview's findings, 2026-12-03): a lap behind a backmarker or being lapped is neither following
nor clear (hand-built line crossings); slick stints on a wet or drying track are left out (British 2024, golden); a
lap without a tyre age cannot bend the line; every pace lap is counted in the ledger (Qatar 2024); one broken race is
skipped, not fatal; a mixed-conditions race is skipped whole (British 2024); an empty lake gives a message, not a
traceback.
"""

import numpy as np
import pandas as pd
import pytest

from src.analytics import degradation as deg
from src.analytics import dirty_air as air
from src.analytics.laps import classify_laps, race_pace
from src.pipeline import lake
from src.pipeline.cleaner import clean_laps
from src.telemetry import corner_features as cf
from src.telemetry import situations as st
from tests.helpers import make_bronze_laps, make_weather

CORNERS = {1: ("slow", 20.0, 0.30), 2: ("medium", 15.0, 0.20), 3: ("fast", 10.0, -0.10)}   # type, base, cost
BRITISH, QATAR = (2024, 12), (2024, 23)


def made_up_stint(driver="AAA", stint="AAA|1|MEDIUM", laps=range(2, 22), following=(8, 9, 10, 15, 16)):
    rows = []
    for lap in laps:
        age = lap - 1.0
        for order, (kind, base, cost) in CORNERS.items():
            follow = lap in following
            rows.append({"driver_code": driver, "stint": stint, "lap_number": lap, "corner_order": order,
                         "corner_type": kind, "tyre_age": age, "traffic": "following" if follow else "clear",
                         "segment_time_sec": base + 0.02 * order * age + (cost if follow else 0.0)})
    return pd.DataFrame(rows)


def test_the_cost_of_following_comes_back_exactly_per_corner_and_adds_up_to_the_lap():
    seg = made_up_stint()
    cost = st.following_cost(seg)
    for order, (_, _, expected) in CORNERS.items():
        assert cost.loc[cost["corner_order"] == order, "cost_sec"].to_numpy() == pytest.approx([expected] * 5)
    table = st.by_type(cost, seg).set_index("corner_type")
    assert table["cost_per_lap_sec"].sum() == pytest.approx(0.40)              # 0.30 + 0.20 - 0.10
    assert table.loc["fast", "cost_per_lap_sec"] == pytest.approx(-0.10)        # the tow: a gain, kept as a gain
    assert table["share_of_cost"].sum() == pytest.approx(1.0)
    assert table.loc["slow", "share_of_time"] == pytest.approx(
        seg.loc[(seg["traffic"] == "clear") & (seg["corner_order"] == 1), "segment_time_sec"].sum()
        / seg.loc[seg["traffic"] == "clear", "segment_time_sec"].sum())


def test_tyre_wear_is_not_mistaken_for_traffic():
    # following only late in the stint, when the tyres are oldest: the clear-air line must remove the wear
    seg = made_up_stint(following=(19, 20, 21))
    cost = st.following_cost(seg)
    assert cost.groupby("corner_order")["cost_sec"].mean().to_numpy() == pytest.approx([0.30, 0.20, -0.10])


def test_a_clear_lap_without_a_tyre_age_does_not_flatten_the_line():
    # before the fix one NaN age made np.ptp NaN, the line went flat, and late following laps were charged the wear
    seg = made_up_stint(following=(19, 20, 21))
    seg.loc[seg["lap_number"] == 3, "tyre_age"] = np.nan
    cost = st.following_cost(seg)
    assert cost.groupby("corner_order")["cost_sec"].mean().to_numpy() == pytest.approx([0.30, 0.20, -0.10])


def test_a_following_lap_without_a_tyre_age_is_not_costed():
    seg = made_up_stint(following=(19, 20, 21))
    seg.loc[(seg["lap_number"] == 20) & (seg["corner_order"] == 2), "tyre_age"] = np.nan
    assert sorted(st.following_cost(seg)["lap_number"].unique()) == [19, 21]   # a lap's corners must all be costed


def test_a_stint_without_enough_clear_laps_says_nothing():
    seg = made_up_stint(laps=range(2, 7), following=(4, 5, 6))       # 2 clear laps only
    assert st.following_cost(seg).empty
    assert st.by_type(st.following_cost(seg), seg).empty


def test_corner_types_by_speed():
    assert [st.corner_type(v) for v in (90, 149.9, 150, 219.9, 220, 300)] == \
        ["slow", "slow", "medium", "medium", "fast", "fast"]


def test_the_thresholds_are_phase_2s():
    assert (st.FOLLOWING_SEC, st.CLEAR_SEC) == (air.FOLLOW_THRESHOLD_SEC, air.CLEAR_AIR_SEC)


# --- which laps ----------------------------------------------------------------------------------------------------

def crossings_race():
    """
    (Phase 2's hand-built race, tests/analytics/test_dirty_air.py.) AAA leads, laps of 100 s. BBB runs 1.2 s behind
    it. CCC starts slowly and is lapped during lap 4: it crosses at 299 (its lap 2) just before AAA ends lap 3 at
    300, then just after AAA ends lap 4.
    """
    rows = []
    for k in range(1, 11):
        rows.append({"driver": "AAA", "lap": k, "start": 100.0 * (k - 1), "end": 100.0 * k})
        rows.append({"driver": "BBB", "lap": k, "start": 100.0 * (k - 1) + (1.2 if k > 1 else 0.0),
                     "end": 100.0 * k + 1.2})
    ccc = [150.0, 299.0, 401.0] + [401.0 + 101.0 * n for n in range(1, 8)]
    for k, end in enumerate(ccc, start=1):
        rows.append({"driver": "CCC", "lap": k, "start": 0.0 if k == 1 else ccc[k - 2], "end": end})
    laps, _ = clean_laps(make_bronze_laps(rows), make_weather([(0.0, 30.0, False)]), 2024, 1, "R")
    return classify_laps(laps)


def test_laps_near_a_car_on_another_lap_are_neither_following_nor_clear():
    t = st.traffic(crossings_race()).set_index(["driver_code", "lap_number"])["traffic"]
    assert t[("AAA", 4)] == air.EXCLUDED_BACKMARKER       # 1.0 s behind CCC, a lap down: was 'following' before
    assert t[("BBB", 5)] == air.EXCLUDED_BACKMARKER       # 0.2 s behind CCC
    assert t[("CCC", 4)] == air.EXCLUDED_BEING_LAPPED     # 1.0 s behind AAA, a lap up: blue flags
    assert t[("BBB", 4)] == st.FOLLOWING                  # 1.2 s behind AAA on the same lap
    assert t[("AAA", 5)] == st.CLEAR                      # 98.8 s behind BBB
    assert t[("AAA", 2)] == air.EXCLUDED_NO_GAP           # nobody crossed before AAA


@pytest.fixture(scope="module")
def golden(golden_silver_laps):
    return {race: st.traffic(race_pace(laps).laps) for race, laps in golden_silver_laps.items()}


def test_british_slick_stints_on_a_wet_track_are_left_out(golden):
    t = golden[BRITISH]
    wet = t[t["traffic"] == deg.EXCLUDED_WET_TRACK]
    assert len(wet) > 0
    used = t[t["traffic"].isin([st.FOLLOWING, st.CLEAR])]
    assert not set(used["stint"]) & set(wet["stint"])     # the whole stint goes, not just its rainy laps


def test_qatar_every_pace_lap_is_counted_once(golden):
    t = golden[QATAR]
    ledger = st.ledger(t).set_index("reason")["laps"]
    assert ledger["pace laps"] == len(t) == ledger.drop("pace laps").sum()
    assert ledger[air.EXCLUDED_BACKMARKER] + ledger[air.EXCLUDED_BEING_LAPPED] > 0
    assert ledger[deg.EXCLUDED_WET_TRACK] == 0
    assert ledger[f"used: {st.FOLLOWING}"] > 0 and ledger[f"used: {st.CLEAR}"] > 0
    lap = t.set_index(["driver_code", "lap_number"]).loc[("PIA", 8)]   # 1.004 s behind RUS (Phase 2's golden)
    assert lap["traffic"] == st.FOLLOWING


# --- every race ----------------------------------------------------------------------------------------------------

def test_a_broken_race_is_skipped_and_an_empty_report_is_a_message(tmp_path, capsys):
    root = tmp_path / "lake"
    # a corner table with no Silver laps beside it: race_segments cannot read the race
    lake.write_table(pd.DataFrame({"driver_code": ["AAA"], "lap_number": [2]}),
                     lake.table_path(lake.GOLD, cf.CORNER_TABLE, 2026, 3, "R", root))
    report, total, skipped = st.season([2026], root)
    assert report.empty and len(skipped) == 1 and "2026 round 3" in skipped[0]
    assert st.main(["--season", "2026", "--lake", str(root)]) == 1
    out = capsys.readouterr().out
    assert "left out: 2026 round 3" in out and "no report" in out


def test_a_mixed_conditions_race_is_left_out_whole(tmp_path, golden_silver_laps):
    root = tmp_path / "lake"
    lake.write_table(golden_silver_laps[BRITISH], lake.table_path(lake.SILVER, "laps", *BRITISH, "R", root))
    lake.write_table(pd.DataFrame({"driver_code": ["VER"], "lap_number": [2], "corner_order": [1],
                                   "is_complete": [True], "corner_speed_kmh": [100.0], "segment_time_sec": [30.0]}),
                     lake.table_path(lake.GOLD, cf.CORNER_TABLE, *BRITISH, "R", root))
    report, total, skipped = st.season([2024], root)
    assert report.empty and total.empty
    assert skipped == ["2024 round 12: mixed conditions (a car on inters or wets)"]
