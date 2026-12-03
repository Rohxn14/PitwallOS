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
from src.telemetry import track_model as tm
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


# === pieces 2 and 3 ================================================================================================
# The race trace, DRS zones and gains, passes and attacks: made-up cars whose answers are known, then Hungary 2024
# (golden, tests/fixtures/situations: NOR and PIA, laps 66-69): Norris let Piastri by on lap 68, before turn 1,
# without DRS (Piastri started the lap 3.0 s behind).

from pathlib import Path

FIXTURES = Path(__file__).parent.parent / "fixtures" / "situations"


def straight_trace(speed_ms, start_m=0.0, end_m=3000.0, t0=0.0, drs=None):
    race_m = np.arange(start_m, end_m, speed_ms * 0.1)
    time = t0 + (race_m - start_m) / speed_ms
    open_ = np.zeros(len(race_m), bool) if drs is None else drs(race_m)
    return st.Trace(race_m, time, np.full(len(race_m), speed_ms * 3.6), open_)


def test_crossing_times_interpolate_and_a_hole_is_unknown():
    tr = straight_trace(50.0)
    assert st.crossing_times(tr, [0.0, 1002.5, 2995.0]) == pytest.approx([0.0, 20.05, 59.9])   # 2995: the last sample
    keep = (tr.race_m < 1000) | (tr.race_m > 1100)                       # 2 s without samples
    holed = st.Trace(tr.race_m[keep], tr.time[keep], tr.speed[keep], tr.drs[keep])
    t = st.crossing_times(holed, [990.0, 1050.0, 1200.0, 5000.0])
    assert t[0] == pytest.approx(19.8) and np.isnan(t[1]) and t[2] == pytest.approx(24.0) and np.isnan(t[3])


def test_side_by_side_flicker_is_not_a_pass_a_lasting_swap_is():
    points = np.arange(0.0, 4000.0, st.GRID_M)
    a = points / 50.0
    b = a + 0.5                                                           # B half a second behind ...
    b[(points > 1000) & (points < 1200)] -= 0.6                          # ... ahead for 200 m: side by side, noise
    b[points >= 2500] -= 1.0                                              # ... then ahead for good from 2500 m
    hold = int(st.HOLD_M / st.GRID_M)
    changes = st.order_changes(a, b, hold)
    assert len(changes) == 1
    new, old, a_ahead = changes[0]
    assert (points[new], points[old], a_ahead) == (2500.0, 2475.0, -1)
    p = st.find_passes(["AAA", "BBB"], points, np.vstack([a, b]))          # the same through find_passes
    assert p[["passer", "passed", "at_m"]].values.tolist() == [["BBB", "AAA", 2500.0]]


def test_lapping_a_car_is_not_a_pass_but_a_real_pass_is():
    lap = 1000.0
    fast, slow = straight_trace(60.0, end_m=5 * lap), straight_trace(40.0, end_m=5 * lap)   # fast laps slow
    late = straight_trace(55.0, end_m=5 * lap, t0=10.0)                                      # starts 10 s late
    drivers, points, times = st.crossing_matrix({"FST": fast, "SLW": slow, "LTE": late}, lap, 5)
    p = st.find_passes(drivers, points, times)
    assert set(zip(p["passer"], p["passed"])) == {("LTE", "SLW")}       # LTE overtakes SLW; FST passes nobody
    # LTE (55 m/s, 10 s late) reaches SLW (40 m/s) where 10 + x/55 = x/40: x = 1466.7 m, next grid point 1475.
    # (A pass in the first HOLD_M of the race is not seen: the old order never held. Lap 1 is counted apart anyway.)
    assert p["at_m"].iloc[0] == 1475.0


def test_a_use_of_drs_must_last_and_cover_ground():
    def flap(m):
        return ((m > 1000) & (m < 1500)) | ((m > 2000) & (m < 2012))         # 500 m, then 12 m (0.25 s at 50 m/s)
    uses = st.drs_uses(straight_trace(50.0, drs=flap), 5000.0)
    assert uses["start_m"].to_numpy() == pytest.approx([1000.0], abs=6)
    still = st.Trace(np.full(10, 700.0), np.arange(10) * 0.1, np.zeros(10), np.ones(10, bool))   # positions stood still
    assert st.drs_uses(still, 5000.0).empty


def test_drs_zones_are_found_where_the_uses_start_one_across_the_line():
    length = 5000.0
    rng = np.random.default_rng(1)
    a = pd.DataFrame({"start_m": 1200 + rng.normal(0, 10, 40), "end_m": 1800 + rng.normal(0, 10, 40)})
    # opening ON the line: half the uses start just before it (4985-4999 m), half just after (1-15 m)
    b = pd.DataFrame({"start_m": np.linspace(4985, 5015, 30) % length, "end_m": 450 + rng.normal(0, 10, 30)})
    noise = pd.DataFrame({"start_m": [3000.0, 3500.0], "end_m": [3100.0, 3600.0]})
    zones = st.find_zones(pd.concat([a, b, noise]), length)
    assert list(zones["uses"]) == [30, 40] and list(zones["zone"]) == [1, 2]      # numbered from the line
    # zone 1 starts at the line: within 5 m of it ROUND THE LOOP (a plain median of 4985-4999 and 1-15 is ~2500 m)
    assert min(zones["start_m"].iloc[0], length - zones["start_m"].iloc[0]) < 5
    assert zones["start_m"].iloc[1] == pytest.approx(1200, abs=10)
    assert zones["length_m"].to_numpy() == pytest.approx([450, 600], abs=10)


def made_up_zone_passes():
    """One car, one stint, one zone. Clear: 20 s + 0.01 s per lap of tyre age, 300 km/h. The tow saves 0.15 s at
    0.3 s behind, 0.05 s at 0.8 s; DRS saves 0.20 s more at either gap. Most DRS passes are at 0.8 s, most tow ones at
    0.3 s: an unmatched comparison would say DRS alone is worth almost nothing."""
    rows = []
    def add(lap, kind, gap, saving, kmh):
        rows.append({"driver_code": "AAA", "stint": "AAA|1|HARD", "zone": 1, "lap_number": lap, "tyre_age": lap,
                     "kind": kind, "gap_sec": gap, "zone_time_sec": 20.0 + 0.01 * lap - saving,
                     "top_speed_kmh": 300.0 + kmh})
    for lap in range(2, 12):
        add(lap, st.CLEAR, 5.0, 0.0, 0.0)
    for lap, gap in zip(range(12, 16), (0.3, 0.8, 0.8, 0.8)):
        add(lap, st.DRS, gap, (0.15 if gap < 0.5 else 0.05) + 0.20, 20.0)
    for lap, gap in zip(range(16, 20), (0.3, 0.3, 0.3, 0.8)):
        add(lap, st.TOW, gap, 0.15 if gap < 0.5 else 0.05, 5.0)
    return pd.DataFrame(rows)


def test_drs_and_tow_gains_come_back_exactly_and_drs_alone_is_matched_by_gap():
    gains = st.zone_gains(made_up_zone_passes())
    drs, tow = gains[gains["kind"] == st.DRS], gains[gains["kind"] == st.TOW]
    assert drs["gain_sec"].to_numpy() == pytest.approx([0.35, 0.25, 0.25, 0.25])
    assert tow["gain_sec"].to_numpy() == pytest.approx([0.15, 0.15, 0.15, 0.05])
    assert drs["speed_gain_kmh"].to_numpy() == pytest.approx([20.0] * 4)
    assert st.drs_alone(gains) == pytest.approx(0.20)
    assert drs["gain_sec"].mean() - tow["gain_sec"].mean() == pytest.approx(0.15)   # unmatched: wrong


def test_zone_passes_are_labelled_by_the_gap_at_the_zone_and_the_flap():
    laps = pd.DataFrame({"driver_code": "AAA", "lap_number": range(1, 9), "stint": "AAA|1|HARD", "tyre_age": 5.0,
                         "traffic": [deg.EXCLUDED_WET_TRACK] + [st.BETWEEN] * 7})
    zones = pd.DataFrame({"zone": [1], "start_m": [1000.0], "length_m": [500.0]})
    passes = pd.DataFrame({"driver_code": "AAA", "zone": 1, "lap_number": range(1, 9),
                           "gap_sec": [0.5, 0.5, 0.5, 0.5, 4.0, 4.0, 0.5, 2.0],
                           "open_share": [1.0, 1.0, 0.0, 0.3, 0.0, 1.0, 1.0, 0.0],
                           "car_ahead_laps_up": [0, 0, 0, 0, 0, 0, -1, 0]})
    kind = st.zone_traffic(passes, laps, zones, 5000.0)["kind"].tolist()
    assert kind == [None,            # a wet-track lap
                    st.DRS, st.TOW,  # under 1 s: flap open / shut
                    None,            # flap open on a third of it: neither
                    st.CLEAR, None,  # 3 s+ with the flap shut; open (a misreading): left out
                    None,            # 0.5 s behind a backmarker
                    None]            # 1-3 s behind


def made_up_laps(rows):
    return pd.DataFrame(rows).assign(is_in_lap=lambda d: d.get("is_in_lap", False),
                                     is_out_lap=lambda d: d.get("is_out_lap", False))


def test_each_pass_gets_why_it_is_or_is_not_a_racing_pass_and_where():
    length = 1000.0
    corners = pd.DataFrame({"order": [1, 2], "label": ["1", "2"], "distance_m": [250.0, 750.0]})
    zones = pd.DataFrame({"zone": [1], "start_m": [900.0], "length_m": [200.0]})            # crosses the line
    laps = []
    for code in ("AAA", "BBB"):
        for n in range(1, 7):
            laps.append({"driver_code": code, "lap_number": n, "lap_time_sec": 60.0, "track_status": "1",
                         "is_in_lap": code == "BBB" and n == 3, "is_out_lap": False})
    laps = pd.DataFrame(laps)
    laps.loc[(laps["driver_code"] == "AAA") & (laps["lap_number"] == 4), "track_status"] = "14"
    laps.loc[(laps["driver_code"] == "BBB") & (laps["lap_number"] == 5), "lap_time_sec"] = np.nan
    passes = pd.DataFrame({"passer": "AAA", "passed": "BBB", "at_m": [150.0, 1300.0, 2400.0, 3500.0, 4600.0, 5450.0, 5700.0],
                           "old_order_m": [125.0, 1275.0, 2375.0, 3475.0, 4575.0, 5425.0, 5300.0], "time_sec": 1.0})
    tr = straight_trace(50.0, end_m=6000.0, drs=lambda m: ((m % length) > 900) | ((m % length) < 100))   # the zone
    d = st.describe_passes(passes, laps, {"AAA": tr, "BBB": tr}, zones, corners, length)
    assert d["status"].tolist() == [st.LAP1, st.RACING, st.PIT, st.NEUTRALISED, st.STOPPING, st.RACING, st.RACING]
    assert d["corner"].tolist()[:2] == ["1", "1"] and d.loc[5, "corner"] == "1"
    assert d.loc[1, "in_drs_zone"] and not d.loc[5, "in_drs_zone"]       # 300 m into the lap: zone end 100 + 300 = 400
    assert d.loc[1, "with_drs"] and not d.loc[5, "with_drs"]
    assert np.isnan(d.loc[6, "lap_m"]) and d.loc[6, "corner"] is None     # seen across 400 m: no place on the lap


def attack_race(bbb_pits_on=None, close_until=12):
    """AAA laps in 100 s; BBB 0.5 s behind at the end of laps 2..close_until (so it starts laps 3..close_until + 1
    0.5 s behind), then 1.2 s. Built through the cleaner, as Phase 2's tests build theirs."""
    def gap(k):
        return 0.0 if k < 2 else (0.5 if k <= close_until else 1.2)
    rows = []
    for k in range(1, 13):
        rows.append({"driver": "AAA", "lap": k, "start": 100.0 * (k - 1), "end": 100.0 * k})
        row = {"driver": "BBB", "lap": k, "start": 100.0 * (k - 1) + gap(k - 1), "end": 100.0 * k + gap(k)}
        if bbb_pits_on == k:
            row["pit_in"] = row["end"] - 2.0
        if bbb_pits_on is not None and k == bbb_pits_on + 1:
            row["pit_out"] = row["start"] + 20.0
        rows.append(row)
    laps, _ = clean_laps(make_bronze_laps(rows), make_weather([(0.0, 30.0, False)]), 2024, 1, "R")
    return classify_laps(laps)


def test_an_attack_is_held_passed_or_ended_by_a_stop():
    none = pd.DataFrame(columns=["passer", "passed", "lap_number", "status"])
    held = st.attacks(attack_race(), none)
    assert held[["attacker", "defender", "first_lap", "last_lap", "outcome"]].values.tolist() == \
        [["BBB", "AAA", 3, 12, st.HELD]]
    won = pd.DataFrame({"passer": ["BBB"], "passed": ["AAA"], "lap_number": [7], "status": [st.RACING]})
    assert st.attacks(attack_race(), won)["outcome"].tolist() == [st.PASSED]
    pit = pd.DataFrame({"passer": ["BBB"], "passed": ["AAA"], "lap_number": [7], "status": [st.PIT]})
    assert st.attacks(attack_race(), pit)["outcome"].tolist() == [st.HELD]        # a swap in the pits is no pass
    # the attack runs laps 3-7; a pass on lap 8, the lap after it, still counts (the move began under 1 s)
    late = pd.DataFrame({"passer": ["BBB"], "passed": ["AAA"], "lap_number": [8], "status": [st.RACING]})
    assert st.attacks(attack_race(close_until=6), late)[["last_lap", "outcome"]].values.tolist() == [[7, st.PASSED]]
    later = late.assign(lap_number=9)
    assert st.attacks(attack_race(close_until=6), later)["outcome"].tolist() == [st.HELD]
    stop = st.attacks(attack_race(bbb_pits_on=8), none)
    assert stop[["first_lap", "last_lap", "outcome"]].values.tolist()[0] == [3, 7, st.STOP]


@pytest.fixture(scope="module")
def hungary():
    tel = pd.read_parquet(FIXTURES / "hungary_2024_telemetry.parquet")
    line = pd.read_parquet(FIXTURES / "hungary_2024_track_line.parquet")
    corners = cf.corner_list(pd.read_parquet(FIXTURES / "hungary_2024_track_corners.parquet"))
    laps = pd.read_parquet(FIXTURES / "hungary_2024_laps.parquet")
    length = tm.lap_length(line)
    return st.race_traces(tel, line, length), laps, corners, length


def test_hungary_2024_norris_lets_piastri_by_before_turn_1_on_lap_68(hungary):
    traces, laps, corners, length = hungary
    drivers, points, times = st.crossing_matrix(traces, length, 69)
    passes = st.find_passes(drivers, points, times)
    zones = pd.DataFrame({"zone": [1], "start_m": [4193.0], "length_m": [585.0]})     # the main straight's zone
    d = st.describe_passes(passes, laps, traces, zones, corners, length)
    assert len(d) == 1
    p = d.iloc[0]
    assert (p["passer"], p["passed"], p["lap_number"], p["status"]) == ("PIA", "NOR", 68, st.RACING)
    assert p["corner"] == "1" and 0 < p["lap_m"] < corners["distance_m"].iloc[0] + 100   # by turn 1
    assert p["in_drs_zone"] and not p["with_drs"]                                     # 3 s behind: no DRS
    lap68 = laps.set_index(["driver_code", "lap_number"]).loc[("NOR", 68)]
    assert lap68["lap_start_sec"] < p["time_sec"] < lap68["lap_start_sec"] + 15


def test_a_lap_that_does_not_measure_a_lap_is_left_out():
    assert not st.off_length(5300.0, 5330.0, 5356.0)
    assert st.off_length(4043.0, 5330.0, 5356.0)              # Bahrain 2025, Russell lap 46: speed sensor low
    assert st.off_length(5360.0, 7819.0, 5356.0)              # ... and his place on the line, lap 45


def test_hungary_traces_keep_every_lap(hungary):
    traces, *_ = hungary
    assert {d: t.dropped_laps for d, t in traces.items()} == {"NOR": 0, "PIA": 0}
