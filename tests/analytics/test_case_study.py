"""The case study's numbers (Phase 6.3), golden on the 2024 Hungarian GP: the real lap data of tests/fixtures/lake_hungary."""

import pandas as pd
import pytest

from src.analytics import case_study as cs
from src.models import evaluate
from src.pipeline import lake
from src.pipeline.cleaner import build_silver
from tests.conftest import HUNGARY


def test_the_lead_changed_hands_three_times(hungary_silver_laps):
    """PIA passed NOR at turn 1 on lap 1, NOR got ahead through the second stops (lap 48), PIA got it back on lap 68."""
    changes = cs.order_changes(hungary_silver_laps, "PIA", "NOR")
    assert list(zip(changes["lap_number"], changes["ahead"])) == [(1, "PIA"), (48, "NOR"), (68, "PIA")]


def test_the_laps_norris_gave_away_and_piastris_track_limits_lap(hungary_silver_laps):
    nor = cs.laps_given_away(hungary_silver_laps, "NOR")
    assert nor["lap_number"].tolist() == [67, 68]                         # the give-back: 3 and 4 s slower
    assert nor["lost_sec"].between(2.5, 5.0).all()
    assert cs.laps_given_away(hungary_silver_laps, "PIA")["lap_number"].tolist() == [33]   # wide at turn 11, deleted


def test_the_gap_leaves_pit_laps_out(hungary_silver_laps):
    with_pits = cs.gap_at_line(hungary_silver_laps, "PIA", "NOR", without_pit_laps=False)
    gap = cs.gap_at_line(hungary_silver_laps, "PIA", "NOR")
    assert with_pits.max() > 15                    # NOR in the pit lane: a lap where PIA looks 20 s ahead
    assert gap.max() < 6 and -gap.min() < 7        # on track they were never more than a few seconds apart
    assert 1.5 < gap.iloc[-1] < 2.5                # PIA won by about 2 s (officially 2.141 s)
    assert not set(gap.index) & {17, 18, 45, 47}   # the stop laps are not in it


def test_nothing_is_made_up_when_a_report_is_missing(hungary_lake):
    build_silver(*HUNGARY, "R", lake_root=hungary_lake, telemetry=False)
    table = cs.facts(*HUNGARY, ("PIA", "NOR"), hungary_lake, model=False)
    assert table.loc[table["quantity"] == "P1", "value"].iloc[0].startswith("PIA")
    absent = table[table["quantity"].str.endswith("not in this lake")]
    assert set(absent["section"]) == {"analytics", "strategy", "pace"}      # named, with the command to make them
    assert (absent["value"].str.startswith("run python -m")).all()
    assert not table["value"].map(lambda v: isinstance(v, float) and pd.isna(v)).any()


def test_the_model_check_refuses_a_locked_season(tmp_path):
    with pytest.raises(evaluate.SeasonLocked):
        cs.held_out_scores(2025, 13, str(tmp_path))


def test_the_command_writes_its_report(hungary_lake, capsys):
    build_silver(*HUNGARY, "R", lake_root=hungary_lake, telemetry=False)
    assert cs.main(["--no-model", "--lake", hungary_lake]) == 0
    written = lake.read_report("case_study_2024_13", hungary_lake)
    assert {"section", "quantity", "value", "source"} <= set(written.columns)
    assert "PIA ahead of the other from lap" in capsys.readouterr().out


def test_a_run_of_slow_laps_is_judged_against_the_laps_before_it():
    """Three laps of 90 s, then three of 95 s: each slow lap is compared with laps before it only, so all three count.
    (Let a lap into its own baseline and by the third 95 s lap the 'normal' pace is 95: the run hides itself.)"""
    laps = pd.DataFrame({"driver_code": "XXX", "lap_number": range(1, 7), "lap_time_sec": [90.0] * 3 + [95.0] * 3,
                         "is_clean_lap": True})
    slow = cs.laps_given_away(laps, "XXX")
    assert slow["lap_number"].tolist() == [4, 5, 6] and (slow["lost_sec"] == 5.0).all()


def _lap(driver, n, end, in_lap=False, out_lap=False):
    return {"driver_code": driver, "lap_number": n, "lap_end_sec": end, "is_in_lap": in_lap, "is_out_lap": out_lap}


def test_the_margin_at_the_flag_is_on_each_cars_own_last_lap():
    """Australia 2023's shape: the race ends on in- and out-laps after a red flag, and Silver holds the lap begun after
    the flag with no end. The margin is the gap on the last lap the two cars completed, pit laps or not; two LAPPED
    cars are compared on their own last lap (not the winner's), a car a lap down is '+1 lap', a retired car has none."""
    laps = pd.DataFrame([_lap("AAA", 1, 100.0), _lap("BBB", 1, 105.0), _lap("CCC", 1, 110.0), _lap("DDD", 1, 112.5),
                         _lap("AAA", 2, 200.0, in_lap=True), _lap("BBB", 2, 200.2, in_lap=True),
                         _lap("CCC", 2, 215.0), _lap("DDD", 2, 218.0),
                         _lap("AAA", 3, 300.0, out_lap=True), _lap("BBB", 3, 300.157, out_lap=True),
                         _lap("AAA", 4, None), _lap("BBB", 4, None), _lap("CCC", 3, None)])
    finished = {"AAA": 3, "BBB": 3, "CCC": 2, "DDD": 2}
    assert cs.margin_at_flag(laps, "AAA", "BBB", finished) == pytest.approx(0.157)    # not lap 1's 5 s
    assert cs.margin_at_flag(laps, "CCC", "DDD", finished) == pytest.approx(3.0)      # both lapped: their lap 2
    assert cs.margin_at_flag(laps, "AAA", "CCC", finished) == "+1 lap"
    assert cs.margin_at_flag(laps, "CCC", "AAA", finished) == "-1 lap"
    assert cs.margin_at_flag(laps, "AAA", "BBB", {"AAA": 3}) is None                  # BBB retired


def test_the_facts_with_the_reports_present(hungary_lake):
    """The path that made the page: reports in the lake. Unknown stays 'unknown' (2023's missing pit table, a step with
    no answer), counts print as whole numbers, the undercut's tyre ages are taken on the SAME lap (NOR's in-lap 45:
    NOR 29 laps old, PIA 28; PIA's 30 is from his own stop two laps later), a driver who never led gets no 'largest
    lead' row, and the last-lap margin is PIA's ~2 s."""
    build_silver(*HUNGARY, "R", lake_root=hungary_lake, telemetry=False)
    race = {"season": HUNGARY[0], "round": HUNGARY[1]}
    lake.write_report(pd.DataFrame([{**race, "step": 2, "quantity": "tyre changes", "value": 40.0, "uncertainty": None},
                                    {**race, "step": 5, "quantity": "undercuts that worked, %", "value": None,
                                     "uncertainty": None}]), "race_report", hungary_lake)
    lake.write_report(pd.DataFrame([{**race, "driver_code": "NOR", "lap_number": 45, "pit_lane_time_sec": None,
                                     "stationary_sec": 2.2}]), "pit_stops", hungary_lake)
    lake.write_report(pd.DataFrame([{**race, "status": "attempt", "driver_code": "NOR", "in_lap": 45, "car_ahead": "PIA",
                                     "car_ahead_in_lap": 47, "gap_before_sec": 2.04, "worked": True, "gain_sec": 5.428,
                                     "stop_gain_sec": 0.6, "between_gain_sec": 0.0, "track_gain_sec": 4.828,
                                     "compound_before": "HARD", "compound_after": "MEDIUM", "car_ahead_compound_before": "HARD",
                                     "car_ahead_compound_after": "MEDIUM"}]), "undercuts", hungary_lake)
    table = cs.facts(*HUNGARY, ("PIA", "NOR"), hungary_lake, model=False)
    value = lambda text: table.loc[table["quantity"].str.contains(text, regex=False), "value"].iloc[0]
    assert value("tyre changes") == 40 and isinstance(value("tyre changes"), int)
    assert value("undercuts that worked") == "unknown"
    assert value("NOR stop on lap 45") == "unknown / 2.2"
    assert value("tyres on lap 45") == "NOR HARD 29 laps old -> MEDIUM; PIA HARD 28 laps old (-> MEDIUM on lap 47)"
    assert 1.5 < value("PIA's margin over NOR at the flag") < 2.5
    assert not table["value"].map(lambda v: isinstance(v, float) and pd.isna(v)).any()
    leader = cs.facts(*HUNGARY, ("PIA", "SAR"), hungary_lake, model=False)    # SAR never ahead of PIA
    assert not leader["quantity"].str.contains("largest lead of SAR").any()
    assert leader["quantity"].str.contains("largest lead of PIA").any()
