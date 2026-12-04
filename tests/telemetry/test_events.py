"""
Phase 5.6: events (src/telemetry/events.py). Piece 1, pit stops.

A stop worked by hand (braking, a wheel-gun flicker in the middle, the offset); a hole, a drive-through. A made-up race
with one passage of every status. The pit-lane referee by hand. Crews: telemetry first, red flags and held cars out.
Golden: Qatar 2024 (every car's telemetry within 32 s of its in-lap's end, `tests/fixtures/events/`): Norris's 10 s
stop-go penalty on lap 45 timed 10.4 s (official 10.8), Verstappen's lap-35 stop 2.4 s (official 2.5), every official
stop found, and the referee backs the telemetry on Norris's and Piastri's stops. The command on a lake.

Piece 2, track limits: every message shape parsed (pit entry, NEXT LAP, LAP DELETED, a time given back); the deleted
lap found by its time, else by the message's lap; the gain against the neighbours by hand. Golden: Austria 2024, Norris's
five deleted laps (turn 3 on laps 10, 51 (PIT), 59, 64 - the lap of his collision with Verstappen, 2:00.257 - and turn 1
on lap 56).

Piece 3, corner mistakes: the loss against the neighbours by hand (traffic, a stint change, too few laps); the pass
split into the same lap and the next; where a mistake sits against the pass point.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline import lake
from src.telemetry import events as ev

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "events"


def trace(stop_from=1.0, stop_to=4.0):
    """10 Hz: 60 km/h braking to 0 at stop_from, standing to stop_to, 10 km/h half a second later, then away."""
    t = np.round(np.arange(0, 6.01, 0.1), 1)
    v = np.interp(t, [0, stop_from, stop_to, stop_to + 0.5, 6.0], [60, 0, 0, 10, 70])
    return t, v


# --- one stop ------------------------------------------------------------------------------------------------------

def test_a_stop_by_hand_with_a_wheel_gun_flicker():
    t, v = trace()
    v[(t >= 2.4) & (t <= 2.6)] = 3.0                      # the wheel gun spins a hub: under STOP_KMH, still a stop
    seconds, status = ev.stop_span(t, v)
    # <= 5 km/h from t = 1.0 (braking reaches 5 at 0.917, first reading after: 1.0) to 4.2 (10 km/h at 4.5 -> 5 at 4.25)
    assert status == ev.STOPPED
    assert seconds == pytest.approx(4.2 - 1.0 + ev.STOP_OFFSET_SEC)
    v[(t >= 2.4) & (t <= 2.6)] = 12.0                     # a flicker above the threshold does not split the stop
    assert ev.stop_span(t, v)[0] == pytest.approx(seconds)


def test_a_hole_is_unknown_and_a_drive_through_has_no_stop():
    t, v = trace()
    v[30] = np.nan
    assert ev.stop_span(t, v)[1] == ev.HOLE and np.isnan(ev.stop_span(t, v)[0])
    assert ev.stop_span(t, np.full(len(t), 78.0))[1] == ev.NO_STOP
    assert ev.stop_span([], [])[1] == ev.HOLE


# --- one race --------------------------------------------------------------------------------------------------------

def made_up_race():
    """Five drivers, in-lap 10 ending at 1000 s (+ 100 s per driver): AAA stops 2.5 s, BBB drives through, CCC's
    in-lap is its last lap, DDD's out-lap is under a red flag, EEE is held in the lane 40 s longer than usual."""
    laps, tel = [], []
    for k, (driver, kind, lane) in enumerate([("AAA", "tyre_change", 22.0), ("BBB", "pass_through", 20.0),
                                              ("CCC", "ended", 21.0), ("DDD", "tyre_change", 22.5),
                                              ("EEE", "tyre_change", 62.0)]):
        end = 1000.0 + 100 * k
        for lap in (9, 10, 11):
            if driver == "CCC" and lap == 11:
                continue
            laps.append({"driver_code": driver, "team": f"T{k}", "lap_number": lap, "lap_end_sec": end + (lap - 10) * 90,
                         "is_in_lap": lap == 10, "is_red": driver == "DDD" and lap == 11,
                         "pit_kind": kind if lap == 10 else None, "pit_stop_time_sec": {"AAA": 2.5, "DDD": 30.0, "EEE": 41.0}.get(driver, np.nan),
                         "pit_lane_time_sec": lane if lap == 10 else np.nan})
        t = np.round(np.arange(end - 35, end + 35, 0.1), 1)
        v = np.full(len(t), 80.0)
        if driver != "BBB":
            v[(t >= end + 5) & (t <= end + 7.5)] = 0.0                       # standing 2.5 s, 5 s after the line
        tel.append(pd.DataFrame({"driver_code": driver, "session_time_sec": t, "speed_kmh": v}))
    return pd.DataFrame(laps), pd.concat(tel, ignore_index=True)


def test_every_status_on_a_made_up_race():
    laps, tel = made_up_race()
    table = ev.stops(laps, tel).set_index("driver_code")
    assert table["status"].to_dict() == {"AAA": ev.STOPPED, "BBB": ev.NO_STOP, "CCC": ev.NO_EXIT,
                                         "DDD": ev.RED_FLAG, "EEE": ev.HELD}
    # 0 from end + 5.0 to end + 7.5 (80 km/h on both sides: nothing in between under 5 km/h) -> 2.5 + offset
    assert table.loc["AAA", "stationary_sec"] == pytest.approx(2.5 + ev.STOP_OFFSET_SEC)
    assert table.loc[["CCC", "DDD", "EEE"], "stationary_sec"].isna().all()       # unknown, never guessed
    assert list(table["lap_number"]) == [10] * 5
    # the accuracy check compares crew stops only: the red-flag and held cars' official times are left out
    result = ev.check(table.reset_index())
    assert result["official stops"] == 1 and result["error median s"] == pytest.approx(0.2)


def test_the_referee_backs_the_time_that_leaves_the_usual_drive_through_the_lane():
    rows = [{"season": 2026, "round": 1, "driver_code": d, "status": ev.STOPPED, "official_stop_sec": o,
             "stationary_sec": s, "pit_lane_time_sec": lane}
            for d, o, s, lane in [("A", 2.5, 2.5, 22.5), ("B", 3.0, 3.1, 23.0), ("C", 2.8, 2.8, 22.8),   # drive 20 s
                                  ("D", 5.5, 2.4, 22.4),       # the lane says 2.4: official wrong
                                  ("E", 2.6, 4.0, 22.6)]]      # the lane says 2.6: telemetry wrong
    judged = ev.referee(pd.DataFrame(rows)).set_index("driver_code")
    assert list(judged.index) == ["D", "E"]
    assert judged.loc["D", "closer"] == "telemetry" and judged.loc["E", "closer"] == "official"
    assert judged.loc["D", "off_official_sec"] == pytest.approx(3.1)
    assert judged.loc["D", "off_telemetry_sec"] == pytest.approx(0.0)


def test_crews_take_the_telemetry_first_and_leave_out_red_flags_and_held_cars():
    rows = [{"season": 2025, "team": "T", "pit_kind": "tyre_change", "status": status, "official_stop_sec": o,
             "stationary_sec": s} for status, o, s in [(ev.STOPPED, 2.5, 2.4), (ev.STOPPED, 5.5, 2.6),
                                                       (ev.HOLE, 3.0, np.nan), (ev.STOPPED, np.nan, 4.5),
                                                       (ev.RED_FLAG, 30.0, np.nan), (ev.HELD, 40.0, np.nan)]]
    crew = ev.crews(pd.DataFrame(rows)).iloc[0]
    assert crew["stops"] == 4                                     # 2.4, 2.6, 3.0 (official: telemetry hole), 4.5
    assert crew["median"] == pytest.approx(2.8)
    assert crew["slow %"] == pytest.approx(25.0)
    assert crew["from telemetry %"] == pytest.approx(75.0)


# --- the golden race -----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qatar():
    laps = pd.read_parquet(FIXTURES / "qatar_2024_laps.parquet")
    tel = pd.read_parquet(FIXTURES / "qatar_2024_pit_telemetry.parquet")
    return laps, tel, ev.stops(laps, tel).assign(season=2024, round=23)


def test_qatar_2024_norris_stop_go_and_verstappen_stop(qatar):
    *_, table = qatar
    by = table.set_index(["driver_code", "lap_number"])
    assert by.loc[("NOR", 45), "pit_kind"] == "pass_through"     # the 10 s stop-go for ignoring yellow flags
    assert by.loc[("NOR", 45), "stationary_sec"] == pytest.approx(10.4, abs=0.05)
    assert by.loc[("NOR", 45), "official_stop_sec"] == pytest.approx(10.8)
    assert by.loc[("VER", 35), "stationary_sec"] == pytest.approx(2.4, abs=0.05)


def test_qatar_2024_every_official_stop_found_and_close(qatar):
    *_, table = qatar
    result = ev.check(table)
    assert result["official stops"] == 27
    assert result["found by telemetry %"] == 100.0
    assert result["error median s"] == pytest.approx(0.1, abs=0.01)
    assert result["over 0.5 s"] == 3                              # NOR 35, PIA 34 (the lane backs telemetry), LAW 35
    judged = ev.referee(table).set_index(["driver_code", "lap_number"])["closer"]
    assert judged[("NOR", 35)] == "telemetry" and judged[("PIA", 34)] == "telemetry"
    # a tyre change cannot happen without stopping: none shows "no stop"
    assert "tyre_change" not in set(table.loc[table["status"] == ev.NO_STOP, "pit_kind"])
    assert (table["status"] == ev.NO_STOP).sum() == 32


def test_the_command_on_a_lake(qatar, tmp_path, capsys):
    laps, tel, _ = qatar
    root = str(tmp_path)
    lake.write_table(laps.assign(season=2024, round=23), lake.table_path(lake.SILVER, "laps", 2024, 23, "R", root))
    lake.write_table(tel, lake.table_path(lake.SILVER, "telemetry", 2024, 23, "R", root))
    assert ev.main(["--season", "2024", "--piece", "pits", "--lake", root]) == 0
    out = capsys.readouterr().out
    assert "60 pit passages in 1 races" in out and "chosen on 2024-25" in out
    assert len(lake.read_report("pit_stops", root)) == 60
    assert lake.read_report("pit_crews", root)["stops"].sum() == 26          # the 26 tyre changes



# --- piece 2: track limits -------------------------------------------------------------------------------------------

from src.pipeline import openf1_translate as tr   # noqa: E402


def messages(*texts):
    return pd.DataFrame({"date": pd.date_range("2024-06-30 13:00", periods=len(texts), freq="min"), "message": texts})


def test_every_track_limits_message_shape_is_read():
    table = tr.track_limit_offences(messages(
        "CAR 4 (NOR) TIME 1:39.777 DELETED - TRACK LIMITS AT TURN 4 LAP 3 18:07:34",
        "CAR 14 (ALO) LAP DELETED - TRACK LIMITS AT TURN 4 LAP 34 18:58:59 (PIT)",
        "CAR 44 (HAM) TIME 1:10.981 DELETED - TRACK LIMITS AT TURN 10 (NEXT LAP)",
        "CAR 27 (HUL) LAP DELETED - TRACK LIMITS AT TURN 10 (NEXT LAP PIT)",
        "CAR 23 (ALB) TIME 1:43.075 DELETED - TRACK LIMITS AT TURN 18 LAP 36 (NEXT LAP)",
        "CAR 77 (BOT) TIME 1:36.251 DELETED - TRACK LIMITS AT PIT ENTRY LAP 23 20:43:50",
        "BLACK AND WHITE FLAG FOR CAR 4 (NOR) - TRACK LIMITS",
        "CAR 4 (NOR) TIME 1:39.777 WILL BE REINSTATED",           # Race Control's two real shapes of a deletion given back
        "CAR 14 (ALO) LAP 34 WILL BE REINSTATED"))
    assert list(table["driver_code"]) == ["NOR", "ALO", "HAM", "HUL", "ALB", "BOT"]     # the flag is not a deletion
    assert list(table["turn"]) == ["4", "4", "10", "10", "18", "PIT ENTRY"]
    assert table["deleted_time_sec"].iloc[0] == pytest.approx(99.777)
    assert np.isnan(table["deleted_time_sec"].iloc[1]) and np.isnan(table["message_lap"].iloc[2])
    assert list(table["next_lap"]) == [False, False, True, True, True, False]
    assert list(table["reinstated"]) == [True, True, False, False, False, False]


def test_the_deleted_lap_by_its_time_else_by_the_message():
    laps = pd.DataFrame({"driver_code": "AAA", "lap_number": [1, 2, 3, 4], "lap_time_sec": [90.0, 80.123, 80.5, 81.0],
                         "stint": 1, "tyre_life": [1, 2, 3, 4], "compound": "SOFT", "is_clean_lap": True,
                         "is_deleted": False, "team": "T"})
    offences = pd.DataFrame({"driver_code": "AAA", "turn": "1", "message_lap": [9.0, 2.0, np.nan],
                             "next_lap": [False, True, False], "deleted_time_sec": [80.1234, np.nan, np.nan]})
    found = ev.offence_laps(offences, laps)
    assert list(found["matched_by"]) == ["time", "message", "unknown"]
    # the time beats a wrong lap; with NEXT LAP the message's lap is already the deleted one (Albon, Britain 2024)
    assert list(found["lap_number"].fillna(-1)) == [2, 2, -1]


def test_the_gain_against_the_neighbours_by_hand():
    times = [90, 80.0, 80.2, 79.7, 80.4, 80.1, 80.3, 85.0]          # lap 8 is a new stint's out-lap
    laps = pd.DataFrame({"driver_code": "AAA", "lap_number": range(1, 9), "lap_time_sec": times,
                         "stint": [1] * 7 + [2], "is_clean_lap": [False] + [True] * 6 + [False],
                         "is_deleted": [False, False, False, True, False, False, False, False]})
    gain = ev.neighbour_gain(laps)
    # lap 4 (deleted, never anyone's neighbour): laps 1-7 within 3, clean, not deleted: 2, 3, 5, 6, 7 -> median 80.2
    assert gain[3] == pytest.approx(80.2 - 79.7)
    # lap 2: neighbours 3 and 5 (4 deleted, 1 not clean) -> only 2: unknown
    assert np.isnan(gain[1])
    assert np.isnan(gain[7])                                        # its stint has no other lap


@pytest.fixture(scope="module")
def austria():
    rc = pd.read_parquet(FIXTURES / "austria_2024_race_control.parquet")
    laps = pd.read_parquet(FIXTURES / "austria_2024_laps.parquet")
    return ev.offence_laps(tr.track_limit_offences(rc), laps.assign(gain_sec=ev.neighbour_gain(laps)))


def test_austria_2024_norris_five_deleted_laps(austria):
    nor = austria[austria["driver_code"] == "NOR"].set_index("lap_number")
    assert list(nor.index) == [10, 51, 56, 59, 64]
    assert list(nor["turn"]) == ["3", "3", "1", "3", "3"]
    assert nor.loc[51, "matched_by"] == "message"                   # 'LAP DELETED ... (PIT)': no time to match
    assert nor.loc[64, "lap_time_sec"] == pytest.approx(120.257)    # the lap of the collision with Verstappen
    assert len(austria) == 15 and (austria["matched_by"] != "unknown").all()


def test_offence_rates_by_tyre_age():
    offences = pd.DataFrame({"is_clean_lap": [True, True, False], "tyre_life": [2, 25, 3]})
    clean = pd.DataFrame({"tyre_life": [1, 2, 3, 4, 25, 26, 27, 28, 29, 30]})
    rates = ev.age_rates(offences, clean)
    assert rates.loc["1-5", "per 100 laps"] == pytest.approx(25.0)   # 1 of 4 (the offence on a pit lap left out)
    assert rates.loc["21+", "per 100 laps"] == pytest.approx(100 / 6, abs=0.01)


# --- piece 3: corner mistakes ----------------------------------------------------------------------------------------

def test_the_loss_at_a_corner_by_hand():
    laps = pd.DataFrame({"driver_code": "AAA", "lap_number": range(1, 10), "stint": [1] * 7 + [2] * 2,
                         "is_clean_lap": [False] + [True] * 8})
    gaps = pd.DataFrame({"driver_code": "AAA", "lap_number": range(1, 10),
                         "gap_on_track_start_sec": [np.nan, 3, 3, 0.8, 3, 3, 3, 3, 3]})      # lap 4 in traffic
    features = pd.DataFrame([{"driver_code": "AAA", "lap_number": n, "corner_order": c, "is_complete": True,
                              "segment_time_sec": 10.0 + 0.01 * c + (0.5 if (n, c) == (5, 1) else 0),
                              "min_speed_kmh": 80.0 - (12 if (n, c) == (5, 1) else 0)}
                             for n in range(1, 10) for c in (1, 2)])
    rows = ev.corner_losses(features, laps, gaps)
    one = rows[rows["corner_order"] == 1].set_index("lap_number")
    assert one.loc[5, "loss_sec"] == pytest.approx(0.5)             # neighbours 2, 3, 6, 7 (4 in traffic, 8 new stint)
    assert one.loc[5, "min_speed_drop_kmh"] == pytest.approx(-12.0)
    assert one.loc[3, "loss_sec"] == pytest.approx(0.0)
    assert np.isnan(one.loc[2, "loss_sec"])                         # neighbours 3, 5 only
    assert one.loc[[7, 8, 9], "loss_sec"].isna().all()              # a stint change leaves too few
    assert list(one["usable"]) == [False, True, True, False, True, True, True, True, True]
    assert rows.loc[rows["corner_order"] == 2, "loss_sec"].dropna().abs().max() == pytest.approx(0.0)


def test_passes_split_into_the_same_lap_and_the_next():
    attacks = pd.DataFrame({"season": 2024, "round": 1, "attacker": "BBB", "defender": "AAA", "first_lap": [10, 20, 30],
                            "last_lap": [12, 21, 31], "outcome": ["passed", "held", "passed"], "mixed": False})
    overtakes = pd.DataFrame({"season": 2024, "round": 1, "passer": ["BBB", "CCC", "BBB", "BBB"],
                              "passed": "AAA", "lap_number": [12, 21, 32, 40],
                              "status": ["racing", "racing", "racing", "pit stop"]})
    corners = pd.DataFrame({"season": 2024, "round": 1, "driver_code": "AAA",
                            "lap_number": [10, 11, 12, 20, 21, 30, 31], "mistake": [False, True, True, False, True,
                                                                                   False, True]})
    table = ev.mistakes_and_passes(corners, attacks, overtakes)
    # BBB passed AAA on lap 12 (the attack's last lap) and on lap 32 (the lap AFTER the attack's last, 31): the mistakes
    # on 12 is the same lap, those on 11 and 31 the lap before. CCC's pass on lap 21 is not BBB's attack.
    assert table.loc[True, "laps"] == 4
    assert table.loc[True, "passed_same"] == 1 and table.loc[True, "passed_next"] == 2
    assert table.loc[False, "laps"] == 3 and table.loc[False, "passed_same"] == 0 and table.loc[False, "passed_next"] == 0


def test_an_offence_is_measured_at_its_corner_on_the_lap_the_car_ran_wide():
    corners = pd.DataFrame({"season": 2024, "round": 1, "driver_code": "AAA", "lap_number": [35, 36, 20],
                            "corner": ["10", "10", "4"], "loss_sec": [0.6, 0.0, 0.1], "mistake": [True, False, False]})
    offences = pd.DataFrame({"season": 2024, "round": 1, "driver_code": "AAA", "turn": ["10", "4", "4"],
                             "lap_number": [36.0, 20.0, np.nan], "next_lap": [True, False, False],
                             "reinstated": [False, True, False], "circuit": "X"})
    joined = ev.with_offences(corners, offences)
    # NEXT LAP: lap 36's time was deleted for running wide at the last corner on lap 35; the given-back one is out
    assert len(joined) == 1
    assert joined["lap_number"].iloc[0] == 35 and bool(joined["mistake"].iloc[0])


def made_up_events_lake(root):
    """One made-up race for the limits and mistakes commands: two cars, 12 laps, a slow and a fast corner. AAA loses
    0.5 s at corner 1 on lap 6 (under attack from BBB, who passes on lap 7) and 0.4 s at corner 2 on lap 8, where it
    runs wide (lap 9's time deleted, NEXT LAP). BBB's deletion on lap 6 is given back."""
    laps = pd.DataFrame([{"driver_code": d, "team": "T", "lap_number": n, "stint": 1, "tyre_life": n,
                          "compound": "SOFT", "lap_time_sec": 91.5 if (d, n) == ("BBB", 6) else 90.0 + n / 10,
                          "is_clean_lap": n > 1, "is_deleted": False} for d in ("AAA", "BBB") for n in range(1, 13)])
    lake.write_table(laps, lake.table_path(lake.SILVER, "laps", 2024, 1, "R", root))
    gaps = laps[["driver_code", "lap_number"]].assign(gap_on_track_start_sec=3.0)
    lake.write_table(gaps, lake.gold_features_path(2024, 1, "R", root))
    loss = {("AAA", 6, 1): 0.5, ("AAA", 8, 2): 0.4}
    features = pd.DataFrame([{"driver_code": d, "lap_number": n, "corner_order": c, "corner": str(c),
                              "corner_distance_m": 500.0 * c, "is_complete": True, "corner_speed_kmh": 100.0 * c,
                              "segment_time_sec": 10.0 + loss.get((d, n, c), 0.0),
                              "min_speed_kmh": 100.0 * c - (10 if (d, n, c) in loss else 0)}
                             for d in ("AAA", "BBB") for n in range(1, 13) for c in (1, 2)])
    from src.telemetry import corner_features as cf
    lake.write_table(features, lake.table_path(lake.GOLD, cf.CORNER_TABLE, 2024, 1, "R", root))
    rc = messages("SESSION STARTED",                                   # lights out: deletions are read from here on
                  "CAR 1 (AAA) TIME 1:30.900 DELETED - TRACK LIMITS AT TURN 2 LAP 9 (NEXT LAP)",
                  "CAR 2 (BBB) TIME 1:31.500 DELETED - TRACK LIMITS AT TURN 1 LAP 6 13:20:00",
                  "CAR 2 (BBB) TIME 1:31.500 WILL BE REINSTATED")
    saturday = messages("CAR 1 (AAA) LAP DELETED - TRACK LIMITS AT TURN 1 LAP 4 13:00:00")   # another session's
    saturday["date"] = saturday["date"] - pd.Timedelta(days=1)
    lake.write_table(pd.concat([saturday, rc], ignore_index=True),
                     lake.table_path(lake.BRONZE, lake.openf1_table("race_control"), 2024, 1, "R", root))
    lake.write_table(pd.DataFrame({"driver_number": [1], "lap_number": [1], "date_start": [pd.Timestamp("2024-06-30 13:00")]}),
                     lake.table_path(lake.BRONZE, lake.openf1_table("laps"), 2024, 1, "R", root))
    lake.write_table(pd.DataFrame({"circuit_short_name": ["Madeup"], "date_start": ["2024-06-30T13:00:00+00:00"]}),
                     lake.table_path(lake.BRONZE, lake.openf1_table("sessions"), 2024, 1, "R", root))
    lake.write_report(pd.DataFrame({"attacker": ["BBB"], "defender": ["AAA"], "first_lap": [5], "last_lap": [6],
                                    "laps": [2], "outcome": ["passed"], "season": [2024], "round": [1],
                                    "mixed": [False]}), "attacks", root)
    lake.write_report(pd.DataFrame({"passer": ["BBB"], "passed": ["AAA"], "lap_number": [7], "status": ["racing"],
                                    "lap_m": [1200.0], "season": [2024], "round": [1], "mixed": [False]}),
                      "overtakes", root)


def test_the_limits_and_mistakes_commands_on_a_made_up_lake(tmp_path, capsys):
    root = str(tmp_path)
    made_up_events_lake(root)
    assert ev.main(["--season", "2024", "--piece", "limits", "--lake", root]) == 0
    out = capsys.readouterr().out
    assert "2 laps deleted for track limits in 1 races" in out and "given back 1" in out
    report = lake.read_report("track_limits", root)
    assert len(report) == 2 and report["reinstated"].sum() == 1         # the report keeps both, flagged
    assert ev.main(["--season", "2024", "--piece", "mistakes", "--lake", root]) == 0
    out = capsys.readouterr().out
    mistakes = lake.read_report("corner_mistakes", root)
    assert sorted(zip(mistakes["lap_number"], mistakes["corner_order"])) == [(6, 1), (8, 2)]
    assert sorted(mistakes["slow_corner"]) == [False, True]             # corner 1 at 100 km/h, corner 2 at 200
    # the NEXT LAP offence measured on lap 8 (a mistake), the given-back one left out
    assert "offences measured at their corner (1): a mistake there on that lap 100 %" in out


def test_where_a_mistake_sits_against_the_pass_point():
    overtakes = pd.DataFrame({"season": 2024, "round": 1, "passer": ["BBB", "CCC"], "passed": ["AAA", "AAA"],
                              "lap_number": [12, 30], "lap_m": [1500.0, 800.0], "status": "racing", "mixed": False})
    mistakes = pd.DataFrame({"season": 2024, "round": 1, "driver_code": "AAA", "lap_number": [12, 12, 30],
                             "corner": ["3", "9", "5"], "corner_distance_m": [600.0, 1800.0, 900.0],
                             "loss_sec": [0.4, 0.9, 0.5]})
    where = ev.mistake_against_pass(mistakes, overtakes)
    # lap 12: the biggest mistake (corner 9, 1800 m) came after the pass at 1500 m; lap 30: 100 m after
    assert sorted(where.round(1).tolist()) == [-300.0, -100.0]
