"""
Phase 6.2: the web API (src/api/app.py), on a lake built from OpenF1 (Qatar 2024, conftest.openf1_qatar_lake).

Golden: Qatar 2024's real result through the API (Verstappen, Leclerc, Piastri; 57 laps). The list of races, one race's
overview, its laps (exactly LAP_COLUMNS, every Silver lap, one driver's laps), valid JSON (no NaN). The refusals: an
unknown race or driver is 404 with the reason, a season that is not a whole number 422, a path-like driver code nothing
but a 404. Read-only: other methods are refused and no file of the lake changes. The command listens on 127.0.0.1.
"""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app as api
from src.pipeline import lake

QATAR = (2024, 23)
# The contract, written out: changing the API's columns must change this test too.
CONTRACT = ["driver_code", "team", "lap_number", "position", "compound", "tyre_life", "stint", "lap_time_sec",
            "sector1_sec", "sector2_sec", "sector3_sec", "lap_start_sec", "lap_end_sec", "track_status",
            "is_clean_lap", "is_pit_lap", "is_in_lap", "is_out_lap", "is_deleted", "pit_kind", "pit_stop_time_sec"]


@pytest.fixture(scope="module")
def client(openf1_qatar_lake):
    return TestClient(api.create_app(openf1_qatar_lake))


def strict(response):
    """The body parsed as strict JSON: NaN or Infinity (Python's json would accept them) fail."""
    def refuse(constant):
        raise ValueError(f"not valid JSON: {constant}")
    return json.loads(response.text, parse_constant=refuse)


def test_health_and_the_list_of_races(client):
    assert strict(client.get("/health")) == {"status": "ok", "races": 1}
    races = strict(client.get("/races"))
    assert races == [{"season": 2024, "round": 23, "event_name": "Qatar Grand Prix", "location": "Lusail",
                      "country": "Qatar", "date": races[0]["date"], "total_laps": 57, "has_gold": True}]
    assert races[0]["date"].startswith("2024-12-01")


def test_one_race_qatar_2024(client, openf1_qatar_lake):
    race = strict(client.get("/races/2024/23"))
    assert race["event_name"] == "Qatar Grand Prix" and race["total_laps"] == 57
    assert [r["driver_code"] for r in race["classification"][:3]] == ["VER", "LEC", "PIA"]
    laps = lake.read_table(lake.table_path(lake.SILVER, "laps", *QATAR, "R", openf1_qatar_lake))
    assert race["quality"]["laps"] == len(laps)
    assert {s["driver_code"] for s in race["strategies"]} == set(laps["driver_code"])


def test_the_laps(client, openf1_qatar_lake):
    laps = strict(client.get("/races/2024/23/laps"))
    silver = lake.read_table(lake.table_path(lake.SILVER, "laps", *QATAR, "R", openf1_qatar_lake))
    assert len(laps) == len(silver) and list(laps[0]) == CONTRACT
    ver = strict(client.get("/races/2024/23/laps", params={"driver": "ver"}))      # any case
    assert len(ver) == (silver["driver_code"] == "VER").sum()
    assert [lap["lap_number"] for lap in ver] == sorted(lap["lap_number"] for lap in ver)
    assert any(lap["lap_time_sec"] is None or lap["pit_stop_time_sec"] is None for lap in laps)   # nulls, not NaN


def test_rows_become_strict_json_by_hand():
    import numpy as np
    import pandas as pd
    table = pd.DataFrame({"a": pd.array([1, None], dtype="Int64"), "b": [np.nan, 2.5], "c": [None, "x"],
                          "d": pd.to_datetime(["2024-12-01 16:00", None]), "e": [np.inf, 1.0]})
    rows = api.records(table)
    assert rows[0]["a"] == 1 and rows[1]["a"] is None and rows[0]["b"] is None and rows[1]["b"] == 2.5
    assert rows[0]["c"] is None and rows[0]["d"].startswith("2024-12-01T16:00") and rows[1]["d"] is None
    assert json.dumps(rows, allow_nan=False)                                 # no NaN, no Infinity left


@pytest.mark.parametrize("url, status", [
    ("/races/2019/1", 404), ("/races/2024/99/laps", 404), ("/races/-1/23", 404),
    ("/races/2024/23/laps?driver=ZZZ", 404), ("/races/2024/23/laps?driver=../../bronze", 404),
    ("/races/2024/x", 422), ("/races/twenty/23/laps", 422),
])
def test_refusals(client, url, status):
    response = client.get(url)
    assert response.status_code == status
    if status == 404:
        assert "not in the lake" in response.json()["detail"] or "No driver" in response.json()["detail"]


@pytest.fixture
def damaged(openf1_qatar_lake, tmp_path):
    """A copy of the lake to break on purpose."""
    root = tmp_path / "lake"
    shutil.copytree(openf1_qatar_lake, root)
    return str(root)


def test_a_race_being_built_is_not_served_anywhere(damaged):
    # Silver laps written, Bronze manifest not yet (it is written last)
    (lake.session_dir(lake.BRONZE, *QATAR, "R", damaged) / lake.MANIFEST_NAME).unlink()
    c = TestClient(api.create_app(damaged))
    assert c.get("/races").json() == [] and c.get("/health").json()["races"] == 0
    assert c.get("/races/2024/23").status_code == 404 and c.get("/races/2024/23/laps").status_code == 404


def test_a_listed_race_with_a_missing_table_says_rebuild(damaged):
    lake.results_path(*QATAR, "R", damaged).unlink()
    c = TestClient(api.create_app(damaged))
    response = c.get("/races/2024/23")
    assert response.status_code == 503 and "--season 2024 --rounds 23 --rebuild" in response.json()["detail"]
    assert damaged not in response.text and "parquet" not in response.text          # no path of this computer
    assert c.get("/races/2024/23/laps").status_code == 200                           # the laps are still there


def test_silver_laps_older_than_the_contract_say_which_columns(damaged):
    path = lake.table_path(lake.SILVER, "laps", *QATAR, "R", damaged)
    lake.write_table(lake.read_table(path).drop(columns=["pit_stop_time_sec", "stint"]), path)
    response = TestClient(api.create_app(damaged)).get("/races/2024/23/laps")
    assert response.status_code == 503 and "lack stint, pit_stop_time_sec" in response.json()["detail"]


def test_read_only(client, openf1_qatar_lake):
    before = {p: p.stat().st_mtime_ns for p in Path(openf1_qatar_lake).rglob("*") if p.is_file()}
    for url in ("/health", "/races", "/races/2024/23", "/races/2024/23/laps"):
        assert client.get(url).status_code == 200
        assert client.post(url).status_code == 405 and client.delete(url).status_code == 405
    after = {p: p.stat().st_mtime_ns for p in Path(openf1_qatar_lake).rglob("*") if p.is_file()}
    assert after == before


def test_the_command_listens_on_this_computer_only(monkeypatch, tmp_path):
    started = {}
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: started.update(host=host, port=port))
    assert api.main(["--lake", str(tmp_path)]) == 0
    assert started == {"host": "127.0.0.1", "port": 8000}


# --- the page (piece 2) ------------------------------------------------------------------------------------------------

def test_the_page_and_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert '<script src="/static/app.js"' in page.text and '/static/style.css' in page.text
    assert page.text.index("/static/chart_math.js") < page.text.index("/static/app.js")     # the arithmetic first
    for name, kind in (("app.js", "javascript"), ("chart_math.js", "javascript"), ("style.css", "text/css")):
        response = client.get(f"/static/{name}")
        assert response.status_code == 200 and kind in response.headers["content-type"]


@pytest.mark.parametrize("url", ["/static/%2e%2e/app.py", "/static/..%2fapp.py", "/static/..%5capp.py", "/static/nothing.js"])
def test_only_the_pages_own_files_are_served(client, url):
    assert client.get(url).status_code == 404


def test_every_address_the_page_asks_for_exists(client):
    import re
    script = (api.STATIC / "app.js").read_text(encoding="utf-8")
    assert script.count("fetch(") == 1                      # every request goes through get(), so this finds them all
    asked = re.findall(r'get\(`?"?(/[^`")]*)', script)
    assert sorted(asked) == ["/races", "/races/${key}", "/races/${key}/laps"]
    for url in [a.replace("${key}", "2024/23") for a in asked]:
        assert client.get(url).status_code == 200, url


def test_the_page_never_writes_data_as_html():
    script = (api.STATIC / "app.js").read_text(encoding="utf-8")
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                   'setAttribute("on', 'setAttribute("href', 'setAttribute("src'):
        assert unsafe not in script, unsafe


def run_node(code):
    """Run JavaScript with Node; skipped on a computer without it, never on CI (GitHub's runners have it)."""
    import os, shutil, subprocess
    if shutil.which("node") is None:
        if os.environ.get("CI"):
            pytest.fail("Node is missing on CI: the page's JavaScript would go untested")
        pytest.skip("Node is not installed")
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_page_scripts_parse():
    import shutil, subprocess
    run_node("")
    for name in ("app.js", "chart_math.js"):
        assert subprocess.run(["node", "--check", str(api.STATIC / name)]).returncode == 0, name


def test_chart_math():
    math_js = json.dumps(str(api.STATIC / "chart_math.js"))
    out = json.loads(run_node(f"""
        const M = require({math_js});
        const points = [[2, 90], [3, 91], [6, 92], [8, 93], [9, 94]];
        const runs = M.runs(points);
        console.log(JSON.stringify({{
          slot_after_toggle: M.freeSlot(new Set([0, 2, 3])), slot_full: M.freeSlot(new Set([0, 1, 2, 3])),
          runs: runs.map(r => r.map(p => p[0])), bridges: M.bridges(runs).map(([a, b]) => [a[0], b[0]]),
          range_with_pit: M.yRange([81, 82, 83], [86.5, 101.8]), pit_only: M.yRange([], [101.8]),
          red_flag: (() => {{ const [lo, hi] = M.yRange([72.0, 73.1, 74.0], [93.2, 2625.5]);
                             return {{range: [lo, hi], gridlines: M.ticks(lo, hi, M.timeStep(hi - lo)).length}}; }})(),
          wide_gridlines: M.ticks(80, 160, M.timeStep(80)).length,
          why_flags: [M.whyLeftOut({{lap_time_sec: 2625.5, lap_number: 65, is_out_lap: true, track_status: "15"}}),
                      M.whyLeftOut({{lap_time_sec: 400, lap_number: 64, is_in_lap: true, is_out_lap: true}}),
                      M.whyLeftOut({{lap_time_sec: 190, lap_number: 1, track_status: "4"}})],
          pit_laps: [M.isPitLap({{lap_number: 18, lap_time_sec: 101.8, is_out_lap: true}}),
                     M.isPitLap({{lap_number: 17, lap_time_sec: 86.5, is_in_lap: true}}),
                     M.isPitLap({{lap_number: 9, lap_time_sec: 83, is_in_lap: false, is_out_lap: false}}),
                     M.isPitLap({{lap_number: 1, lap_time_sec: 95, is_out_lap: true}}),
                     M.isPitLap({{lap_number: 40, lap_time_sec: null, is_in_lap: true}})],
          range: M.yRange([80, 80.5, 81, 81.2, 81.4, 81.5, 81.6, 81.7, 81.8, 81.9, 82, 82.1, 82.2, 82.3, 82.4, 82.5,
                           82.6, 82.7, 82.8, 82.9, 83, 83.1, 83.2, 83.3, 83.4, 83.5, 83.6, 83.7, 83.8, 83.9, 84, 84.1,
                           84.2, 84.3, 84.4, 84.5, 84.6, 84.7, 84.8, 84.9, 85, 85.1, 85.2, 85.3, 85.4, 85.5, 85.6,
                           85.7, 85.8, 85.9, 120]),
          ticks_44s: M.ticks(80, 124, M.timeStep(44)).length,
          labels: M.spreadLabels([100, 101, 340, 388], 22, 344, 14),
          lap_one_lap_race: M.lapAt(0.7, 10, 10), lap_past_edge: M.lapAt(1.3, 2, 70),
          why: [M.whyLeftOut(undefined), M.whyLeftOut({{lap_time_sec: 101, is_out_lap: true}}),
                M.whyLeftOut({{lap_time_sec: 101, is_in_lap: true}}), M.whyLeftOut({{lap_time_sec: 101, lap_number: 1}}),
                M.whyLeftOut({{lap_time_sec: 101, lap_number: 9, track_status: "14"}}),
                M.whyLeftOut({{lap_time_sec: null, lap_number: 9}})],
        }}));"""))
    assert out["slot_after_toggle"] == 1 and out["slot_full"] is None        # a freed colour is reused, others kept
    assert out["runs"] == [[2, 3], [6], [8, 9]]                              # lap 6 alone: drawn as a dot
    assert out["bridges"] == [[3, 6], [6, 8]]                                # dashed across laps 4-5 and 7
    low, high = out["range"]
    assert low == pytest.approx(79.7) and high == pytest.approx(86.4)        # the 120 s lap clipped, not the axis
    assert out["range_with_pit"] == pytest.approx([80.7, 102.3])            # the slowest out-lap is never clipped
    assert out["pit_only"] == pytest.approx([101.5, 102.3])                  # a driver with only pit laps still drawn
    assert out["pit_laps"] == [True, True, False, False, False]              # not lap 1, not without a time
    # the review's case, Dutch GP 2023: VER's out-lap after the red flag took 2,625.5 s (the whole stoppage)
    assert out["red_flag"]["range"] == pytest.approx([71.7, 144.5])          # capped at 2 x the fastest lap
    assert out["red_flag"]["gridlines"] <= 12 and out["wide_gridlines"] <= 12
    assert out["why_flags"] == ["pit out-lap, red flag", "through the pit lane", "first lap, safety car"]
    assert out["ticks_44s"] <= 10
    labels = out["labels"]                                                   # the review's case: 388 was off the chart
    assert all(22 <= y <= 344 for y in labels)
    assert all(abs(a - b) >= 14 for i, a in enumerate(labels) for b in labels[i + 1:])
    assert labels == sorted(labels)                                          # the order of the lines kept
    assert out["lap_one_lap_race"] == 10 and out["lap_past_edge"] == 70
    assert out["why"] == ["no lap", "pit out-lap", "pit in-lap", "first lap", "safety car", "no lap time"]
