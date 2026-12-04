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
    for name, kind in (("app.js", "javascript"), ("style.css", "text/css")):
        response = client.get(f"/static/{name}")
        assert response.status_code == 200 and kind in response.headers["content-type"]


@pytest.mark.parametrize("url", ["/static/../app.py", "/static/%2e%2e/app.py", "/static/..%2fapp.py", "/static/nothing.js"])
def test_only_the_pages_own_files_are_served(client, url):
    assert client.get(url).status_code == 404


def test_every_address_the_page_asks_for_exists(client):
    import re
    script = (api.STATIC / "app.js").read_text(encoding="utf-8")
    asked = re.findall(r'get\(`?"?(/[^`")]*)', script)
    assert sorted(asked) == ["/races", "/races/${key}", "/races/${key}/laps"]
    for url in [a.replace("${key}", "2024/23") for a in asked]:
        assert client.get(url).status_code == 200, url


def test_the_page_never_writes_data_as_html():
    script = (api.STATIC / "app.js").read_text(encoding="utf-8")
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in script, unsafe
