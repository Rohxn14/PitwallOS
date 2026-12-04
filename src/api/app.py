"""
Phase 6.2: a web API over the lake (read-only).

    python -m src.api.app                       # open http://127.0.0.1:8000 (the page; the API's docs at /docs)
    python -m src.api.app --lake data --port 8001

What it is: a small program that answers web requests with the lake's data as JSON, so a browser page (next piece),
a notebook or any other program can read PitwallOS's results without Python, the code or the lake on their machine.
It adds no analysis: every answer comes from what the Analyze window already reads.

    GET /                                the page (src/api/static): pick a race, its result and lap-time chart
    GET /health                          {"status": "ok", "races": 90}
    GET /races                           every race in the lake: season, round, event, place, date, laps
    GET /races/{season}/{round}          one race's overview: event, classification, strategies, data quality
    GET /races/{season}/{round}/laps     its laps (LAP_COLUMNS), optionally ?driver=PIA

Rules kept:
- Read-only: no endpoint writes anything.
- Paths only through lake.py, and only from whole numbers (season, round): no text from a request ever becomes part of
  a file path.
- A race is served when its Bronze manifest and Silver laps exist (is_ready): /health, /races and every address agree.
- Unknown race: 404. A listed race with a missing or outdated table: 503 naming the rebuild command (never a path).
  A season or round that is not a whole number: 422 (FastAPI checks the types).
- The answer's shape is a contract: LAP_COLUMNS are fixed and tested, like the lake's own contracts.
- It listens on 127.0.0.1 (this computer only) unless told otherwise.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.analytics import race_overview
from src.pipeline import lake

SESSION = "R"
LAP_COLUMNS = ["driver_code", "team", "lap_number", "position", "compound", "tyre_life", "stint", "lap_time_sec",
               "sector1_sec", "sector2_sec", "sector3_sec", "lap_start_sec", "lap_end_sec", "track_status",
               "is_clean_lap", "is_pit_lap", "is_in_lap", "is_out_lap", "is_deleted", "pit_kind", "pit_stop_time_sec"]
HOST = "127.0.0.1"
STATIC = Path(__file__).resolve().parent / "static"     # the page: index.html, app.js, style.css (code, not data)
PORT = 8000


def records(table: pd.DataFrame) -> List[Dict[str, Any]]:
    """A table as JSON-ready rows: missing values become null (never NaN, which is not valid JSON), numpy numbers
    plain numbers, dates ISO text."""
    return json.loads(table.to_json(orient="records", date_format="iso"))


def is_ready(season: int, round_number: int, root: str) -> bool:
    """A race the API serves: its Bronze manifest (written LAST, so a race being built is not ready) and its Silver
    laps exist. The same test as the Analyze window's (race_overview.LakeStatus.ready), without sizing folders."""
    manifest = lake.session_dir(lake.BRONZE, season, round_number, SESSION, root) / lake.MANIFEST_NAME
    return manifest.exists() and lake.table_path(lake.SILVER, "laps", season, round_number, SESSION, root).exists()


def ready_races(root: str) -> List[tuple]:
    """(season, round) of every race the API serves, in calendar order: /health, /races and each race agree."""
    return [race for race in lake.list_races(lake.SILVER, "laps", root, SESSION) if is_ready(*race, root)]


def not_in_lake(season: int, round_number: int) -> HTTPException:
    return HTTPException(status_code=404, detail=f"{season} round {round_number} is not in the lake.")


def needs_rebuild(season: int, round_number: int, what: str) -> HTTPException:
    """A listed race whose tables are missing or older than the API: 503 with what to run. Never the exception's
    own text (it holds this computer's paths)."""
    return HTTPException(status_code=503, detail=f"{season} round {round_number}: {what}. Rebuild it: python -m "
                                                 f"src.pipeline.backfill --season {season} --rounds {round_number} --rebuild")


def race_list(root: str) -> List[Dict[str, Any]]:
    """Every race the API serves (ready_races), with what its manifest says. Reads only the manifest and Silver's
    total-laps tag: race_overview.lake_status also sizes every folder on disk (2.1 s for 90 races, measured), for
    numbers this list does not show."""
    rows = []
    for season, round_number in ready_races(root):
        manifest = lake.read_manifest(season, round_number, SESSION, root)
        total = manifest.get("total_laps")
        if total is None:                       # a Bronze from OpenF1 has no race distance: Silver has it
            written = lake.read_metadata(lake.table_path(lake.SILVER, "laps", season, round_number, SESSION, root)
                                         ).get("total_laps", "")
            total = int(written) if written.isdigit() else None
        rows.append({"season": season, "round": round_number, "event_name": manifest.get("event_name"),
                     "location": manifest.get("location"), "country": manifest.get("country"),
                     "date": str(manifest.get("event_date", ""))[:10] or None, "total_laps": total,
                     "has_gold": lake.gold_features_path(season, round_number, SESSION, root).exists()})
    return rows


def _overview(season: int, round_number: int, root: str) -> race_overview.RaceOverview:
    if not is_ready(season, round_number, root):
        raise not_in_lake(season, round_number)
    try:
        return race_overview.load_overview(season, round_number, SESSION, root)
    except FileNotFoundError:
        raise needs_rebuild(season, round_number, "a table the overview reads is missing (Silver results?)")


def _laps(season: int, round_number: int, root: str) -> pd.DataFrame:
    """The race's laps, LAP_COLUMNS only; a Silver older than the contract is named, not a crash."""
    if not is_ready(season, round_number, root):
        raise not_in_lake(season, round_number)
    path = lake.table_path(lake.SILVER, "laps", season, round_number, SESSION, root)
    missing = [c for c in LAP_COLUMNS if c not in pq.read_schema(path).names]
    if missing:
        raise needs_rebuild(season, round_number, f"its Silver laps lack {', '.join(missing)}")
    return lake.read_table(path, columns=LAP_COLUMNS)


def create_app(root: str = lake.DEFAULT_LAKE_ROOT) -> FastAPI:
    """The API over the lake at `root` (tests pass their own)."""
    app = FastAPI(title="PitwallOS", version="0.1",
                  description="Formula 1 races 2023-2026 from the PitwallOS lake (OpenF1 data, CC BY-NC-SA 4.0). Read-only.")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "races": len(ready_races(root))}

    @app.get("/races")
    def races() -> List[Dict[str, Any]]:
        return race_list(root)

    @app.get("/races/{season}/{round_number}")
    def race(season: int, round_number: int) -> Dict[str, Any]:
        o = _overview(season, round_number, root)
        s = o.status
        return {"season": season, "round": round_number, "event_name": s.event_name, "location": s.location,
                "country": s.country, "date": s.event_date, "total_laps": s.total_laps,
                "classification": records(o.classification), "strategies": records(o.strategies),
                "strategy_groups": records(o.strategy_groups), "quality": o.quality, "warnings": o.warnings}

    @app.get("/races/{season}/{round_number}/laps")
    def laps(season: int, round_number: int,
             driver: Optional[str] = Query(None, description="a driver code, e.g. PIA")) -> List[Dict[str, Any]]:
        table = _laps(season, round_number, root)
        if driver is not None:
            table = table[table["driver_code"] == driver.upper()]
            if table.empty:
                raise HTTPException(status_code=404, detail=f"No driver '{driver}' in {season} round {round_number}.")
        return records(table.sort_values(["driver_code", "lap_number"], kind="stable"))

    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6.2: the PitwallOS web API (read-only)")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT, help="lake root folder (default: data)")
    parser.add_argument("--host", default=HOST, help="127.0.0.1 = this computer only (default)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    import uvicorn
    uvicorn.run(create_app(args.lake), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
