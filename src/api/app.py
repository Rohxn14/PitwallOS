"""
Phase 6.2: a web API over the lake (read-only).

    python -m src.api.app                       # http://127.0.0.1:8000  (docs at http://127.0.0.1:8000/docs)
    python -m src.api.app --lake data --port 8001

What it is: a small program that answers web requests with the lake's data as JSON, so a browser page (next piece),
a notebook or any other program can read PitwallOS's results without Python, the code or the lake on their machine.
It adds no analysis: every answer comes from what the Analyze window already reads.

    GET /health                          {"status": "ok", "races": 90}
    GET /races                           every race in the lake: season, round, event, place, date, laps
    GET /races/{season}/{round}          one race's overview: event, classification, strategies, data quality
    GET /races/{season}/{round}/laps     its laps (LAP_COLUMNS), optionally ?driver=PIA

Rules kept:
- Read-only: no endpoint writes anything.
- Paths only through lake.py, and only from whole numbers (season, round): no text from a request ever becomes part of
  a file path.
- Unknown race: 404 with the reason. A season or round that is not a whole number: 422 (FastAPI checks the types).
- The answer's shape is a contract: LAP_COLUMNS are fixed and tested, like the lake's own contracts.
- It listens on 127.0.0.1 (this computer only) unless told otherwise.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.analytics import race_overview
from src.pipeline import lake

SESSION = "R"
LAP_COLUMNS = ["driver_code", "team", "lap_number", "position", "compound", "tyre_life", "stint", "lap_time_sec",
               "sector1_sec", "sector2_sec", "sector3_sec", "lap_start_sec", "lap_end_sec", "track_status",
               "is_clean_lap", "is_pit_lap", "is_in_lap", "is_out_lap", "is_deleted", "pit_kind", "pit_stop_time_sec"]
HOST = "127.0.0.1"
PORT = 8000


def records(table: pd.DataFrame) -> List[Dict[str, Any]]:
    """A table as JSON-ready rows: missing values become null (never NaN, which is not valid JSON), numpy numbers
    plain numbers, dates ISO text."""
    return json.loads(table.to_json(orient="records", date_format="iso"))


def race_list(root: str) -> List[Dict[str, Any]]:
    """Every race (main race, Silver laps built) in calendar order, with what its manifest says. Reads only the
    manifest and Silver's total-laps tag: race_overview.lake_status also sizes every folder on disk (2.1 s for 90
    races, measured), for numbers this list does not show."""
    rows = []
    for season, round_number in lake.list_races(lake.SILVER, "laps", root, SESSION):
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
    try:
        return race_overview.load_overview(season, round_number, SESSION, root)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"{season} round {round_number} is not in the lake.")


def create_app(root: str = lake.DEFAULT_LAKE_ROOT) -> FastAPI:
    """The API over the lake at `root` (tests pass their own)."""
    app = FastAPI(title="PitwallOS", version="0.1",
                  description="Formula 1 races 2023-2026 from the PitwallOS lake (OpenF1 data, CC BY-NC-SA 4.0). Read-only.")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "races": len(lake.list_races(lake.SILVER, "laps", root, SESSION))}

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
        path = lake.table_path(lake.SILVER, "laps", season, round_number, SESSION, root)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"{season} round {round_number} is not in the lake.")
        table = lake.read_table(path, columns=LAP_COLUMNS)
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
