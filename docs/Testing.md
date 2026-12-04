# Testing

The project uses `pytest`. The suite needs no data lake, no network and no display: GitHub runs it on Python 3.11
and 3.12 on every push to `main` and on every pull request.

    python -m pip install -r requirements-dev.txt
    python -m pytest                       # everything, about 10 minutes
    python -m pytest tests/pipeline        # one part

## What is where

| Folder | Tests |
|---|---|
| `tests/pipeline/` | OpenF1's client, Bronze and the translation, Silver, Gold, contracts, the backfill, the telemetry quality report: tiny hand-built tables (`tests/helpers.py`) and small real cuts |
| `tests/test_pipeline.py` | End to end on real Bronze fixtures, including the leakage test (Gold rebuilt from a cut race must be identical) |
| `tests/analytics/` | Each Phase 2 step: simulated races with known physics recovered exactly, and hand-checked facts of real races |
| `tests/models/` | The harness and each pace model: made-up races with the formula's physics (`simulated_race.py`), no leak, golden laps |
| `tests/gui/` | Charts off-screen, and the windows with Qt's `offscreen` platform (the Compare tab: nothing until two drivers are picked, swapping flips every sign, a race built laps only says why) |
| `tests/telemetry/` | The track model: made-up circuits with known corners, the shared distance, the scoring, Qatar 2024 against Lusail's official corners. Corner features: a lap driven by hand with known braking and throttle, holes, a retirement, a hairpin that passes close to itself, the official sector times, stale positions fused with the car's own distance. Comparison: a made-up race where every gain is known, a lock-up moving the mean and not the median, following counts, Qatar 2024 against its official lap times. The pipeline's telemetry step: track model and corner tables built together, never left older than the telemetry. Tyres: a real race's laps split into corners add up to Phase 2's wear exactly; trends seen at once, noise rarely called wear, the fuel effect recovered for both signals. Racing situations: following costs and DRS / tow gains recovered exactly from made-up stints (DRS alone compared at the same gap), backmarkers and wet tracks left out, side-by-side flicker not a pass, lapping not a pass, DRS zones across the line, attacks held / passed / ended by a stop, and Hungary 2024: Norris lets Piastri by before turn 1 on lap 68 |
| `tests/telemetry/test_events.py` | Events. Pit stops: a stop worked by hand through a wheel-gun flicker, a hole and a drive-through, every status on a made-up race (red flag, held in the lane, no exit), the pit-lane referee by hand, crews from the telemetry first; Qatar 2024: Norris's 10 s stop-go timed 10.4 s, every official stop found. Track limits: every Race Control message shape, the deleted lap found by its time, the gain against neighbouring laps by hand, Austria 2024 (Norris's five deleted laps). Corner mistakes: the loss against neighbouring laps by hand (traffic, a stint change), passes by the attacker on the same lap and the next, an offence measured on the lap the car ran wide, where a mistake sits against the pass point, the limits and mistakes commands on a made-up lake (a deletion given back) |
| `tests/models/test_telemetry_inputs.py` | Telemetry in the lap-time model: each input against the driver's own recent clean laps, worked by hand and never from a later lap; a made-up season where coasting on one lap slows the next: the trees find it on unseen races, only with the telemetry; no leak on Qatar 2024; the join from the corner tables; 2026 locked, and the one-time test fits on the old seasons and states its decision |
| `tests/models/test_reproduce.py` | The reproduce kit: on made-up races that follow the formula, "linear beats persistence" holds, the reverse is worse, a model against itself is no clear difference; the judge (within 0.005 s either way, a missing expected number fails, numbers judged only on the whole season); the verdicts in order (incomplete, claim failed, numbers differ, reproduced); EXPECTED, the ladder and the claims agree; the command with the download faked at backfill (laps only, the given lake): a failed race or a short season is INCOMPLETE, numbers that differ exit 2 with the library versions, a failed claim exits 1, --rounds compares no numbers; only 2023 and 2024 accepted |
| `tests/analytics/test_case_study.py` | The case study, on the real lap data of the 2024 Hungarian GP: the lead changed hands on laps 1, 48 and 68; NOR's laps 67-68 given away and PIA's lap 33 (track limits) found; the gap leaves pit laps out (PIA won by about 2 s); a run of slow laps is judged against the laps before it; a report missing from the lake is named with its command, never made up; with the reports present, unknown values print as unknown, counts as whole numbers, the undercut's tyre ages are read on the same lap and a driver who never led has no largest lead; the margin at the flag is on each car's own last lap (pit laps kept for a red-flag finish; two lapped cars on their own lap; '+1 lap' for a car a lap down; none when a car retired); the model check refuses a locked season; the command writes its report |
| `tests/api/test_app.py` | The web API and page, on Qatar 2024 built from OpenF1: the list of races, one race's result (VER, LEC, PIA; 57 laps), its laps (the 21-column contract written out, every Silver lap, one driver's laps sorted), strict JSON (no NaN, by hand too); refusals (unknown race or driver 404, a path-like driver code, non-integer 422); a race being built is served nowhere, a missing table or an older Silver answers 503 with the rebuild command and never a path; read-only (other methods 405, no lake file changes); listens on 127.0.0.1; the page and its files served, path tricks refused, every address the page asks for exists, the page's script never writes data as HTML |
| `tests/lib/`, `tests/insights/` | The replay's running order, the lake read as a replay session (race and qualifying), the calendar, rewind behaviour of the live windows |

## The rules

- **A golden test for every number.** New analytics or model code is tested against a known fact from a source other than the code
  (Race Control's log, official lap times, a hand-worked gain), not just a type check.
- **Reference races** in `tests/fixtures/`: British 2024 (wet and dry), Qatar 2024 (safety cars, a VSC), Hungary 2024 (Norris's undercut
  on Piastri, 5.428 s), in `lake/` as the lap tables the cleaner reads (and in `situations/`: Norris and Piastri's telemetry, laps 66-69, with the race's track line); Qatar 2024 and Baku 2026 qualifying in `openf1/` as OpenF1
  delivers them (`openf1_qatar_lake` in `tests/conftest.py` builds a whole lake from them once per run).
- **Never the real lake.** Pass `root=` to anything that reads the lake. A test that falls back on `data/` passes on a machine that has
  the lake and fails on GitHub, which has none.
- **Never the network.** Downloads are always faked.
