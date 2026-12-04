# PitwallOS 🏎️

An end-to-end Formula 1 data project: a data lake of 90 races (2023-2026) with telemetry, built from [OpenF1](https://openf1.org), an analytics engine that measures what
actually decides a race, and a ladder of pace models. Every number comes with its sample size and uncertainty, and is tested
against a known fact of a real race.

PitwallOS is built on top of **[F1 Race Replay](https://github.com/IAmTomShaw/f1-race-replay) by
[Tom Shaw](https://tomshaw.dev)**, a Python app that replays a race on a 2D track map.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/track_speed-dark.png">
  <img alt="Suzuka 2024: Verstappen's fastest clean lap drawn on the track map, coloured by speed, with the speed trace below. Top speed 322 km/h, slowest point 70 km/h." src="docs/images/track_speed-light.png">
</picture>

## The idea everything is built around

    lap time = base pace (driver, car, track)
             + fuel effect
             + tyre effect (compound, age)
             + traffic effect (dirty air)
             + track evolution
             + noise

Each phase works on these terms. The analytics measure them from real races, the models learn them, and telemetry explains
them corner by corner. Every phase is checked by the one after it.

## What 70 races say (2023-2025)

All from 2023-2025: 77,373 laps, 65,121 of them showing true pace. Each analysis started from a written design and a predicted
number, and ended with tests on real races. The race report checks 688 numbers against ranges written down before measuring,
and none is left unexplained.

**Tyres wear more than lap times show.** A car gets lighter as it burns fuel, which hides most of the wear. Corrected for fuel, a
soft loses 0.063 s for every lap of tyre age, a medium 0.050 s and a hard 0.044 s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tyre_wear-dark.png">
  <img alt="Tyre wear per race by compound. Median corrected wear: soft +0.063, medium +0.050, hard +0.044 seconds per lap of tyre age; raw medians +0.019, +0.002 and -0.013." src="docs/images/tyre_wear-light.png">
</picture>

**Following a car is expensive, and it does not stop at the famous 1.5 s.** Within half a second it costs about 0.77 s a lap, and
cars 2-3 s back still lose 0.10 s. The cost is net: lost downforce and being held up, minus what DRS gives back.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dirty_air-dark.png">
  <img alt="Cost of following by gap to the car ahead: +0.773 seconds a lap at 0 to 0.5 s behind, falling steadily to +0.095 at 2 to 3 s behind." src="docs/images/dirty_air-light.png">
</picture>

**A pit stop's price depends on the circuit.** A stop under green costs a median of 22.2 s, from 18 s at Spa to 28 s at Imola. A
typical car stands still for 2.7 s of that.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pit_loss-dark.png">
  <img alt="Time lost to a green pit stop per circuit, ranked: Imola highest at 28.1 s, Spa lowest at 18.3 s." src="docs/images/pit_loss-light.png">
</picture>

**An undercut is about the gap, and about how fast the rival answers.** Of 146 real attempts, 45 % worked (95 % interval 37-53 %).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/undercuts-dark.png">
  <img alt="Undercut success by gap: 76 % under 1 s, 45 % at 1 to 2 s, 25 % at 2 to 3 s. By response: 38 % if the car ahead stops next lap, 50 % two laps later, 68 % three laps later." src="docs/images/undercuts-light.png">
</picture>

## Predicting the next lap, and the ten after it

When a lap ends, how fast will the driver's next lap be? Four models, each built to beat the one before it, were developed on the
46 races of 2023-2024 (cross-validated by race, never by lap) and scored once on 2025, a season locked in the code until all
four existed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pace_models-dark.png">
  <img alt="Mean error by laps ahead on 2025. Next lap: last clean lap 0.42 s, linear terms 0.40, Kalman filter 0.39, LightGBM corrections 0.36. Ten laps: 0.71, 0.65, 0.64, 0.58." src="docs/images/pace_models-light.png">
</picture>

| Model | What it predicts with | Next lap | 10 laps ahead |
|---|---|---|---|
| Persistence | the driver's last clean lap | 0.421 s | 0.706 s |
| Linear decomposition | base pace + tyre, fuel and traffic terms fitted on other races | 0.400 s | 0.652 s |
| State-space | the same, with the base pace followed by a Kalman filter | 0.389 s | 0.643 s |
| LightGBM corrections | the state-space model + boosted trees that learn its errors | **0.355 s** | **0.582 s** |

For scale: two clean laps in a row by the same driver differ by about 0.38 s on average in 2025. What is left is mostly rare big
misses (traffic, battles, restarts).

**Does what a model learns from one season hold in the next?** Yes. The models never carry a driver's pace between
races: they read it from the driver's own laps in the race. What they learn is the shared physics (tyre wear, fuel,
traffic). Each 2024 race was predicted twice: once trained on 2023 and the 2024 races before it, as in real use, and
once trained on every other race of 2023-2024. The difference is under a thousandth of a second, for linear
(-0.0004 s) and boosted (+0.0009 s), and too small to tell from luck, even over the season's first five races.
`python -m src.models.new_season` (about 25 minutes; `--rungs linear` takes 15 s).

### Check it yourself in a quarter of an hour

```bash
python -m src.models.reproduce          # downloads the 22 races of 2023 (laps only), scores the four models, compares
```

The full result above needs 90 races. One season, split into 5 folds of whole races (each fold predicted by models fitted on
the other four), carries a narrower claim, and the command checks exactly that one: **gradient boosting beats the driver's
last clean lap, 1 and 10 laps ahead, and beats the linear model 10 laps ahead** (each held on 2023 alone and on 2024 alone).
Not separable on every season: boosting against linear for the next lap, and the Kalman filter against linear (2024: no
clear difference for either). The command prints its numbers next to the expected ones and gives one verdict: REPRODUCED,
CLAIMS REPRODUCED, NUMBERS DIFFER (other library versions, or OpenF1 revised a race: it prints both sets of versions),
DID NOT REPRODUCE, or INCOMPLETE (a race failed to download). Tested from an empty folder on 2026-12-04 (Windows, Python
3.11, lightgbm 4.7): 13 minutes, all eight numbers identical to the fourth decimal (2023, next lap: 0.487 / 0.422 / 0.413 /
0.380 s).

### One race, all the way through

[The 2024 Hungarian Grand Prix, through PitwallOS](docs/case_study_hungary_2024.md): how Norris undercut Piastri at the
second stops and gave the win back on lap 68, read from the data; who was faster, corner by corner; how three
separate parts of the project agree on one lap; and how well the lap-time model, never shown this race, predicted it.
Every number comes from one command (`python -m src.analytics.case_study`).

## How it is built

### The data lake

| Layer | Holds | Rules |
|---|---|---|
| **Bronze** | Raw tables, as delivered: laps, weather, track status, race control, results, F1's pit-stop record, telemetry | Never changed after download |
| **Silver** | Cleaned laps with flags (pit passage kind, stints, safety car / VSC / red flag, clean lap, wet tyre, weather); telemetry on a shared 10 Hz clock | Never invent a value; never delete a lap, flag it |
| **Gold** | One row per lap, ready for models: fuel estimate, gaps, recent pace, next-lap target | Every feature is known when the lap ends (a test enforces no leakage) |

Every table is checked against a data contract before it is written, and every dropped row is counted.

**Telemetry** covers all 90 races: 1,789 car-races and 97 million samples. Each race gets a quality report covering data holes, lap
length, speed against position and the finish line's place on the map. 74 races pass every check. The others are source faults, such as
feed outages or one car's speed sensor, and 2026 has more of them (Monaco 2026's car positions stop 45 minutes before the flag).

**Where the data comes from.** Everything comes from [OpenF1](https://openf1.org), free from 2023, no login. Until October 2026 the lap
data came from FastF1, which F1's archive now refuses without a paid login. The move:
the lake was rebuilt from OpenF1 beside the old one and compared race by race;
every analytics headline and every model score above was reproduced on it.

### The Analyze window

`python main.py` → pick a race → **Analyze**. Without running the replay, it shows the result, the race report, the tyre strategies and a
tab per analysis, with hover tooltips on every chart. The **Compare** tab puts two drivers side by side, corner by corner, on the laps both
ran clean: where the gap is made, and how (braking later, more speed through the corner, out of it, on the throttle sooner).

![The Analyze window's Strategy tab on the 2024 Hungarian Grand Prix: every driver's stints by compound and length.](docs/images/analyze_strategy.png)

![The Analyze window's Degradation tab on the same race: raw against fuel-corrected wear, and tyre wear inside each stint.](docs/images/analyze_degradation.png)

## Roadmap

| Phase | Work | Status |
|---|---|---|
| 0. Pipeline | Bronze / Silver / Gold, data contracts, tests | Done |
| 1. Backfill | 2023-2025, a quality report per race | Done |
| 2. Analytics | Lap selection, pit loss, fuel-corrected degradation, dirty air, undercuts, race report | Done |
| 3. Pace model | Persistence → linear decomposition → state-space → gradient boosting, on races each has never seen | Done |
| 4. Telemetry | In the lake, with a quality report; a track model of every race (reference line, shared lap distance, corners: 88 % of official corners found, 99.5 % of those taken under 150 km/h); per car, lap and corner: segment time, corner and minimum speed, entry and exit speed, braking point, throttle pick-up (each cut lands a median 20 ms from the official sector times); every teammate pair compared corner by corner (a 0.2 s gap is spread thin: the faster teammate wins about 10 of 16 corners; corners under 150 km/h hold two thirds of it), and the Analyze window's Compare tab; tyre wear by corner (slow corners carry three quarters of it in half the lap time; corner speeds and lap time see wear on the same lap, median). racing situations: following a car costs most in slow corners (about three quarters of the cost in 55 % of the lap time); DRS saves about 0.22 s a zone on top of the tow (0.04-0.07 s); 40-50 racing passes a dry race in 2023-25, three quarters at the end of a DRS zone; an attack from under 1 s is held about 6 times in 10, 2 in 10 against tyres 5+ laps fresher. Back into the lap-time model: how a lap was driven (coasting, full throttle, braking, top speed) and slow-corner speed, each against the driver's recent laps, cut the next-lap error by 1 % on 2023-24 but made no clear difference on 2026, the one-time test (0.475 s with or without): dropped. Events: every pit stop of 90 races timed from the car's own speed (median 0.1 s from the official time; 1,459 stops that have none), pit crews compared season by season; 1,454 laps deleted for track limits (the deleted lap is usually 0.29 s slower than the laps around it: most run-wides are mistakes, not gains); corner mistakes (0.3 s lost at one corner, 4 per driver per race, 2.4 times more often at slow corners), and being passed causes the loss more often than a mistake causes the pass | Done |
| 5. Presentation | One command reproduces a one-season version of the pace-model claim from an empty folder (13 minutes, numbers identical); a read-only web API over the lake and a browser page (pick a race: its result, strategies and lap-time chart; on this computer only); a case study of one race (Hungary 2024), every number from one command | Done |

## Getting started

Requires Python 3.11+ (developed on 3.11; tests run on 3.11 and 3.12).

```bash
git clone https://github.com/Rohxn14/PitwallOS
cd PitwallOS
python -m venv venv
# Windows: .\venv\Scripts\activate      macOS / Linux: source venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest            # run the test suite, needs no data
python main.py              # pick a race, then Replay or Analyze
python -m src.api.app       # or in a browser: open http://127.0.0.1:8000 (a race's result and lap times; the data API at /docs)
```

The lake is not in the repository: you build it from [OpenF1](https://openf1.org) (free, no login, races from 2023 on; about 3 minutes
a race with telemetry at OpenF1's free request rate).

```bash
python -m src.pipeline.runner --year 2024 --round 12                  # one race, from OpenF1
python -m src.pipeline.runner --year 2024 --round 12 --no-telemetry   # laps only
python -m src.pipeline.backfill --season 2024                         # a whole season; resumes where it stopped
python -m src.analytics.report --season 2023 2024 2025                # every analytics number, checked
python -m src.models.holdout                                          # every pace model, scored on 2025
python -m docs.make_figures                                           # this page's charts
```

## Race replay

The replay comes from F1 Race Replay (Tom Shaw and its contributors), with a few fixes (an accurate leaderboard at the end of a race,
rewind-safe insight windows).

Every race, sprint and qualifying session from 2023 on replays from the data lake (OpenF1's telemetry): 90 races so far. A session
that is not in the lake yet is downloaded first, about 3 minutes, once. Checked against FastF1 on the one race weekend both have
(Baku 2026): in the race the same car is a median 0.5 m apart in the two replays, with the same order 99.6 % of the time and the same
result; in qualifying all 47 fastest laps have the same time.

**Current limits:** the track outline of a race is drawn from a race lap, and gaps between cars update about every 4 s. Seasons before
2023 are not available: OpenF1 starts there.

**Features**

- Watch the race unfold with live driver positions on the track map
- Leaderboard with positions, tyre compounds and retired drivers marked "OUT"
- Simulated safety car, placed ahead of the leader whenever the official feed shows one
- Pause, rewind, fast forward and playback speed controls
- Driver telemetry (speed, gear, DRS) for the selected drivers
- Insights menu with live telemetry windows, and qualifying replays (in development)

![Race Replay Preview](./resources/preview.png)

**Controls**

- **Pause / resume:** SPACE
- **Rewind / fast forward:** ← / →
- **Playback speed:** ↑ / ↓ (0.5x, 1x, 2x, 4x), or keys 1-4
- **Restart:** R · **DRS zones:** D · **Progress bar:** B · **Driver names:** L
- **Select drivers:** click, or shift-click for several

**From the command line**

```bash
python main.py --cli                                      # menu in the terminal
python main.py --viewer --year 2025 --round 12            # a race directly
python main.py --viewer --year 2025 --round 12 --sprint   # the sprint
python main.py --viewer --year 2025 --round 12 --qualifying
python main.py --viewer --year 2025 --round 12 --refresh-data   # recompute the cached replay
```

**Custom insight windows:** subclass `PitWallWindow` to build a window fed by the live telemetry stream. See
[docs/PitWallWindow.md](./docs/PitWallWindow.md), [docs/InsightsMenu.md](./docs/InsightsMenu.md) and [telemetry.md](./telemetry.md).

**Known issue:** in a `conda` environment you may see `Unable to create an OpenGL 3.3+ context`; `conda install -c conda-forge libstdcxx-ng`
fixes it (thanks to @el-mandaloriano, #12).

## Project layout

```
main.py                  entry point: session picker, then Replay or Analyze
src/pipeline/            the data lake: OpenF1 client, Bronze and translation, cleaner (Silver), feature store (Gold),
                         telemetry quality report, contracts, backfill
src/analytics/           lap selection, neutralised periods, pit stops, tyre wear, dirty air, undercuts, race report
src/models/              the evaluation harness, the four pace models, the 2025 test
src/telemetry/           track model (reference line, corners), corner features, two drivers compared
src/gui/                 session picker, Analyze window and its charts, insights menu
src/interfaces/          race and qualifying replay (Arcade)
src/insights/            live telemetry windows
src/lib/                 running order, tyres, time, settings
tests/                   unit tests and golden tests on real races (fixtures in tests/fixtures/)
docs/                    developer's guides, a catalogue of F1 strategies, this page's charts
```

## Credits and data

- **[Tom Shaw](https://tomshaw.dev)** created [F1 Race Replay](https://github.com/IAmTomShaw/f1-race-replay), the replay, track map, insights menu and
  telemetry stream this project is built on. Its contributors are listed in [contributors.md](./contributors.md), and its roadmap is kept in
  [docs/upstream_roadmap.md](./docs/upstream_roadmap.md).
- **[FastF1](https://github.com/theOehrly/Fast-F1)** supplied this project's lap data until October 2026, and its table layout is still what the
  pipeline's cleaner reads. It is no longer a dependency.
- **[MultiViewer](https://multiviewer.app)** provides each circuit's map rotation and corner numbers.
- **[OpenF1](https://openf1.org)** provides all the data (laps, pit stops, Race Control, results, telemetry), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The charts on this page and the
  test fixtures in `tests/fixtures/openf1/` are derived from it and shared under the same licence, for non-commercial use.

## License

The code is under the MIT License, as the original project.

## Disclaimer

Unofficial project, for education and non-commercial use. Not associated with Formula 1. Formula 1 and related trademarks are the property of their
respective owners. All data comes from publicly available sources.
