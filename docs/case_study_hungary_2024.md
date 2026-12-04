# Case study: the 2024 Hungarian Grand Prix, through PitwallOS

One race, followed through every part of the project: the data lake, the race analytics, the telemetry and the
lap-time model. The aim is to show what each part can say about a real race, and how the parts check each other.

Every measured number below comes from one command, which reads the lake and writes them all to
`data/reports/case_study_2024_13.csv`. The only other numbers are the official result and one measurement from an
earlier phase, each named where it is used, and an estimate written down before measuring:

    python -m src.analytics.case_study          # about 45 s; --no-model skips the lap-time models
    python -m docs.case_study_figures           # the two charts

Abbreviations: PIA Oscar Piastri, NOR Lando Norris (both McLaren), HAM Lewis Hamilton (Mercedes).

## The race in one chart

Norris started on pole and Piastri second. After 70 laps Piastri won, Norris was second and Hamilton third (from
fifth on the grid). The chart is the whole fight for the win: Piastri's lead over Norris at the end of every lap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/case_study_fight-dark.png">
  <img alt="Piastri's lead over Norris lap by lap: about 2 to 4 s ahead until the second stops, then 4 to 6 s behind, then ahead again from lap 68" src="images/case_study_fight-light.png">
</picture>

The lead changed hands three times, read from the cars' positions at the line:

| From lap | Ahead | How |
|---|---|---|
| 1 | PIA | passed NOR at turn 1 on the opening lap |
| 48 | NOR | stopped two laps earlier than PIA (an undercut) |
| 68 | PIA | passed NOR, who had slowed on laps 67 and 68 |

## Where the data comes from

The data is OpenF1's (free, from 2023 onwards), kept in three layers:
- **Bronze**: OpenF1's tables exactly as downloaded.
- **Silver**: one row per car and lap, with flags such as clean or pit lap.
- **Gold**: what the models read.

For this race:
- **1,356 laps** were driven, **1,234** of them *clean*: an accurate lap time, no pit stop, not lap 1, green flag the whole way.
- **21 laps** were not green from start to finish. They had yellow flags, with no safety car in this race.

## Lap 1

Piastri passed Norris at turn 1. The overtake finder (Phase 5.5) counts a pass as a lasting change of order at the
same point of the track, and it finds this one on the opening lap.

## The stops: how Norris got ahead

Both cars used the same tyres in the same order: mediums, then hards, then mediums. They stopped on different laps,
17 and 18, then 45 and 47, and the second pair of stops decided the race.

- **Before the stop.** Norris was 2.04 s behind. On lap 45, when he stopped, both were on hard tyres: his 29 laps
  old, Piastri's 28.
- **The stops.** Norris stopped on lap 45, Piastri on lap 47.
- **The result.** Norris gained **5.43 s** and came out ahead. That is an *undercut*: stopping first and using the
  new tyres while the car ahead is still on old ones. The undercut finder (Phase 2) splits the 5.43 s in two:
  - **0.6 s in the pit lane:** 21.2 s from entry to exit for Norris, 21.8 s for Piastri.
  - **4.8 s on the track,** over laps 45 to 48: Norris's out-lap and next lap on new mediums against Piastri's last
    laps on old hards, then Piastri's own in-lap and his out-lap on cold new tyres. It is what is left of the 5.43 s
    once the pit lane is taken off, not a separate measurement.
- **After the stop.** Norris's lead grew to 6.0 s, leaving pit laps out of the count.

The race's own numbers explain why stopping first paid:
- the hard tyre lost **0.077 s a lap** for every lap of age, the medium **0.065 s**, after correcting for the car
  getting lighter as it burns fuel;
- a stop under green flags cost **20.5 s** (40 stops, half of them between 19.4 and 21.3 s).

## Lap 68: the lead changes back

Norris's laps 67 and 68 were **3.2 s** and **4.3 s** slower than his own previous laps, most of it in one corner
each: 2.1 s at turn 14 on lap 67, 3.8 s at turn 1 on lap 68. Nothing in the data explains that: they were clean laps,
under green flags, out of the pits. On lap 68 Piastri passed him at turn 1, with DRS
closed. Piastri won by **2.13 s** at the line. The
official margin is 2.141 s; an 11 ms difference is within the lake's usual error in placing line crossings (a median
of 20 ms against the official sector times, measured in Phase 5.2).

**What the data cannot say** is why Norris slowed. It shows that he did and when, not that it was a team order.
That came from team radio, which is not in the data.

## Who was faster?

Laps where both drove clean, compared corner by corner with the telemetry (Phase 5.3):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/case_study_corners-dark.png">
  <img alt="Time Piastri gained or lost against Norris in each of 16 corners: biggest gains at turns 1 and 2, biggest losses at turns 7 and 11" src="images/case_study_corners-light.png">
</picture>

| | Paired laps | Piastri's lead per lap, mean / median | Corners won |
|---|---|---|---|
| All paired laps | 61 | +0.097 s / +0.059 s | 8 of 16 |
| Without Piastri's deleted lap 33 | 60 | +0.130 s / +0.059 s | 9 of 16 |

- **The faster driver was close to even.** Piastri was a little quicker, and he made it in the **slow corners**: under
  150 km/h he gained 0.25 s a lap. Norris took 0.14-0.16 s of it back in the fast ones.
- **Lap 33: two separate records agree on where.** Piastri ran wide at turn 11:
  - the *lap time* is 2.8 s slower than his recent laps;
  - the *corner telemetry* puts the loss at turns 11 and 12, 0.67 s and 0.51 s (Phase 5.6);
  - *Race Control* deleted the lap for track limits at turn 11.

  The lap time and the corner times are not independent: they are the same clock, cut into corners, so a slow lap
  must show up somewhere among them. The telemetry and Race Control are independent, and both point at turn 11.
- **Why the median.** That one lap moves Piastri's mean lead by 0.033 s; the median does not move at all. With a
  0.06 s gap between teammates, a single mistake can decide what a mean says.

## A hard race to follow in

Following another car within 1.5 s cost **0.54 s a lap** here. That is the **7th costliest of 62 dry races**; the
median race costs 0.28 s. There were 35 racing passes, not counting pit stops or lap 1, and 33 of them came at a DRS
zone. That is about average: the median dry race of 2024 had 36. So the costly part here was following, not passing.

## Could the lap-time model see it coming?

The model predicts each car's next lap time.
- **Persistence**, the simplest version: "the next lap equals the last clean lap".
- **Boosted**, the project's best: a decomposition of lap time (fuel, tyre age, traffic and so on), corrected by
  gradient boosting.

For this case study both were trained on every other race of 2023-2024, then asked about Hungary 2024. They never saw
this race in training.

| Next-lap error on dry laps (1,207 laps) | Mean | Median | Whole 2024 season, mean |
|---|---|---|---|
| Persistence | 0.450 s | 0.233 s | 0.509 s |
| Boosted | 0.368 s | 0.214 s | 0.447 s |

- **Better than an average race.** One possible reason, not tested: Hungary had no safety car to break the rhythm.
- **Worse than predicted.** Before measuring, the estimate was 0.30 s for the boosted model; it was too optimistic.
  A likely reason is the traffic above: laps shaped by the car in front are harder to predict.
- **Not exactly comparable.** The season figures come from 5-fold cross-validation (trained on four fifths of the
  races). This race's model was trained on all the others, slightly more data.

## What this case study cannot tell you

- **Intent.** Team orders, radio and strategy calls are not in the data, only their effects.
- **Tyres beyond their age.** The data does not say how worn a tyre was, only how old it was and what the lap times
  did.
- **Deleted laps count as clean.** Clean means no pit stop, no flag and not lap 1; a lap deleted for track limits
  stays clean, with its own flag. Each analysis decides what to do with it, which is why the pace table shows both.
- **This is not the model's hardest test.** Hungary 2024 belongs to the development seasons. The model's real test
  is 2025, a season held back until the models were finished.

## Check it yourself

You need the lake for this race (about 3 minutes to download from OpenF1), then:

    python -m src.pipeline.runner --year 2024 --round 13
    python -m src.analytics.case_study
    python -m docs.case_study_figures

The model comparison trains on every race of 2023-2024, so it needs those in the lake too:

    python -m src.pipeline.backfill --season 2023 --telemetry
    python -m src.pipeline.backfill --season 2024 --telemetry

The code: `src/analytics/case_study.py`, tested in `tests/analytics/test_case_study.py` on the real lap data of this
race.

Data: OpenF1 (CC BY-NC-SA 4.0).
