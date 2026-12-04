"""
The case study's charts (docs/case_study_hungary_2024.md), from the lake: python -m docs.case_study_figures

Same look as the README's (docs/make_figures.py: themes, helpers, the validated blue / orange), a light and a dark
version of each. Numbers come from src/analytics/case_study.py and src/telemetry/compare.py, never typed in.
"""

from __future__ import annotations

import argparse
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from docs.make_figures import OUT, THEMES, _figure, _note
from src.analytics import case_study as cs
from src.telemetry import compare
from src.pipeline import lake

SEASON, ROUND = cs.CASE
A, B = cs.PAIR


def _runs(index: np.ndarray):
    """Consecutive laps as runs: a line inside a run, a gap where laps are missing (pit laps)."""
    breaks = np.where(np.diff(index) != 1)[0] + 1
    return np.split(np.arange(len(index)), breaks)


def the_fight(theme: Dict, root: str):
    laps = cs.silver_laps(SEASON, ROUND, root)
    gap = cs.gap_at_line(laps, A, B)
    changes = cs.order_changes(laps, A, B)
    fig, ax = _figure(theme, 9, 4.4, f"{A} led, lost the lead at the stops, and got it back on lap 68",
                      f"{A}'s lead over {B} at the line, lap by lap (seconds; below zero, {B} ahead).")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.17)
    lapno, value = gap.index.to_numpy(), gap.to_numpy()
    for run in _runs(lapno):
        ax.plot(lapno[run], value[run], color=theme["series"][0], linewidth=2, zorder=3, solid_capstyle="round")
    ax.axhline(0, color=theme["axis"], linewidth=1, zorder=1)
    lost = cs.laps_given_away(laps, A)
    change = changes["lap_number"].tolist()
    marks = [(change[0], f"lap {change[0]}: {A} passes {B} at turn 1", (12, 22)),
             (change[1], f"lap {change[1]}: {B} ahead, after\nstopping 2 laps earlier", (-230, -34)),
             (change[2], f"lap {change[2]}: {A} passes {B}, who had slowed", (-190, 26))]
    if len(lost):
        lap = int(lost["lap_number"].iloc[0])
        marks.append((lap, f"lap {lap}: {A} runs wide at turn 11 (lap deleted)", (10, -34)))
    for lap, text, offset in marks:
        drawn = gap.index[gap.index >= lap]          # a pit lap is not drawn: mark the first lap that is
        if not len(drawn):
            continue
        at = int(drawn[0])
        if at != lap:
            text += f"\n(drawn at lap {at}: lap {lap} was a pit lap)"
        ax.annotate(text, (at, gap[at]), textcoords="offset points", xytext=offset, fontsize=10, color=theme["ink"],
                    arrowprops={"arrowstyle": "-", "color": theme["muted"], "linewidth": 0.8})
        ax.scatter([at], [gap[at]], s=50, color=theme["series"][0], edgecolors=theme["surface"], linewidths=2, zorder=4)
    ax.set_xlim(0, lapno.max() + 1)
    ax.set_xlabel("lap", color=theme["ink2"])
    ax.set_ylabel("seconds", color=theme["ink2"])
    _note(fig, theme, f"{SEASON} Hungarian GP. Breaks in the line: laps where either car was in the pits. "
                      "Data: OpenF1, via the PitwallOS lake.")
    return fig


def where_the_gap_was(theme: Dict, root: str):
    result = compare.load_comparison(SEASON, ROUND, A, B, root=root)
    corners = result.corners.sort_values("corner_order")
    gain = -corners["gap_mean_sec"].to_numpy()                 # positive: A faster through that corner
    fig, ax = _figure(theme, 9, 4.4, f"Where {A} gained and lost against {B}, corner by corner",
                      f"Time {A} gained (up) or lost (down) against {B} in each corner, mean over "
                      f"{len(result.laps)} laps both drove clean.")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.77, bottom=0.2)
    x = np.arange(len(corners))
    colours = [theme["series"][0] if g > 0 else theme["series"][1] for g in gain]
    ax.bar(x, gain, width=0.62, color=colours, edgecolor=theme["surface"], linewidth=2, zorder=2)
    ax.axhline(0, color=theme["axis"], linewidth=1, zorder=1)
    ax.set_xticks(x, [f"T{c}" for c in corners["corner"]], color=theme["ink2"])
    ax.grid(False, axis="x")
    ax.set_ylabel("seconds a lap", color=theme["ink2"])
    top, bottom = gain.max(), gain.min()
    ax.text(len(x) - 0.5, top, f"{A} faster", ha="right", va="top", fontsize=10, color=theme["ink"])
    ax.text(len(x) - 0.5, bottom, f"{B} faster", ha="right", va="bottom", fontsize=10, color=theme["ink"])
    slow = -result.slow_gap_sec()
    fast = -result.lap_gap_mean_sec - slow
    _note(fig, theme, f"{A} won {result.corners_won_by_a} of {len(corners)} corners. Under {compare.SLOW_KMH:.0f} km/h "
                      f"{A} {slow:+.2f} s, faster corners {fast:+.2f} s: together the mean lap gap, "
                      f"{-result.lap_gap_mean_sec:+.2f} s.\nLaps deleted for track limits are included (see the text).")
    return fig


CHARTS = {"case_study_fight": the_fight, "case_study_corners": where_the_gap_was}


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw the case study's charts from the lake")
    parser.add_argument("--lake", default=lake.DEFAULT_LAKE_ROOT)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in CHARTS.items():
        for mode, theme in THEMES.items():
            fig = draw(theme, args.lake)
            path = OUT / f"{name}-{mode}.png"
            fig.savefig(path, dpi=160, facecolor=theme["surface"])
            plt.close(fig)
            print(f"{path}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
