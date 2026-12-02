"""
situations.py piece 1: where following costs time. Made-up stints where the answer is known: each corner has its own
level and tyre wear, following adds a fixed cost to some corners (and takes time off a fast one: the tow). The method
must give back exactly those costs, they must add up to the lap's, and a stint without enough clear laps says nothing.
"""

import numpy as np
import pandas as pd
import pytest

from src.telemetry import situations as st

CORNERS = {1: ("slow", 20.0, 0.30), 2: ("medium", 15.0, 0.20), 3: ("fast", 10.0, -0.10)}   # type, base, cost


def made_up_stint(driver="AAA", stint=1, laps=range(2, 22), following=(8, 9, 10, 15, 16)):
    rows = []
    for lap in laps:
        age = lap - 1.0
        for order, (kind, base, cost) in CORNERS.items():
            follow = lap in following
            rows.append({"driver_code": driver, "stint_number": stint, "lap_number": lap, "corner_order": order,
                         "corner_type": kind, "tyre_age": age, "traffic": "following" if follow else "clear",
                         "segment_time_sec": base + 0.02 * order * age + (cost if follow else 0.0)})
    return pd.DataFrame(rows)


def test_the_cost_of_following_comes_back_exactly_per_corner_and_adds_up_to_the_lap():
    seg = made_up_stint()
    cost = st.following_cost(seg)
    for order, (_, _, expected) in CORNERS.items():
        assert cost.loc[cost["corner_order"] == order, "cost_sec"].to_numpy() == pytest.approx([expected] * 5)
    table = st.by_type(cost, seg).set_index("corner_type")
    assert table["cost_per_lap_sec"].sum() == pytest.approx(0.40)              # 0.30 + 0.20 - 0.10
    assert table.loc["fast", "cost_per_lap_sec"] == pytest.approx(-0.10)        # the tow: a gain, kept as a gain
    assert table["share_of_cost"].sum() == pytest.approx(1.0)
    assert table.loc["slow", "share_of_time"] == pytest.approx(
        seg.loc[(seg["traffic"] == "clear") & (seg["corner_order"] == 1), "segment_time_sec"].sum()
        / seg.loc[seg["traffic"] == "clear", "segment_time_sec"].sum())


def test_tyre_wear_is_not_mistaken_for_traffic():
    # following only late in the stint, when the tyres are oldest: the clear-air line must remove the wear
    seg = made_up_stint(following=(19, 20, 21))
    cost = st.following_cost(seg)
    assert cost.groupby("corner_order")["cost_sec"].mean().to_numpy() == pytest.approx([0.30, 0.20, -0.10])


def test_a_stint_without_enough_clear_laps_says_nothing():
    seg = made_up_stint(laps=range(2, 7), following=(4, 5, 6))       # 2 clear laps only
    assert st.following_cost(seg).empty
    assert st.by_type(st.following_cost(seg), seg).empty


def test_corner_types_by_speed():
    assert [st.corner_type(v) for v in (90, 149.9, 150, 219.9, 220, 300)] == \
        ["slow", "slow", "medium", "medium", "fast", "fast"]
