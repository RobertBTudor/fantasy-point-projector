import pandas as pd

from fantasy_projector.scoring import fantasy_points

PPR = {"pass_yd": 0.04, "pass_td": 4, "pass_int": -2, "rush_yd": 0.1, "rush_td": 6,
       "rec": 1.0, "rec_yd": 0.1, "rec_td": 6, "two_pt": 2, "fumble_lost": -2, "st_td": 6}

ZERO = {"pass_yards": 0, "pass_tds": 0, "pass_ints": 0, "rush_yards": 0, "rush_tds": 0,
        "receptions": 0, "rec_yards": 0, "rec_tds": 0, "two_pt": 0, "fumbles_lost": 0,
        "st_tds": 0}


def test_wr_line():
    # 7 catches, 95 yards, 1 TD = 7 + 9.5 + 6
    row = {**ZERO, "receptions": 7, "rec_yards": 95, "rec_tds": 1}
    assert fantasy_points(pd.DataFrame([row]), PPR).iloc[0] == 22.5


def test_qb_line():
    # 280 pass yds, 2 TD, 1 INT, 30 rush yds, 1 fumble lost = 11.2 + 8 - 2 + 3 - 2
    row = {**ZERO, "pass_yards": 280, "pass_tds": 2, "pass_ints": 1,
           "rush_yards": 30, "fumbles_lost": 1}
    assert round(fantasy_points(pd.DataFrame([row]), PPR).iloc[0], 2) == 18.2


def test_missing_values_count_as_zero():
    row = {**ZERO, "receptions": None, "rec_yards": 10}
    assert fantasy_points(pd.DataFrame([row]), PPR).iloc[0] == 1.0
