import numpy as np
import pandas as pd

from fantasy_projector.models import intervals


def _rows(n, position, std, games=8, proj=10.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "position": position, "points_std": std, "games_played": games,
        "projection": proj, "actual": proj + rng.normal(0, std, n),
    })


def test_ranges_cover_about_80_percent():
    past = pd.concat([_rows(2000, "WR", 6.0, seed=1), _rows(2000, "RB", 4.0, seed=2)])
    q = intervals.fit(past)
    new = pd.concat([_rows(2000, "WR", 6.0, seed=3), _rows(2000, "RB", 4.0, seed=4)])
    out = intervals.apply(new, q)
    inside = ((out.actual >= out.floor) & (out.actual <= out.ceiling)).mean()
    assert 0.76 < inside < 0.84


def test_volatile_players_get_wider_ranges():
    past = pd.concat([_rows(1000, "WR", 3.0, seed=1), _rows(1000, "WR", 9.0, seed=2)])
    q = intervals.fit(past)
    new = pd.DataFrame({"position": "WR", "points_std": [3.0, 9.0], "games_played": 8,
                        "projection": 10.0})
    out = intervals.apply(new, q)
    width = out.ceiling - out.floor
    # 3x the volatility -> clearly wider, though shrinkage toward the position's
    # typical volatility (8 games) keeps it below 3x
    assert 1.5 * width.iloc[0] < width.iloc[1] < 3 * width.iloc[0]


def test_floor_never_negative_and_inactive_has_no_range():
    q = {"WR": (-3.0, 2.0), "_pooled": (-3.0, 2.0)}
    new = pd.DataFrame({"position": "WR", "points_std": 5.0, "games_played": 8,
                        "projection": [4.0, 0.0]})
    out = intervals.apply(new, q)
    assert out.floor.iloc[0] == 0.0
    assert out.floor.iloc[1] == 0.0 and out.ceiling.iloc[1] == 0.0
