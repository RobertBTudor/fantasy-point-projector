"""Floor and ceiling around each projection.

Each player's spread is his own volatility (how much his weekly scoring varies,
this season and in prior seasons, shrunk toward his position's typical volatility
when he has few games). The floor/ceiling multiples of that spread are learned from
the model's own past misses at each position, using only earlier weeks:

    z = (actual - projection) / player_spread
    floor   = projection + spread * (10th percentile of past z)
    ceiling = projection + spread * (90th percentile of past z)

So a boom-or-bust player gets a wider range than a steady one, and the range can be
lopsided (fantasy points skew upward: a big game is further above the projection than
a bad game is below it).
"""
import numpy as np
import pandas as pd

LOW_Q, HIGH_Q = 0.10, 0.90
SHRINK_GAMES = 4  # games at which a player's own volatility counts half
MIN_ROWS = 150    # past player-weeks needed per position; otherwise all positions pooled


def player_spread(rows: pd.DataFrame) -> pd.Series:
    """Each player's typical game-to-game swing in fantasy points."""
    own = rows["points_std"]
    if "prev_ppg_std" in rows:
        # prior seasons help when this season is short
        w = rows["games_played"] / (rows["games_played"] + SHRINK_GAMES)
        own = own.fillna(rows["prev_ppg_std"])
        own = w * own + (1 - w) * rows["prev_ppg_std"].fillna(own)
    typical = own.groupby(rows["position"]).transform("median")
    gp = rows["games_played"].fillna(0)
    shrunk = np.sqrt((gp * own.fillna(typical) ** 2 + SHRINK_GAMES * typical ** 2)
                     / (gp + SHRINK_GAMES))
    return shrunk.clip(lower=1.0)


def fit(past: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per position: (low, high) quantiles of z = miss / player spread."""
    past = past[past["actual"].notna() & (past["projection"] > 0)]
    z = (past["actual"] - past["projection"]) / player_spread(past)
    pooled = (float(z.quantile(LOW_Q)), float(z.quantile(HIGH_Q))) if len(z) else (-1.3, 1.3)
    out = {}
    for pos, zs in z.groupby(past["position"]):
        out[pos] = ((float(zs.quantile(LOW_Q)), float(zs.quantile(HIGH_Q)))
                    if len(zs) >= MIN_ROWS else pooled)
    out["_pooled"] = pooled
    return out


def apply(rows: pd.DataFrame, quantiles: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Add floor and ceiling columns to projected rows."""
    spread = player_spread(rows)
    lo = rows["position"].map(lambda p: quantiles.get(p, quantiles["_pooled"])[0])
    hi = rows["position"].map(lambda p: quantiles.get(p, quantiles["_pooled"])[1])
    rows = rows.copy()
    rows["floor"] = np.clip(rows["projection"] + lo * spread, 0, None).round(1)
    rows["ceiling"] = (rows["projection"] + hi * spread).round(1)
    # a player who isn't projected to play has no range
    rows.loc[rows["projection"] <= 0, ["floor", "ceiling"]] = 0.0
    return rows
