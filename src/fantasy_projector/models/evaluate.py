"""Walk-forward evaluation: project each week using only earlier weeks, then score
the projections against what players actually scored.

Any model can be evaluated as long as it is a function
`project(conn, week, season) -> DataFrame` with `player_id` and `projection` columns.

Only players who played in a week are scored, matching the baseline's rule that
missing weeks (bye, injury) are skipped rather than treated as zero.
"""
import sqlite3
from typing import Callable

import numpy as np
import pandas as pd

from fantasy_projector import db
from fantasy_projector.scoring import fantasy_points

ProjectFn = Callable[[sqlite3.Connection, int, int], pd.DataFrame]


def actual_points(conn: sqlite3.Connection, season: int, week: int) -> pd.DataFrame:
    pg = db.read_sql(
        conn, "SELECT * FROM player_games WHERE season = ? AND week = ?", [season, week],
    )
    pg["actual"] = fantasy_points(pg)
    return pg[["player_id", "player_name", "position", "week", "actual"]]


def walk_forward(conn: sqlite3.Connection, project: ProjectFn, season: int,
                 weeks: list[int]) -> pd.DataFrame:
    """One row per player-week that has both a projection and an actual score."""
    rows = []
    for week in weeks:
        actual = actual_points(conn, season, week)
        if actual.empty:
            continue
        proj = project(conn, week, season)[["player_id", "projection"]]
        rows.append(actual.merge(proj, on="player_id", how="inner"))
    if not rows:
        return pd.DataFrame(columns=["player_id", "player_name", "position", "week",
                                     "actual", "projection", "error"])
    out = pd.concat(rows, ignore_index=True)
    out["error"] = out["projection"] - out["actual"]
    return out


def summarize(results: pd.DataFrame, by: str | list[str] = "position") -> pd.DataFrame:
    """MAE, RMSE and bias (positive = projections too high), grouped by `by`."""
    def _stats(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n": len(g),
            "mae": g["error"].abs().mean(),
            "rmse": np.sqrt((g["error"] ** 2).mean()),
            "bias": g["error"].mean(),
        })

    grouped = results.groupby(by).apply(_stats, include_groups=False)
    overall = _stats(results).to_frame("ALL").T
    out = pd.concat([grouped, overall]) if isinstance(by, str) else grouped
    out["n"] = out["n"].astype(int)
    return out.round(2)
