"""Baseline projection: a player's average fantasy points over their last N games played.

Weeks with no player_games row (bye, injury, inactive) are skipped, not counted
as zero, so "last 3 games" means the last 3 games the player actually played.
Only weeks before the target week are used, so there is no leakage.
"""
import sqlite3

import pandas as pd

from fantasy_projector import db
from fantasy_projector.config import SEASON
from fantasy_projector.scoring import fantasy_points

COLUMNS = ["player_id", "player_name", "position", "team", "games", "last_week", "projection"]


def teams_playing(conn: sqlite3.Connection, season: int, week: int) -> set[str] | None:
    """Teams with a game in `week`, or None if the schedule isn't loaded."""
    games = db.read_sql(
        conn, "SELECT home_team, away_team FROM games WHERE season = ? AND week = ?",
        [season, week],
    )
    if games.empty:
        return None
    return set(games["home_team"]) | set(games["away_team"])


def project(conn: sqlite3.Connection, week: int, season: int = SEASON,
            n_games: int = 3) -> pd.DataFrame:
    """Projected fantasy points for `week`, one row per player, highest first.

    Players whose team is on bye in `week` are left out when the schedule is loaded.
    """
    pg = db.read_sql(
        conn, "SELECT * FROM player_games WHERE season = ? AND week < ?", [season, week],
    )
    if pg.empty:
        return pd.DataFrame(columns=COLUMNS)

    pg["points"] = fantasy_points(pg)
    recent = pg.sort_values(["player_id", "week"]).groupby("player_id").tail(n_games)

    out = (
        recent.groupby("player_id")
        .agg(
            player_name=("player_name", "last"),
            position=("position", "last"),
            team=("team", "last"),  # most recent team, in case of a trade
            games=("points", "size"),
            last_week=("week", "max"),
            projection=("points", "mean"),
        )
        .reset_index()
    )

    playing = teams_playing(conn, season, week)
    if playing is not None:
        out = out[out["team"].isin(playing)]

    out["projection"] = out["projection"].round(1)
    return out.sort_values("projection", ascending=False).reset_index(drop=True)[COLUMNS]
