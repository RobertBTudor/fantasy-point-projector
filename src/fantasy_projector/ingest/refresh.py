"""Refresh the pre-game context that changes during the week: injuries, rosters,
QB depth charts, weather.

These tables are small, so the whole season is replaced each time.
"""
import sqlite3

from fantasy_projector import db
from fantasy_projector.ingest import nflverse, weather


def refresh_context(conn: sqlite3.Connection, season: int) -> dict[str, int]:
    counts = {}
    for table, df in [("injuries", nflverse.fetch_injuries(season)),
                      ("roster_status", nflverse.fetch_roster_status(season)),
                      ("qb_depth", nflverse.fetch_qb_depth(season)),
                      ("depth_chart", nflverse.fetch_depth_chart(season)),
                      ("weather", weather.fetch_weather(season))]:
        weeks = sorted(df["week"].unique().tolist())
        counts[table] = db.write_weeks(conn, table, df, season, weeks) if weeks else 0
    return counts
