import sqlite3

import pandas as pd

from fantasy_projector import db
from fantasy_projector.models.baseline import project


def _conn(player_games: list[dict], games: list[dict] | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    db.create_schema(conn)
    pd.DataFrame(player_games).to_sql("player_games", conn, if_exists="append", index=False)
    if games:
        pd.DataFrame(games).to_sql("games", conn, if_exists="append", index=False)
    return conn


def _wr(week: int, receptions: int, team: str = "KC") -> dict:
    # receptions only, so PPR points == receptions
    return {"player_id": "p1", "player_name": "Test WR", "position": "WR",
            "season": 2026, "week": week, "team": team, "receptions": receptions}


def test_missing_weeks_are_skipped_not_zero():
    # Plays weeks 1, 2, 4, 6 (bye week 3, injured week 5). Last 3 played = 2, 4, 6.
    conn = _conn([_wr(1, 30), _wr(2, 10), _wr(4, 20), _wr(6, 30)])
    proj = project(conn, week=7, season=2026, n_games=3)
    row = proj.iloc[0]
    assert row["projection"] == 20.0
    assert row["games"] == 3


def test_only_uses_weeks_before_target():
    conn = _conn([_wr(1, 10), _wr(2, 20), _wr(3, 90)])
    proj = project(conn, week=3, season=2026, n_games=3)
    assert proj.iloc[0]["projection"] == 15.0


def test_team_on_bye_is_left_out():
    games = [{"game_id": "g1", "season": 2026, "week": 3, "home_team": "BUF", "away_team": "MIA"}]
    conn = _conn([_wr(1, 10), _wr(2, 20)], games)
    assert project(conn, week=3, season=2026).empty
