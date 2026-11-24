import sqlite3

import pandas as pd
import pytest

from fantasy_projector import db
from fantasy_projector.players import game_log, missed_weeks, search


def _row(pid: str, name: str, week: int, team: str = "CIN") -> dict:
    return {"player_id": pid, "player_name": name, "position": "WR", "season": 2026,
            "week": week, "team": team, "receptions": 5}


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    db.create_schema(c)
    rows = [_row("p1", "Ja'Marr Chase", 1), _row("p1", "Ja'Marr Chase", 4),
            _row("p2", "C.J. Stroud", 1, "HOU"), _row("p3", "Amon-Ra St. Brown", 1, "DET"),
            _row("p4", "Other Guy", 2, "HOU"), _row("p4", "Other Guy", 3, "HOU"),
            _row("p4", "Other Guy", 4, "HOU")]
    pd.DataFrame(rows).to_sql("player_games", c, if_exists="append", index=False)
    games = [{"game_id": f"g{w}", "season": 2026, "week": w, "home_team": "CIN",
              "away_team": "HOU"} for w in (1, 2, 4)]  # CIN bye in week 3
    pd.DataFrame(games).to_sql("games", c, if_exists="append", index=False)
    return c


@pytest.mark.parametrize("query, expected", [
    ("jamarr", "Ja'Marr Chase"),
    ("CHASE", "Ja'Marr Chase"),
    ("cj stroud", "C.J. Stroud"),
    ("st brown", "Amon-Ra St. Brown"),
])
def test_search_ignores_case_and_punctuation(conn, query, expected):
    assert search(conn, query, 2026)["player_name"].tolist() == [expected]


def test_search_no_match(conn):
    assert search(conn, "nobody", 2026).empty


def test_missed_weeks_labels_bye_vs_did_not_play(conn):
    log = game_log(conn, "p1", 2026)
    assert missed_weeks(conn, log, 2026) == {2: "did not play", 3: "bye"}
