import sqlite3

import pandas as pd
import pytest

from fantasy_projector import db
from fantasy_projector.models.baseline import project
from fantasy_projector.models.evaluate import summarize, walk_forward


def _row(pid: str, week: int, receptions: int, pos: str = "WR") -> dict:
    # receptions only, so PPR points == receptions
    return {"player_id": pid, "player_name": pid, "position": pos, "season": 2026,
            "week": week, "team": "KC", "receptions": receptions}


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    db.create_schema(c)
    rows = [_row("a", 1, 10), _row("a", 2, 20), _row("a", 3, 30),
            # "b" is hurt in week 2: not scored that week, and week 3 uses only week 1
            _row("b", 1, 8, "TE"), _row("b", 3, 4, "TE")]
    pd.DataFrame(rows).to_sql("player_games", c, if_exists="append", index=False)
    return c


def test_walk_forward_uses_only_earlier_weeks(conn):
    res = walk_forward(conn, project, 2026, [2, 3]).set_index(["player_id", "week"])
    assert res.loc[("a", 2), "projection"] == 10.0   # week 1 only
    assert res.loc[("a", 3), "projection"] == 15.0   # weeks 1-2
    assert res.loc[("b", 3), "projection"] == 8.0    # week 1 only (week 2 missing)
    assert ("b", 2) not in res.index                 # didn't play: not scored


def test_summarize(conn):
    res = walk_forward(conn, project, 2026, [2, 3])
    # errors: a wk2 -10, a wk3 -15, b wk3 +4
    s = summarize(res)
    assert s.loc["ALL", "n"] == 3
    assert s.loc["ALL", "mae"] == round((10 + 15 + 4) / 3, 2)
    assert s.loc["WR", "bias"] == -12.5
