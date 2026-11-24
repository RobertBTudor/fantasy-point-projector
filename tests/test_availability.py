import pandas as pd
import pytest

from fantasy_projector.features import availability, rolling
from fantasy_projector.features.build import candidates


def _pg(pid, team, pos, week, targets=0, carries=0, attempts=0):
    row = {c: 0.0 for c in rolling.USAGE}
    row.update({"player_id": pid, "player_name": pid, "position": pos, "team": team,
                "week": week, "targets": targets, "carries": carries, "attempts": attempts,
                "points": 10.0})
    return row


PG = pd.DataFrame([
    _pg("qb", "KC", "QB", w, attempts=35) for w in (1, 2)
] + [_pg("wr1", "KC", "WR", w, targets=10) for w in (1, 2)]
  + [_pg("wr2", "KC", "WR", w, targets=4) for w in (1, 2)]
  + [_pg("rb", "KC", "RB", w, carries=18) for w in (1, 2)]
  + [_pg("traded", "KC", "WR", 1, targets=6)])

GAMES = pd.DataFrame([{"game_id": "g3", "week": 3, "home_team": "KC", "away_team": "LV",
                       "spread_line": 7.0, "total_line": 48.0, "home_implied": 27.5,
                       "away_implied": 20.5}])


def _status(rows: list[dict]) -> pd.DataFrame:
    return availability.week_status(
        pd.DataFrame([r for r in rows if "report_status" in r],
                     columns=["player_id", "week", "report_status", "practice_status"]),
        pd.DataFrame([r for r in rows if "status" in r],
                     columns=["player_id", "week", "team", "status"]), 3)


def _rows(status: pd.DataFrame) -> pd.DataFrame:
    rows = candidates(PG, GAMES, 3, status)
    for col in ["roster_team", "roster_status", "report_status", "practice_status"]:
        if col not in rows:
            rows[col] = None
    return availability.apply_to_candidates(rows)


def test_out_ir_and_traded_players_are_dropped():
    status = _status([
        {"player_id": "wr1", "week": 3, "report_status": "Out", "practice_status": "DNP"},
        {"player_id": "rb", "week": 3, "team": "KC", "status": "RES"},
        {"player_id": "traded", "week": 3, "team": "BUF", "status": "ACT"},  # BUF not playing
        {"player_id": "wr2", "week": 3, "report_status": "Questionable",
         "practice_status": "Limited"},
    ])
    rows = _rows(status).set_index("player_id")
    assert set(rows.index) == {"qb", "wr2"}
    assert rows.loc["wr2", "is_questionable"] == 1 and rows.loc["wr2", "practice_limited"] == 1


def test_returning_star_takes_targets_back_from_teammates():
    scoring = {"rec": 1.0, "rec_yd": 0.1, "rec_td": 6, "rush_yd": 0.1, "rush_td": 6}
    # team averages 20 targets/game; a star with 10 targets/game missed all recent games
    pg = pd.DataFrame([{"team": "KC", "week": w, "targets": 20, "carries": 25,
                        "receptions": 10, "rec_yards": 100, "rec_tds": 0,
                        "rush_yards": 100, "rush_tds": 0} for w in (1, 2, 3)])
    rows = pd.DataFrame([
        {"player_id": "te", "team": "KC", "position": "TE", "is_returning": 0,
         "targets_l3": 6.0, "carries_l3": 0.0, "returning_tgt_eff": 10.0, "returning_car_eff": 0.0},
        {"player_id": "star", "team": "KC", "position": "WR", "is_returning": 1,
         "targets_l3": 10.0, "carries_l3": 0.0, "returning_tgt_eff": 10.0, "returning_car_eff": 0.0},
        {"player_id": "qb", "team": "KC", "position": "QB", "is_returning": 0,
         "targets_l3": 0.0, "carries_l3": 3.0, "returning_tgt_eff": 10.0, "returning_car_eff": 0.0},
    ])
    adj = availability.returning_adjustment(rows, pg, scoring)
    # TE loses half his 6 targets (star's 10 of 20 = 50% share); league value is
    # (10 catches + 100 yds * 0.1) / 20 targets = 1.0 pt/target
    assert adj[0] == pytest.approx(6 * 0.5 * 1.0)
    assert adj[1] == 0 and adj[2] == 0  # the returning player and QBs aren't adjusted


def test_vacated_opportunity_goes_to_team():
    status = _status([
        {"player_id": "wr1", "week": 3, "report_status": "Out", "practice_status": "DNP"},
        {"player_id": "qb", "week": 3, "report_status": "Out", "practice_status": "DNP"},
    ])
    rows = _rows(status)
    usage = rolling.usage(PG, 3)
    rows = rows.merge(usage, left_on="player_id", right_index=True, how="left")
    shifts = availability.teammate_shifts(rows, usage, PG).loc["KC"]
    assert shifts["vacated_targets_pg"] == 10   # wr1's 10 targets/game
    assert shifts["qb_out"] == 1
