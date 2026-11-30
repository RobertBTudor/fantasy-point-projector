import sqlite3

import numpy as np
import pandas as pd
import pytest

from fantasy_projector import db
from fantasy_projector.features import defense, roles, tendencies
from fantasy_projector.features.build import build
from fantasy_projector.models.matchup import FEATURES

TEAMS = ["AAA", "BBB", "CCC", "DDD"]
SCHEDULE = {1: [("AAA", "BBB"), ("CCC", "DDD")],
            2: [("AAA", "CCC"), ("BBB", "DDD")],
            3: [("AAA", "DDD"), ("BBB", "CCC")]}


def _synthetic_db(week3_scale: float = 1.0) -> sqlite3.Connection:
    """4 teams, 3 weeks, one QB/WR/RB per team. `week3_scale` changes only week-3 data."""
    rng = np.random.default_rng(0)
    conn = sqlite3.connect(":memory:")
    db.create_schema(conn)
    games, pg, plays = [], [], []
    for week, matchups in SCHEDULE.items():
        scale = week3_scale if week == 3 else 1.0
        for home, away in matchups:
            gid = f"2026_{week:02d}_{away}_{home}"
            games.append({"game_id": gid, "season": 2026, "week": week, "home_team": home,
                          "away_team": away, "spread_line": 3.0, "total_line": 44.0,
                          "home_implied": 23.5, "away_implied": 20.5})
            for team, opp in [(home, away), (away, home)]:
                for pos, stats in [("QB", {"attempts": 30, "pass_yards": 250 * scale}),
                                   ("WR", {"targets": 8, "receptions": 5 * scale,
                                           "rec_yards": 70 * scale}),
                                   ("RB", {"carries": 15, "rush_yards": 60 * scale})]:
                    pg.append({"player_id": f"{team}_{pos}", "player_name": f"{team} {pos}",
                               "position": pos, "season": 2026, "week": week, "game_id": gid,
                               "team": team, "opp": opp, "snap_pct": 0.8, **stats})
                for i in range(20):
                    is_pass = i % 2 == 0
                    plays.append({
                        "game_id": gid, "play_id": len(plays), "season": 2026, "week": week,
                        "posteam": team, "defteam": opp, "qtr": 1 + i // 6, "down": 1,
                        "yardline_100": 5 + i * 4, "play_type": "pass" if is_pass else "run",
                        "passer_id": f"{team}_QB" if is_pass else None,
                        "receiver_id": f"{team}_WR" if is_pass else None,
                        "rusher_id": None if is_pass else f"{team}_RB",
                        "air_yards": float(rng.integers(-3, 30)) if is_pass else None,
                        "pass_location": rng.choice(["left", "middle", "right"]) if is_pass else None,
                        "run_location": None if is_pass else rng.choice(["left", "middle", "right"]),
                        "run_gap": None if is_pass else rng.choice(["end", "tackle", "guard"]),
                        "qb_scramble": 0, "epa": float(rng.normal(0, 1)) * scale,
                        "wp": float(rng.uniform(0.1, 0.9)), "pass_oe": float(rng.normal(0, 10)),
                    })
    for name, rows in [("games", games), ("player_games", pg), ("plays", plays)]:
        pd.DataFrame(rows).to_sql(name, conn, if_exists="append", index=False)
    return conn


def test_week_features_ignore_that_weeks_data():
    """Changing week-3 stats must not change any week-3 feature (no leakage)."""
    a = build(_synthetic_db(1.0)).query("week == 3").sort_values("player_id")
    b = build(_synthetic_db(5.0)).query("week == 3").sort_values("player_id")
    assert len(a) == 12
    pd.testing.assert_frame_equal(a[FEATURES].reset_index(drop=True),
                                  b[FEATURES].reset_index(drop=True))
    assert not np.allclose(a["actual"].astype(float), b["actual"].astype(float))  # target changes


def test_game_lines_spread_from_team_view():
    games = pd.DataFrame([{"game_id": "g1", "week": 1, "home_team": "KC", "away_team": "LV", "spread_line": 7.0,
                           "total_line": 45.0, "home_implied": 26.0, "away_implied": 19.0}])
    lines = tendencies.game_lines(games, 1).set_index("team")
    assert lines.loc["KC", "spread_team"] == 7.0 and lines.loc["KC", "opp"] == "LV"
    assert lines.loc["LV", "spread_team"] == -7.0 and lines.loc["LV", "implied"] == 19.0


def test_label_plays_buckets():
    plays = pd.DataFrame({
        "play_type": ["pass", "pass", "pass", "run", "run"],
        "receiver_id": ["w", "w", None, None, None],
        "air_yards": [-2.0, 20.0, None, None, None],
        "pass_location": ["left", "right", None, None, None],
        "is_screen_pass": [1, 0, None, None, None], "is_play_action": [0, 1, None, None, None],
        "run_location": [None, None, None, "left", "middle"],
        "run_gap": [None, None, None, "end", None],
        "qb_scramble": [0, 0, 0, 0, 0], "n_blitzers": [0, 2, 1, None, None],
    })
    p = roles.label_plays(plays)
    assert p["depth"].tolist()[:2] == ["behind", "deep"] and pd.isna(p["depth"][2])
    assert p["pass_type"].tolist()[:2] == ["screen", "play_action"]
    assert p["run_gap_type"].tolist()[3:] == ["outside", "inside"]
    assert p["blitzed"].tolist()[:3] == [0.0, 1.0, 1.0]


def test_qb_rating_starts_backups_at_backup_average():
    from fantasy_projector.features import qb
    rows = []
    for week in (1, 2, 3):  # STAR starts every week at +0.3
        rows += [{"week": week, "posteam": "AAA", "qb": "star", "epa": 0.3,
                  "sack": 0, "interception": 0}] * 100
    rows += [{"week": 1, "posteam": "BBB", "qb": "vet", "epa": 0.0, "sack": 0,
              "interception": 0}] * 100
    # backups: one with lots of bad tape, one with 5 good dropbacks
    rows += [{"week": 2, "posteam": "BBB", "qb": "bad_backup", "epa": -0.4, "sack": 0,
              "interception": 0}] * 100
    rows += [{"week": 3, "posteam": "BBB", "qb": "new_backup", "epa": 0.5, "sack": 0,
              "interception": 0}] * 5
    r = qb.ratings(pd.DataFrame(rows))
    assert r.loc["star", "qb_opening_starter"] and not r.loc["new_backup", "qb_opening_starter"]
    # 5 great dropbacks barely move a backup off the backup average
    backup_avg = (100 * -0.4 + 5 * 0.5) / 105
    assert r.loc["new_backup", "qb_rating"] < 0
    assert r.loc["new_backup", "qb_rating"] == pytest.approx(
        (5 * 0.5 + qb.K * backup_avg) / (5 + qb.K))
    assert r.loc["star", "qb_rating"] > 0.1


def test_history_averages_and_rookie_fallback():
    from fantasy_projector.features import history
    prior = pd.DataFrame([
        {"player_id": pid, "position": "WR", "season": 2025, "week": w, "receptions": rec,
         "rec_yards": rec * 10, "rec_tds": 0, "targets": tgt, "carries": 0, "attempts": 0,
         "rush_yards": 0, "rush_tds": 0, "pass_yards": 0, "pass_tds": 0, "pass_ints": 0,
         "two_pt": 0, "fumbles_lost": 0, "st_tds": 0, "snap_pct": 0.8}
        for w in range(1, 17)
        # vet: same role as now; backup: was a low-volume rookie (2 targets/game)
        for pid, tgt, rec in [("vet", 8, 5), ("backup", 2, 1)]])
    h = history.prior_averages(prior)
    assert h.loc["vet", "prev_ppg"] == pytest.approx(10.0)  # 5 catches + 50 yds (PPR)
    assert h.loc["vet", "prev_games"] == 16
    rows = pd.DataFrame([
        {"player_id": pid, "position": "WR", "points_szn": pts, "targets_szn": tgt,
         "carries_szn": 0, "attempts_szn": 0, "snap_pct_szn": 0.9, "points_std": 3.0,
         "games_played": 6}
        for pid, pts, tgt in [("vet", 14.0, 8), ("rookie", 7.0, 4), ("backup", 12.0, 8)]])
    out = history.add_history(rows, h).set_index("player_id")
    assert out.loc["vet", "has_prev"] == 1 and out.loc["rookie", "has_prev"] == 0
    assert out.loc["rookie", "prev_ppg"] == 7.0  # no history: falls back to this season
    # 6 games this season = equal weight with history
    assert out.loc["vet", "blend_ppg"] == pytest.approx((14.0 + 10.0) / 2)
    # same volume as before -> similar role; 2 -> 8 targets/game -> very different role
    assert out.loc["vet", "role_similarity"] == pytest.approx(1.0)
    assert out.loc["backup", "role_similarity"] == pytest.approx(0.25)
    # his old 2.0 pts/game came on 2 targets; at today's 8 targets his history is worth
    # much more (efficiency x current volume), not his old low totals
    assert out.loc["backup", "prev_ppg"] == pytest.approx(2.0)
    assert out.loc["backup", "prev_ppg_role_adj"] > 6.0


def test_vs_position_shrinks_small_samples():
    res = pd.DataFrame({"opp": ["X"] * 2 + ["Y"] * 30, "position": "WR",
                        "resid": [10.0] * 2 + [10.0] * 30})
    vp = defense.vs_position(res, k=10)
    assert vp[("X", "WR")] == pytest.approx(20 / 12)   # 2 games: pulled toward 0
    assert vp[("Y", "WR")] == pytest.approx(300 / 40)  # 30 games: closer to +10
