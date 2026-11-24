"""Team tendencies and game script: how much a team throws, and in what situations.

Teams that fall behind throw more, so a big underdog with a team that leans on
the pass when trailing should boost its pass catchers and hurt its RBs.
"""
import pandas as pd


def _neutral(plays: pd.DataFrame) -> pd.DataFrame:
    """Plays where the score isn't forcing either team's hand."""
    return plays[plays["wp"].between(0.2, 0.8) & (plays["qtr"] <= 3)]


def team_offense(plays: pd.DataFrame) -> pd.DataFrame:
    """Per offense: pass rate over expected, pass boost when trailing, volume."""
    p = plays.assign(is_pass=(plays["play_type"] == "pass").astype(float))
    neutral = _neutral(p)
    trailing = p[p["wp"] < 0.25]
    n_games = p.groupby("posteam")["game_id"].nunique()
    return pd.DataFrame({
        "team_pass_oe": neutral.groupby("posteam")["pass_oe"].mean(),
        "team_trailing_boost": (trailing.groupby("posteam")["is_pass"].mean()
                                - neutral.groupby("posteam")["is_pass"].mean()),
        "team_plays_pg": p.groupby("posteam").size() / n_games,
        "team_pass_att_pg": p.groupby("posteam")["is_pass"].sum() / n_games,
    })


def defense_faced(plays: pd.DataFrame) -> pd.Series:
    """How much opponents pass vs. this defense beyond expectation (neutral script)."""
    return _neutral(plays).groupby("defteam")["pass_oe"].mean().rename("def_pass_oe_faced")


def team_scoring(games: pd.DataFrame, week: int, k: float = 2) -> pd.Series:
    """Each team's average points scored before `week`, shrunk toward the league average."""
    g = games[(games["week"] < week) & games["home_score"].notna()]
    scores = pd.concat([
        pd.DataFrame({"team": g["home_team"], "pts": g["home_score"]}),
        pd.DataFrame({"team": g["away_team"], "pts": g["away_score"]}),
    ])
    if scores.empty:
        return pd.Series(dtype=float, name="team_avg_score")
    league = scores["pts"].mean()
    agg = scores.groupby("team")["pts"].agg(["sum", "count"])
    return ((agg["sum"] + k * league) / (agg["count"] + k)).rename("team_avg_score")


def game_lines(games: pd.DataFrame, week: int) -> pd.DataFrame:
    """One row per team playing in `week`: opponent, home flag, spread and implied totals.

    spread_team > 0 means the team is favored by that many points.
    """
    g = games[games["week"] == week]
    home = pd.DataFrame({
        "game_id": g["game_id"], "team": g["home_team"], "opp": g["away_team"], "home": 1,
        "spread_team": g["spread_line"], "implied": g["home_implied"],
        "opp_implied": g["away_implied"], "total": g["total_line"],
    })
    away = pd.DataFrame({
        "game_id": g["game_id"], "team": g["away_team"], "opp": g["home_team"], "home": 0,
        "spread_team": -g["spread_line"], "implied": g["away_implied"],
        "opp_implied": g["home_implied"], "total": g["total_line"],
    })
    return pd.concat([home, away], ignore_index=True)
