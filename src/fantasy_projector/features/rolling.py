"""Player usage over prior weeks: last 3 games played and season averages.

Every function takes data that is already restricted to weeks before the target
week; build.py does that filtering.
"""
import pandas as pd

USAGE = ["points", "targets", "receptions", "carries", "attempts", "pass_yards",
         "rush_yards", "rec_yards", "rec_air_yards", "target_share", "air_yards_share",
         "wopr", "snap_pct"]


def usage(pg: pd.DataFrame, week: int) -> pd.DataFrame:
    """Per-player usage, indexed by player_id. Missed weeks are skipped, not zero."""
    pg = pg.sort_values("week")
    g = pg.groupby("player_id")
    season = g[USAGE].mean().add_suffix("_szn")
    last3 = pg.groupby("player_id").tail(3).groupby("player_id")[USAGE].mean().add_suffix("_l3")
    points_l5 = pg.groupby("player_id").tail(5).groupby("player_id")["points"].mean()
    extra = pd.DataFrame({
        "points_l5": points_l5,
        "points_std": g["points"].std(),
        "games_played": g.size(),
        "weeks_since_played": week - g["week"].max(),
    })
    return pd.concat([season, last3, extra], axis=1)


def _target_bucket(p: pd.DataFrame) -> pd.Series:
    depth = pd.cut(p["air_yards"], [-100, -0.5, 9.5, 19.5, 100],
                   labels=["behind", "short", "mid", "deep"]).astype(str)
    zone = pd.cut(p["yardline_100"], [0, 10, 20, 100], labels=["rz10", "rz20", "field"]).astype(str)
    return depth + "_" + zone


def _carry_bucket(p: pd.DataFrame) -> pd.Series:
    return pd.cut(p["yardline_100"], [0, 2, 10, 20, 100],
                  labels=["goal", "rz10", "rz20", "field"]).astype(str)


def expected_points(plays: pd.DataFrame, pg: pd.DataFrame,
                    scoring: dict[str, float]) -> pd.DataFrame:
    """Expected fantasy points (xFP) from a player's targets and carries.

    Each target is valued at the league-average PPR points for targets of that depth
    and field position; each carry at the league average for that field position.
    So a red-zone target counts for far more than a short target at midfield, and a
    player who is on the field but rarely gets the ball has low xFP.
    """
    tgt = plays[(plays["play_type"] == "pass") & plays["receiver_id"].notna()].copy()
    caught = tgt["complete_pass"].fillna(0)
    tgt["pts"] = caught * (scoring["rec"] + tgt["yards_gained"].fillna(0) * scoring["rec_yd"]
                           + tgt["touchdown"].fillna(0) * scoring["rec_td"])
    tgt["bucket"] = _target_bucket(tgt)
    tgt["player_id"] = tgt["receiver_id"]

    car = plays[(plays["play_type"] == "run") & plays["rusher_id"].notna()].copy()
    car["pts"] = (car["yards_gained"].fillna(0) * scoring["rush_yd"]
                  + car["touchdown"].fillna(0) * scoring["rush_td"])
    car["bucket"] = _carry_bucket(car)
    car["player_id"] = car["rusher_id"]

    opps = []
    for df in (tgt, car):
        df["xfp"] = df.groupby("bucket")["pts"].transform("mean")
        df["rz"] = df["yardline_100"] <= 20
        opps.append(df[["player_id", "week", "xfp", "rz"]])
    opps = pd.concat(opps)

    gp = pg.groupby("player_id").size()
    last3 = pg.sort_values("week").groupby("player_id").tail(3)[["player_id", "week"]]
    per_game_l3 = last3.groupby("player_id").size()
    o3 = opps.merge(last3, on=["player_id", "week"])
    out = pd.DataFrame({
        "xfp_szn": opps.groupby("player_id")["xfp"].sum(),
        "xfp_l3": o3.groupby("player_id")["xfp"].sum(),
        "xfp_rz": opps[opps["rz"]].groupby("player_id")["xfp"].sum(),
    }).reindex(gp.index).fillna(0)
    out["xfp_szn"] /= gp
    out["xfp_rz"] /= gp
    out["xfp_l3"] /= per_game_l3.reindex(gp.index)
    return out.rename(columns={"xfp_rz": "xfp_rz_pg"})


def red_zone(plays: pd.DataFrame, games_played: pd.Series) -> pd.DataFrame:
    """Targets and carries inside the opponent's 10, per game played."""
    rz = plays[plays["yardline_100"] <= 10]
    counts = pd.DataFrame({
        "rz_targets_pg": rz[rz["play_type"] == "pass"].groupby("receiver_id").size(),
        "rz_carries_pg": rz[rz["play_type"] == "run"].groupby("rusher_id").size(),
    })
    counts = counts.reindex(games_played.index).fillna(0)
    return counts.div(games_played, axis=0)
