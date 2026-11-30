"""Player history from prior seasons (config: prior_seasons).

Prior seasons are fully in the past, so using them for any week of the current
season is never leakage. Players without history (rookies) fall back to their
current-season numbers, and `has_prev` tells the model which is which.
"""
import pandas as pd

from fantasy_projector.scoring import fantasy_points

PREV_FEATURES = ["prev_ppg", "prev_games", "prev_targets_pg", "prev_carries_pg",
                 "prev_snap_pct", "prev_ppg_std", "prev_yds_per_touch", "has_prev",
                 "blend_ppg"]
# role-aware history: past efficiency applied to this season's volume
ROLE_FEATURES = ["role_similarity", "prev_ppg_role_adj", "blend_ppg_role"]
BLEND_GAMES = 6  # current-season games at which this season and history weigh equally
OPP_PRIOR = 60   # prior-season opportunities at which a player's own efficiency counts half


def prior_averages(prior_pg: pd.DataFrame) -> pd.DataFrame:
    """Per-player averages over the prior seasons, indexed by player_id."""
    if prior_pg.empty:
        return pd.DataFrame(columns=["prev_opps_pg", "prev_pts_per_opp"] + PREV_FEATURES[:7])
    p = prior_pg.assign(points=fantasy_points(prior_pg))
    p["opps"] = _opportunities(p)
    g = p.groupby("player_id")
    touches = (g["receptions"].sum() + g["carries"].sum()).clip(lower=1)

    # points per opportunity, shrunk toward the position average when the player had
    # few opportunities (a rookie with 20 targets doesn't define his efficiency)
    pos = g["position"].last()
    pos_rate = (p.groupby("position")["points"].sum()
                / p.groupby("position")["opps"].sum().clip(lower=1))
    opps_total = g["opps"].sum()
    prior_rate = pos.map(pos_rate)
    pts_per_opp = (g["points"].sum() + OPP_PRIOR * prior_rate) / (opps_total + OPP_PRIOR)
    return pd.DataFrame({
        "prev_opps_pg": g["opps"].mean(),
        "prev_pts_per_opp": pts_per_opp,
        "prev_ppg": g["points"].mean(),
        "prev_games": g.size(),
        "prev_targets_pg": g["targets"].mean(),
        "prev_carries_pg": g["carries"].mean(),
        "prev_snap_pct": g["snap_pct"].mean(),
        "prev_ppg_std": g["points"].std(),
        # yards per touch: a skill signal (big-play backs, gadget receivers)
        "prev_yds_per_touch": (g["rec_yards"].sum() + g["rush_yards"].sum()) / touches,
    })


def _opportunities(df: pd.DataFrame, suffix: str = "") -> pd.Series:
    """Targets + carries per game, plus pass attempts for QBs (their volume)."""
    opps = df[f"targets{suffix}"].fillna(0) + df[f"carries{suffix}"].fillna(0)
    return opps + df[f"attempts{suffix}"].fillna(0).where(df["position"] == "QB", 0)


def add_history(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Merge prior-season averages onto feature rows, with fallbacks for rookies."""
    rows = rows.merge(history, left_on="player_id", right_index=True, how="left")
    rows["has_prev"] = rows["prev_ppg"].notna().astype(int)
    for col, current in [("prev_ppg", "points_szn"), ("prev_targets_pg", "targets_szn"),
                         ("prev_carries_pg", "carries_szn"), ("prev_snap_pct", "snap_pct_szn"),
                         ("prev_ppg_std", "points_std")]:
        rows[col] = rows[col].fillna(rows[current])
    rows["prev_games"] = rows["prev_games"].fillna(0)
    median_ypt = history["prev_yds_per_touch"].median() if not history.empty else 6.0
    rows["prev_yds_per_touch"] = rows["prev_yds_per_touch"].fillna(median_ypt)
    w = rows["games_played"] / (rows["games_played"] + BLEND_GAMES)
    rows["blend_ppg"] = w * rows["points_szn"] + (1 - w) * rows["prev_ppg"]

    # Role-aware history: did his role change? (1 = same volume as before, near 0 =
    # very different, e.g. a low-volume rookie who is now a WR2.) His past efficiency
    # applied to this season's volume replaces his old point totals.
    cur_opps = _opportunities(rows, "_szn")
    prev_opps = rows["prev_opps_pg"].fillna(cur_opps)
    hi = pd.concat([cur_opps, prev_opps], axis=1).max(axis=1).clip(lower=1)
    lo = pd.concat([cur_opps, prev_opps], axis=1).min(axis=1)
    rows["role_similarity"] = (lo / hi).where(rows["has_prev"] == 1, 0.0)
    role_adj = rows["prev_pts_per_opp"] * cur_opps
    rows["prev_ppg_role_adj"] = role_adj.where(rows["has_prev"] == 1, rows["points_szn"])
    rows["blend_ppg_role"] = w * rows["points_szn"] + (1 - w) * rows["prev_ppg_role_adj"]
    return rows
