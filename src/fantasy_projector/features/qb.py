"""QB quality: who starts this week, how good he's been, and how that compares to the
QB(s) behind each player's recent stats.

Ratings are EPA per dropback (passes, sacks, scrambles), shrunk toward a prior:
opening-day starters toward the average starter, everyone else toward the average
backup. A backup with 2 games of tape is judged mostly as "a backup", and his own
play takes over as he accumulates dropbacks; a backup who plays well climbs fast.
"""
import pandas as pd

from fantasy_projector.features import roles

K = 100  # dropbacks of "prior" weight; at 100 dropbacks a QB's own play is half his rating
FALLBACK_PRIOR = {True: 0.0, False: -0.10}  # if no data yet (starter, backup)


def dropbacks(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per dropback with the QB's id: passes (incl. sacks) and scrambles."""
    qb = plays["passer_id"].where(plays["play_type"] == "pass",
                                  plays["rusher_id"].where(plays["qb_scramble"] == 1))
    return plays.assign(qb=qb).dropna(subset=["qb", "epa"])


def game_starters(db_plays: pd.DataFrame) -> pd.DataFrame:
    """The QB with the most dropbacks for each team in each game."""
    n = db_plays.groupby(["week", "posteam", "qb"]).size().reset_index(name="n")
    return n.sort_values("n").groupby(["week", "posteam"]).tail(1)


def _shrunk(agg: pd.DataFrame, col: str, fallback: dict[bool, float]) -> pd.Series:
    """(sum + K * group prior) / (n + K), where the prior is the starter or backup average."""
    prior = {}
    for is_starter in (True, False):
        g = agg[agg["opening_starter"] == is_starter]
        prior[is_starter] = (g[col].sum() / g["n"].sum() if g["n"].sum() >= 50
                             else fallback[is_starter])
    return (agg[col] + K * agg["opening_starter"].map(prior)) / (agg["n"] + K)


def ratings(db_plays: pd.DataFrame) -> pd.DataFrame:
    """Per QB: dropbacks, EPA/dropback (raw and shrunk), sack and interception rates."""
    starts = game_starters(db_plays)
    first_week = starts.groupby("posteam")["week"].transform("min")
    opening = set(starts.loc[starts["week"] == first_week, "qb"])

    d = db_plays.assign(sack=db_plays["sack"].fillna(0),
                        interception=db_plays["interception"].fillna(0))
    agg = d.groupby("qb").agg(n=("epa", "size"), epa=("epa", "sum"),
                              sacks=("sack", "sum"), ints=("interception", "sum"))
    agg["opening_starter"] = agg.index.isin(opening)
    return pd.DataFrame({
        "qb_dropbacks": agg["n"],
        "qb_epa_raw": agg["epa"] / agg["n"],
        "qb_opening_starter": agg["opening_starter"],
        "qb_rating": _shrunk(agg, "epa", FALLBACK_PRIOR),
        "qb_sack_rate": _shrunk(agg, "sacks", {True: 0.065, False: 0.085}),
        "qb_int_rate": _shrunk(agg, "ints", {True: 0.022, False: 0.030}),
    })


def expected_starters(depth: pd.DataFrame, db_plays: pd.DataFrame, week: int,
                      unavailable: set[str]) -> pd.Series:
    """Team -> expected starting QB for `week`.

    Depth-chart QB1 if available, else QB2; with no depth chart, whoever started the
    team's last game (if he's available).
    """
    out = {}
    d = depth[depth["week"] == week].sort_values("depth_rank")
    for team, g in d.groupby("team"):
        avail = g[~g["player_id"].isin(unavailable)]
        if not avail.empty:
            out[team] = avail["player_id"].iloc[0]
    starts = game_starters(db_plays)
    last = starts.sort_values("week").groupby("posteam").tail(1)
    for team, qb in zip(last["posteam"], last["qb"]):
        if team not in out and qb not in unavailable:
            out[team] = qb
    return pd.Series(out, name="starter_qb")


def team_qb_features(depth: pd.DataFrame, plays: pd.DataFrame, week: int,
                     unavailable: set[str]) -> pd.DataFrame:
    """Per team: starter's rating/experience, and change vs. the QBs of the last 3 games."""
    db_plays = dropbacks(plays)
    if db_plays.empty:
        return pd.DataFrame()
    r = ratings(db_plays)
    starters = expected_starters(depth, db_plays, week, unavailable)

    # rating of the QBs who threw the team's passes in its last 3 games
    team_weeks = db_plays[["posteam", "week"]].drop_duplicates()
    recent_weeks = team_weeks.sort_values("week").groupby("posteam").tail(3)
    recent = db_plays.merge(recent_weeks, on=["posteam", "week"])
    recent = recent.assign(rating=recent["qb"].map(r["qb_rating"]))
    recent_rating = recent.groupby("posteam")["rating"].mean()

    out = pd.DataFrame({"starter_qb": starters})
    out = out.join(r, on="starter_qb")
    # starter with no dropbacks yet (e.g. first career start): typical backup values
    backups = r[~r["qb_opening_starter"]]
    for col, fallback in [("qb_rating", FALLBACK_PRIOR[False]), ("qb_sack_rate", 0.085),
                          ("qb_int_rate", 0.030)]:
        out[col] = out[col].fillna(backups[col].median() if not backups.empty else fallback)
    out["qb_dropbacks"] = out["qb_dropbacks"].fillna(0)
    out["qb_is_backup"] = (~out["qb_opening_starter"].fillna(False).astype(bool)).astype(int)
    # 1.0 with no dropbacks, 0.5 at K dropbacks, ~0.2 for a full-season starter
    out["qb_inexperience"] = K / (out["qb_dropbacks"] + K)
    out["qb_change"] = out["qb_rating"] - recent_rating.reindex(out.index)
    # vs. the QBs behind the team's whole season (season averages were built with them)
    season = db_plays.assign(rating=db_plays["qb"].map(r["qb_rating"]))
    out["qb_change_szn"] = out["qb_rating"] - season.groupby("posteam")["rating"].mean()
    # starter's EPA when blitzed vs. not (from roles.qb_vs_blitz), 0 if unknown
    blitz = roles.qb_vs_blitz(plays)
    out["starter_blitz_diff"] = out["starter_qb"].map(blitz).fillna(0)
    return out[["starter_qb", "qb_rating", "qb_epa_raw", "qb_dropbacks", "qb_is_backup",
                "qb_inexperience", "qb_change", "qb_change_szn", "qb_sack_rate",
                "qb_int_rate", "starter_blitz_diff"]]
