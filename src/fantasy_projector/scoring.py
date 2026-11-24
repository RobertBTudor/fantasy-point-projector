"""Fantasy points from a player_games stat line, using league scoring from config."""
import pandas as pd

from fantasy_projector.config import SCORING


def fantasy_points(df: pd.DataFrame, scoring: dict[str, float] = SCORING) -> pd.Series:
    s = scoring
    cols = df.fillna(0)
    return (
        cols["pass_yards"] * s["pass_yd"]
        + cols["pass_tds"] * s["pass_td"]
        + cols["pass_ints"] * s["pass_int"]
        + cols["rush_yards"] * s["rush_yd"]
        + cols["rush_tds"] * s["rush_td"]
        + cols["receptions"] * s["rec"]
        + cols["rec_yards"] * s["rec_yd"]
        + cols["rec_tds"] * s["rec_td"]
        + cols["two_pt"] * s["two_pt"]
        + cols["fumbles_lost"] * s["fumble_lost"]
        + cols["st_tds"] * s["st_td"]
    )
