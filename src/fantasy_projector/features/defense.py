"""How each defense performs, overall and against specific play types.

All values are deltas from the league average (positive = defense gives up
more = good matchup for the offense), shrunk toward 0 when a defense has faced
few plays of that type so one big play doesn't define a defense.
"""
import pandas as pd

from fantasy_projector.features.roles import PASS_LABELS, RUN_LABELS


def _shrunk_delta(values: pd.DataFrame, group: str, label: str | None, col: str,
                  k: float) -> pd.Series:
    """(sum - n * league_mean) / (n + k), per group (and label, if given)."""
    keys = [group] if label is None else [group, label]
    d = values.dropna(subset=keys + [col])
    league = d[col].mean() if label is None else d.groupby(label)[col].transform("mean")
    d = d.assign(_dev=d[col] - league)
    agg = d.groupby(keys)["_dev"].agg(["sum", "count"])
    return agg["sum"] / (agg["count"] + k)


def play_type_deltas(plays: pd.DataFrame, k: float = 40) -> pd.DataFrame:
    """EPA per play allowed vs. league, by pass depth/direction/type and run direction/gap."""
    parts = []
    for label, buckets in {**PASS_LABELS, **RUN_LABELS}.items():
        delta = _shrunk_delta(plays, "defteam", label, "epa", k).unstack()
        parts.append(delta.reindex(columns=buckets).add_prefix(f"def_{label}_"))
    is_pass = plays["play_type"] == "pass"
    parts.append(_shrunk_delta(plays[is_pass], "defteam", None, "epa", k)
                 .rename("def_pass_epa"))
    parts.append(_shrunk_delta(plays[~is_pass], "defteam", None, "epa", k)
                 .rename("def_run_epa"))
    parts.append(_shrunk_delta(plays, "defteam", None, "blitzed", k)
                 .rename("def_blitz_rate"))
    return pd.concat(parts, axis=1).fillna(0)


def pressure(plays: pd.DataFrame, k: float = 100) -> pd.DataFrame:
    """Sack rate and interception rate a defense forces per dropback, vs. league."""
    dropbacks = plays[plays["play_type"] == "pass"].assign(
        sack=plays["sack"].fillna(0), interception=plays["interception"].fillna(0))
    return pd.DataFrame({
        "def_sack_rate": _shrunk_delta(dropbacks, "defteam", None, "sack", k),
        "def_int_rate": _shrunk_delta(dropbacks, "defteam", None, "interception", k),
    })


def vs_position(residuals: pd.DataFrame, k: float = 10) -> pd.Series:
    """Fantasy points allowed above what players usually score, by (defense, position).

    `residuals` has opp, position and resid (actual points - player's recent average),
    so a defense isn't penalized just for facing good players.
    """
    d = residuals.dropna(subset=["resid"])
    agg = d.groupby(["opp", "position"])["resid"].agg(["sum", "count"])
    return (agg["sum"] / (agg["count"] + k)).rename("def_vs_pos")


def coverage(ngs: pd.DataFrame, k: float = 5) -> pd.DataFrame:
    """Coverage-style proxy from Next Gen Stats, by defense.

    def_cushion: how far off defenders play at the snap vs. league (high = off/zone).
    def_separation: separation receivers get at the catch point vs. league (high = beatable).
    """
    return pd.DataFrame({
        "def_cushion": _shrunk_delta(ngs, "opp", None, "avg_cushion", k),
        "def_separation": _shrunk_delta(ngs, "opp", None, "avg_separation", k),
    })


def player_separation(ngs: pd.DataFrame, k: float = 3) -> pd.Series:
    """A receiver's typical separation vs. league, by player_id."""
    return _shrunk_delta(ngs, "player_id", None, "avg_separation", k).rename("player_separation")
