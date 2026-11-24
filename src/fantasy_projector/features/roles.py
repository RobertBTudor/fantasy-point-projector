"""How each player is used: where they get targeted and where they run.

Route data isn't public, so target depth and direction stand in for a player's
route tree (a deep threat vs. a slot/underneath receiver vs. a screen RB).
"""
import numpy as np
import pandas as pd

DEPTH = ["behind", "short", "deep"]            # air yards < 0, 0-14, 15+
DIRECTION = ["left", "middle", "right"]
PASS_TYPE = ["screen", "play_action", "standard"]
RUN_GAP = ["inside", "outside"]                # guard/tackle/middle vs. end

# label column -> (bucket values, short name used in feature columns)
PASS_LABELS = {"depth": DEPTH, "pass_dir": DIRECTION, "pass_type": PASS_TYPE}
RUN_LABELS = {"run_dir": DIRECTION, "run_gap_type": RUN_GAP}


def label_plays(plays: pd.DataFrame) -> pd.DataFrame:
    """Add bucket labels to plays (merged with charting). Unknown values stay NaN."""
    p = plays.copy()
    is_pass = p["play_type"] == "pass"
    is_run = (p["play_type"] == "run") & (p["qb_scramble"] != 1)
    targeted = is_pass & p["receiver_id"].notna()

    air = p["air_yards"]
    p["depth"] = np.select([air < 0, air < 15, air >= 15], DEPTH, default=None)
    p["depth"] = p["depth"].where(targeted & air.notna())
    p["pass_dir"] = p["pass_location"].where(targeted)

    pass_type = np.select([p["is_screen_pass"] == 1, p["is_play_action"] == 1],
                          ["screen", "play_action"], default="standard")
    p["pass_type"] = pd.Series(pass_type, index=p.index).where(
        targeted & p["is_screen_pass"].notna())

    p["run_dir"] = p["run_location"].where(is_run)
    gap = np.where(p["run_gap"] == "end", "outside", "inside")
    p["run_gap_type"] = pd.Series(gap, index=p.index).where(
        is_run & (p["run_gap"].notna() | (p["run_location"] == "middle")))

    p["blitzed"] = (p["n_blitzers"] > 0).astype(float).where(is_pass & p["n_blitzers"].notna())
    return p


def _shares(plays: pd.DataFrame, id_col: str, label: str, buckets: list[str],
            prefix: str) -> pd.DataFrame:
    d = plays.dropna(subset=[id_col, label])
    shares = pd.crosstab(d[id_col], d[label], normalize="index")
    return shares.reindex(columns=buckets, fill_value=0).add_prefix(prefix)


def pass_profile(plays: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Share of a player's targets (or a QB's throws) in each bucket, plus aDOT."""
    parts = [_shares(plays, id_col, label, buckets, f"tgt_{label}_")
             for label, buckets in PASS_LABELS.items()]
    targeted = plays.dropna(subset=[id_col, "depth"])
    parts.append(targeted.groupby(id_col)["air_yards"].mean().rename("adot"))
    return pd.concat(parts, axis=1)


def run_profile(plays: pd.DataFrame) -> pd.DataFrame:
    """Share of a player's designed runs by direction and inside/outside."""
    return pd.concat([_shares(plays, "rusher_id", label, buckets, f"run_{label}_")
                      for label, buckets in RUN_LABELS.items()], axis=1)


def qb_vs_blitz(plays: pd.DataFrame, k: float = 40) -> pd.Series:
    """QB EPA per dropback when blitzed minus when not, shrunk toward 0."""
    d = plays.dropna(subset=["passer_id", "blitzed", "epa"])
    g = d.groupby(["passer_id", "blitzed"])["epa"].agg(["mean", "count"]).unstack()
    if ("mean", 1.0) not in g or ("mean", 0.0) not in g:  # no charting data yet
        return pd.Series(dtype=float, name="qb_blitz_epa_diff")
    n_blitz = g[("count", 1.0)].fillna(0)
    diff = g[("mean", 1.0)] - g[("mean", 0.0)]
    return (diff * n_blitz / (n_blitz + k)).rename("qb_blitz_epa_diff")
