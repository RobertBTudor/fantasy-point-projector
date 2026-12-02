"""Manual notes (notes.yaml): adjust a player's projection and range by hand.

Applied only for display (lineup, rankings, menu), never inside the model, so model
accuracy stays measurable on its own and notes can be scored against it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fantasy_projector.config import ROOT
from fantasy_projector.players import _norm

DEFAULT_PATH = ROOT / "notes.yaml"


def load(path: str | Path = DEFAULT_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get("notes") or []


def game_corrections(pg: pd.DataFrame, path: str | Path = DEFAULT_PATH
                     ) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """(injured, not_injured) sets of (player_id, week) from notes.yaml's fact
    corrections, matched against player names in `pg`."""
    path = Path(path)
    if not path.exists():
        return set(), set()
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    out = []
    for key in ("injured_games", "not_injured_games"):
        found = set()
        for item in cfg.get(key) or []:
            hit = pg[(pg["week"] == item["week"])
                     & pg["player_name"].map(lambda n: _matches(item["player"], n))]
            found |= set(zip(hit["player_id"], hit["week"]))
        out.append(found)
    return out[0], out[1]


def _matches(note_player: str, player_name: str) -> bool:
    """Every word of the note's name appears in the player's name ("Deebo Samuel"
    matches "Deebo Samuel Sr."), ignoring case and punctuation."""
    words = [_norm(w) for w in note_player.split() if _norm(w)]
    name = _norm(player_name)
    return bool(words) and all(w in name for w in words)


def _active(note: dict, week: int) -> bool:
    return note.get("start", 1) <= week <= note.get("end", 99)


def apply(df: pd.DataFrame, week: int, notes: list[dict] | None = None) -> pd.DataFrame:
    """Add model_projection / note columns and apply active notes to projection,
    floor and ceiling (if present)."""
    notes = load() if notes is None else notes
    df = df.copy()
    df["model_projection"] = df["projection"]
    df["note"] = ""
    for n in notes:
        if not _active(n, week):
            continue
        hit = df["player_name"].map(lambda name: _matches(n["player"], name))
        if not hit.any():
            continue
        proj = df.loc[hit, "projection"]
        adj = n.get("adjust", 0)
        if isinstance(adj, str) and adj.strip().endswith("%"):
            new = proj * (1 + float(adj.strip().rstrip("%")) / 100)
        else:
            new = proj + float(adj)
        new = new.where(proj > 0, 0.0).clip(lower=0)  # a player who isn't playing stays 0
        widen = float(n.get("widen", 1.0))
        if "floor" in df and "ceiling" in df:
            down = (proj - df.loc[hit, "floor"]) * widen
            up = (df.loc[hit, "ceiling"] - proj) * widen
            df.loc[hit, "floor"] = np.clip(new - down, 0, None).round(1)
            df.loc[hit, "ceiling"] = (new + up).round(1)
            df.loc[hit & (new <= 0), ["floor", "ceiling"]] = 0.0
        df.loc[hit, "projection"] = new.round(1)
        df.loc[hit, "note"] = n.get("note", "manual note")
    return df
