"""Look up individual players: name search, game logs, and weeks missed."""
import re
import sqlite3
import unicodedata

import pandas as pd

from fantasy_projector import db
from fantasy_projector.config import SEASON
from fantasy_projector.scoring import fantasy_points


def _norm(text: str) -> str:
    """Lowercase, strip accents and punctuation: "Ja'Marr" -> "jamarr", "C.J." -> "cj"."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def search(conn: sqlite3.Connection, query: str, season: int = SEASON) -> pd.DataFrame:
    """Players whose name contains every word of `query`, with their latest team."""
    words = [_norm(w) for w in query.split() if _norm(w)]
    if not words:
        return pd.DataFrame(columns=["player_id", "player_name", "position", "team"])

    players = (
        db.read_sql(conn, "SELECT player_id, player_name, position, team, week "
                          "FROM player_games WHERE season = ?", [season])
        .sort_values("week")
        .groupby("player_id").last()
        .reset_index()
    )
    names = players["player_name"].map(_norm)
    mask = pd.Series(True, index=players.index)
    for w in words:
        mask &= names.str.contains(w, regex=False)
    return (players[mask][["player_id", "player_name", "position", "team"]]
            .sort_values(["position", "player_name"])
            .reset_index(drop=True))


def game_log(conn: sqlite3.Connection, player_id: str, season: int = SEASON) -> pd.DataFrame:
    """Every game the player played this season, with fantasy points, oldest first."""
    log = db.read_sql(
        conn, "SELECT * FROM player_games WHERE player_id = ? AND season = ? ORDER BY week",
        [player_id, season],
    )
    log["points"] = fantasy_points(log).round(1)
    return log


def unavailable_reason(conn: sqlite3.Connection, player_id: str, season: int,
                       week: int) -> str | None:
    """Why a player has no projection: injury report or roster status for the week."""
    inj = db.read_sql(conn, "SELECT report_status, injury FROM injuries "
                            "WHERE player_id = ? AND season = ? AND week = ?",
                      [player_id, season, week])
    if not inj.empty and inj.iloc[0].report_status == "Out":
        return f"ruled OUT ({inj.iloc[0].injury or 'injury'})"
    ros = db.read_sql(conn, "SELECT status FROM roster_status "
                            "WHERE player_id = ? AND season = ? AND week = ?",
                      [player_id, season, week])
    labels = {"RES": "on injured reserve", "INA": "inactive", "CUT": "released",
              "DEV": "on the practice squad", "RET": "retired"}
    if not ros.empty and ros.iloc[0].status in labels:
        return labels[ros.iloc[0].status]
    return None


def missed_weeks(conn: sqlite3.Connection, log: pd.DataFrame,
                 season: int = SEASON) -> dict[int, str]:
    """Weeks (up to the latest loaded week) the player didn't play: 'bye' or 'did not play'."""
    last = db.read_sql(conn, "SELECT MAX(week) AS w FROM player_games WHERE season = ?",
                       [season])["w"].iloc[0]
    if last is None or log.empty:
        return {}
    games = db.read_sql(conn, "SELECT week, home_team, away_team FROM games WHERE season = ?",
                        [season])
    played = set(log["week"])
    out = {}
    for week in range(1, int(last) + 1):
        if week in played:
            continue
        # check the team the player was on around that week
        team = log.loc[(log["week"] - week).abs().idxmin(), "team"]
        wk = games[games["week"] == week]
        has_game = ((wk["home_team"] == team) | (wk["away_team"] == team)).any()
        out[week] = "did not play" if has_game or games.empty else "bye"
    return out
