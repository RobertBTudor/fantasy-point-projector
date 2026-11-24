"""SQLite access. The only module that knows how to connect to and write the database."""
import sqlite3

import pandas as pd

from fantasy_projector.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS plays (
    game_id TEXT, play_id INTEGER, season INTEGER, week INTEGER,
    posteam TEXT, defteam TEXT, qtr INTEGER, game_seconds_remaining REAL,
    down INTEGER, ydstogo INTEGER, yardline_100 INTEGER, play_type TEXT,
    passer_id TEXT, receiver_id TEXT, rusher_id TEXT,
    yards_gained REAL, air_yards REAL, yards_after_catch REAL,
    pass_location TEXT, run_location TEXT, run_gap TEXT,
    complete_pass INTEGER, touchdown INTEGER, interception INTEGER,
    sack INTEGER, qb_scramble INTEGER, fumble_lost INTEGER,
    shotgun INTEGER, no_huddle INTEGER, xpass REAL, pass_oe REAL,
    epa REAL, wp REAL,
    PRIMARY KEY (game_id, play_id)
);

CREATE TABLE IF NOT EXISTS player_games (
    player_id TEXT, player_name TEXT, position TEXT,
    season INTEGER, week INTEGER, game_id TEXT, team TEXT, opp TEXT,
    attempts INTEGER, completions INTEGER, pass_yards REAL, pass_tds INTEGER,
    pass_ints INTEGER, pass_air_yards REAL,
    carries INTEGER, rush_yards REAL, rush_tds INTEGER,
    targets INTEGER, receptions INTEGER, rec_yards REAL, rec_tds INTEGER,
    rec_air_yards REAL, target_share REAL, air_yards_share REAL, wopr REAL,
    two_pt INTEGER, fumbles_lost INTEGER, st_tds INTEGER,
    offense_snaps INTEGER, snap_pct REAL,
    fantasy_points_ppr REAL,
    PRIMARY KEY (player_id, season, week)
);

CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY, season INTEGER, week INTEGER, gameday TEXT,
    home_team TEXT, away_team TEXT, home_score INTEGER, away_score INTEGER,
    spread_line REAL, total_line REAL, home_implied REAL, away_implied REAL,
    roof TEXT, surface TEXT, temp REAL, wind REAL, div_game INTEGER
);

CREATE TABLE IF NOT EXISTS charting (
    game_id TEXT, play_id INTEGER, season INTEGER, week INTEGER,
    is_play_action INTEGER, is_screen_pass INTEGER, is_rpo INTEGER, is_motion INTEGER,
    is_contested_ball INTEGER, is_catchable_ball INTEGER,
    n_blitzers INTEGER, n_pass_rushers INTEGER, n_defense_box INTEGER,
    PRIMARY KEY (game_id, play_id)
);

CREATE TABLE IF NOT EXISTS ngs_receiving (
    player_id TEXT, season INTEGER, week INTEGER,
    avg_cushion REAL, avg_separation REAL, avg_intended_air_yards REAL, targets INTEGER,
    PRIMARY KEY (player_id, season, week)
);

CREATE TABLE IF NOT EXISTS injuries (
    player_id TEXT, season INTEGER, week INTEGER, team TEXT, position TEXT,
    report_status TEXT, practice_status TEXT, injury TEXT,
    PRIMARY KEY (player_id, season, week)
);

CREATE TABLE IF NOT EXISTS roster_status (
    player_id TEXT, season INTEGER, week INTEGER, team TEXT, status TEXT,
    PRIMARY KEY (player_id, season, week)
);

CREATE TABLE IF NOT EXISTS qb_depth (
    season INTEGER, week INTEGER, team TEXT, depth_rank INTEGER, player_id TEXT,
    PRIMARY KEY (season, week, team, depth_rank)
);

CREATE TABLE IF NOT EXISTS depth_chart (
    season INTEGER, week INTEGER, team TEXT, position TEXT, depth_rank INTEGER,
    player_id TEXT,
    PRIMARY KEY (season, week, player_id)
);

CREATE TABLE IF NOT EXISTS weather (
    game_id TEXT PRIMARY KEY, season INTEGER, week INTEGER,
    indoor INTEGER, temp REAL, wind REAL, precip REAL
);

CREATE INDEX IF NOT EXISTS idx_plays_week ON plays (season, week);
CREATE INDEX IF NOT EXISTS idx_pg_week ON player_games (season, week);
CREATE INDEX IF NOT EXISTS idx_games_week ON games (season, week);
"""


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def write_weeks(conn: sqlite3.Connection, table: str, df: pd.DataFrame,
                season: int, weeks: list[int]) -> int:
    """Replace the rows for (season, weeks) in `table` with `df`.

    Delete-then-insert makes reruns idempotent: loading a week twice never
    creates duplicates.
    """
    placeholders = ",".join("?" * len(weeks))
    with conn:
        conn.execute(
            f"DELETE FROM {table} WHERE season = ? AND week IN ({placeholders})",
            [season, *weeks],
        )
        df.to_sql(table, conn, if_exists="append", index=False)
    return len(df)


def read_sql(conn: sqlite3.Connection, query: str, params=None) -> pd.DataFrame:
    return pd.read_sql_query(query, conn, params=params)
