"""Fetch raw tables from nflverse via nflreadpy.

Each function downloads, keeps only the columns we need, renames them to the
database schema, and returns a pandas DataFrame. Polars stays inside this file.

Note: participation data (man/zone coverage) is not published for 2026, so it
is not ingested.
"""
import nflreadpy as nfl
import polars as pl
import pandas as pd

from fantasy_projector.config import POSITIONS

PLAY_COLUMNS = {
    "game_id": "game_id", "play_id": "play_id", "season": "season", "week": "week",
    "posteam": "posteam", "defteam": "defteam", "qtr": "qtr",
    "game_seconds_remaining": "game_seconds_remaining",
    "down": "down", "ydstogo": "ydstogo", "yardline_100": "yardline_100",
    "play_type": "play_type",
    "passer_player_id": "passer_id", "receiver_player_id": "receiver_id",
    "rusher_player_id": "rusher_id",
    "yards_gained": "yards_gained", "air_yards": "air_yards",
    "yards_after_catch": "yards_after_catch",
    "pass_location": "pass_location", "run_location": "run_location", "run_gap": "run_gap",
    "complete_pass": "complete_pass", "touchdown": "touchdown",
    "interception": "interception", "sack": "sack", "qb_scramble": "qb_scramble",
    "fumble_lost": "fumble_lost", "shotgun": "shotgun", "no_huddle": "no_huddle",
    "xpass": "xpass", "pass_oe": "pass_oe", "epa": "epa", "wp": "wp",
}


def _filter_weeks(df: pl.DataFrame, weeks: list[int] | None) -> pl.DataFrame:
    return df if weeks is None else df.filter(pl.col("week").is_in(weeks))


def fetch_plays(season: int, weeks: list[int] | None = None) -> pd.DataFrame:
    """Regular-season pass and run plays (no kneels, spikes, or 2-pt tries)."""
    df = _filter_weeks(nfl.load_pbp([season]), weeks)
    df = df.filter(
        (pl.col("season_type") == "REG")
        & pl.col("play_type").is_in(["pass", "run"])
        & (pl.col("qb_kneel") == 0)
        & (pl.col("qb_spike") == 0)
        & (pl.col("two_point_attempt") == 0)
    )
    return df.select(list(PLAY_COLUMNS)).rename(PLAY_COLUMNS).to_pandas()


def _snap_counts(season: int, weeks: list[int] | None) -> pl.DataFrame:
    """Offensive snaps keyed by gsis player_id (snap data uses PFR ids)."""
    snaps = _filter_weeks(nfl.load_snap_counts([season]), weeks)
    id_map = (
        nfl.load_ff_playerids()
        .select(["pfr_id", "gsis_id"])
        .drop_nulls()
        .unique(subset="pfr_id")
    )
    return (
        snaps.join(id_map, left_on="pfr_player_id", right_on="pfr_id", how="inner")
        .select(
            pl.col("gsis_id").alias("player_id"), "week",
            pl.col("offense_snaps").cast(pl.Int64),
            pl.col("offense_pct").alias("snap_pct"),
        )
        .unique(subset=["player_id", "week"])
    )


def fetch_player_games(season: int, weeks: list[int] | None = None) -> pd.DataFrame:
    """One row per QB/RB/WR/TE per regular-season game, with snap share."""
    ps = _filter_weeks(nfl.load_player_stats([season]), weeks).filter(
        (pl.col("season_type") == "REG") & pl.col("position").is_in(POSITIONS)
    )
    df = ps.select(
        "player_id",
        pl.col("player_display_name").alias("player_name"),
        "position", "season", "week", "game_id", "team",
        pl.col("opponent_team").alias("opp"),
        "attempts", "completions",
        pl.col("passing_yards").alias("pass_yards"),
        pl.col("passing_tds").alias("pass_tds"),
        pl.col("passing_interceptions").alias("pass_ints"),
        pl.col("passing_air_yards").alias("pass_air_yards"),
        "carries",
        pl.col("rushing_yards").alias("rush_yards"),
        pl.col("rushing_tds").alias("rush_tds"),
        "targets", "receptions",
        pl.col("receiving_yards").alias("rec_yards"),
        pl.col("receiving_tds").alias("rec_tds"),
        pl.col("receiving_air_yards").alias("rec_air_yards"),
        "target_share", "air_yards_share", "wopr",
        (pl.col("passing_2pt_conversions") + pl.col("rushing_2pt_conversions")
         + pl.col("receiving_2pt_conversions")).alias("two_pt"),
        (pl.col("sack_fumbles_lost") + pl.col("rushing_fumbles_lost")
         + pl.col("receiving_fumbles_lost")).alias("fumbles_lost"),
        pl.col("special_teams_tds").alias("st_tds"),
        "fantasy_points_ppr",
    )
    df = df.join(_snap_counts(season, weeks), on=["player_id", "week"], how="left")
    return df.to_pandas()


def fetch_games(season: int) -> pd.DataFrame:
    """Regular-season schedule with Vegas lines and implied team totals.

    nflverse spread_line is the expected home margin (positive = home favored),
    so home_implied = total/2 + spread/2.
    """
    df = nfl.load_schedules([season]).filter(pl.col("game_type") == "REG")
    df = df.with_columns(
        (pl.col("total_line") / 2 + pl.col("spread_line") / 2).alias("home_implied"),
        (pl.col("total_line") / 2 - pl.col("spread_line") / 2).alias("away_implied"),
    )
    return df.select(
        "game_id", "season", "week", "gameday", "home_team", "away_team",
        "home_score", "away_score", "spread_line", "total_line",
        "home_implied", "away_implied", "roof", "surface", "temp", "wind", "div_game",
    ).to_pandas()
