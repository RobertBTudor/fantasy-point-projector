"""Fetch raw tables from nflverse via nflreadpy.

Each function downloads, keeps only the columns we need, renames them to the
database schema, and returns a pandas DataFrame. Polars stays inside this file.

Note: participation data (man/zone coverage) is not published for 2026, so it
is not ingested. FTN charting (play action, screens, blitzes) and Next Gen Stats
(cushion, separation) are used as proxies.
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


def fetch_charting(season: int, weeks: list[int] | None = None) -> pd.DataFrame:
    """FTN charting per play: play action, screens, RPOs, motion, blitzers, box count."""
    flags = ["is_play_action", "is_screen_pass", "is_rpo", "is_motion",
             "is_contested_ball", "is_catchable_ball"]
    df = _filter_weeks(nfl.load_ftn_charting([season]), weeks)
    return (
        df.select(
            pl.col("nflverse_game_id").alias("game_id"),
            pl.col("nflverse_play_id").alias("play_id"),
            "season", "week",
            *[pl.col(c).cast(pl.Int64) for c in flags],
            "n_blitzers", "n_pass_rushers", "n_defense_box",
        )
        .drop_nulls(subset=["game_id", "play_id"])
        .unique(subset=["game_id", "play_id"])
        .to_pandas()
    )


def fetch_ngs_receiving(season: int, weeks: list[int] | None = None) -> pd.DataFrame:
    """Next Gen Stats per receiver-week: cushion and separation (coverage proxies).

    Week 0 is NGS's season total, so it is dropped.
    """
    df = _filter_weeks(nfl.load_nextgen_stats([season], stat_type="receiving"), weeks)
    return (
        df.filter((pl.col("season_type") == "REG") & (pl.col("week") > 0))
        .select(
            pl.col("player_gsis_id").alias("player_id"), "season", "week",
            "avg_cushion", "avg_separation", "avg_intended_air_yards", "targets",
        )
        .drop_nulls(subset="player_id")
        .unique(subset=["player_id", "week"])
        .to_pandas()
    )


def fetch_injuries(season: int) -> pd.DataFrame:
    """Weekly injury reports: game status (Out/Doubtful/Questionable) and practice status.

    Reports come out before each week's games, so using week W's report for week W
    is not leakage.
    """
    practice = (pl.when(pl.col("practice_status").str.starts_with("Did Not")).then(pl.lit("DNP"))
                .when(pl.col("practice_status").str.starts_with("Limited")).then(pl.lit("Limited"))
                .when(pl.col("practice_status").str.starts_with("Full")).then(pl.lit("Full"))
                .otherwise(None))
    return (
        nfl.load_injuries([season])
        .filter(pl.col("game_type") == "REG")
        .select(
            pl.col("gsis_id").alias("player_id"), "season", "week", "team", "position",
            "report_status", practice.alias("practice_status"),
            pl.col("report_primary_injury").alias("injury"),
        )
        .drop_nulls(subset="player_id")
        .unique(subset=["player_id", "week"], keep="last")
        .to_pandas()
    )


def fetch_roster_status(season: int) -> pd.DataFrame:
    """Weekly roster status per player (ACT, RES = injured reserve, INA = inactive, ...).

    Also gives each player's current team, which catches trades.
    """
    return (
        nfl.load_rosters_weekly([season])
        .filter(pl.col("game_type") == "REG")
        .select(pl.col("gsis_id").alias("player_id"), "season", "week", "team", "status")
        .drop_nulls(subset="player_id")
        .unique(subset=["player_id", "week"], keep="last")
        .to_pandas()
    )


def fetch_depth_chart(season: int) -> pd.DataFrame:
    """Depth rank for every QB/RB/WR/TE, as of the last snapshot before each kickoff.

    Ranks are per position within a team (WR1, WR2, WR3 across the three WR slots).
    Depth charts are published daily, so this catches announced role changes
    (benchings, injuries) before they show up in game stats.
    """
    return _depth_before_kickoff(season, ["QB", "RB", "WR", "TE"], max_rank=6)


def fetch_qb_depth(season: int) -> pd.DataFrame:
    """QB1/QB2 per team-week (used to pick the expected starting QB)."""
    d = _depth_before_kickoff(season, ["QB"], max_rank=2)
    return d.drop(columns="position")


def _depth_before_kickoff(season: int, positions: list[str], max_rank: int) -> pd.DataFrame:
    sched = (nfl.load_schedules([season]).filter(pl.col("game_type") == "REG")
             .select("week", "gameday", "gametime", "home_team", "away_team").to_pandas())
    kickoff = pd.to_datetime(sched["gameday"] + " " + sched["gametime"].fillna("13:00"))
    sched["kickoff_utc"] = kickoff.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    games = pd.concat([sched.rename(columns={"home_team": "team"}),
                       sched.rename(columns={"away_team": "team"})])[["week", "team", "kickoff_utc"]]

    depth = (nfl.load_depth_charts([season])
             .filter(pl.col("pos_abb").is_in(positions) & (pl.col("pos_rank") <= max_rank))
             .select("dt", "team", pl.col("gsis_id").alias("player_id"),
                     pl.col("pos_abb").alias("position"), pl.col("pos_rank").alias("depth_rank"))
             .drop_nulls(subset="player_id").to_pandas())
    depth["dt"] = pd.to_datetime(depth["dt"], utc=True)

    out = []
    for (team, kickoff), g in games.groupby(["team", "kickoff_utc"]):
        before = depth[(depth["team"] == team) & (depth["dt"] < kickoff)]
        if before.empty:
            continue
        snap = before[before["dt"] == before["dt"].max()]
        # a player listed in two slots keeps his best rank; one player per rank
        snap = (snap.sort_values("depth_rank").drop_duplicates("player_id")
                .drop_duplicates(["position", "depth_rank"]))
        out.append(snap.assign(season=season, week=g["week"].iloc[0]))
    cols = ["season", "week", "team", "position", "depth_rank", "player_id"]
    return pd.concat(out)[cols] if out else pd.DataFrame(columns=cols)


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
