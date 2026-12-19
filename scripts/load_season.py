"""Backfill the whole season into SQLite.

Usage: python scripts/load_season.py
"""
import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db
from fantasy_projector.config import PRIOR_SEASONS, SEASON
from fantasy_projector.ingest import nflverse
from fantasy_projector.ingest.refresh import refresh_context


def load_prior_seasons(conn, force: bool = False) -> None:
    """Player stat lines for config.prior_seasons (history features). Loaded once:
    past seasons don't change, so a season already in the database is skipped."""
    for season in PRIOR_SEASONS:
        have = db.read_sql(conn, "SELECT COUNT(*) AS n FROM player_games WHERE season = ?",
                           [season])["n"].iloc[0]
        if have and not force:
            print(f"player_games {season}: already loaded ({have} rows)")
            continue
        pg = nflverse.fetch_player_games(season)
        weeks = sorted(pg["week"].unique().tolist())
        print(f"player_games {season}: {db.write_weeks(conn, 'player_games', pg, season, weeks)} rows")


def main() -> None:
    conn = db.get_conn()
    db.create_schema(conn)

    games = nflverse.fetch_games(SEASON)
    db.write_weeks(conn, "games", games, SEASON, sorted(games["week"].unique().tolist()))
    print(f"games:        {len(games):>6} rows")

    plays = nflverse.fetch_plays(SEASON)
    weeks = sorted(plays["week"].unique().tolist())
    print(f"plays:        {db.write_weeks(conn, 'plays', plays, SEASON, weeks):>6} rows (weeks {weeks[0]}-{weeks[-1]})")

    pg = nflverse.fetch_player_games(SEASON)
    print(f"player_games: {db.write_weeks(conn, 'player_games', pg, SEASON, weeks):>6} rows")

    ch = nflverse.fetch_charting(SEASON)
    print(f"charting:     {db.write_weeks(conn, 'charting', ch, SEASON, weeks):>6} rows")

    ngs = nflverse.fetch_ngs_receiving(SEASON)
    print(f"ngs_receiving:{db.write_weeks(conn, 'ngs_receiving', ngs, SEASON, weeks):>6} rows")

    for table, n in refresh_context(conn, SEASON).items():
        print(f"{table + ':':14s}{n:>6} rows")

    load_prior_seasons(conn)

    conn.close()


if __name__ == "__main__":
    main()
