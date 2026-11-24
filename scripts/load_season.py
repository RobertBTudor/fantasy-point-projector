"""Backfill the whole season into SQLite.

Usage: python scripts/load_season.py
"""
from fantasy_projector import db
from fantasy_projector.config import SEASON
from fantasy_projector.ingest import nflverse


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

    conn.close()


if __name__ == "__main__":
    main()
