"""Load (or reload) a single week, and refresh the schedule/lines.

Usage: python scripts/update_week.py --week 12
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db
from fantasy_projector.config import SEASON
from fantasy_projector.ingest import nflverse
from fantasy_projector.ingest.refresh import refresh_context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--season", type=int, default=SEASON)
    args = parser.parse_args()
    weeks = [args.week]

    conn = db.get_conn()
    try:
        db.create_schema(conn)

        games = nflverse.fetch_games(args.season)
        db.write_weeks(conn, "games", games, args.season, sorted(games["week"].unique().tolist()))

        plays = nflverse.fetch_plays(args.season, weeks)
        pg = nflverse.fetch_player_games(args.season, weeks)
        if plays.empty:
            print(f"No plays found for week {args.week} yet; nflverse may not have published it.")
            return

        n_plays = db.write_weeks(conn, "plays", plays, args.season, weeks)
        n_pg = db.write_weeks(conn, "player_games", pg, args.season, weeks)
        n_ch = db.write_weeks(conn, "charting", nflverse.fetch_charting(args.season, weeks),
                              args.season, weeks)
        n_ngs = db.write_weeks(conn, "ngs_receiving",
                               nflverse.fetch_ngs_receiving(args.season, weeks),
                               args.season, weeks)
        print(f"Week {args.week}: {n_plays} plays, {n_pg} player games, {n_ch} charted plays, "
              f"{n_ngs} NGS receivers; schedule refreshed.")
        if n_ch == 0:
            print("  (FTN charting not published for this week yet; rerun later.)")
        counts = refresh_context(conn, args.season)
        print("Injuries, rosters, weather refreshed: "
              + ", ".join(f"{t} {n}" for t, n in counts.items()))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
