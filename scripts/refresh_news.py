"""Refresh injuries, roster status and the weather forecast without reloading stats.

Run this before setting lineups (injury reports finalize Friday; inactives come
~90 minutes before kickoff), then rerun project_week.py.

Usage: python scripts/refresh_news.py
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db
from fantasy_projector.config import SEASON
from fantasy_projector.ingest.refresh import refresh_context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=SEASON)
    args = parser.parse_args()

    conn = db.get_conn()
    try:
        db.create_schema(conn)
        for table, n in refresh_context(conn, args.season).items():
            print(f"{table}: {n} rows")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
