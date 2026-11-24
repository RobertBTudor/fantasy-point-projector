"""Print baseline projections for a week, ranked by position.

Usage: python scripts/project_week.py --week 13
       python scripts/project_week.py --week 13 --position WR --top 40
       python scripts/project_week.py --week 13 --out projections_w13.csv
"""
import argparse

from fantasy_projector import db
from fantasy_projector.config import POSITIONS, SEASON
from fantasy_projector.models import baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--games", type=int, default=3, help="recent games played to average")
    parser.add_argument("--position", choices=POSITIONS, help="show one position only")
    parser.add_argument("--top", type=int, default=20, help="rows to show per position")
    parser.add_argument("--out", help="also save all projections to this CSV file")
    args = parser.parse_args()

    conn = db.get_conn()
    try:
        proj = baseline.project(conn, args.week, args.season, args.games)
    finally:
        conn.close()

    if proj.empty:
        print(f"No games before week {args.week} in the database. Run scripts/load_season.py first.")
        return

    if args.out:
        proj.to_csv(args.out, index=False)
        print(f"Saved {len(proj)} projections to {args.out}\n")

    for pos in [args.position] if args.position else POSITIONS:
        rows = proj[proj["position"] == pos].head(args.top)
        print(f"== {pos} (week {args.week}, avg of last {args.games} games played) ==")
        print(rows[["player_name", "team", "games", "projection"]].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
