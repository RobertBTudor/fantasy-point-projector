"""Print projections for a week, ranked by position.

Usage: python scripts/project_week.py --week 12
       python scripts/project_week.py --week 12 --position WR --top 40
       python scripts/project_week.py --week 12 --model baseline
       python scripts/project_week.py --week 12 --out projections_w12.csv
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db
from fantasy_projector import notes as manual_notes
from fantasy_projector.config import POSITIONS, SEASON
from fantasy_projector.models import baseline
from fantasy_projector.models.matchup import MatchupModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--model", choices=["matchup", "baseline"], default="matchup")
    parser.add_argument("--games", type=int, default=3,
                        help="baseline only: recent games played to average")
    parser.add_argument("--position", choices=POSITIONS, help="show one position only")
    parser.add_argument("--top", type=int, default=20, help="rows to show per position")
    parser.add_argument("--out", help="also save all projections to this CSV file")
    parser.add_argument("--all", action="store_true",
                        help="include deep backups (by default only role 1-3 are shown)")
    args = parser.parse_args()

    conn = db.get_conn()
    try:
        if args.model == "matchup":
            print("Building features...")
            proj = MatchupModel(conn, args.season).project_with_range(args.week)
            proj = manual_notes.apply(proj, args.week)  # your notes.yaml adjustments
            if not args.all:
                proj = proj[proj["role_rank"] <= 3]
            proj = proj.rename(columns={"points_l3": "last3_avg", "spread_team": "spread"})
            proj["last3_avg"] = proj["last3_avg"].round(1)
            proj["role"] = proj["position"] + proj["role_rank"].astype(int).astype(str)
            proj["note"] = proj["note"].str.slice(0, 40)
            show = ["player_name", "team", "role", "opp", "spread", "last3_avg", "floor",
                    "projection", "ceiling", "note"]
            note = "matchup model"
        else:
            proj = baseline.project(conn, args.week, args.season, args.games)
            show = ["player_name", "team", "games", "projection"]
            note = f"avg of last {args.games} games played"
    finally:
        conn.close()

    if proj.empty:
        print(f"No projections for week {args.week}. Check the data is loaded and the "
              f"week has a schedule (and, for the matchup model, at least 2 earlier weeks).")
        return

    if args.out:
        proj.to_csv(args.out, index=False)
        print(f"Saved {len(proj)} projections to {args.out}\n")

    for pos in [args.position] if args.position else POSITIONS:
        rows = proj[proj["position"] == pos].head(args.top)
        print(f"== {pos} (week {args.week}, {note}) ==")
        print(rows[show].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
