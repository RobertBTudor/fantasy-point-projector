"""Score the baseline with walk-forward evaluation over the loaded season.

Usage: python scripts/evaluate_baseline.py
       python scripts/evaluate_baseline.py --games 1 3 5 --min-proj 5
"""
import argparse
from functools import partial

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db
from fantasy_projector.config import MIN_TRAIN_WEEK, SEASON
from fantasy_projector.models import baseline, evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--start", type=int, default=MIN_TRAIN_WEEK, help="first week to score")
    parser.add_argument("--games", type=int, nargs="+", default=[3],
                        help="baseline window(s) to compare, e.g. --games 1 3 5")
    parser.add_argument("--min-proj", type=float, default=0.0,
                        help="only score players projected at least this many points")
    parser.add_argument("--by-week", action="store_true", help="also show MAE for each week")
    args = parser.parse_args()

    conn = db.get_conn()
    try:
        last = db.read_sql(conn, "SELECT MAX(week) AS w FROM player_games WHERE season = ?",
                           [args.season])["w"].iloc[0]
        if last is None:
            print("No data loaded. Run scripts/load_season.py first.")
            return
        weeks = list(range(args.start, int(last) + 1))

        for n in args.games:
            results = evaluate.walk_forward(
                conn, partial(baseline.project, n_games=n), args.season, weeks)
            results = results[results["projection"] >= args.min_proj]

            print(f"== Baseline: avg of last {n} games played | weeks {weeks[0]}-{weeks[-1]}"
                  f"{f' | projected >= {args.min_proj:g}' if args.min_proj else ''} ==")
            print(evaluate.summarize(results).to_string())
            if args.by_week:
                print()
                print(evaluate.summarize(results, by="week")[["n", "mae", "bias"]].to_string())
            print()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
