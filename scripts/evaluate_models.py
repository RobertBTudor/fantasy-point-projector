"""Compare the matchup model against the baseline, walk-forward, on the same player-weeks.

Scored on the players that matter: role 1-2 at each position (team's top two by usage,
e.g. RB1/RB2, WR1/WR2), with role 3 shown separately. Deeper backups are ignored.

Usage: python scripts/evaluate_models.py
       python scripts/evaluate_models.py --start 5 --importance
       python scripts/evaluate_models.py --groups   (should optional feature groups be added?)
"""
import argparse
from functools import partial

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db
from fantasy_projector.config import SEASON
from fantasy_projector.models import baseline, evaluate
from fantasy_projector.models.matchup import FEATURES, OPTIONAL_GROUPS, MatchupModel


def compare_groups(conn, frame: pd.DataFrame, season: int, weeks: list[int]) -> None:
    """Add each optional feature group to the model and check if role 1-2 MAE improves.

    The 90% range comes from resampling player-weeks; if it includes 0, the change
    is within noise.
    """
    roles = frame.set_index(["player_id", "week"])["role_rank"]

    def focus_error(features: list[str]) -> pd.Series:
        r = evaluate.walk_forward(conn, MatchupModel(conn, season, features=features,
                                                     frame=frame).project, season, weeks)
        r = r.set_index(["player_id", "week"])
        return r[roles.reindex(r.index) <= 2]["error"].abs()

    current = focus_error(FEATURES)
    rng = np.random.default_rng(0)
    print(f"\n== Optional feature groups (role 1-2, weeks {weeks[0]}-{weeks[-1]}) ==")
    print(f"current model: MAE {current.mean():.3f}")
    for name, cols in OPTIONAL_GROUPS.items():
        err = focus_error(FEATURES + cols)
        d = (err - current.reindex(err.index)).dropna().to_numpy()
        lo, hi = np.percentile([rng.choice(d, len(d)).mean() for _ in range(2000)], [5, 95])
        verdict = "helps" if hi < 0 else "hurts" if lo > 0 else "no clear effect"
        print(f"+ {name:12s} MAE {err.mean():.3f} ({d.mean():+.3f}, 90% range "
              f"{lo:+.3f} to {hi:+.3f}) -> {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--start", type=int, default=5,
                        help="first week to score (earlier weeks have little training data)")
    parser.add_argument("--importance", action="store_true", help="show top features")
    parser.add_argument("--groups", action="store_true",
                        help="test whether optional feature groups (injuries, ...) help")
    args = parser.parse_args()

    conn = db.get_conn()
    try:
        print("Building features...")
        ridge = MatchupModel(conn, args.season)
        frame = ridge.frame
        last = int(frame.loc[frame["actual"].notna(), "week"].max())
        weeks = list(range(args.start, last + 1))

        models = {
            "baseline_l3": partial(baseline.project, n_games=3),
            "baseline_l5": partial(baseline.project, n_games=5),
            "matchup": ridge.project,
        }
        results = {name: evaluate.walk_forward(conn, fn, args.season, weeks)
                   .set_index(["player_id", "week"]) for name, fn in models.items()}
        if args.groups:
            compare_groups(conn, frame, args.season, weeks)
    finally:
        conn.close()

    # score every model on the same player-weeks
    common = None
    for r in results.values():
        common = r.index if common is None else common.intersection(r.index)
    info = frame.set_index(["player_id", "week"])[["role_rank", "position"]].reindex(common)

    for label, mask in [("role 1-2 (e.g. RB1/RB2, WR1/WR2)", info["role_rank"] <= 2),
                        ("role 3", info["role_rank"] == 3)]:
        idx = common[mask.to_numpy()]
        print(f"\n== Weeks {weeks[0]}-{weeks[-1]}, {label} ==")
        table = {name: evaluate.summarize(r.loc[idx].reset_index())["mae"]
                 for name, r in results.items()}
        print(pd.DataFrame(table).to_string())
        print(f"(MAE, lower is better; {len(idx)} player-weeks)")

    if args.importance:
        print(f"\n== Top features (LightGBM trained on weeks before {last + 1}) ==")
        print(ridge.importance(last + 1).to_string())


if __name__ == "__main__":
    main()
