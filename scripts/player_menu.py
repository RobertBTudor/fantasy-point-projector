"""Interactive player lookup: search a name, see their projection and game log.

Usage: python scripts/player_menu.py              (projects the next unplayed week)
       python scripts/player_menu.py --week 13 --games 5
"""
import argparse

import pandas as pd

from fantasy_projector import db, players
from fantasy_projector.config import SEASON
from fantasy_projector.models import baseline

# Stat columns shown in the game log, by position: (db column, header)
LOG_COLUMNS = {
    "QB": [("completions", "Cmp"), ("attempts", "Att"), ("pass_yards", "PaYd"),
           ("pass_tds", "PaTD"), ("pass_ints", "Int"), ("carries", "Car"),
           ("rush_yards", "RuYd"), ("rush_tds", "RuTD")],
    "RB": [("carries", "Car"), ("rush_yards", "RuYd"), ("rush_tds", "RuTD"),
           ("targets", "Tgt"), ("receptions", "Rec"), ("rec_yards", "ReYd"),
           ("rec_tds", "ReTD"), ("snap_pct", "Snap%")],
    "WR": [("targets", "Tgt"), ("receptions", "Rec"), ("rec_yards", "ReYd"),
           ("rec_tds", "ReTD"), ("target_share", "Tgt%"), ("snap_pct", "Snap%")],
}
LOG_COLUMNS["TE"] = LOG_COLUMNS["WR"]
PCT_COLUMNS = {"snap_pct", "target_share"}


def choose(matches: pd.DataFrame) -> pd.Series | None:
    if len(matches) == 1:
        return matches.iloc[0]
    for i, p in matches.iterrows():
        print(f"  {i + 1:>2}. {p.player_name} ({p.position}, {p.team})")
    pick = input("Pick a number (Enter to search again): ").strip()
    if pick.isdigit() and 1 <= int(pick) <= len(matches):
        return matches.iloc[int(pick) - 1]
    return None


def show_player(conn, player: pd.Series, week: int, season: int, n_games: int,
                projections: pd.DataFrame) -> None:
    log = players.game_log(conn, player.player_id, season)
    print(f"\n{player.player_name}  |  {player.position}, {player.team}")
    print("-" * 50)

    proj = projections[projections["player_id"] == player.player_id]
    playing = baseline.teams_playing(conn, season, week)
    if not proj.empty:
        p = proj.iloc[0]
        print(f"Week {week} projection: {p.projection:.1f} pts  "
              f"(avg of last {int(p.games)} games played)")
    elif playing is not None and player.team not in playing:
        print(f"Week {week}: {player.team} is on bye")
    else:
        print(f"Week {week}: no projection (no games before week {week})")

    if not log.empty:
        print(f"Season: {log.points.mean():.1f} pts/game over {len(log)} games, "
              f"high {log.points.max():.1f}, low {log.points.min():.1f}")

    missed = players.missed_weeks(conn, log, season)
    if missed:
        print("Missed: " + ", ".join(f"wk {w} ({why})" for w, why in missed.items()))

    cols = LOG_COLUMNS.get(player.position, LOG_COLUMNS["WR"])
    table = pd.DataFrame({"Wk": log["week"], "Opp": log["opp"], "Pts": log["points"]})
    for col, header in cols:
        vals = log[col]
        table[header] = (vals * 100).round().astype("Int64") if col in PCT_COLUMNS \
            else vals.round().astype("Int64")
    print()
    print(table.fillna("-").to_string(index=False))
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--week", type=int, help="week to project (default: next unplayed week)")
    parser.add_argument("--games", type=int, default=3, help="recent games played to average")
    args = parser.parse_args()

    conn = db.get_conn()
    try:
        last = db.read_sql(conn, "SELECT MAX(week) AS w FROM player_games WHERE season = ?",
                           [args.season])["w"].iloc[0]
        if last is None:
            print("No data loaded. Run scripts/load_season.py first.")
            return
        week = args.week or int(last) + 1
        projections = baseline.project(conn, week, args.season, args.games)

        print(f"Player lookup: {args.season}, projecting week {week}. Type q to quit.")
        while True:
            try:
                query = input("\nSearch player: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if query.lower() in {"q", "quit", "exit"}:
                break
            matches = players.search(conn, query, args.season)
            if matches.empty:
                print("No players found.")
                continue
            if len(matches) > 25:
                print(f"{len(matches)} matches; type more of the name.")
                continue
            player = choose(matches)
            if player is not None:
                show_player(conn, player, week, args.season, args.games, projections)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
