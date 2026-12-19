"""Interactive player lookup: search a name, see their projection and game log.

Usage: python scripts/player_menu.py              (projects the next unplayed week)
       python scripts/player_menu.py --week 13 --games 5
"""
import argparse

import pandas as pd

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db, players
from fantasy_projector import notes as manual_notes
from fantasy_projector.config import SEASON
from fantasy_projector.models import baseline
from fantasy_projector.models.matchup import MatchupModel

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


def _verdict(epa: float) -> str:
    if pd.isna(epa):
        return "n/a"
    return "favorable" if epa > 0.03 else "tough" if epa < -0.03 else "neutral"


def matchup_lines(r: pd.Series, week_rows: pd.DataFrame,
                  qb_names: dict[str, str] | None = None) -> list[str]:
    """Plain-English matchup breakdown from a player's feature row."""
    lines = []
    qb_names = qb_names or {}
    if pd.isna(r.spread_team):
        line = "no betting line yet"
    elif r.spread_team == 0:
        line = "pick'em"
    else:
        side = "favored" if r.spread_team > 0 else "underdog"
        line = f"{r.team} {side} by {abs(r.spread_team):g}, implied {r.implied:.1f} pts"
    lines.append(f"vs {r.opp} ({'home' if r.home else 'away'}), {line}")
    if pd.notna(r.get("role_rank")):
        dc = (f"; depth chart lists {r.position}{int(r.depth_rank)}"
              if pd.notna(r.get("depth_rank")) and r.depth_rank != r.role_rank else "")
        lines.append(f"Role: {r.team} {r.position}{int(r.role_rank)} by usage{dc}")
    if r.get("has_prev") == 1:
        lines.append(f"History: {r.prev_ppg:.1f} pts/game over {int(r.prev_games)} games in "
                     f"prior seasons ({r.points_szn:.1f} this season)")
        if r.role_similarity < 0.5:
            bigger = "bigger" if r.prev_ppg_role_adj > r.prev_ppg else "smaller"
            lines.append(f"  Role changed ({bigger} role now, similarity {r.role_similarity:.2f}): "
                         f"his past efficiency at today's volume = {r.prev_ppg_role_adj:.1f} pts/game")
    elif "has_prev" in r:
        lines.append("History: no prior-season games (rookie or new to the league)")
    if r.position != "QB" and pd.notna(r.get("xfp_l3")):
        luck = r.points_szn - r.xfp_szn
        trend = ("running hot, likely to cool off" if luck > 2
                 else "running cold, due to bounce back" if luck < -2 else "scoring about as expected")
        lines.append(f"Usage worth (xFP): {r.xfp_l3:.1f} pts/game last 3, {r.xfp_szn:.1f} season, "
                     f"{r.xfp_rz_pg:.1f} from red zone; actual {r.points_szn:.1f}/game "
                     f"({luck:+.1f}, {trend})")

    by_def = week_rows[week_rows["position"] == r.position].groupby("opp")["def_vs_pos"].first()
    rank = int((by_def > r.def_vs_pos).sum()) + 1
    adj = r.get("matchup_adj", 0)
    adj_note = f" -> projection {adj:+.1f} pts" if pd.notna(adj) and abs(adj) >= 0.05 else ""
    lines.append(f"{r.opp} vs {r.position}s: {r.def_vs_pos:+.1f} pts vs. what players usually "
                 f"score (#{rank} of {len(by_def)} most generous){adj_note}")

    if r.position == "QB":
        lines.append(f"{r.opp} pass D: {r.def_pass_epa:+.3f} EPA/dropback vs avg "
                     f"({_verdict(r.def_pass_epa)})")
        if pd.notna(r.qb_blitz_epa_diff):
            lines.append(f"Blitz: {r.opp} blitz rate {r.def_blitz_rate:+.1%} vs avg; "
                         f"{r.player_name} is {r.qb_blitz_epa_diff:+.2f} EPA when blitzed "
                         f"({_verdict(r.qb_blitz_matchup * 10)})")
    elif pd.notna(r.def_cushion):
        style = ("plays off / zone-heavy" if r.def_cushion > 0.3
                 else "plays tight / press" if r.def_cushion < -0.3 else "average cushion")
        lines.append(f"Coverage proxy: {r.opp} cushion {r.def_cushion:+.1f} yd, separation "
                     f"allowed {r.def_separation:+.2f} yd vs avg ({style})")
        if pd.notna(r.player_separation):
            lines.append(f"{r.player_name} gets {r.player_separation:+.2f} yd separation vs avg")

    if pd.notna(r.get("tgt_depth_deep")):
        who = "Throws" if r.position == "QB" else "Targets"
        lines.append(f"{who}: {r.tgt_depth_deep:.0%} deep, {r.tgt_depth_short:.0%} short, "
                     f"{r.tgt_depth_behind:.0%} behind LOS; aDOT {r.adot:.1f} -> depth matchup "
                     f"{_verdict(r.matchup_depth)}")
        lines.append(f"  {r.tgt_pass_type_screen:.0%} screens, {r.tgt_pass_type_play_action:.0%} "
                     f"play action -> play-type matchup {_verdict(r.matchup_pass_type)}; "
                     f"direction matchup {_verdict(r.matchup_pass_dir)}")
    if pd.notna(r.get("run_run_dir_left")) and r.position != "QB":
        lines.append(f"Runs: {r.run_run_dir_left:.0%} left, {r.run_run_dir_middle:.0%} middle, "
                     f"{r.run_run_dir_right:.0%} right, {r.run_run_gap_type_outside:.0%} outside "
                     f"-> direction {_verdict(r.matchup_run_dir)}, gap {_verdict(r.matchup_run_gap)}")

    if pd.notna(r.team_trailing_boost):
        lines.append(f"Script: {r.team} passes {r.team_pass_oe:+.1f}% over expected in neutral "
                     f"games, {r.team_trailing_boost:+.0%} pass rate when trailing")

    if pd.notna(r.get("starter_qb")):
        qb_name = qb_names.get(r.starter_qb, r.starter_qb)
        role = "backup" if r.qb_is_backup else "opening-day starter"
        lines.append(f"QB: {qb_name} ({role}, {r.qb_dropbacks:.0f} dropbacks): "
                     f"{r.qb_epa_raw:+.2f} EPA/dropback -> rated {r.qb_rating:+.2f}; "
                     f"sacks {r.qb_sack_rate:.1%}, INTs {r.qb_int_rate:.1%}")
        if r.qb_inexperience > 0.4:
            lines.append(f"  Inexperienced QB vs {r.opp}: blitz {r.def_blitz_rate:+.1%}, "
                         f"sacks {r.def_sack_rate:+.1%}, INTs {r.def_int_rate:+.1%} vs avg "
                         f"-> pressure matchup {_verdict(-r.pressure_matchup * 3)}")
        if r.position != "QB" and pd.notna(r.qb_change) and abs(r.qb_change) > 0.03:
            better = "better" if r.qb_change > 0 else "worse"
            lines.append(f"  This QB is {better} than the QBs behind his last 3 games "
                         f"({r.qb_change:+.2f} EPA/dropback)")
        if r.position == "QB" and not r.is_qb_starter:
            lines.append(f"  NOT this week's starter ({qb_name} is)")

    if pd.notna(r.get("report_status")) or pd.notna(r.get("practice_status")):
        lines.append(f"Injury report: {r.report_status if pd.notna(r.report_status) else 'no game status'}"
                     f", practice: {r.practice_status if pd.notna(r.practice_status) else '-'}")
    if r.vacated_targets_pg > 0 or r.vacated_carries_pg > 0 or r.qb_out:
        qb = "; starting QB is OUT" if r.qb_out else ""
        gain = r.get("vacated_adj", 0)
        gain_note = f" -> projection raised {gain:.1f} pts" if pd.notna(gain) and gain >= 0.05 else ""
        lines.append(f"Teammates out: {r.vacated_targets_pg:.1f} targets and "
                     f"{r.vacated_carries_pg:.1f} carries/game up for grabs{qb}{gain_note}")
    if r.returning_targets_pg > 0.5 or r.returning_carries_pg > 0.5:
        adj = f" -> projection lowered {r.returning_adj:.1f} pts" if r.returning_adj > 0.05 else ""
        lines.append(f"Teammates returning from injury: {r.returning_targets_pg:.1f} targets and "
                     f"{r.returning_carries_pg:.1f} carries/game coming back{adj}")

    if r.get("indoor") == 1:
        lines.append("Weather: indoors")
    elif pd.notna(r.get("temp")):
        rain = f", {r.precip:.2f} in rain" if r.precip > 0.01 else ""
        windy = " (strong wind hurts passing)" if r.wind >= 15 else ""
        lines.append(f"Weather: {r.temp:.0f}F, wind {r.wind:.0f} mph{rain}{windy}")
    return lines


def show_player(conn, player: pd.Series, week: int, season: int, n_games: int,
                projections: pd.DataFrame, week_rows: pd.DataFrame) -> None:
    log = players.game_log(conn, player.player_id, season)
    print(f"\n{player.player_name}  |  {player.position}, {player.team}")
    print("-" * 50)

    proj = projections[projections["player_id"] == player.player_id]
    mrow = week_rows[week_rows["player_id"] == player.player_id]
    playing = baseline.teams_playing(conn, season, week)
    reason = (players.unavailable_reason(conn, player.player_id, season, week)
              if mrow.empty else None)
    if not mrow.empty and pd.notna(mrow.iloc[0].get("projection")):
        r0 = mrow.iloc[0]
        print(f"Week {week} projection: {r0.projection:.1f} pts (matchup model)")
        if r0.get("note"):
            print(f"  Your note: {r0.note} (model alone: {r0.model_projection:.1f})")
        if pd.notna(r0.get("floor")):
            print(f"  Range: floor {r0.floor:.1f} - ceiling {r0.ceiling:.1f} "
                  f"(below/above ~1 week in 10)")
    if reason:
        print(f"Week {week}: no projection, {reason}")
    elif not proj.empty:
        p = proj.iloc[0]
        print(f"Week {week} baseline:   {p.projection:.1f} pts "
              f"(avg of last {int(p.games)} games played)")
    elif playing is not None and player.team not in playing:
        print(f"Week {week}: {player.team} is on bye")
    else:
        print(f"Week {week}: no projection (no games before week {week})")

    if not mrow.empty:
        print("\nMatchup:")
        qb_names = dict(zip(week_rows["player_id"], week_rows["player_name"]))
        for line in matchup_lines(mrow.iloc[0], week_rows, qb_names):
            print(f"  {line}")
        print()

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
        print("Building matchup features...")
        model = MatchupModel(conn, args.season)
        week_rows = model.frame[model.frame["week"] == week].merge(
            manual_notes.apply(model.project_with_range(week), week)[
                ["player_id", "projection", "matchup_adj", "vacated_adj", "floor", "ceiling",
                 "model_projection", "note"]],
            on="player_id", how="left")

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
                show_player(conn, player, week, args.season, args.games, projections, week_rows)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
