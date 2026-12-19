"""Project my lineup (from lineup.yaml) for a week, with actual points once played.

Each player gets a floor (he scores below it ~1 week in 10), a projection, and a
ceiling (above it ~1 week in 10).

Usage: python scripts/my_lineup.py                (next unplayed week)
       python scripts/my_lineup.py --week 12
       python scripts/my_lineup.py --week 11 --espn  (add ESPN's projections)
       python scripts/my_lineup.py --file other_lineup.yaml
"""
import argparse
import json

import pandas as pd
import requests
import yaml

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db, players
from fantasy_projector import notes as manual_notes
from fantasy_projector.config import ROOT, SEASON
from fantasy_projector.models.matchup import MatchupModel

ESPN_URL = ("https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}"
            "/segments/0/leaguedefaults/3?view=kona_player_info")


def espn_projection(name: str, season: int, week: int) -> float | None:
    """ESPN's PPR projection for a player-week from their public fantasy API."""
    header = {"players": {"filterName": {"value": name}}}
    try:
        r = requests.get(ESPN_URL.format(season=season), timeout=20,
                         headers={"User-Agent": "Mozilla/5.0",
                                  "X-Fantasy-Filter": json.dumps(header)})
        r.raise_for_status()
        for p in r.json().get("players", [])[:1]:
            for s in p["player"].get("stats", []):
                if (s.get("scoringPeriodId") == week and s.get("statSplitTypeId") == 1
                        and s.get("seasonId") == season and s.get("statSourceId") == 1):
                    return round(s.get("appliedTotal", 0), 1)
    except (requests.RequestException, ValueError, KeyError):
        return None
    return None


def notes(r: pd.Series) -> str:
    out = []
    if r.get("report_status") in ("Questionable", "Doubtful"):
        out.append(r.report_status)
    if pd.notna(r.get("matchup_adj")) and r.matchup_adj <= -0.5:
        out.append(f"tough D {r.matchup_adj:+.1f}")
    if pd.notna(r.get("returning_adj")) and r.returning_adj >= 0.5:
        out.append(f"teammate back -{r.returning_adj:.1f}")
    if pd.notna(r.get("vacated_adj")) and r.vacated_adj >= 0.5:
        out.append(f"teammate out +{r.vacated_adj:.1f}")
    if r.get("qb_is_backup") == 1 and r.position != "QB":
        out.append("backup QB")
    if pd.notna(r.get("wind")) and r.wind >= 15 and r.position != "RB":
        out.append(f"wind {r.wind:.0f}mph")
    return ", ".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--week", type=int, help="default: next unplayed week")
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--file", default=str(ROOT / "lineup.yaml"))
    parser.add_argument("--espn", action="store_true", help="also fetch ESPN projections")
    args = parser.parse_args()

    with open(args.file) as f:
        lineup = yaml.safe_load(f)
    starters = lineup.get("starters") or lineup.get("players") or []
    bench = lineup.get("bench") or []
    names = [(n, "starter") for n in starters] + [(n, "bench") for n in bench]

    conn = db.get_conn()
    try:
        last = db.read_sql(conn, "SELECT MAX(week) AS w FROM player_games WHERE season = ?",
                           [args.season])["w"].iloc[0]
        week = args.week or int(last) + 1
        print(f"Building features... (week {week})")
        model = MatchupModel(conn, args.season)
        proj = manual_notes.apply(model.project_with_range(week), week).set_index("player_id")
        frame = model.frame[model.frame["week"] == week].set_index("player_id")
        played = week <= int(last)

        rows = []
        for name, slot in names:
            match = players.search(conn, name, args.season)
            if match.empty:
                rows.append({"player": name, "slot": slot, "proj": 0.0, "note": "not found"})
                continue
            p = match.iloc[0]
            row = {"player": p.player_name, "slot": slot, "pos": p.position, "team": p.team}
            if p.player_id in proj.index:
                r = proj.loc[p.player_id]
                if p.player_id in frame.index:
                    r = pd.concat([frame.loc[p.player_id], r[~r.index.isin(frame.columns)]])
                    r["projection"] = proj.loc[p.player_id, "projection"]
                    r["matchup_adj"] = proj.loc[p.player_id, "matchup_adj"]
                    r["vacated_adj"] = proj.loc[p.player_id, "vacated_adj"]
                mine = proj.loc[p.player_id, "note"]
                row.update({"role": f"{r.position}{int(r.role_rank)}", "opp": r.opp,
                            "floor": proj.loc[p.player_id, "floor"], "proj": r.projection,
                            "ceiling": proj.loc[p.player_id, "ceiling"],
                            "note": ", ".join(x for x in [notes(r), mine and f"NOTE: {mine}"] if x)})
                if mine:
                    row["model"] = proj.loc[p.player_id, "model_projection"]
            else:
                reason = players.unavailable_reason(conn, p.player_id, args.season, week)
                row.update({"proj": 0.0, "note": reason or "no game (bye?)"})
            if args.espn:
                row["ESPN"] = espn_projection(p.player_name, args.season, week)
            if played:
                log = players.game_log(conn, p.player_id, args.season)
                act = log.loc[log["week"] == week, "points"]
                row["actual"] = float(act.iloc[0]) if len(act) else 0.0
            if len(match) > 1:
                row["note"] = (row.get("note", "") + f" (also matched {len(match) - 1} other)").strip()
            rows.append(row)
    finally:
        conn.close()

    t = pd.DataFrame(rows)
    cols = [c for c in ["player", "pos", "team", "role", "opp", "floor", "proj", "ceiling",
                        "model", "ESPN", "actual", "note"] if c in t]
    for slot, title in [("starter", "Starters"), ("bench", "Bench")]:
        s = t[t["slot"] == slot]
        if s.empty:
            continue
        print(f"\n== {title}, week {week} ==")
        print(s[cols].astype(object).fillna("").to_string(index=False))
        total = f"{title} projected: {s['proj'].sum():.1f}"
        if "ESPN" in s:
            total += f" | ESPN: {pd.to_numeric(s['ESPN'], errors='coerce').sum():.1f}"
        if played:
            total += f" | actual: {s['actual'].sum():.1f}"
        print(total)

    # did my notes help? (played weeks, players with an active note)
    if played and "model" in t:
        noted = t[t["model"].notna()]
        if not noted.empty:
            m_miss = (noted["model"] - noted["actual"]).abs().mean()
            n_miss = (noted["proj"] - noted["actual"]).abs().mean()
            verdict = "notes helped" if n_miss < m_miss else "model alone was closer"
            print(f"\nYour notes ({len(noted)} players): avg miss {n_miss:.1f} with notes vs "
                  f"{m_miss:.1f} model alone -> {verdict}")

    # start/sit: bench players projected above a starter at the same position
    # (RB/WR/TE can swap through a flex spot, so they're compared together)
    group = lambda pos: "QB" if pos == "QB" else "FLEX"  # noqa: E731
    st, bn = t[t["slot"] == "starter"].dropna(subset=["pos"]), t[t["slot"] == "bench"].dropna(subset=["pos"])
    swaps = []
    for _, b in bn.iterrows():
        same = st[st["pos"].map(group) == group(b["pos"])]
        same_pos = same[same["pos"] == b["pos"]]
        target = (same_pos if not same_pos.empty else same).sort_values("proj").head(1)
        if not target.empty and b["proj"] > target.iloc[0]["proj"]:
            w = target.iloc[0]
            swaps.append(f"  Start {b['player']} ({b['proj']:.1f}) over {w['player']} "
                         f"({w['proj']:.1f}): +{b['proj'] - w['proj']:.1f}")
    if swaps:
        print("\nPossible swaps (by our projections):")
        print("\n".join(swaps))
    elif not bn.empty:
        print("\nNo bench player is projected above a starter at his position.")


if __name__ == "__main__":
    main()
