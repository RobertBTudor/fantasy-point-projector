"""Who is actually available this week, and how that shifts opportunity to teammates.

Uses the week's injury report and roster status, both published before kickoff:
- Players ruled Out, on IR (RES), inactive, or no longer on the team are dropped.
- Questionable/Doubtful and practice participation become features.
- Targets and carries of recently active teammates who are out become "vacated"
  opportunity; teammates coming back from a missed game become "returning" opportunity.
"""
import numpy as np
import pandas as pd

UNAVAILABLE_ROSTER = {"RES", "INA", "CUT", "RET", "DEV", "EXE", "SUS", "PUP", "NON"}


def week_status(injuries: pd.DataFrame, rosters: pd.DataFrame, week: int) -> pd.DataFrame:
    """Per player for `week`: roster team/status, report status and practice status.

    Early in the week the new injury report isn't published yet; until it is, players
    ruled Out/Doubtful last week are assumed still out (otherwise they'd look healthy
    and "returning", and their teammates would be marked down for nothing).
    """
    this_week = injuries[injuries["week"] == week]
    # carry forward per team: midweek, only some teams (e.g. Thursday's) have reported.
    # (Without a team column, fall back to: carry forward only if nobody has reported.)
    if "team" in injuries:
        not_reported = ~injuries["team"].isin(set(this_week["team"]))
    else:
        not_reported = pd.Series(this_week.empty, index=injuries.index)
    prev = injuries[(injuries["week"] < week) & not_reported]
    carried = pd.DataFrame(columns=injuries.columns)
    if not prev.empty:
        last = prev.sort_values("week").groupby("player_id").tail(1)
        last = last[last["week"] >= week - 2]  # last week's (or the week before a bye)
        carried = last[last["report_status"].isin(["Out", "Doubtful"])]
    inj = pd.concat([this_week, carried]).drop_duplicates("player_id").set_index("player_id")
    # roster status: this week's if published, else the player's most recent one from
    # the last 2 weeks (someone on IR last week is still on IR until a new roster says so)
    recent = rosters[rosters["week"].between(week - 2, week)].sort_values("week")
    ros = recent.groupby("player_id").last()
    out = pd.DataFrame({
        "roster_team": ros["team"], "roster_status": ros["status"],
    }).join(inj[["report_status", "practice_status"]], how="outer")
    return out


def apply_to_candidates(rows: pd.DataFrame) -> pd.DataFrame:
    """Drop unavailable players and add injury flags. `rows` already has status columns."""
    rows = rows[~rows["roster_status"].isin(UNAVAILABLE_ROSTER)]
    rows = rows[rows["report_status"] != "Out"].copy()
    rows["is_questionable"] = (rows["report_status"] == "Questionable").astype(int)
    rows["is_doubtful"] = (rows["report_status"] == "Doubtful").astype(int)
    rows["practice_dnp"] = (rows["practice_status"] == "DNP").astype(int)
    rows["practice_limited"] = (rows["practice_status"] == "Limited").astype(int)
    return rows


def flag_partial_games(pg: pd.DataFrame, injuries: pd.DataFrame,
                       rosters: pd.DataFrame | None = None,
                       fumbles: set[tuple[str, int]] | None = None,
                       hard: float = 0.35, soft: float = 0.75) -> pd.Series:
    """True for games a player left early because he got hurt, so they don't count as a
    real performance -- for his own averages or for the defense he faced.

    A low-snap game (vs. his median snap share in 2+ earlier games) only counts as an
    injury if the injury report backs it up; benchings (e.g. pulled after a fumble),
    role changes and blowout rest look the same in snap counts but are real games.

    - Confirmed: snaps under `soft` (75% of usual) and the next report (within 2 weeks)
      lists him -- Out/Doubtful/Questionable or a DNP/limited practice -- or he's on IR.
    - Not an injury: the next report is out and he isn't on it.
    - Pending (next report not published yet): provisionally an injury if snaps were
      under `hard` (about a third of usual), unless he lost a fumble that game.

    `injuries`/`rosters` must only contain reports published so far (the caller
    filters by week), so a game is judged on what was known at the time.
    """
    p = pg.sort_values("week")[["player_id", "team", "week", "snap_pct"]].copy()
    g = p.groupby("player_id")["snap_pct"]
    prior_med = g.transform(lambda s: s.shift().expanding().median())
    prior_n = g.cumcount()
    ratio = p["snap_pct"] / prior_med.replace(0, np.nan)
    low = (prior_n >= 2) & (ratio < soft)

    hurt = injuries[injuries["report_status"].isin(["Out", "Doubtful", "Questionable"])
                    | injuries["practice_status"].isin(["DNP", "Limited"])]
    listed = set(zip(hurt["player_id"], hurt["week"]))
    if rosters is not None and not rosters.empty:
        ir = rosters[rosters["status"] == "RES"]
        listed |= set(zip(ir["player_id"], ir["week"]))
    published = set(injuries["week"])  # weeks whose report is out
    fumbles = fumbles or set()

    def judge(pid, week, r):
        nxt = [w for w in (week + 1, week + 2) if w in published]
        if any((pid, w) in listed for w in nxt):
            return True                      # confirmed by the injury report
        if nxt:
            return False                     # report is out and he isn't on it
        return r < hard and (pid, week) not in fumbles   # pending: provisional

    out = pd.Series(False, index=p.index)
    idx = p.index[low.fillna(False)]
    if len(idx):
        out.loc[idx] = [judge(pid, w, r) for pid, w, r in
                        zip(p.loc[idx, "player_id"], p.loc[idx, "week"], ratio.loc[idx])]
    return out.reindex(pg.index)


def recently_unavailable(injuries: pd.DataFrame, rosters: pd.DataFrame, week: int,
                         lookback: int = 3,
                         roster_statuses: frozenset[str] = frozenset({"RES", "INA"})) -> set[str]:
    """Players listed Out, or with one of `roster_statuses` (default IR or inactive), in
    any of the `lookback` weeks before `week`."""
    window = range(week - lookback, week)
    inj = injuries[injuries["week"].isin(window) & (injuries["report_status"] == "Out")]
    ros = rosters[rosters["week"].isin(window) & rosters["status"].isin(roster_statuses)]
    return set(inj["player_id"]) | set(ros["player_id"])


def teammate_shifts(rows: pd.DataFrame, usage: pd.DataFrame, pg_prior: pd.DataFrame,
                    recently_out: set[str] | None = None) -> pd.DataFrame:
    """Per team: opportunity vacated by out teammates and returning from missed games."""
    latest = (pg_prior.sort_values("week").groupby("player_id")[["team", "position", "week"]]
              .last().rename(columns={"week": "last_played"}))
    recent = latest.join(usage[["targets_l3", "carries_l3", "attempts_l3",
                                "weeks_since_played"]], how="inner")
    # only teammates who played the team's most recent game are *newly* out; anyone
    # already missing has had his work redistributed in teammates' recent stats
    team_last = pg_prior.groupby("team")["week"].max()
    recent = recent[recent["last_played"] == recent["team"].map(team_last)]

    playing = rows[rows["is_doubtful"] == 0]
    active = set(zip(playing["player_id"], playing["team"]))
    is_out = [(pid, team) not in active for pid, team in zip(recent.index, recent["team"])]
    out = recent[is_out]
    vacated = out.groupby("team").agg(vacated_targets_pg=("targets_l3", "sum"),
                                      vacated_carries_pg=("carries_l3", "sum"))

    # the team's main QB (most attempts recently) is out
    top_qb = (recent[recent["position"] == "QB"].sort_values("attempts_l3")
              .groupby("team").tail(1))
    qb_out = pd.Series(1, index=top_qb.loc[top_qb.index.isin(out.index), "team"].unique(),
                       name="qb_out")

    # teammates who missed the team's last game because they were hurt/inactive, and are
    # available now (not depth players who just haven't been getting snaps)
    r = rows  # already has usage columns
    last_played = r["week"] - r["weeks_since_played"]
    returning = r[(last_played < r["team"].map(team_last)) & (r["games_played"] >= 2)
                  & r["player_id"].isin(recently_out or set())].copy()
    # how much of teammates' last-3-games stats were built without him (0 to 1)
    team_weeks = pg_prior[["team", "week"]].drop_duplicates().sort_values("week")
    last3 = team_weeks.groupby("team")["week"].apply(lambda w: set(w.tail(3)))
    played = pg_prior.groupby("player_id")["week"].apply(set)
    returning["missed_share"] = [
        len(last3.get(t, set()) - played.get(p, set())) / max(len(last3.get(t, set())), 1)
        for p, t in zip(returning["player_id"], returning["team"])]
    returning["tgt_eff"] = returning["targets_szn"].fillna(0) * returning["missed_share"]
    returning["car_eff"] = returning["carries_szn"].fillna(0) * returning["missed_share"]
    ret = returning.groupby("team").agg(returning_targets_pg=("targets_szn", "sum"),
                                        returning_carries_pg=("carries_szn", "sum"),
                                        returning_tgt_eff=("tgt_eff", "sum"),
                                        returning_car_eff=("car_eff", "sum"))
    return pd.concat([vacated, qb_out, ret], axis=1).fillna(0)


def _league_rates(pg_prior: pd.DataFrame, scoring: dict[str, float]) -> tuple[float, float]:
    """League-average fantasy points per target and per carry."""
    p = pg_prior.fillna(0)
    per_target = ((p["receptions"] * scoring["rec"] + p["rec_yards"] * scoring["rec_yd"]
                   + p["rec_tds"] * scoring["rec_td"]).sum() / max(p["targets"].sum(), 1))
    per_carry = ((p["rush_yards"] * scoring["rush_yd"] + p["rush_tds"] * scoring["rush_td"])
                 .sum() / max(p["carries"].sum(), 1))
    return per_target, per_carry


def vacated_gain(rows: pd.DataFrame, usage: pd.DataFrame, pg_prior: pd.DataFrame,
                 scoring: dict[str, float]) -> pd.Series:
    """Fantasy points each player stands to gain from teammates who are out this week,
    at full (starter-level) efficiency. The model scales it down (backups are usually
    less efficient than the starter they replace).

    Fixed rule, not learned: an out player's carries go to the available RBs and his
    targets to the available pass catchers, in proportion to their current workload.
    Only the part of his workload that teammates' recent stats don't already reflect
    counts: weighted by how many of the team's last 3 games he played (hurt last week
    = all of it; out for 3+ weeks = none, it's already in their numbers).
    """
    zero = pd.Series(0.0, index=rows.index)
    if rows.empty or pg_prior.empty:
        return zero
    team_weeks = pg_prior[["team", "week"]].drop_duplicates().sort_values("week")
    last3 = team_weeks.groupby("team")["week"].apply(lambda w: set(w.tail(3)))
    played = pg_prior.groupby("player_id")["week"].apply(set)
    latest = pg_prior.sort_values("week").groupby("player_id")[["team", "position"]].last()
    recent = latest.join(usage[["targets_l3", "carries_l3"]], how="inner")

    available = rows[rows.get("is_doubtful", 0) == 0]
    active = set(zip(available["player_id"], available["team"]))
    out = recent[[(pid, t) not in active and t in last3.index
                  for pid, t in zip(recent.index, recent["team"])]].copy()
    if out.empty:
        return zero
    out["weight"] = [len(last3[t] & played.get(pid, set())) / max(len(last3[t]), 1)
                     for pid, t in zip(out.index, out["team"])]
    out["vac_tgt"] = out["targets_l3"].fillna(0) * out["weight"]
    out["vac_car"] = (out["carries_l3"].fillna(0) * out["weight"]).where(out["position"] == "RB", 0)
    vac = out.groupby("team")[["vac_tgt", "vac_car"]].sum()

    per_target, per_carry = _league_rates(pg_prior, scoring)
    r = rows.copy()
    r["_tgt"] = r["targets_l3"].fillna(0).where(r["position"] != "QB", 0)
    r["_car"] = r["carries_l3"].fillna(0).where(r["position"] == "RB", 0)
    tgt_share = r["_tgt"] / r.groupby("team")["_tgt"].transform("sum").replace(0, np.nan)
    car_share = r["_car"] / r.groupby("team")["_car"].transform("sum").replace(0, np.nan)
    gain = (r["team"].map(vac["vac_tgt"]).fillna(0) * tgt_share.fillna(0) * per_target
            + r["team"].map(vac["vac_car"]).fillna(0) * car_share.fillna(0) * per_carry)
    return gain.where(r["position"] != "QB", 0.0).fillna(0.0)


def returning_adjustment(rows: pd.DataFrame, pg_prior: pd.DataFrame,
                         scoring: dict[str, float]) -> pd.Series:
    """Fantasy points each player likely loses to teammates returning from injury.

    Fixed rule, not learned: a returning player takes back his normal share of the
    team's targets/carries, and each teammate gives up that share of their recent
    (inflated) volume, valued at league-average points per target/carry.
    """
    tw = pg_prior.groupby(["team", "week"])[["targets", "carries"]].sum()
    team_pg = tw.groupby("team").mean()
    pts_per_target, pts_per_carry = _league_rates(pg_prior, scoring)

    tgt_share = (rows["returning_tgt_eff"] / rows["team"].map(team_pg["targets"])).clip(0, 0.5)
    car_share = (rows["returning_car_eff"] / rows["team"].map(team_pg["carries"])).clip(0, 0.5)
    lost = (rows["targets_l3"].fillna(0) * tgt_share.fillna(0) * pts_per_target
            + rows["carries_l3"].fillna(0) * car_share.fillna(0) * pts_per_carry)
    exempt = (rows["position"] == "QB") | rows["is_returning"].astype(bool)
    return lost.where(~exempt, 0.0)
