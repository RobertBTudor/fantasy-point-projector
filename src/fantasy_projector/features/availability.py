"""Who is actually available this week, and how that shifts opportunity to teammates.

Uses the week's injury report and roster status, both published before kickoff:
- Players ruled Out, on IR (RES), inactive, or no longer on the team are dropped.
- Questionable/Doubtful and practice participation become features.
- Targets and carries of recently active teammates who are out become "vacated"
  opportunity; teammates coming back from a missed game become "returning" opportunity.
"""
import pandas as pd

UNAVAILABLE_ROSTER = {"RES", "INA", "CUT", "RET", "DEV", "EXE", "SUS", "PUP", "NON"}


def week_status(injuries: pd.DataFrame, rosters: pd.DataFrame, week: int) -> pd.DataFrame:
    """Per player for `week`: roster team/status, report status and practice status.

    Early in the week the new injury report isn't published yet; until it is, players
    ruled Out/Doubtful last week are assumed still out (otherwise they'd look healthy
    and "returning", and their teammates would be marked down for nothing).
    """
    inj = injuries[injuries["week"] == week].set_index("player_id")
    if inj.empty and not injuries.empty:
        prev = injuries[injuries["week"] < week]
        if not prev.empty:
            last = prev[prev["week"] == prev["week"].max()]
            inj = last[last["report_status"].isin(["Out", "Doubtful"])].set_index("player_id")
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


def returning_adjustment(rows: pd.DataFrame, pg_prior: pd.DataFrame,
                         scoring: dict[str, float]) -> pd.Series:
    """Fantasy points each player likely loses to teammates returning from injury.

    Fixed rule, not learned: a returning player takes back his normal share of the
    team's targets/carries, and each teammate gives up that share of their recent
    (inflated) volume, valued at league-average points per target/carry.
    """
    tw = pg_prior.groupby(["team", "week"])[["targets", "carries"]].sum()
    team_pg = tw.groupby("team").mean()
    p = pg_prior.fillna(0)
    pts_per_target = ((p["receptions"] * scoring["rec"] + p["rec_yards"] * scoring["rec_yd"]
                       + p["rec_tds"] * scoring["rec_td"]).sum() / max(p["targets"].sum(), 1))
    pts_per_carry = ((p["rush_yards"] * scoring["rush_yd"] + p["rush_tds"] * scoring["rush_td"])
                     .sum() / max(p["carries"].sum(), 1))

    tgt_share = (rows["returning_tgt_eff"] / rows["team"].map(team_pg["targets"])).clip(0, 0.5)
    car_share = (rows["returning_car_eff"] / rows["team"].map(team_pg["carries"])).clip(0, 0.5)
    lost = (rows["targets_l3"].fillna(0) * tgt_share.fillna(0) * pts_per_target
            + rows["carries_l3"].fillna(0) * car_share.fillna(0) * pts_per_carry)
    exempt = (rows["position"] == "QB") | rows["is_returning"].astype(bool)
    return lost.where(~exempt, 0.0)
