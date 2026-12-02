"""Build the feature table: one row per player per week they're expected to play.

For each week W, candidates are players who have played before W and whose team
has a game in W. Every feature for week W is computed from weeks 1..W-1 only.
`actual` is the player's fantasy points in W, or NaN if they didn't play.
"""
import sqlite3

import pandas as pd

from fantasy_projector import db
from fantasy_projector import notes as manual_notes
from fantasy_projector.config import POSITIONS, PRIOR_SEASONS, SCORING, SEASON
from fantasy_projector.features import (availability, defense, history, qb, roles, rolling,
                                        tendencies)
from fantasy_projector.scoring import fantasy_points

# (player share prefix, defense delta prefix, buckets, matchup feature name)
MATCHUPS = [
    ("tgt_depth_", "def_depth_", roles.DEPTH, "matchup_depth"),
    ("tgt_pass_dir_", "def_pass_dir_", roles.DIRECTION, "matchup_pass_dir"),
    ("tgt_pass_type_", "def_pass_type_", roles.PASS_TYPE, "matchup_pass_type"),
    ("run_run_dir_", "def_run_dir_", roles.DIRECTION, "matchup_run_dir"),
    ("run_run_gap_type_", "def_run_gap_type_", roles.RUN_GAP, "matchup_run_gap"),
]


def load(conn: sqlite3.Connection, season: int = SEASON,
         use_corrections: bool = True) -> dict[str, pd.DataFrame]:
    """All inputs for feature building. `use_corrections` applies notes.yaml's fact
    corrections (injured_games / not_injured_games)."""
    pg = db.read_sql(conn, "SELECT * FROM player_games WHERE season = ?", [season])
    pg["points"] = fantasy_points(pg)
    plays = db.read_sql(conn, """
        SELECT p.*, c.is_play_action, c.is_screen_pass, c.n_blitzers
        FROM plays p LEFT JOIN charting c ON p.game_id = c.game_id AND p.play_id = c.play_id
        WHERE p.season = ?""", [season])
    games = db.read_sql(conn, "SELECT * FROM games WHERE season = ?", [season])
    ngs = db.read_sql(conn, "SELECT * FROM ngs_receiving WHERE season = ?", [season])
    ngs = ngs.merge(pg[["player_id", "week", "opp"]], on=["player_id", "week"], how="inner")
    injuries = db.read_sql(conn, "SELECT * FROM injuries WHERE season = ?", [season])
    rosters = db.read_sql(conn, "SELECT * FROM roster_status WHERE season = ?", [season])
    weather = db.read_sql(conn, "SELECT game_id, indoor, temp, wind, precip FROM weather "
                                "WHERE season = ?", [season])
    depth = db.read_sql(conn, "SELECT * FROM qb_depth WHERE season = ?", [season])
    depth_chart = db.read_sql(conn, "SELECT week, player_id, depth_rank FROM depth_chart "
                                    "WHERE season = ?", [season])
    prior = [s for s in PRIOR_SEASONS if s < season]
    prior_pg = (db.read_sql(conn, f"SELECT * FROM player_games WHERE season IN "
                                  f"({','.join('?' * len(prior))})", prior)
                if prior else pd.DataFrame())
    corrections = manual_notes.game_corrections(pg) if use_corrections else (set(), set())
    return {"pg": pg, "plays": roles.label_plays(plays), "games": games, "ngs": ngs,
            "game_corrections": corrections,
            "injuries": injuries, "rosters": rosters, "weather": weather, "qb_depth": depth,
            "depth_chart": depth_chart, "history": history.prior_averages(prior_pg)}


def candidates(pg_prior: pd.DataFrame, games: pd.DataFrame, week: int,
               status: pd.DataFrame | None = None) -> pd.DataFrame:
    """Players with a game before `week` whose current team plays in `week`.

    The team comes from that week's roster when available (catches trades),
    otherwise from the player's most recent game.
    """
    latest = (pg_prior.sort_values("week").groupby("player_id")
              [["player_name", "position", "team"]].last())
    if status is not None and not status.empty:
        latest = latest.join(status, how="left")
        latest["team"] = latest["roster_team"].fillna(latest["team"])
    rows = latest.reset_index().merge(tendencies.game_lines(games, week), on="team", how="inner")
    return rows.assign(week=week)


def _matchups(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()  # defragment after the many merges
    for share_p, def_p, buckets, name in MATCHUPS:
        total = 0
        for b in buckets:
            total = total + rows[share_p + b] * rows[def_p + b].fillna(0)
        rows[name] = total
    rows["qb_blitz_matchup"] = rows["qb_blitz_epa_diff"] * rows["def_blitz_rate"]
    # teammates out: a player's share of the vacated work (targets by target share,
    # carries by share of team carries)
    team_rush_pg = (rows["team_plays_pg"] - rows["team_pass_att_pg"]).clip(lower=1)
    rows["vacated_tgt_x_share"] = rows["vacated_targets_pg"] * rows["target_share_l3"].fillna(0)
    rows["vacated_car_x_share"] = (rows["vacated_carries_pg"]
                                   * (rows["carries_l3"].fillna(0) / team_rush_pg))
    rows["qb_out_x_pass"] = rows["qb_out"] * rows["targets_l3"].fillna(0)
    # wind mostly hurts passing; only matters once it's strong
    is_passer = rows["position"].isin(["QB", "WR", "TE"]).astype(int)
    rows["high_wind_x_pass"] = (rows["wind"] - 12).clip(lower=0) * is_passer

    # QB quality. For QBs: is he this week's starter? For pass catchers: the starter's
    # quality times how much of the passing game runs through them.
    if "starter_qb" not in rows:
        for col in ["starter_qb", "qb_rating", "qb_inexperience", "qb_change", "qb_change_szn",
                    "qb_sack_rate", "qb_int_rate", "starter_blitz_diff", "qb_is_backup"]:
            rows[col] = float("nan")
    rows["is_qb_starter"] = ((rows["position"] == "QB")
                             & (rows["player_id"] == rows["starter_qb"])).astype(int)
    pass_share = rows["target_share_l3"].fillna(0).where(rows["position"] != "QB",
                                                          rows["is_qb_starter"])
    rows["qb_rating_x_share"] = rows["qb_rating"] * pass_share
    rows["qb_change_x_targets"] = rows["qb_change"].fillna(0) * rows["targets_l3"].fillna(0)
    rows["qb_change_szn_x_targets"] = (rows["qb_change_szn"].fillna(0)
                                       * rows["targets_szn"].fillna(0))
    # inexperienced QBs vs. defenses that blitz, sack and pick it off
    rows["pressure_matchup"] = rows["qb_inexperience"] * (
        rows["def_blitz_rate"].fillna(0) + rows["def_sack_rate"].fillna(0)
        + rows["def_int_rate"].fillna(0)) * (pass_share > 0)
    rows["starter_blitz_matchup"] = (rows["starter_blitz_diff"] * rows["def_blitz_rate"].fillna(0)
                                     * (pass_share > 0))
    rows["qb_turnover_risk"] = (rows["qb_sack_rate"] + rows["qb_int_rate"]) * pass_share
    # underdogs fall behind; teams that throw more when trailing get more pass volume
    rows["script_pass"] = -rows["spread_team"] * rows["team_trailing_boost"]
    # Vegas scaling: a player's usual output x (this week's implied total / team's usual score),
    # so a high team total boosts the players who get a big share of that team's production
    rows["vegas_ratio"] = rows["implied"] / rows["team_avg_score"]
    rows["vegas_proj"] = rows["points_szn"] * rows["vegas_ratio"]
    rows["vegas_proj_l3"] = rows["points_l3"] * rows["vegas_ratio"]
    # expected points from usage: scaled by Vegas, and how far actual points have run
    # above/below what the usage is worth (TD luck tends to even out)
    rows["xfp_vegas"] = rows["xfp_l3"] * rows["vegas_ratio"]
    rows["points_over_xfp"] = rows["points_szn"] - rows["xfp_szn"]
    for pos in POSITIONS:
        rows[f"is_{pos}"] = (rows["position"] == pos).astype(int)
    # depth chart rank (7 = not listed in the top 6). Official depth charts are often
    # stale, so it's only a minor input; the role that matters is role_rank below.
    if "depth_rank" not in rows:
        rows["depth_rank"] = float("nan")
    rows["depth_rank_filled"] = rows["depth_rank"].fillna(7)
    # role rank: order within team + position by actual usage among players available
    # this week (expected points per game, recent and season). An injured starter isn't
    # in `rows`, so the next man up moves up automatically. QBs: the expected starter is 1.
    # a short hot stretch isn't a role: full weight only after 4 games played, unless
    # the player has few games because he was hurt (IR / ruled Out earlier this season)
    # AND the depth chart confirms he's back in the rotation (top 3), e.g. a starter
    # back from IR fighting for his old spot
    games_weight = rows["games_played"].clip(upper=4) / 4
    back_from_injury = (rows["was_injured"] == 1) & (rows["depth_rank"] <= 3)
    games_weight = games_weight.where(~back_from_injury, 1.0)
    usage = (rows["xfp_l3"].fillna(0) + rows["xfp_szn"].fillna(0)) / 2 * games_weight
    qb_key = rows["is_qb_starter"] * 1000 + rows["attempts_l3"].fillna(0)
    rows["_role_key"] = usage.where(rows["position"] != "QB", qb_key)
    rows["role_rank"] = (rows.groupby(["team", "position"])["_role_key"]
                         .rank(ascending=False, method="first"))
    rows = rows.drop(columns="_role_key")
    for r in (1, 2, 3):
        rows[f"is_role{r}"] = (rows["role_rank"] == r).astype(int)
    return rows


def partial_games_before(data: dict[str, pd.DataFrame], week: int) -> set[tuple[str, int]]:
    """(player_id, week) of games before `week` that a player left early, judged only
    from games before `week` and injury reports published by `week`'s kickoff."""
    pg = data["pg"][data["pg"]["week"] < week]
    if pg.empty:
        return set()
    inj = data["injuries"][data["injuries"]["week"] <= week]
    ros = data["rosters"][data["rosters"]["week"] <= week]
    plays = data["plays"][(data["plays"]["week"] < week) & (data["plays"]["fumble_lost"] == 1)]
    fumbles = (set(zip(plays["rusher_id"].dropna(), plays.loc[plays["rusher_id"].notna(), "week"]))
               | set(zip(plays["receiver_id"].dropna(),
                         plays.loc[plays["receiver_id"].notna(), "week"])))
    flags = availability.flag_partial_games(pg, inj, ros, fumbles)
    found = set(zip(pg.loc[flags, "player_id"], pg.loc[flags, "week"]))
    # your fact corrections in notes.yaml override the detection
    injured, not_injured = data.get("game_corrections", (set(), set()))
    found |= {(p, w) for p, w in injured if w < week}
    return found - not_injured


def features_for_week(data: dict[str, pd.DataFrame], week: int,
                      residuals: pd.DataFrame,
                      left_early: set[tuple[str, int]] | None = None) -> pd.DataFrame:
    pg = data["pg"][data["pg"]["week"] < week]
    plays = data["plays"][data["plays"]["week"] < week]
    ngs = data["ngs"][data["ngs"]["week"] < week]
    status = availability.week_status(data["injuries"], data["rosters"], week)
    rows = candidates(pg, data["games"], week, status)
    for col in ["roster_team", "roster_status", "report_status", "practice_status"]:
        if col not in rows:
            rows[col] = None
    rows = availability.apply_to_candidates(rows)
    if rows.empty:
        return rows

    # a game he left early (injury) is skipped like a missed game, not averaged in
    if left_early:
        full = [(p, w) not in left_early for p, w in zip(pg["player_id"], pg["week"])]
        use = rolling.usage(pg[full], week)
    else:
        use = rolling.usage(pg, week)
    qb_ids = set(rows.loc[rows["position"] == "QB", "player_id"])
    recv, thrown = roles.pass_profile(plays, "receiver_id"), roles.pass_profile(plays, "passer_id")
    pass_prof = pd.concat([thrown[thrown.index.isin(qb_ids)], recv[~recv.index.isin(qb_ids)]])

    by_player = pd.concat([
        use,
        rolling.red_zone(plays, use["games_played"]),
        rolling.expected_points(plays, pg, SCORING),
        pass_prof,
        roles.run_profile(plays),
        roles.qb_vs_blitz(plays),
        defense.player_separation(ngs),
    ], axis=1)
    by_player = by_player[~by_player.index.duplicated()]

    by_def = pd.concat([defense.play_type_deltas(plays), defense.coverage(ngs),
                        defense.pressure(plays), tendencies.defense_faced(plays)], axis=1)

    unavailable = set(status.index[(status["report_status"] == "Out")
                                   | status["roster_status"].isin(availability.UNAVAILABLE_ROSTER)])
    team_qb = qb.team_qb_features(data["qb_depth"], plays, week, unavailable)

    rows = (rows
            .merge(by_player, left_on="player_id", right_index=True, how="left")
            .merge(tendencies.team_offense(plays), left_on="team", right_index=True, how="left")
            .merge(tendencies.team_scoring(data["games"], week), left_on="team",
                   right_index=True, how="left")
            .merge(data["weather"], on="game_id", how="left")
            .merge(team_qb, left_on="team", right_index=True, how="left")
            .merge(data["depth_chart"][data["depth_chart"]["week"] == week]
                   [["player_id", "depth_rank"]], on="player_id", how="left")
            .merge(by_def, left_on="opp", right_index=True, how="left"))
    if not residuals.empty:
        rows = rows.merge(defense.vs_position(residuals), left_on=["opp", "position"],
                          right_index=True, how="left")
    else:
        rows["def_vs_pos"] = float("nan")
    rows["def_vs_pos"] = rows["def_vs_pos"].fillna(0)

    recently_out = availability.recently_unavailable(data["injuries"], data["rosters"], week)
    rows = history.add_history(rows, data["history"])
    rows = rows.copy()  # defragment after the many merges
    rows["was_injured"] = rows["player_id"].isin(
        availability.recently_unavailable(data["injuries"], data["rosters"], week,
                                          lookback=week,  # whole season so far
                                          roster_statuses=frozenset({"RES"}))).astype(int)
    shifts = availability.teammate_shifts(rows, use, pg, recently_out)
    rows = rows.merge(shifts, left_on="team", right_index=True, how="left")
    for col in ["vacated_targets_pg", "vacated_carries_pg", "qb_out",
                "returning_targets_pg", "returning_carries_pg",
                "returning_tgt_eff", "returning_car_eff"]:
        rows[col] = rows[col].fillna(0) if col in rows else 0.0
    # a returning player shouldn't count his own return against himself
    own_return = (((rows["week"] - rows["weeks_since_played"])
                   < rows["team"].map(pg.groupby("team")["week"].max()))
                  & (rows["games_played"] >= 2) & rows["player_id"].isin(recently_out))
    rows["is_returning"] = own_return.astype(int)
    rows["returning_targets_pg"] -= rows["targets_szn"].fillna(0).where(own_return, 0)
    rows["returning_carries_pg"] -= rows["carries_szn"].fillna(0).where(own_return, 0)
    rows["returning_adj"] = availability.returning_adjustment(rows, pg, SCORING)
    rows["vacated_gain"] = availability.vacated_gain(rows, use, pg, SCORING)
    return _matchups(rows)


def build(conn: sqlite3.Connection, season: int = SEASON) -> pd.DataFrame:
    """Feature rows for every week from 2 through the week after the latest loaded week."""
    data = load(conn, season)
    if data["pg"].empty:
        return pd.DataFrame()
    last = int(data["pg"]["week"].max())
    actual = data["pg"].set_index(["player_id", "week"])["points"]

    built: list[pd.DataFrame] = []
    for week in range(2, last + 2):
        # games a player left early (injury), as known before this week's kickoff:
        # skipped in his averages, in defense ratings, and as training targets
        left_early = partial_games_before(data, week)
        if built:  # last week's games get their flag now, once, and keep it
            b = built[-1]
            b["partial"] = [int((p, w) in left_early) for p, w in zip(b["player_id"], b["week"])]
        prior = pd.concat(built) if built else pd.DataFrame()
        if not prior.empty:
            keep = [(p, w) not in left_early for p, w in zip(prior["player_id"], prior["week"])]
            residuals = (prior[keep].assign(resid=lambda d: d["actual"] - d["points_l3"])
                         [["opp", "position", "resid"]])
        else:
            residuals = prior
        rows = features_for_week(data, week, residuals, left_early)
        if rows.empty:
            continue
        idx = pd.MultiIndex.from_arrays([rows["player_id"], rows["week"]])
        rows["actual"] = actual.reindex(idx).to_numpy()
        rows["partial"] = 0  # unknown until next week is projected
        built.append(rows)
    return pd.concat(built, ignore_index=True) if built else pd.DataFrame()
