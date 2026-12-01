"""Matchup model: usage + opponent + play-type matchups + game script.

Trained walk-forward: to project week W it trains only on weeks before W.
"""
import sqlite3

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fantasy_projector.config import MIN_TRAIN_WEEK, POSITIONS, SEASON
from fantasy_projector.features.build import build
from fantasy_projector.features.history import PREV_FEATURES, ROLE_FEATURES
from fantasy_projector.models import intervals

FEATURES = [
    # recent usage and production
    "points_l3", "points_l5", "points_szn", "points_std", "games_played",
    "weeks_since_played", "targets_l3", "targets_szn", "receptions_l3", "carries_l3",
    "carries_szn", "attempts_l3", "snap_pct_l3", "snap_pct_szn", "target_share_l3",
    "air_yards_share_l3", "wopr_l3", "rec_air_yards_l3", "rz_targets_pg", "rz_carries_pg",
    "adot", "tgt_depth_deep", "tgt_pass_type_screen",
    # opponent (overall strength -- def_vs_pos, pass/run EPA allowed -- is applied as a
    # separate direction-locked matchup adjustment instead; see project())
    "def_cushion", "def_separation",
    "player_separation", "def_blitz_rate", "def_pass_oe_faced",
    # play-type matchups (player's usage x defense's weakness)
    "matchup_depth", "matchup_pass_dir", "matchup_pass_type", "matchup_run_dir",
    "matchup_run_gap", "qb_blitz_matchup",
    # game script
    "spread_team", "implied", "opp_implied", "total", "home", "team_pass_oe",
    "team_trailing_boost", "team_plays_pg", "team_pass_att_pg", "script_pass",
    # Vegas scaling of the player's own production
    "vegas_ratio", "vegas_proj", "vegas_proj_l3",
    # weather (strong wind hurts passing; rain)
    "high_wind_x_pass", "precip",
    # QB quality: this week's starter, his rating, change vs. recent QBs, and how an
    # inexperienced QB handles a defense that blitzes, sacks and intercepts
    "is_qb_starter", "qb_rating", "qb_rating_x_share", "qb_change_x_targets",
    "qb_is_backup", "pressure_matchup", "starter_blitz_matchup", "qb_turnover_risk",
    # role: usage rank within team + position (1 = top), plus the official depth chart
    "is_role1", "is_role2", "is_role3", "role_rank", "depth_rank_filled",
    # prior-season history (config: prior_seasons), plus a role-aware version: past
    # efficiency x this season's volume, and how similar his role is to before
    *PREV_FEATURES, *ROLE_FEATURES,
    *[f"is_{p}" for p in POSITIONS],
]

# Built and shown in the player menu, but not in the model yet: on weeks 5-11 they
# didn't measurably improve accuracy (too few injured player-weeks to learn from).
# Re-test with: python scripts/evaluate_models.py --groups
OPTIONAL_GROUPS = {
    "injuries": ["is_questionable", "practice_dnp", "practice_limited"],
    "teammates": ["vacated_tgt_x_share", "vacated_car_x_share", "qb_out_x_pass",
                  "returning_targets_pg", "returning_carries_pg"],
    "weather_raw": ["indoor", "temp", "wind"],
    "xfp": ["xfp_szn", "xfp_l3", "xfp_rz_pg", "xfp_vegas", "points_over_xfp"],
    # as regular model inputs these got backwards weights; they're used via the
    # matchup adjustment instead
    "opp_strength": ["def_vs_pos", "def_pass_epa", "def_run_epa"],
}

COLUMNS = ["player_id", "player_name", "position", "team", "opp", "games",
           "points_l3", "projection"]


def _make_model(kind: str):
    if kind == "lgbm":
        return lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
            verbose=-1, random_state=0,
        )
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RidgeCV(alphas=np.logspace(-1, 3, 20)))
    raise ValueError(f"unknown model kind: {kind}")


class MatchupModel:
    """Builds features once, then projects any week by training on earlier weeks."""

    def __init__(self, conn: sqlite3.Connection, season: int = SEASON, kind: str = "ridge",
                 features: list[str] | None = None, frame: pd.DataFrame | None = None,
                 returning_adj: float = 1.0, calibrate: bool = True,
                 usage_anchor: float = 0.25, train_max_role: int | None = 3,
                 calib_max_role: int | None = None, matchup_adj: bool = True,
                 anchor_eff_games: float | None = None, vacated_eff: float = 0.3):
        """`returning_adj` scales the fixed returning-teammate rule (0 turns it off).
        `calibrate` applies the usage calibration to non-QBs (see `_calibration`).
        `usage_anchor` is how far non-QB projections are pulled toward xFP (0 = off)."""
        self.season, self.kind = season, kind
        self.features = features or FEATURES
        self.returning_adj = returning_adj
        self.calibrate = calibrate
        self.usage_anchor = usage_anchor
        # focus on real roles: train / calibrate only on players at or above this
        # team-position usage rank (None = everyone)
        self.train_max_role = train_max_role
        self.calib_max_role = calib_max_role
        self.frame = build(conn, season) if frame is None else frame
        self.matchup_adj = matchup_adj
        # efficiency credit in the usage anchor: games needed for half credit (None = off)
        self.anchor_eff_games = anchor_eff_games
        # backups inheriting an out starter's workload, as a fraction of league-average
        # value (0 = rule off). 0.3 tested best on weeks 5-12: the backup's promotion to
        # RB1/WR1 in role_rank already captures much of the bump, and backups are less
        # efficient, so only ~30% of the vacated workload's value is added on top.
        self.vacated_eff = vacated_eff
        self.last_model = None
        self._raw_cache: dict[int, pd.DataFrame] = {}
        self._adj_cache: dict[int, pd.DataFrame] = {}

    def training_rows(self, week: int) -> pd.DataFrame:
        f = self.frame
        rows = f[(f["week"] >= MIN_TRAIN_WEEK) & (f["week"] < week) & f["actual"].notna()]
        if "partial" in rows:  # games cut short by injury aren't a fair training target
            rows = rows[rows["partial"] == 0]
        if self.train_max_role and "role_rank" in rows:
            rows = rows[rows["role_rank"] <= self.train_max_role]
        return rows

    def _raw(self, week: int) -> pd.DataFrame:
        """Uncalibrated projections for `week`, trained on earlier weeks (cached)."""
        if week in self._raw_cache:
            return self._raw_cache[week]
        train = self.training_rows(week)
        out = self.frame[self.frame["week"] == week].copy()
        if train.empty or out.empty:
            return out.assign(projection=pd.Series(dtype=float))
        model = _make_model(self.kind)
        model.fit(train[self.features], train["actual"])
        self.last_model = model
        pred = model.predict(out[self.features])
        # fixed rule (not learned): teammates returning from injury take back their share
        if "returning_adj" in out:
            pred = pred - self.returning_adj * out["returning_adj"].fillna(0).to_numpy()
        # fixed rule: backups inherit an injured starter's workload, at reduced
        # efficiency (they're usually less skilled than the player they replace)
        if self.vacated_eff and "vacated_gain" in out:
            pred = pred + self.vacated_eff * out["vacated_gain"].fillna(0).to_numpy()
        out["projection"] = np.clip(pred, 0, None)
        self._raw_cache[week] = out
        return out

    def _calibration(self, week: int) -> tuple[float, float] | None:
        """(a, b) so that actual ~ a + b * projection, for non-QBs, from past weeks.

        The model pulls everyone toward the middle (backups too high, workhorses too
        low); fitting the model's own past out-of-sample misses spreads projections
        back out. Only weeks before `week` are used. QBs score on a different scale and
        are left alone.
        """
        past = [self._raw(w) for w in range(MIN_TRAIN_WEEK + 1, week)]
        past = pd.concat(past) if past else pd.DataFrame()
        if past.empty:
            return None
        past = past[past["actual"].notna() & (past["position"] != "QB")]
        if self.calib_max_role and "role_rank" in past:
            past = past[past["role_rank"] <= self.calib_max_role]
        if len(past) < 200:
            return None
        b, a = np.polyfit(past["projection"], past["actual"], 1)
        return a, b

    def _adjusted(self, week: int) -> pd.DataFrame:
        """Projections after calibration and usage anchor, before the matchup
        adjustment (cached, unrounded)."""
        if week in self._adj_cache:
            return self._adj_cache[week]
        out = self._raw(week)
        if out.empty or out["projection"].isna().all():
            return out
        out = out.copy()
        non_qb = out["position"] != "QB"
        cal = self._calibration(week) if self.calibrate else None
        if cal is not None:
            a, b = cal
            out.loc[non_qb, "projection"] = np.clip(a + b * out.loc[non_qb, "projection"],
                                                    0, None)
        # usage anchor (fixed rule): pull non-QBs part of the way toward what their
        # targets/carries are worth (xFP), so low-usage players can't project high
        if self.usage_anchor and "xfp_l3" in out:
            xfp = (out["xfp_l3"] + out["xfp_szn"]) / 2
            if self.anchor_eff_games:
                # some players reliably beat (or miss) what their usage is worth --
                # gadget players with big runs after the catch, or receivers stuck with
                # an inaccurate QB. Credit that efficiency, more as games back it up.
                gp = out["games_played"]
                eff = (out["points_szn"] - out["xfp_szn"]).fillna(0)
                xfp = xfp + eff * gp / (gp + self.anchor_eff_games)
            anchor = xfp * out["vegas_ratio"].fillna(1).clip(0.7, 1.3)
            pull = non_qb & anchor.notna()
            out.loc[pull, "projection"] = ((1 - self.usage_anchor) * out.loc[pull, "projection"]
                                           + self.usage_anchor * anchor[pull])
        self._adj_cache[week] = out
        return out

    def _matchup_slopes(self, week: int) -> dict[str, float]:
        """Per position: points per point of `def_vs_pos`, learned from past misses.

        Fits (actual - projection) ~ def_vs_pos on weeks before `week` (role 1-3
        players), and keeps the slope between 0 and 1 so a tough defense can only lower
        a projection and the adjustment can't exceed the defense's own track record.
        """
        past = [self._adjusted(w) for w in range(MIN_TRAIN_WEEK + 1, week)]
        past = pd.concat(past) if past else pd.DataFrame()
        slopes = {}
        if past.empty or "def_vs_pos" not in past:
            return slopes
        past = past[past["actual"].notna() & (past["role_rank"] <= 3)]
        for pos, g in past.groupby("position"):
            tough = g["def_vs_pos"].clip(upper=0)
            if len(g) >= 100 and tough.std() > 0:
                slope = np.polyfit(tough, g["actual"] - g["projection"], 1)[0]
                slopes[pos] = float(np.clip(slope, 0, 1))
        return slopes

    def project(self, conn: sqlite3.Connection | None = None, week: int = 0,
                season: int | None = None) -> pd.DataFrame:
        """Same shape as baseline.project, plus opp and the baseline (points_l3)."""
        out = self._adjusted(week)
        if out.empty or out["projection"].isna().all():
            return pd.DataFrame(columns=COLUMNS)
        out = out.copy()
        # matchup adjustment: how players at this position have done vs. this defense,
        # weighted by how much that has actually predicted misses in past weeks. Tough
        # defenses only: shutting down good players week after week is a skill, while a
        # "soft" record is often one blowout or garbage time and didn't carry forward.
        out["matchup_adj"] = 0.0
        if self.matchup_adj:
            slopes = self._matchup_slopes(week)
            out["matchup_adj"] = (out["position"].map(slopes).fillna(0)
                                  * out["def_vs_pos"].fillna(0).clip(upper=0))
            out["projection"] = np.clip(out["projection"] + out["matchup_adj"], 0, None)
        out["projection"] = out["projection"].round(1)
        out["games"] = out["games_played"]
        if "vacated_gain" in out:
            out["vacated_adj"] = (self.vacated_eff * out["vacated_gain"].fillna(0)).round(1)
        extra = [c for c in ["xfp_l3", "xfp_szn", "xfp_rz_pg", "returning_adj", "vacated_adj",
                             "depth_rank", "matchup_adj", "def_vs_pos"] if c in out]
        return out.sort_values("projection", ascending=False).reset_index(drop=True)[
            COLUMNS + [c for c in FEATURES + extra if c not in COLUMNS]]

    def project_with_range(self, week: int) -> pd.DataFrame:
        """project() plus floor (10th percentile) and ceiling (90th percentile).

        The range comes from the model's own misses in earlier weeks only.
        """
        out = self.project(None, week)
        if out.empty:
            return out.assign(floor=pd.Series(dtype=float), ceiling=pd.Series(dtype=float))
        past = []
        for w in range(MIN_TRAIN_WEEK + 1, week):
            p = self.project(None, w)
            if not p.empty:
                past.append(p.merge(self.frame.loc[self.frame["week"] == w,
                                                   ["player_id", "actual"]], on="player_id"))
        past = pd.concat(past) if past else pd.DataFrame()
        if past.empty:
            return out.assign(floor=np.nan, ceiling=np.nan)
        past = past[past["role_rank"] <= 3]  # the players that matter
        return intervals.apply(out, intervals.fit(past))

    def importance(self, week: int, top: int = 15) -> pd.Series:
        """Gain-based feature importance from a LightGBM fit on weeks before `week`."""
        train = self.training_rows(week)
        model = _make_model("lgbm").fit(train[FEATURES], train["actual"])
        imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
        return (imp / imp.sum()).sort_values(ascending=False).head(top).round(3)
