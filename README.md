# Fantasy Point Projector

A side project to predict weekly fantasy football points for QBs, RBs, WRs and TEs, using data from the 2026 NFL season.

The data comes from nflverse and is stored in a local SQLite database.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Usage

Load the season so far:

```
python scripts/load_season.py
```

Update a single week:

```
python scripts/update_week.py --week 12
```

Projections for a week (matchup model by default; `--model baseline` for the simple average):

```
python scripts/project_week.py --week 13
```

Look up a player (projection, matchup breakdown, game log):

```
python scripts/player_menu.py
```

Compare models walk-forward:

```
python scripts/evaluate_models.py --importance
```

Run tests:

```
pytest
```

## How projections work

- **Baseline:** average fantasy points over a player's last 3 games played (byes and injuries skipped).
- **Matchup model:** Ridge regression trained only on earlier weeks, using usage (snaps, targets,
  carries, red-zone touches), the opponent (points allowed vs. position, EPA allowed by pass
  depth/direction, screens, play action, run direction/gap), a coverage proxy (Next Gen Stats
  cushion and separation), game script (spread, implied totals, pass rate over expected,
  how much a team throws when trailing), Vegas-scaled production, weather, and QB quality
  (this week's depth-chart starter rated by EPA/dropback, with backups starting from the
  backup average; inexperienced QBs vs. defenses that blitz, sack and intercept).
- Players ruled Out, on IR, or inactive are dropped; traded players move to their new team.
- Prior seasons (`prior_seasons` in config.yaml, default 2024-2025) add each player's
  history: points per game, usage, yards per touch. Rookies fall back to this season.

Man/zone coverage and route data aren't published for 2026, so FTN charting and Next Gen Stats
stand in for them.

## Status

Data loading, baseline, matchup model, and player lookup work. Next: injury reports.
