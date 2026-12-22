# Fantasy Point Projector

Weekly fantasy football projections for QBs, RBs, WRs and TEs. Each player gets a projection, a floor and a ceiling.

```
       player_name team role opp  floor  projection  ceiling
      Jahmyr Gibbs  DET  RB1 ATL   15.9        27.1     43.1
     Jonah Coleman  DEN  RB1 MIA   11.8        21.6     35.6
    Bijan Robinson  ATL  RB1 DET   12.5        21.6     34.6
```

It runs locally, stores its data in SQLite, and needs no API keys.

## Setup

Requires Python 3.11 or newer.

```
git clone https://github.com/RobertBTudor/fantasy-point-projector.git
cd fantasy-point-projector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/load_season.py
```

On a Mac, if LightGBM fails to load, run `brew install libomp`.

## Usage

| Task | Command |
|---|---|
| Open the dashboard (search players, compare, rankings, lineup) | `python scripts/dashboard.py` |
| Rank players for a week | `python scripts/project_week.py --week 13` |
| Look up a player | `python scripts/player_menu.py` |
| Project a lineup | `python scripts/my_lineup.py --week 13` |
| Load a finished week | `python scripts/update_week.py --week 13` |
| Refresh injuries, depth charts and weather | `python scripts/refresh_news.py` |
| Check accuracy | `python scripts/evaluate_models.py` |
| Run the tests | `pytest` |

## Make it yours

- `config.yaml`: season and league scoring (PPR by default).
- `lineup.yaml`: a sample lineup. Replace it with your own.
- `notes.yaml`: manual adjustments to players. The sample notes are active, so replace or delete them.

## How it works

A ridge regression model predicts each player's points from recent usage, past seasons, betting lines, quarterback quality, the opponent and the weather. Simple rules then adjust for injured and returning teammates. The floor and ceiling come from how far off past projections were: a player should land below his floor, or above his ceiling, about one week in ten each.

## Accuracy

Average miss in PPR points for each team's top two players at each position, 2026 weeks 5-12. Every week is projected using only earlier games.

| Position | Average of last 5 games | This model |
|---|---|---|
| QB | 6.72 | **6.16** |
| RB | 5.72 | **5.43** |
| WR | 5.96 | **5.65** |
| TE | 4.51 | **4.09** |
| All | 5.64 | **5.26** |

Some settings were chosen using these same weeks, so expect slightly larger misses on new ones.

## Data

[nflverse](https://github.com/nflverse) (stats, play-by-play, injuries, rosters, depth charts, and charting by FTN Data) and [Open-Meteo](https://open-meteo.com) (weather). The optional `--espn` flag compares against ESPN's projections through an unofficial endpoint that may stop working.
