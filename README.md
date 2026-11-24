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

Run tests:

```
pytest
```

## Status

Work in progress. Data loading works; the model is not built yet.
