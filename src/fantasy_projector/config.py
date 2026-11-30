"""Loads config.yaml and .env. Everything else imports settings from here."""
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

with open(ROOT / "config.yaml") as f:
    _cfg = yaml.safe_load(f)

SEASON: int = _cfg["season"]
PRIOR_SEASONS: list[int] = _cfg.get("prior_seasons", [])
DB_PATH: Path = ROOT / _cfg["db_path"]
MIN_TRAIN_WEEK: int = _cfg["min_train_week"]
POSITIONS: list[str] = _cfg["positions"]
SCORING: dict[str, float] = _cfg["scoring"]
