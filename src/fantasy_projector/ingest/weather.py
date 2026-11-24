"""Game-time weather from Open-Meteo (free, no API key).

nflverse's weather fields are mostly empty for 2026, so this looks up hourly
temperature, wind and precipitation at each stadium for the kickoff window.
Past games use recorded weather; upcoming games (up to ~2 weeks out) use the
forecast, which is what you'd actually know before setting a lineup.

Indoor games (dome / closed roof) get temp 70, no wind, no rain.
"""
import datetime as dt

import nflreadpy as nfl
import pandas as pd
import polars as pl
import requests

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = "temperature_2m,wind_speed_10m,precipitation"
INDOOR_ROOFS = {"dome", "closed"}
GAME_HOURS = 3  # average over the kickoff hour and the next 3

# Home stadium coordinates by team
TEAM_COORDS = {
    "ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4008), "BAL": (39.2780, -76.6227),
    "BUF": (42.7738, -78.7870), "CAR": (35.2258, -80.8528), "CHI": (41.8623, -87.6167),
    "CIN": (39.0955, -84.5161), "CLE": (41.5061, -81.6995), "DAL": (32.7473, -97.0945),
    "DEN": (39.7439, -105.0201), "DET": (42.3400, -83.0456), "GB": (44.5013, -88.0622),
    "HOU": (29.6847, -95.4107), "IND": (39.7601, -86.1639), "JAX": (30.3239, -81.6373),
    "KC": (39.0489, -94.4839), "LV": (36.0909, -115.1833), "LAC": (33.9535, -118.3392),
    "LA": (33.9535, -118.3392), "MIA": (25.9580, -80.2389), "MIN": (44.9737, -93.2575),
    "NE": (42.0909, -71.2643), "NO": (29.9511, -90.0812), "NYG": (40.8135, -74.0745),
    "NYJ": (40.8135, -74.0745), "PHI": (39.9008, -75.1675), "PIT": (40.4468, -80.0158),
    "SF": (37.4030, -121.9700), "SEA": (47.5952, -122.3316), "TB": (27.9759, -82.5033),
    "TEN": (36.1665, -86.7713), "WAS": (38.9077, -76.8645),
}
# Neutral-site stadiums with weather exposure (indoor ones don't need coordinates)
NEUTRAL_COORDS = {
    "Maracana Stadium": (-22.9122, -43.2302),
    "Tottenham Hotspur Stadium": (51.6043, -0.0664),
    "Wembley Stadium": (51.5560, -0.2796),
    "Estadio Banorte": (19.3029, -99.1505),
    "Estadio Azteca": (19.3029, -99.1505),
}


def _hourly(lat: float, lon: float, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Hourly weather in US Eastern time (nflverse kickoff times are Eastern)."""
    today = dt.date.today()
    params = {"latitude": lat, "longitude": lon, "hourly": HOURLY,
              "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
              "precipitation_unit": "inch", "timezone": "America/New_York"}
    frames = []
    # the forecast API covers the last ~90 days and the next 16; older dates need the archive
    split = max(start, today - dt.timedelta(days=90))
    if start < split:
        frames.append((ARCHIVE_URL, start, min(end, split - dt.timedelta(days=1))))
    if split <= end:
        frames.append((FORECAST_URL, split, min(end, today + dt.timedelta(days=15))))
    out = []
    for url, s, e in frames:
        if s > e:
            continue
        r = requests.get(url, params={**params, "start_date": s.isoformat(),
                                      "end_date": e.isoformat()}, timeout=30)
        r.raise_for_status()
        out.append(pd.DataFrame(r.json()["hourly"]))
    if not out:
        return pd.DataFrame(columns=["time", "temperature_2m", "wind_speed_10m", "precipitation"])
    h = pd.concat(out, ignore_index=True)
    h["time"] = pd.to_datetime(h["time"])
    return h


def fetch_weather(season: int) -> pd.DataFrame:
    """One row per regular-season game: indoor flag, temp (F), wind (mph), precip (in/hr)."""
    sched = (nfl.load_schedules([season]).filter(pl.col("game_type") == "REG")
             .select("game_id", "season", "week", "gameday", "gametime", "home_team",
                     "location", "roof", "stadium").to_pandas())
    sched["kickoff"] = pd.to_datetime(sched["gameday"] + " " + sched["gametime"].fillna("13:00"))
    sched["indoor"] = sched["roof"].isin(INDOOR_ROOFS).astype(int)

    def coords(g: pd.Series):
        if g["location"] == "Neutral":
            return NEUTRAL_COORDS.get(g["stadium"])
        return TEAM_COORDS.get(g["home_team"])

    sched["coords"] = sched.apply(coords, axis=1)
    outdoor = sched[(sched["indoor"] == 0) & sched["coords"].notna()]

    rows = []
    for (lat, lon), games in outdoor.groupby("coords"):
        start = games["kickoff"].min().date()
        end = games["kickoff"].max().date()
        hourly = _hourly(lat, lon, start, end)
        for _, g in games.iterrows():
            window = hourly[(hourly["time"] >= g["kickoff"].floor("h"))
                            & (hourly["time"] <= g["kickoff"].floor("h")
                               + pd.Timedelta(hours=GAME_HOURS))]
            if window["temperature_2m"].notna().any():
                rows.append({"game_id": g["game_id"],
                             "temp": window["temperature_2m"].mean(),
                             "wind": window["wind_speed_10m"].mean(),
                             "precip": window["precipitation"].sum()})
    weather = pd.DataFrame(rows, columns=["game_id", "temp", "wind", "precip"])

    out = sched[["game_id", "season", "week", "indoor"]].merge(weather, on="game_id", how="left")
    indoor = out["indoor"] == 1
    out.loc[indoor, ["temp", "wind", "precip"]] = [70.0, 0.0, 0.0]
    return out
