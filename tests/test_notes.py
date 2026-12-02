import pandas as pd
import pytest

from fantasy_projector import notes


def _df():
    return pd.DataFrame({
        "player_name": ["Deebo Samuel Sr.", "Kyren Williams", "Blake Corum", "Out Guy"],
        "projection": [8.0, 15.0, 10.0, 0.0],
        "floor": [2.0, 8.0, 4.0, 0.0],
        "ceiling": [16.0, 25.0, 18.0, 0.0],
    })


NOTES = [
    {"player": "Deebo Samuel", "note": "gadget", "adjust": 2, "widen": 1.5, "start": 13},
    {"player": "Kyren Williams", "note": "hurt", "adjust": "-20%", "start": 13, "end": 14},
    {"player": "Out Guy", "note": "x", "adjust": 5},
]


def test_points_percent_and_widen():
    out = notes.apply(_df(), 13, NOTES).set_index("player_name")
    deebo = out.loc["Deebo Samuel Sr."]
    assert deebo.projection == 10.0 and deebo.model_projection == 8.0
    # range widened 1.5x around the new projection: 6 below -> 9, 8 above -> 12
    assert deebo.floor == 1.0 and deebo.ceiling == 22.0
    assert out.loc["Kyren Williams", "projection"] == pytest.approx(12.0)
    assert out.loc["Blake Corum", "projection"] == 10.0  # no note
    assert out.loc["Blake Corum", "note"] == ""


def test_game_corrections(tmp_path):
    path = tmp_path / "notes.yaml"
    path.write_text("injured_games:\n  - player: Colston Loveland\n    week: 12\n"
                    "not_injured_games:\n  - player: Kyren Williams\n    week: 9\n")
    pg = pd.DataFrame({"player_id": ["te", "te", "rb"], "week": [11, 12, 9],
                       "player_name": ["Colston Loveland", "Colston Loveland", "Kyren Williams"]})
    injured, not_injured = notes.game_corrections(pg, path)
    assert injured == {("te", 12)}
    assert not_injured == {("rb", 9)}


def test_week_window_and_not_playing():
    out = notes.apply(_df(), 12, NOTES).set_index("player_name")
    assert out.loc["Deebo Samuel Sr.", "projection"] == 8.0  # before start
    out = notes.apply(_df(), 15, NOTES).set_index("player_name")
    assert out.loc["Kyren Williams", "projection"] == 15.0  # after end
    assert out.loc["Out Guy", "projection"] == 0.0  # a note can't make a bye/out player score
