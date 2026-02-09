"""Tests for xP prediction heuristic."""

import pandas as pd
import pytest

from fpl.xp import HeuristicPredictor, DIFFICULTY_MULTIPLIER


def _make_player_df():
    return pd.DataFrame([{
        "element_id": 1,
        "team": 1,
        "chance_of_playing": 1.0,
        "points_per_game": "5.0",
        "form": "5.0",
    }])


def _make_fixtures_df(gameweek: int, team_h: int = 1, difficulty: int = 3):
    return pd.DataFrame([{
        "event": gameweek,
        "team_h": team_h,
        "team_a": 2,
        "team_h_difficulty": difficulty,
        "team_a_difficulty": 3,
    }])


def test_heuristic_uses_ppg_fallback():
    """Without player history, should use points_per_game from bootstrap."""
    predictor = HeuristicPredictor()
    players_df = _make_player_df()
    fixtures_df = _make_fixtures_df(10, difficulty=3)

    result = predictor.predict(players_df, fixtures_df, gameweek=10, horizon=1)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["element_id"] == 1
    assert row["event_id"] == 10
    # ppg=5.0, difficulty=3 (multiplier=1.0), cop=1.0 -> xp=5.0
    assert row["xp"] == 5.0


def test_heuristic_fixture_difficulty_adjustment():
    """Easier fixtures should increase xP, harder should decrease."""
    predictor = HeuristicPredictor()
    players_df = _make_player_df()

    results = {}
    for diff in [1, 3, 5]:
        fixtures_df = _make_fixtures_df(10, difficulty=diff)
        result = predictor.predict(players_df, fixtures_df, gameweek=10, horizon=1)
        results[diff] = result.iloc[0]["xp"]

    assert results[1] > results[3] > results[5]


def test_heuristic_blank_gameweek():
    """No fixture for the team should result in xP=0."""
    predictor = HeuristicPredictor()
    players_df = _make_player_df()
    # Fixture is for teams 5 and 6, not team 1
    fixtures_df = pd.DataFrame([{
        "event": 10, "team_h": 5, "team_a": 6,
        "team_h_difficulty": 3, "team_a_difficulty": 3,
    }])

    result = predictor.predict(players_df, fixtures_df, gameweek=10, horizon=1)
    assert result.iloc[0]["xp"] == 0.0


def test_heuristic_injury_discount():
    """Injured player (chance_of_playing < 1) should have reduced xP."""
    predictor = HeuristicPredictor()

    healthy = pd.DataFrame([{
        "element_id": 1, "team": 1, "chance_of_playing": 1.0, "points_per_game": "5.0",
    }])
    injured = pd.DataFrame([{
        "element_id": 1, "team": 1, "chance_of_playing": 0.5, "points_per_game": "5.0",
    }])
    fixtures_df = _make_fixtures_df(10, difficulty=3)

    xp_healthy = predictor.predict(healthy, fixtures_df, 10, 1).iloc[0]["xp"]
    xp_injured = predictor.predict(injured, fixtures_df, 10, 1).iloc[0]["xp"]

    assert xp_injured == xp_healthy * 0.5


def test_heuristic_double_gameweek():
    """Two fixtures in a gameweek should average multipliers, not sum xP."""
    predictor = HeuristicPredictor()
    players_df = _make_player_df()

    fixtures_df = pd.DataFrame([
        {
            "event": 10,
            "team_h": 1,
            "team_a": 2,
            "team_h_difficulty": 2,  # 1.05
            "team_a_difficulty": 3,
        },
        {
            "event": 10,
            "team_h": 3,
            "team_a": 1,
            "team_h_difficulty": 3,
            "team_a_difficulty": 4,  # 0.90
        },
    ])

    result = predictor.predict(players_df, fixtures_df, gameweek=10, horizon=1)
    xp = result.iloc[0]["xp"]

    # base_xp = 5.0, avg multiplier = (1.05 + 0.90) / 2 = 0.975
    avg_mult = (DIFFICULTY_MULTIPLIER[2] + DIFFICULTY_MULTIPLIER[4]) / 2
    assert xp == round(5.0 * avg_mult, 2)
