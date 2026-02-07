import pandas as pd
import pytest

from fpl.backtest import build_fixtures_from_history, compute_metrics


def test_build_fixtures_from_history_dedup():
    fpl_hist = pd.DataFrame(
        {
            "gw": [1, 1, 1, 1],
            "team": [1, 1, 2, 2],
            "opponent_team": [2, 2, 1, 1],
            "was_home": [True, True, False, False],
        }
    )

    fixtures = build_fixtures_from_history(fpl_hist)
    assert len(fixtures) == 1
    row = fixtures.iloc[0]
    assert row["event"] == 1
    assert row["team_h"] == 1
    assert row["team_a"] == 2
    assert row["team_h_difficulty"] == 3
    assert row["team_a_difficulty"] == 3


def test_build_fixtures_from_history_team_names():
    fpl_hist = pd.DataFrame(
        {
            "gw": [1, 1],
            "team": ["Brighton", "Brighton"],
            "opponent_team": ["Arsenal", "Arsenal"],
            "was_home": [True, True],
        }
    )

    fixtures = build_fixtures_from_history(fpl_hist)
    assert len(fixtures) == 1
    assert fixtures.iloc[0]["team_h"] != fixtures.iloc[0]["team_a"]


def test_compute_metrics_basic():
    pred_df = pd.DataFrame(
        {
            "element_id": [1, 2, 3],
            "xp": [5.0, 2.0, 1.0],
        }
    )
    actual_df = pd.DataFrame(
        {
            "element_id": [1, 2],
            "actual": [4.0, 0.0],
        }
    )

    metrics = compute_metrics(pred_df, actual_df, top_n=1)
    assert metrics["mae"] == pytest.approx(4.0 / 3.0, rel=1e-6)
    assert metrics["rmse"] == pytest.approx(2.0**0.5, rel=1e-6)
    assert metrics["top_n_points"] == pytest.approx(4.0, rel=1e-6)
    assert -1.0 <= metrics["spearman"] <= 1.0
