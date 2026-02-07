import numpy as np
import pandas as pd
import pytest

from fpl.backtest import (
    _coerce_team_columns,
    _mask_future_fixture_scores,
    _pick_xi_and_captain,
    _select_initial_squad,
    build_fixtures_from_history,
    compute_metrics,
)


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


def test_build_fixtures_from_history_includes_scores():
    fpl_hist = pd.DataFrame(
        {
            "gw": [1, 1],
            "team": [1, 2],
            "opponent_team": [2, 1],
            "was_home": [True, False],
            "team_h_score": [2, 2],
            "team_a_score": [1, 1],
            "date": pd.to_datetime(["2025-08-15", "2025-08-15"]),
        }
    )
    fixtures = build_fixtures_from_history(fpl_hist)
    assert len(fixtures) == 1
    row = fixtures.iloc[0]
    assert row["team_h_score"] == 2
    assert row["team_a_score"] == 1
    assert pd.notna(row["kickoff_time"])


def test_mask_future_fixture_scores():
    fixtures = pd.DataFrame(
        {
            "event": [1, 2, 3],
            "team_h": [1, 1, 1],
            "team_a": [2, 3, 4],
            "team_h_score": [2.0, 1.0, 3.0],
            "team_a_score": [0.0, 2.0, 1.0],
        }
    )
    masked = _mask_future_fixture_scores(fixtures, gameweek=2)
    assert masked.loc[masked["event"] == 1, "team_h_score"].iloc[0] == 2.0
    assert np.isnan(masked.loc[masked["event"] == 2, "team_h_score"].iloc[0])
    assert np.isnan(masked.loc[masked["event"] == 3, "team_a_score"].iloc[0])


def test_initial_squad_and_xi_selection():
    rows = []
    # 2 GKP
    rows.extend(
        [
            {"element_id": 1, "team": 1, "element_type": 1, "now_cost": 50},
            {"element_id": 2, "team": 2, "element_type": 1, "now_cost": 50},
        ]
    )
    # 6 DEF (id 8 is low-xP extra)
    rows.extend(
        [
            {"element_id": 3, "team": 1, "element_type": 2, "now_cost": 45},
            {"element_id": 4, "team": 2, "element_type": 2, "now_cost": 45},
            {"element_id": 5, "team": 3, "element_type": 2, "now_cost": 45},
            {"element_id": 6, "team": 4, "element_type": 2, "now_cost": 45},
            {"element_id": 7, "team": 5, "element_type": 2, "now_cost": 45},
            {"element_id": 8, "team": 6, "element_type": 2, "now_cost": 45},
        ]
    )
    # 6 MID (id 14 is low-xP extra)
    rows.extend(
        [
            {"element_id": 9, "team": 1, "element_type": 3, "now_cost": 70},
            {"element_id": 10, "team": 2, "element_type": 3, "now_cost": 70},
            {"element_id": 11, "team": 3, "element_type": 3, "now_cost": 70},
            {"element_id": 12, "team": 4, "element_type": 3, "now_cost": 70},
            {"element_id": 13, "team": 5, "element_type": 3, "now_cost": 70},
            {"element_id": 14, "team": 6, "element_type": 3, "now_cost": 70},
        ]
    )
    # 3 FWD
    rows.extend(
        [
            {"element_id": 15, "team": 7, "element_type": 4, "now_cost": 75},
            {"element_id": 16, "team": 8, "element_type": 4, "now_cost": 75},
            {"element_id": 17, "team": 9, "element_type": 4, "now_cost": 75},
        ]
    )
    players_df = pd.DataFrame(rows)

    xp_rows = []
    for pid in players_df["element_id"]:
        xp = 5.0
        if pid in (8, 14):
            xp = 0.1
        if pid == 10:
            xp = 9.0
        xp_rows.append({"element_id": pid, "event_id": 1, "xp": xp})
    xp_df = pd.DataFrame(xp_rows)

    squad_ids, bank = _select_initial_squad(
        players_df=players_df,
        xp_df=xp_df,
        gw_start=1,
        horizon=1,
        decay=0.95,
        budget=1000,
        composition={"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
        max_per_team=3,
    )
    assert len(squad_ids) == 15
    assert bank >= 0
    assert 8 not in squad_ids
    assert 14 not in squad_ids

    xi, captain = _pick_xi_and_captain(
        squad_ids=squad_ids,
        players_df=players_df,
        xp_df=xp_df,
        gameweek=1,
    )
    assert len(xi) == 11
    assert captain in xi


def test_coerce_team_columns_mixed_name_and_id(tmp_path, monkeypatch):
    monkeypatch.setattr("fpl.backtest.PROJECT_ROOT", tmp_path)
    teams_dir = tmp_path / "data" / "fpl_historical" / "2025"
    teams_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "id": [1, 2],
            "name": ["Arsenal", "Burnley"],
            "short_name": ["ARS", "BUR"],
        }
    ).to_csv(teams_dir / "teams.csv", index=False)

    fpl_hist = pd.DataFrame(
        {
            "element_id": [101, 102],
            "gw": [1, 1],
            "team": ["Arsenal", "Burnley"],
            "opponent_team": [2, 1],
            "fpl_points": [6, 2],
        }
    )
    players_df = pd.DataFrame(
        {
            "element_id": [101, 102],
            "team": ["Arsenal", "Burnley"],
            "element_type": [3, 4],
        }
    )

    hist2, players2 = _coerce_team_columns(fpl_hist, players_df, 2025)
    assert set(hist2["team"].unique()) == {1, 2}
    assert set(hist2["opponent_team"].unique()) == {1, 2}
    assert set(players2["team"].unique()) == {1, 2}
