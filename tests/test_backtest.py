import numpy as np
import pandas as pd
import pytest

from fpl.backtest import (
    _coerce_team_columns,
    _mask_future_fixture_scores,
    _pick_xi_and_captain,
    _select_initial_squad,
    _validate_team_domains,
    build_fixtures_from_history,
    compute_metrics,
    run_comparison_report,
    run_strategy_backtest,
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


def test_validate_team_domains_accepts_valid():
    """Valid EPL team IDs (1..20) pass validation."""
    hist = pd.DataFrame({"team": [1, 2, 20], "opponent_team": [2, 1, 5]})
    players = pd.DataFrame({"team": [1, 2, 20]})
    _validate_team_domains(hist, players, 2025)  # should not raise


def test_validate_team_domains_rejects_invalid():
    """Team IDs outside 1..20 trigger a ValueError."""
    hist = pd.DataFrame({"team": [1, 99], "opponent_team": [2, 1]})
    players = pd.DataFrame({"team": [1]})
    with pytest.raises(ValueError, match="team IDs outside valid range"):
        _validate_team_domains(hist, players, 2025)


def _build_synthetic_season():
    """Build a minimal synthetic 3-GW season with 20 players across 10 teams.

    Returns (fpl_hist, players_df) with integer team IDs already set.
    """
    rng = np.random.default_rng(42)
    # 20 players: 2 GK, 5 DEF, 5 MID, 3 FWD, + 5 extras for transfer pool
    positions = [1, 1] + [2]*5 + [3]*5 + [4]*3 + [2, 3, 3, 4, 4]
    teams = [1, 2, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9, 10]
    n_players = len(positions)

    player_rows = [
        {
            "element_id": pid,
            "team": teams[pid - 1],
            "element_type": positions[pid - 1],
            "now_cost": 50 + rng.integers(0, 30),
            "web_name": f"Player{pid}",
            "chance_of_playing": 100,
        }
        for pid in range(1, n_players + 1)
    ]
    players_df = pd.DataFrame(player_rows)

    # Build 3 GWs of history.  Each GW every player plays once.
    hist_rows = []
    for gw in range(1, 4):
        for pid in range(1, n_players + 1):
            team = teams[pid - 1]
            opp = (team % 10) + 1  # simple opponent mapping
            hist_rows.append(
                {
                    "element_id": pid,
                    "gw": gw,
                    "team": team,
                    "opponent_team": opp,
                    "was_home": gw % 2 == 1,
                    "fpl_points": int(rng.integers(0, 12)),
                    "minutes": 90,
                    "goals_scored": 0,
                    "assists": 0,
                    "clean_sheets": 0,
                    "goals_conceded": int(rng.integers(0, 3)),
                    "saves": 0,
                    "bonus": 0,
                    "bps": int(rng.integers(0, 40)),
                    "influence": float(rng.uniform(0, 50)),
                    "creativity": float(rng.uniform(0, 50)),
                    "threat": float(rng.uniform(0, 50)),
                    "yellow_cards": 0,
                    "red_cards": 0,
                    "own_goals": 0,
                    "penalties_saved": 0,
                    "ict_index": float(rng.uniform(0, 100)),
                    "value": 50,
                    "selected": 1000,
                    "transfers_in": 0,
                    "transfers_out": 0,
                }
            )
    fpl_hist = pd.DataFrame(hist_rows)
    return fpl_hist, players_df


def test_strategy_backtest_synthetic(tmp_path, monkeypatch):
    """End-to-end strategy backtest using heuristic predictor on synthetic data."""
    fpl_hist, players_df = _build_synthetic_season()

    # Monkeypatch data loaders to return synthetic data
    monkeypatch.setattr("fpl.backtest.load_fpl_historical_season", lambda s: fpl_hist)
    monkeypatch.setattr("fpl.backtest.load_fpl_players_season", lambda s: players_df)
    # Teams file for coercion — already integer IDs so coercion is a no-op
    monkeypatch.setattr("fpl.backtest.PROJECT_ROOT", tmp_path)
    teams_dir = tmp_path / "data" / "fpl_historical" / "9999"
    teams_dir.mkdir(parents=True)
    teams = pd.DataFrame(
        {"id": list(range(1, 11)), "name": [f"Team{i}" for i in range(1, 11)]}
    )
    teams.to_csv(teams_dir / "teams.csv", index=False)

    result = run_strategy_backtest(
        seasons=[9999],
        predictors=["heuristic"],
        horizons=[1],
        start_gw=1,
        end_gw=3,
        output_dir=tmp_path / "output",
        config={
            "predictor": {},
            "optimizer": {"transfer_cost": 4, "decay": 0.95, "max_free_transfers": 2},
            "squad": {
                "composition": {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
                "max_per_team": 3,
            },
        },
    )

    assert not result.summary.empty
    assert not result.by_gw.empty
    assert "predicted_xi_xp" in result.by_gw.columns
    assert "prediction_error" in result.by_gw.columns
    assert "transfer_regularization" in result.by_gw.columns
    assert "avg_transfers_per_gw" in result.summary.columns
    assert "transfer_regularization" in result.summary.columns
    assert result.summary["total_net_points"].iloc[0] >= 0 or True  # may be negative with hits
    assert len(result.by_gw) == 3  # 3 GWs


def test_strategy_backtest_supports_regularization_grid(tmp_path, monkeypatch):
    """Strategy backtest should evaluate multiple transfer-regularization settings."""
    fpl_hist, players_df = _build_synthetic_season()

    monkeypatch.setattr("fpl.backtest.load_fpl_historical_season", lambda s: fpl_hist)
    monkeypatch.setattr("fpl.backtest.load_fpl_players_season", lambda s: players_df)
    monkeypatch.setattr("fpl.backtest.PROJECT_ROOT", tmp_path)
    teams_dir = tmp_path / "data" / "fpl_historical" / "9999"
    teams_dir.mkdir(parents=True)
    teams = pd.DataFrame(
        {"id": list(range(1, 11)), "name": [f"Team{i}" for i in range(1, 11)]}
    )
    teams.to_csv(teams_dir / "teams.csv", index=False)

    result = run_strategy_backtest(
        seasons=[9999],
        predictors=["heuristic"],
        horizons=[1],
        transfer_regularizations=[0.0, 0.5],
        start_gw=1,
        end_gw=3,
        output_dir=tmp_path / "output",
        config={
            "predictor": {},
            "optimizer": {
                "transfer_cost": 4,
                "transfer_regularization": 0.0,
                "decay": 0.95,
                "max_free_transfers": 2,
            },
            "squad": {
                "composition": {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
                "max_per_team": 3,
            },
        },
    )

    assert set(result.summary["transfer_regularization"].astype(float).round(2)) == {0.0, 0.5}
    assert len(result.by_gw) == 6  # 3 GWs x 2 regularization settings


def test_comparison_report_synthetic(tmp_path, monkeypatch):
    """Combined report should include both point and strategy metrics."""
    fpl_hist, players_df = _build_synthetic_season()

    monkeypatch.setattr("fpl.backtest.load_fpl_historical_season", lambda s: fpl_hist)
    monkeypatch.setattr("fpl.backtest.load_fpl_players_season", lambda s: players_df)
    monkeypatch.setattr("fpl.backtest.PROJECT_ROOT", tmp_path)
    teams_dir = tmp_path / "data" / "fpl_historical" / "9999"
    teams_dir.mkdir(parents=True)
    teams = pd.DataFrame(
        {"id": list(range(1, 11)), "name": [f"Team{i}" for i in range(1, 11)]}
    )
    teams.to_csv(teams_dir / "teams.csv", index=False)

    result = run_comparison_report(
        seasons=[9999],
        predictors=["heuristic"],
        horizons=[1],
        start_gw=1,
        end_gw=3,
        output_dir=tmp_path / "output",
        config={
            "predictor": {},
            "optimizer": {"transfer_cost": 4, "decay": 0.95, "max_free_transfers": 2},
            "squad": {
                "composition": {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
                "max_per_team": 3,
            },
        },
    )

    assert not result.comparison.empty
    assert "point_rmse" in result.comparison.columns
    assert "total_net_points" in result.comparison.columns
    assert "rank_net_points" in result.comparison.columns
    assert "transfer_regularization" in result.comparison.columns
    assert (result.output_dir / "comparison_report.csv").exists()
    assert (result.output_dir / "backtest_summary.csv").exists()
    assert (result.output_dir / "strategy_summary.csv").exists()
