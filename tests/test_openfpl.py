import random

import numpy as np
import pandas as pd
import pytest

from fpl.openfpl import (
    _build_required_columns,
    _evaluate_and_collect,
    _make_sample_weights,
    _sample_rf_params,
    _sample_xgb_params,
    compute_league_ranks_from_matches,
    get_openfpl_feature_columns,
    train_openfpl_models,
)
from fpl.xp import _build_fpl_to_understat_name_map, _enrich_with_understat_team_data


def _make_minimal_df(position: int, n_rows: int = 6) -> pd.DataFrame:
    """Build a minimal DataFrame containing all required features for a position."""
    rng = np.random.default_rng(42)
    required_cols = _build_required_columns(position)
    data: dict = {c: rng.random(n_rows).astype(np.float32) for c in required_cols}
    data["element_type"] = [position] * n_rows
    data["target_points"] = rng.random(n_rows).astype(np.float32) * 10
    data["team_id"] = [i % 3 + 1 for i in range(n_rows)]
    return pd.DataFrame(data)


def test_compute_league_ranks_from_matches():
    matches = pd.DataFrame(
        {
            "gw": [1, 1, 2, 2],
            "team": [1, 2, 1, 2],
            "team_goals_scored": [2, 0, 1, 3],
            "team_goals_conceded": [0, 2, 1, 1],
        }
    )
    ranks = compute_league_ranks_from_matches(matches)
    assert {"team", "gw", "team_league_rank"}.issubset(ranks.columns)
    gw2 = ranks[ranks["gw"] == 2].set_index("team")["team_league_rank"].to_dict()
    # Ranks are based on cumulative GD *before* the current GW (shift(1)):
    # Team 1 prior cumGD = +2 (scored 2, conceded 0 in GW1) → rank 1
    # Team 2 prior cumGD = -2 (scored 0, conceded 2 in GW1) → rank 2
    assert gw2[1] == 1
    assert gw2[2] == 2


def test_fpl_to_understat_name_map():
    fpl_teams = pd.DataFrame({
        "id": [1, 13, 18],
        "name": ["Arsenal", "Man City", "Spurs"],
    })
    understat_names = ["Arsenal", "Manchester City", "Tottenham"]
    mapping = _build_fpl_to_understat_name_map(fpl_teams, understat_names)
    assert mapping[1] == "Arsenal"
    assert mapping[13] == "Manchester City"
    assert mapping[18] == "Tottenham"


def test_enrich_with_understat_graceful_fallback(tmp_path, monkeypatch):
    """If Understat data is missing, enrichment returns the original DataFrame unchanged."""
    monkeypatch.setattr("fpl.config.PROJECT_ROOT", tmp_path)
    (tmp_path / "data").mkdir()

    team_matches = pd.DataFrame({
        "team": [1, 2],
        "date": pd.to_datetime(["2025-09-01", "2025-09-01"]),
        "gw": [1, 1],
        "team_goals_scored": [2, 1],
        "team_goals_conceded": [1, 2],
    })
    result = _enrich_with_understat_team_data(team_matches)
    # Should return without error, no new columns
    assert "team_xG" not in result.columns
    assert len(result) == 2


def test_enrich_with_understat_prefers_historical_teams(tmp_path, monkeypatch):
    monkeypatch.setattr("fpl.config.PROJECT_ROOT", tmp_path)
    base = tmp_path / "data"
    (base / "fpl_historical" / "2025").mkdir(parents=True)
    (base / "understat" / "processed" / "2025").mkdir(parents=True)

    # Current teams.csv intentionally mismatched to ensure fallback would fail if chosen.
    pd.DataFrame({"id": [1, 2], "name": ["Team One", "Team Two"]}).to_csv(
        base / "teams.csv", index=False
    )
    # Historical teams.csv has correct names for season 2025.
    pd.DataFrame({"id": [1, 2], "name": ["Arsenal", "Burnley"]}).to_csv(
        base / "fpl_historical" / "2025" / "teams.csv", index=False
    )
    pd.DataFrame(
        {
            "team_title": ["Arsenal", "Burnley"],
            "date": ["2025-09-01", "2025-09-01"],
            "team_xG": [1.4, 0.8],
            "team_xGA": [0.7, 1.2],
            "deep": [8, 4],
            "deep_allowed": [5, 9],
        }
    ).to_csv(base / "understat" / "processed" / "2025" / "team_matches.csv", index=False)

    team_matches = pd.DataFrame(
        {
            "team": [1, 2],
            "date": pd.to_datetime(["2025-09-01", "2025-09-01"]),
            "gw": [5, 5],
            "team_goals_scored": [2, 1],
            "team_goals_conceded": [1, 2],
        }
    )
    result = _enrich_with_understat_team_data(team_matches)
    assert result["team_xG"].notna().sum() == 2


def test_make_sample_weights_balanced_clipped_and_rescaled():
    pytest.importorskip("sklearn")
    from sklearn.utils.class_weight import compute_sample_weight

    y = np.array([0.0] * 95 + [10.0] * 5)
    weights = _make_sample_weights(y, n_bins=4)

    bins = np.asarray(pd.qcut(y, q=4, labels=False, duplicates="drop"), dtype=int)
    raw = compute_sample_weight("balanced", bins)
    cap = np.percentile(raw, 95)
    expected = np.clip(raw, 0, cap)
    expected = expected / expected.mean()

    np.testing.assert_allclose(weights, expected)
    assert weights.mean() == pytest.approx(1.0, rel=1e-9)


def test_sample_param_grids_use_discrete_values():
    rng = random.Random(42)

    rf_allowed = {
        "n_estimators": {200, 400, 800},
        "max_depth": {10, 20, None},
        "min_samples_split": {2, 5},
        "min_samples_leaf": {1, 2, 5},
        "max_features": {"sqrt", 0.2, 1.0},
        "bootstrap": {True, False},
    }
    xgb_allowed = {
        "n_estimators": {300, 600, 1200},
        "learning_rate": {0.01, 0.05, 0.1},
        "max_depth": {3, 5, 7},
        "subsample": {0.5, 0.75, 1.0},
        "colsample_bytree": {0.5, 0.75, 1.0},
        "min_child_weight": {1.0, 5.0},
        "gamma": {0.0, 0.1},
        "reg_lambda": {1.0, 5.0},
    }

    for _ in range(100):
        rf = _sample_rf_params(rng, n_jobs=3)
        assert rf["n_jobs"] == 3
        for key, allowed in rf_allowed.items():
            assert rf[key] in allowed

        xgb = _sample_xgb_params(rng, n_jobs=2)
        assert xgb["n_jobs"] == 2
        assert xgb["objective"] == "reg:squarederror"
        for key, allowed in xgb_allowed.items():
            assert xgb[key] in allowed


def test_train_openfpl_models_keeps_cv_fold_models(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")

    df = _make_minimal_df(position=1, n_rows=6)

    class DummyModel:
        def predict(self, X):
            return np.zeros(len(X))

    def fake_eval(*args, **kwargs):
        return 0.123, [DummyModel(), DummyModel()]

    monkeypatch.setattr("fpl.openfpl._evaluate_and_collect", fake_eval)
    monkeypatch.setattr("fpl.openfpl._save_bundle", lambda bundle, path: None)

    bundles = train_openfpl_models(
        df,
        output_dir=tmp_path,
        n_search=2,
        k_best=1,
        n_splits=2,
        random_state=7,
        positions=[1],
        n_jobs=1,
    )

    assert 1 in bundles
    bundle = bundles[1]
    assert bundle.meta["n_models"] == 2
    assert len(bundle.models) == 2


def test_ensemble_metadata_tracks_model_families(tmp_path, monkeypatch):
    """Bundle metadata records rf_count and xgb_count from K-best selection."""
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")

    df = _make_minimal_df(position=1, n_rows=6)

    class DummyModel:
        def predict(self, X):
            return np.zeros(len(X))

    call_count = 0

    def fake_eval(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # Alternate RF (odd) and XGB (even) calls within each iteration
        return 0.5 - 0.01 * call_count, [DummyModel()] * 3

    monkeypatch.setattr("fpl.openfpl._evaluate_and_collect", fake_eval)
    monkeypatch.setattr("fpl.openfpl._save_bundle", lambda bundle, path: None)

    bundles = train_openfpl_models(
        df,
        output_dir=tmp_path,
        n_search=3,
        k_best=2,
        n_splits=3,
        random_state=7,
        positions=[1],
        n_jobs=1,
    )

    bundle = bundles[1]
    assert "rf_count" in bundle.meta
    assert "xgb_count" in bundle.meta
    assert bundle.meta["rf_count"] + bundle.meta["xgb_count"] == 2  # k_best=2
    assert bundle.meta["n_models"] == 2 * 3  # k_best × n_splits


def test_feature_columns_raises_on_missing_required():
    """get_openfpl_feature_columns must raise ValueError when required features are absent."""
    # DataFrame with only one column — missing most required features
    df = pd.DataFrame({"p_fpl_points_mean_1": [0.1, 0.2]})
    with pytest.raises(ValueError, match="missing.*required features"):
        get_openfpl_feature_columns(df, position=2)


def test_feature_columns_warns_on_missing_optional(caplog):
    """Missing optional features log a warning but don't raise."""
    import logging

    df = _make_minimal_df(position=2, n_rows=4)
    # Required features present, optional (xG, xA, etc.) are absent
    with caplog.at_level(logging.WARNING, logger="fpl.openfpl"):
        cols = get_openfpl_feature_columns(df, position=2)
    assert len(cols) > 0
    assert any("optional features absent" in r.message for r in caplog.records)


def test_feature_columns_returns_all_when_complete():
    """When all features present, all are returned without warnings."""
    from fpl.openfpl import (
        OPENFPL_OPP_FEATURES,
        OPENFPL_PLAYER_FEATURES_GK,
        OPENFPL_STATIC_FEATURES,
        OPENFPL_TEAM_FEATURES,
        _expand_rolling,
    )

    all_cols = (
        _expand_rolling("p_", OPENFPL_PLAYER_FEATURES_GK)
        + _expand_rolling("t_", OPENFPL_TEAM_FEATURES)
        + _expand_rolling("o_", OPENFPL_OPP_FEATURES)
        + OPENFPL_STATIC_FEATURES
    )
    df = pd.DataFrame({c: [0.1, 0.2] for c in all_cols})
    cols = get_openfpl_feature_columns(df, position=1)
    assert len(cols) == len(all_cols)


def test_evaluate_and_collect_raises_when_gpu_falls_back():
    """GPU mode must fail if model reports CPU device after fit."""
    pytest.importorskip("sklearn")

    X = pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4], "f2": [1.0, 2.0, 3.0, 4.0]})
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)
    groups = np.array([1, 1, 2, 2], dtype=int)
    sample_weight = np.ones_like(y)

    class DummyBooster:
        def save_config(self):
            return '{"learner": {"generic_param": {"device": "cpu"}}}'

    class DummyXGB:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X_train, y_train, sample_weight=None):
            return self

        def predict(self, X_val):
            return np.zeros(len(X_val), dtype=float)

        def get_booster(self):
            return DummyBooster()

    with pytest.raises(RuntimeError, match="GPU requested"):
        _evaluate_and_collect(
            DummyXGB,
            {"device": "cuda"},
            X,
            y,
            groups,
            n_splits=2,
            sample_weight=sample_weight,
            random_state=42,
        )
