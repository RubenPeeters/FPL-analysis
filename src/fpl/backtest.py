"""Historical backtesting utilities for comparing xP predictors."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fpl.config import PROJECT_ROOT, load_config
from fpl.datasets import build_training_dataset, load_fpl_historical_season, load_fpl_players_season
from fpl.features import compute_rolling_means
from fpl.xp import HeuristicPredictor, LGBMPredictor, _PLAYER_STATS

logger = logging.getLogger(__name__)


@dataclass
class BacktestOutputs:
    summary: pd.DataFrame
    by_gw: pd.DataFrame
    output_dir: Path


def build_fixtures_from_history(fpl_hist: pd.DataFrame) -> pd.DataFrame:
    required = {"gw", "team", "opponent_team", "was_home"}
    missing = required.difference(fpl_hist.columns)
    if missing:
        raise ValueError(f"fpl_hist missing required columns: {sorted(missing)}")

    fx = fpl_hist[["gw", "team", "opponent_team", "was_home"]].dropna().copy()
    if (
        not pd.api.types.is_numeric_dtype(fx["team"])
        or not pd.api.types.is_numeric_dtype(fx["opponent_team"])
    ):
        team_values = pd.concat([fx["team"], fx["opponent_team"]]).dropna()
        team_names = sorted({str(t) for t in team_values})
        team_map = {name: idx + 1 for idx, name in enumerate(team_names)}
        fx["team"] = fx["team"].map(lambda x: team_map.get(str(x)))
        fx["opponent_team"] = fx["opponent_team"].map(lambda x: team_map.get(str(x)))

    fx["gw"] = pd.to_numeric(fx["gw"], errors="coerce")
    fx["team"] = pd.to_numeric(fx["team"], errors="coerce")
    fx["opponent_team"] = pd.to_numeric(fx["opponent_team"], errors="coerce")
    fx = fx.dropna(subset=["gw", "team", "opponent_team"])
    fx["gw"] = fx["gw"].astype(int)
    fx["team"] = fx["team"].astype(int)
    fx["opponent_team"] = fx["opponent_team"].astype(int)

    if fx["was_home"].dtype == object:
        fx["was_home"] = (
            fx["was_home"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "t", "h", "home"])
        )
    else:
        fx["was_home"] = fx["was_home"].astype(bool)

    fx["event"] = fx["gw"]
    fx["team_h"] = np.where(fx["was_home"], fx["team"], fx["opponent_team"])
    fx["team_a"] = np.where(fx["was_home"], fx["opponent_team"], fx["team"])

    fixtures = (
        fx[["event", "team_h", "team_a"]]
        .drop_duplicates()
        .sort_values(["event", "team_h", "team_a"])
        .reset_index(drop=True)
    )
    fixtures["team_h_difficulty"] = 3
    fixtures["team_a_difficulty"] = 3
    return fixtures


def _normalize_players(players: pd.DataFrame) -> pd.DataFrame:
    df = players.copy()
    if "id" in df.columns and "element_id" not in df.columns:
        df = df.rename(columns={"id": "element_id"})
    if "team_id" in df.columns and "team" not in df.columns:
        df = df.rename(columns={"team_id": "team"})

    required = {"element_id", "team", "element_type"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"players.csv missing required columns: {sorted(missing)}")

    cols = ["element_id", "team", "element_type", "web_name", "chance_of_playing"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].copy()


class HistoricalHistoryProvider:
    """Provide historical player history filtered to < current_gw."""

    def __init__(self, hist_df: pd.DataFrame):
        self._hist_df = hist_df
        self._current_gw: int | None = None

    def set_gw(self, gw: int) -> None:
        self._current_gw = gw

    def __call__(self, element_id: int) -> pd.DataFrame:
        if self._current_gw is None:
            raise RuntimeError("Current GW not set on history provider.")
        return self._hist_df[
            (self._hist_df["element_id"] == element_id)
            & (self._hist_df["round"] < self._current_gw)
        ]


def _precompute_player_features(fpl_hist: pd.DataFrame) -> pd.DataFrame:
    df = fpl_hist.copy()
    if "date" not in df.columns:
        raise ValueError("fpl_hist must include date column for rolling features.")

    for col in _PLAYER_STATS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = compute_rolling_means(df, ["element_id"], _PLAYER_STATS, prefix="p_")
    return df


def _build_team_fixtures_map(fixtures_df: pd.DataFrame, gw: int) -> dict[int, list[bool]]:
    gw_fx = fixtures_df[fixtures_df["event"] == gw]
    team_fixtures: dict[int, list[bool]] = {}
    for _, fx in gw_fx.iterrows():
        team_fixtures.setdefault(int(fx["team_h"]), []).append(True)
        team_fixtures.setdefault(int(fx["team_a"]), []).append(False)
    return team_fixtures


def _predict_lgbm_for_gw(
    players_df: pd.DataFrame,
    fixtures_df: pd.DataFrame,
    features_df: pd.DataFrame,
    model,
    model_features: list[str],
    gw: int,
) -> pd.DataFrame:
    snap = features_df[features_df["gw"] < gw]
    if not snap.empty:
        latest = snap.sort_values(["element_id", "gw"]).groupby("element_id").tail(1)
        feature_index = latest.set_index("element_id")
    else:
        feature_index = pd.DataFrame()

    team_fixtures = _build_team_fixtures_map(fixtures_df, gw)

    batch_rows: list[dict] = []
    batch_pids: list[int] = []
    cop_map: dict[int, float] = {}

    for _, player in players_df.iterrows():
        pid = int(player["element_id"])
        team = int(player["team"])
        fixtures = team_fixtures.get(team, [])
        if not fixtures:
            continue

        snapshot = feature_index.loc[pid] if pid in feature_index.index else pd.Series(dtype=float)
        element_type = int(player.get("element_type", 3))
        cop = float(player.get("chance_of_playing", 1.0) or 1.0)
        cop_map[pid] = cop

        for was_home in fixtures:
            feat = LGBMPredictor._make_feature_row(
                snapshot, model_features, was_home=was_home, element_type=element_type, cop=cop
            )
            batch_rows.append(feat)
            batch_pids.append(pid)

    xp_by_pid: dict[int, float] = {}
    if batch_rows:
        batch = pd.DataFrame(batch_rows)
        preds = model.predict(batch[model_features])
        for pid, pred in zip(batch_pids, preds):
            xp_by_pid[pid] = xp_by_pid.get(pid, 0.0) + max(float(pred), 0.0)

    rows = []
    for _, player in players_df.iterrows():
        pid = int(player["element_id"])
        cop = float(player.get("chance_of_playing", 1.0) or 1.0)
        xp = xp_by_pid.get(pid, 0.0) * cop
        rows.append({"element_id": pid, "event_id": gw, "xp": round(xp, 2)})

    return pd.DataFrame(rows)


def compute_metrics(pred_df: pd.DataFrame, actual_df: pd.DataFrame, top_n: int) -> dict[str, float]:
    df = pred_df.merge(actual_df, on="element_id", how="left")
    df["actual"] = df["actual"].fillna(0.0)

    errors = df["xp"] - df["actual"]
    rmse = float(np.sqrt((errors**2).mean())) if not df.empty else 0.0
    mae = float(errors.abs().mean()) if not df.empty else 0.0

    if df["xp"].nunique() > 1 and df["actual"].nunique() > 1:
        spearman = float(df["xp"].corr(df["actual"], method="spearman"))
        if np.isnan(spearman):
            spearman = 0.0
    else:
        spearman = 0.0

    top_points = float(df.sort_values("xp", ascending=False).head(top_n)["actual"].sum())
    return {
        "rmse": rmse,
        "mae": mae,
        "spearman": spearman,
        "top_n_points": top_points,
    }


def run_backtest(
    seasons: list[int],
    predictors: list[str],
    start_gw: int | None = None,
    end_gw: int | None = None,
    horizon: int = 1,
    top_n: int = 11,
    output_dir: str | Path | None = None,
    config: dict | None = None,
) -> BacktestOutputs:
    if horizon != 1:
        raise ValueError("Backtesting currently supports horizon=1 only.")

    cfg = config or load_config()
    output_root = Path(output_dir) if output_dir else PROJECT_ROOT / "data" / "backtests"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    predictors = [p.lower() for p in predictors]
    allowed = {"heuristic", "lgbm", "openfpl"}
    unknown = set(predictors).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown predictors: {sorted(unknown)}")

    by_gw_rows: list[dict] = []

    lgbm_model_path = None
    openfpl_model_dir = None
    if "lgbm" in predictors:
        model_path = cfg.get("predictor", {}).get("lgbm_model_path", "data/models/lgbm_xp.txt")
        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = PROJECT_ROOT / model_file
        if not model_file.exists():
            raise FileNotFoundError(f"LightGBM model not found at {model_file}")
        lgbm_model_path = model_file
    if "openfpl" in predictors:
        model_dir = cfg.get("predictor", {}).get("openfpl_model_dir", "data/models/openfpl")
        model_path = Path(model_dir)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        openfpl_model_dir = model_path

    for season in seasons:
        fpl_hist = load_fpl_historical_season(int(season))
        players = load_fpl_players_season(int(season))
        players_df = _normalize_players(players)

        if not pd.api.types.is_numeric_dtype(fpl_hist["team"]):
            team_values = pd.concat([fpl_hist["team"], fpl_hist["opponent_team"]]).dropna()
            team_names = sorted({str(t) for t in team_values})
            team_map = {name: idx + 1 for idx, name in enumerate(team_names)}

            fpl_hist = fpl_hist.copy()
            fpl_hist["team"] = fpl_hist["team"].map(lambda x: team_map.get(str(x)))
            fpl_hist["opponent_team"] = fpl_hist["opponent_team"].map(lambda x: team_map.get(str(x)))

            if "team" in players_df.columns:
                if not pd.api.types.is_numeric_dtype(players_df["team"]):
                    players_df = players_df.copy()
                    players_df["team"] = players_df["team"].map(lambda x: team_map.get(str(x)))
                players_df = players_df[players_df["team"].notna()].copy()
                players_df["team"] = players_df["team"].astype(int)

        active_ids = set(fpl_hist["element_id"].unique())
        players_df = players_df[players_df["element_id"].isin(active_ids)].copy()

        fixtures_df = build_fixtures_from_history(fpl_hist)

        gws = sorted({int(g) for g in fpl_hist["gw"].dropna().unique()})
        if not gws:
            logger.warning("No gameweeks found for season %s", season)
            continue
        start = start_gw or (min(gws) + 1)
        end = end_gw or max(gws)

        actual_by_gw = {}
        for gw in range(start, end + 1):
            actual = fpl_hist[fpl_hist["gw"] == gw][["element_id", "fpl_points"]].rename(
                columns={"fpl_points": "actual"}
            )
            actual_by_gw[gw] = actual

        if "heuristic" in predictors:
            hist_heur = fpl_hist.rename(columns={"gw": "round", "fpl_points": "total_points"})
            history_provider = HistoricalHistoryProvider(hist_heur)
            heuristic = HeuristicPredictor(player_history_fn=history_provider)

            for gw in range(start, end + 1):
                history_provider.set_gw(gw)
                xp_df = heuristic.predict(players_df, fixtures_df, gw, horizon=1)
                xp_df = xp_df[xp_df["event_id"] == gw][["element_id", "xp"]]

                actual = actual_by_gw[gw]
                metrics = compute_metrics(xp_df, actual, top_n=top_n)
                by_gw_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "predictor": "heuristic",
                        **metrics,
                    }
                )

        if "lgbm" in predictors and lgbm_model_path is not None:
            lgbm = LGBMPredictor(lgbm_model_path)
            model_features = lgbm.model.feature_name()
            features_df = _precompute_player_features(fpl_hist)

            for gw in range(start, end + 1):
                xp_df = _predict_lgbm_for_gw(
                    players_df, fixtures_df, features_df, lgbm.model, model_features, gw
                )
                xp_df = xp_df[xp_df["event_id"] == gw][["element_id", "xp"]]

                actual = actual_by_gw[gw]
                metrics = compute_metrics(xp_df, actual, top_n=top_n)
                by_gw_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "predictor": "lgbm",
                        **metrics,
                    }
                )

        if "openfpl" in predictors and openfpl_model_dir is not None:
            from fpl.openfpl import load_openfpl_models, predict_openfpl_from_features

            bundles = load_openfpl_models(openfpl_model_dir)
            features_df = build_training_dataset(seasons=[int(season)], config=cfg)
            if "season" in features_df.columns:
                features_df = features_df[features_df["season"] == int(season)]

            for gw in range(start, end + 1):
                gw_df = features_df[features_df["gw"] == gw]
                if gw_df.empty:
                    continue
                preds = predict_openfpl_from_features(gw_df, bundles)
                xp_df = pd.DataFrame(
                    {
                        "element_id": gw_df["element_id"].values,
                        "event_id": gw,
                        "xp": preds.values,
                    }
                )
                actual = actual_by_gw[gw]
                metrics = compute_metrics(xp_df[["element_id", "xp"]], actual, top_n=top_n)
                by_gw_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "predictor": "openfpl",
                        **metrics,
                    }
                )

    by_gw_df = pd.DataFrame(by_gw_rows)
    if by_gw_df.empty:
        raise RuntimeError("Backtest produced no results.")

    summary = (
        by_gw_df.groupby(["season", "predictor"], as_index=False)
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            spearman=("spearman", "mean"),
            top_n_points=("top_n_points", "sum"),
        )
        .sort_values(["season", "predictor"])
        .reset_index(drop=True)
    )

    summary.to_csv(out_dir / "metrics.csv", index=False)
    by_gw_df.to_csv(out_dir / "by_gw.csv", index=False)

    return BacktestOutputs(summary=summary, by_gw=by_gw_df, output_dir=out_dir)
