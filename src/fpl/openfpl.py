"""OpenFPL-style model training and inference utilities."""

from __future__ import annotations

import gc
import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

from fpl.features import ROLLING_WINDOWS

logger = logging.getLogger(__name__)


POSITION_NAMES = {1: "gk", 2: "def", 3: "mid", 4: "fwd"}
POSITION_BINS = {1: 2, 2: 3, 3: 4, 4: 3}


def _expand_rolling(prefix: str, features: Iterable[str]) -> list[str]:
    return [f"{prefix}{feat}_mean_{w}" for feat in features for w in ROLLING_WINDOWS]


OPENFPL_TEAM_FEATURES = [
    "team_goals_scored",
    "team_goals_conceded",
    "team_xG",
    "team_xGA",
    "team_deep",
    "team_ppda",
    "team_ppda_allowed",
    "team_deep_allowed",
]

OPENFPL_OPP_FEATURES = OPENFPL_TEAM_FEATURES.copy()

OPENFPL_STATIC_FEATURES = [
    "was_home",
    "availability_bucket",
    "team_league_rank",
    "opponent_team_league_rank",
]

OPENFPL_PLAYER_FEATURES_GK = [
    "fpl_points",
    "minutes",
    "saves",
    "penalties_saved",
    "goals_conceded",
    "own_goals",
    "yellow_cards",
    "red_cards",
    "bonus",
    "bps",
]

OPENFPL_PLAYER_FEATURES_OUTFIELD = [
    "fpl_points",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "own_goals",
    "yellow_cards",
    "red_cards",
    "influence",
    "creativity",
    "threat",
    "xG",
    "xA",
    "xGChain",
    "xGBuildup",
    "shots",
    "key_passes",
    "bonus",
    "bps",
    "relevant_fpl_points",
]


def get_openfpl_feature_columns(df: pd.DataFrame, position: int) -> list[str]:
    """Build OpenFPL feature list for a position, filtered to existing columns."""
    if position == 1:
        player_feats = OPENFPL_PLAYER_FEATURES_GK
    else:
        player_feats = OPENFPL_PLAYER_FEATURES_OUTFIELD

    cols = []
    cols.extend(_expand_rolling("p_", player_feats))
    cols.extend(_expand_rolling("t_", OPENFPL_TEAM_FEATURES))
    cols.extend(_expand_rolling("o_", OPENFPL_OPP_FEATURES))
    cols.extend(OPENFPL_STATIC_FEATURES)

    existing = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        logger.warning("Missing %d OpenFPL features for position %s", len(missing), position)
    return existing


def get_openfpl_candidate_feature_columns() -> list[str]:
    """Return the full candidate OpenFPL feature list across all positions."""
    cols = []
    cols.extend(_expand_rolling("p_", OPENFPL_PLAYER_FEATURES_GK))
    cols.extend(_expand_rolling("p_", OPENFPL_PLAYER_FEATURES_OUTFIELD))
    cols.extend(_expand_rolling("t_", OPENFPL_TEAM_FEATURES))
    cols.extend(_expand_rolling("o_", OPENFPL_OPP_FEATURES))
    cols.extend(OPENFPL_STATIC_FEATURES)
    # Preserve order while de-duplicating.
    return list(dict.fromkeys(cols))


def compute_league_ranks_from_matches(team_matches: pd.DataFrame) -> pd.DataFrame:
    """Compute league ranks per GW from team match rows."""
    required = {"gw", "team", "team_goals_scored", "team_goals_conceded"}
    if not required.issubset(team_matches.columns):
        raise ValueError("team_matches missing required columns for league ranks.")

    df = team_matches.copy()
    df["gw"] = pd.to_numeric(df["gw"], errors="coerce")
    df["team"] = pd.to_numeric(df["team"], errors="coerce")
    df = df.dropna(subset=["gw", "team"])
    df["gw"] = df["gw"].astype(int)
    df["team"] = df["team"].astype(int)

    df = df.sort_values(["team", "gw"])
    df["gs_cum"] = df.groupby("team")["team_goals_scored"].cumsum().shift(1).fillna(0.0)
    df["gc_cum"] = df.groupby("team")["team_goals_conceded"].cumsum().shift(1).fillna(0.0)
    df["gd_cum"] = df["gs_cum"] - df["gc_cum"]

    ranks = df.sort_values(["gw", "gd_cum", "gs_cum"], ascending=[True, False, False]).copy()
    ranks["team_league_rank"] = ranks.groupby("gw").cumcount() + 1
    ranks = ranks[["team", "gw", "team_league_rank"]]
    return ranks


def _make_sample_weights(y: np.ndarray, n_bins: int) -> np.ndarray:
    if len(y) == 0:
        return np.array([])
    try:
        bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    except ValueError:
        bins = pd.Series([0] * len(y))
    bins = bins.astype(int)
    counts = np.bincount(bins, minlength=int(bins.max()) + 1)
    weights = 1.0 / counts[bins]
    return weights


def _sample_rf_params(rng: random.Random, n_jobs: int) -> dict:
    return {
        "n_estimators": rng.randint(100, 600),
        "max_features": rng.uniform(0.2, 1.0),
        "max_depth": rng.randint(2, 25),
        "min_samples_split": rng.randint(2, 10),
        "min_samples_leaf": rng.randint(1, 10),
        "max_samples": rng.uniform(0.5, 1.0),
        "n_jobs": n_jobs,
    }


def _sample_xgb_params(rng: random.Random, n_jobs: int) -> dict:
    return {
        "n_estimators": rng.randint(100, 600),
        "learning_rate": rng.uniform(0.01, 0.3),
        "max_depth": rng.randint(2, 8),
        "subsample": rng.uniform(0.5, 1.0),
        "colsample_bytree": rng.uniform(0.5, 1.0),
        "n_jobs": n_jobs,
        "objective": "reg:squarederror",
        "verbosity": 0,
    }


def _evaluate_model(
    model_cls,
    params: dict,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    sample_weight: np.ndarray,
    random_state: int,
) -> float:
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import MinMaxScaler

    cv = GroupKFold(n_splits=n_splits)
    maes: list[float] = []

    for train_idx, val_idx in cv.split(X, y, groups=groups):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        w_train = sample_weight[train_idx]

        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        scaler_x = MinMaxScaler()
        X_train_scaled = scaler_x.fit_transform(X_train_imp)
        X_val_scaled = scaler_x.transform(X_val_imp)

        scaler_y = MinMaxScaler()
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

        params = dict(params)
        params["random_state"] = random_state
        model = model_cls(**params)
        model.fit(X_train_scaled, y_train_scaled, sample_weight=w_train)

        preds_scaled = model.predict(X_val_scaled)
        preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()

        maes.append(mean_absolute_error(y_val, preds))

    return float(np.mean(maes)) if maes else float("inf")


@dataclass
class OpenFPLModelBundle:
    position: int
    feature_cols: list[str]
    imputer: object
    scaler_x: object
    scaler_y: object
    models: list
    meta: dict

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].copy()
        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler_x.transform(X_imp)
        preds = [model.predict(X_scaled) for model in self.models]
        stacked = np.vstack(preds) if preds else np.zeros((1, len(X)))
        median_scaled = np.median(stacked, axis=0)
        return self.scaler_y.inverse_transform(median_scaled.reshape(-1, 1)).ravel()


def train_openfpl_models(
    df: pd.DataFrame,
    output_dir: Path,
    n_search: int = 100,
    k_best: int = 10,
    n_splits: int = 5,
    random_state: int = 42,
    positions: Iterable[int] | None = None,
    skip_existing: bool = False,
    n_jobs: int = 1,
) -> dict[int, OpenFPLModelBundle]:
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import MinMaxScaler
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "OpenFPL training dependencies are missing. "
            "Install with: uv pip install 'fpl-analysis[openfpl]'"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(random_state)
    bundles: dict[int, OpenFPLModelBundle] = {}

    positions = list(positions) if positions is not None else sorted(POSITION_NAMES)
    for position in positions:
        if position not in POSITION_NAMES:
            logger.warning("Skipping unknown position id %s", position)
            continue

        bundle_path = output_dir / f"{POSITION_NAMES[position]}.joblib"
        if skip_existing and bundle_path.exists():
            logger.info("Skipping %s (bundle already exists)", POSITION_NAMES[position])
            continue

        pos_df = df[df["element_type"] == position].copy()
        pos_df = pos_df.dropna(subset=["target_points"])
        if pos_df.empty:
            logger.warning("No rows for position %s", position)
            continue
        pos_name = POSITION_NAMES[position]
        pos_start = time.monotonic()

        feature_cols = get_openfpl_feature_columns(pos_df, position)
        valid_cols = [c for c in feature_cols if pos_df[c].notna().any()]
        dropped = sorted(set(feature_cols) - set(valid_cols))
        if dropped:
            logger.warning(
                "Dropping %d all-NaN features for position %s", len(dropped), position
            )
        feature_cols = valid_cols
        if not feature_cols:
            raise ValueError(f"No usable features for position {position}")
        # Drop unused columns early to reduce memory pressure
        keep_cols = feature_cols + ["target_points"]
        if "team_id" in pos_df.columns:
            keep_cols.append("team_id")
        if "team" in pos_df.columns:
            keep_cols.append("team")
        pos_df = pos_df[keep_cols].copy()
        X = pos_df[feature_cols].astype(np.float32)
        y = pos_df["target_points"].astype(np.float32).values
        groups = (
            pos_df["team_id"].values
            if "team_id" in pos_df.columns
            else pos_df["team"].values
        )

        weights = _make_sample_weights(y, POSITION_BINS[position])
        logger.info(
            "Training %s: rows=%d features=%d n_search=%d k_best=%d n_splits=%d",
            pos_name, len(X), len(feature_cols), n_search, k_best, n_splits,
        )

        candidates: list[tuple[str, dict, float]] = []
        progress = tqdm(
            range(n_search),
            desc=f"OpenFPL search ({pos_name})",
            unit="trial",
            leave=False,
        )
        checkpoint = max(1, n_search // 5)
        for i in progress:
            rf_params = _sample_rf_params(rng, n_jobs=n_jobs)
            rf_score = _evaluate_model(
                RandomForestRegressor,
                rf_params,
                X,
                y,
                groups,
                n_splits,
                weights,
                random_state,
            )
            candidates.append(("rf", rf_params, rf_score))

            xgb_params = _sample_xgb_params(rng, n_jobs=n_jobs)
            xgb_score = _evaluate_model(
                XGBRegressor,
                xgb_params,
                X,
                y,
                groups,
                n_splits,
                weights,
                random_state,
            )
            candidates.append(("xgb", xgb_params, xgb_score))

            if len(candidates) % 10 == 0:
                best = min(c[2] for c in candidates)
                progress.set_postfix(best_mae=f"{best:.3f}")
            if (i + 1) % checkpoint == 0 or (i + 1) == n_search:
                best = min(c[2] for c in candidates)
                logger.info(
                    "%s search progress: %d/%d trials, best_cv_mae=%.4f",
                    pos_name, i + 1, n_search, best,
                )

        candidates.sort(key=lambda x: x[2])
        selected = candidates[:k_best]
        logger.info(
            "%s search complete: selected %d models, best_cv_mae=%.4f",
            pos_name, len(selected), selected[0][2] if selected else float("nan"),
        )

        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X)
        scaler_x = MinMaxScaler()
        X_scaled = scaler_x.fit_transform(X_imp)
        scaler_y = MinMaxScaler()
        y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        models = []
        for kind, params, _score in selected:
            params = dict(params)
            params["random_state"] = random_state
            if kind == "rf":
                model = RandomForestRegressor(**params)
            else:
                model = XGBRegressor(**params)
            model.fit(X_scaled, y_scaled, sample_weight=weights)
            models.append(model)

        meta = {
            "n_search": n_search,
            "k_best": k_best,
            "n_splits": n_splits,
            "random_state": random_state,
        }

        bundle = OpenFPLModelBundle(
            position=position,
            feature_cols=feature_cols,
            imputer=imputer,
            scaler_x=scaler_x,
            scaler_y=scaler_y,
            models=models,
            meta=meta,
        )
        bundles[position] = bundle

        _save_bundle(bundle, bundle_path)
        logger.info(
            "Saved %s bundle to %s (elapsed %.1fs)",
            pos_name, bundle_path, time.monotonic() - pos_start,
        )

        # Free memory before next position
        del pos_df, X, y, candidates, models, bundle
        gc.collect()

    return bundles


def _save_bundle(bundle: OpenFPLModelBundle, path: Path) -> None:
    try:
        import joblib
    except ImportError as exc:
        raise ImportError(
            "OpenFPL model persistence requires joblib. "
            "Install with: uv pip install 'fpl-analysis[openfpl]'"
        ) from exc

    payload = {
        "position": bundle.position,
        "feature_cols": bundle.feature_cols,
        "imputer": bundle.imputer,
        "scaler_x": bundle.scaler_x,
        "scaler_y": bundle.scaler_y,
        "models": bundle.models,
        "meta": bundle.meta,
    }
    joblib.dump(payload, path)

    meta_path = path.with_suffix(".json")
    meta = {k: v for k, v in bundle.meta.items()}
    meta["position"] = bundle.position
    meta["feature_cols"] = bundle.feature_cols
    meta_path.write_text(json.dumps(meta, indent=2))


def load_openfpl_models(model_dir: Path | str) -> dict[int, OpenFPLModelBundle]:
    try:
        import joblib
    except ImportError as exc:
        raise ImportError(
            "OpenFPL model loading requires joblib. "
            "Install with: uv pip install 'fpl-analysis[openfpl]'"
        ) from exc

    model_dir = Path(model_dir)
    bundles: dict[int, OpenFPLModelBundle] = {}
    for pos, name in POSITION_NAMES.items():
        path = model_dir / f"{name}.joblib"
        if not path.exists():
            continue
        payload = joblib.load(path)
        bundles[pos] = OpenFPLModelBundle(
            position=payload["position"],
            feature_cols=payload["feature_cols"],
            imputer=payload["imputer"],
            scaler_x=payload["scaler_x"],
            scaler_y=payload["scaler_y"],
            models=payload["models"],
            meta=payload.get("meta", {}),
        )
    if not bundles:
        raise FileNotFoundError(f"No OpenFPL models found in {model_dir}")
    return bundles


def predict_openfpl_from_features(
    df: pd.DataFrame, bundles: dict[int, OpenFPLModelBundle]
) -> pd.Series:
    preds = pd.Series(index=df.index, dtype=float)
    for position, bundle in bundles.items():
        pos_df = df[df["element_type"] == position].copy()
        if pos_df.empty:
            continue
        needed = bundle.feature_cols
        missing = [c for c in needed if c not in pos_df.columns]
        if missing:
            for col in missing:
                pos_df[col] = np.nan
        preds.loc[pos_df.index] = bundle.predict(pos_df)
    return preds
