"""OpenFPL-style model training and inference utilities."""

from __future__ import annotations

import gc
import heapq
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


# Position mapping follows the FPL API: 1=GKP, 2=DEF, 3=MID, 4=FWD.
# The paper's reference repo (daniegr/OpenFPL) does not distinguish AM;
# attacking midfielders are mapped into MID (position code 3).
POSITION_NAMES = {1: "gk", 2: "def", 3: "mid", 4: "fwd"}
POSITION_BINS = {1: 2, 2: 3, 3: 4, 4: 3}


def _expand_rolling(prefix: str, features: Iterable[str]) -> list[str]:
    return [f"{prefix}{feat}_mean_{w}" for feat in features for w in ROLLING_WINDOWS]


# --- Feature classification: required (FPL API) vs optional (Understat) ---
#
# Required features are always available from the FPL API.  Training and
# inference MUST fail if any required feature is absent.
#
# Optional features come from Understat scraping and may be missing for
# some seasons or at live inference time.  A warning is logged but execution
# continues.
#
# Feature source mapping (paper feature → local column prefix):
#   FPL API player stats  → p_  (fpl_points, minutes, goals_scored, ...)
#   FPL API team fixtures  → t_ / o_  (team_goals_scored, team_goals_conceded)
#   Understat player stats → p_  (xG, xA, shots, key_passes, xGChain, xGBuildup)
#   Understat team metrics → t_ / o_  (team_xG, team_xGA, team_deep, team_ppda, ...)
#   Static per-fixture     → was_home, availability_bucket, league ranks

REQUIRED_TEAM_FEATURES = [
    "team_goals_scored",
    "team_goals_conceded",
]
OPTIONAL_TEAM_FEATURES = [
    "team_xG",
    "team_xGA",
    "team_deep",
    "team_ppda",
    "team_ppda_allowed",
    "team_deep_allowed",
]
OPENFPL_TEAM_FEATURES = REQUIRED_TEAM_FEATURES + OPTIONAL_TEAM_FEATURES

OPENFPL_OPP_FEATURES = OPENFPL_TEAM_FEATURES.copy()

OPENFPL_STATIC_FEATURES = [
    "was_home",
    "availability_bucket",
    "team_league_rank",
    "opponent_team_league_rank",
]

REQUIRED_PLAYER_FEATURES_GK = [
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
OPTIONAL_PLAYER_FEATURES_GK: list[str] = []
OPENFPL_PLAYER_FEATURES_GK = REQUIRED_PLAYER_FEATURES_GK + OPTIONAL_PLAYER_FEATURES_GK

REQUIRED_PLAYER_FEATURES_OUTFIELD = [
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
    "bonus",
    "bps",
    "relevant_fpl_points",
]
OPTIONAL_PLAYER_FEATURES_OUTFIELD = [
    "xG",
    "xA",
    "xGChain",
    "xGBuildup",
    "shots",
    "key_passes",
]
OPENFPL_PLAYER_FEATURES_OUTFIELD = (
    REQUIRED_PLAYER_FEATURES_OUTFIELD + OPTIONAL_PLAYER_FEATURES_OUTFIELD
)


def _build_required_columns(position: int) -> list[str]:
    """Return the columns that MUST be present for a position."""
    if position == 1:
        req_player = REQUIRED_PLAYER_FEATURES_GK
    else:
        req_player = REQUIRED_PLAYER_FEATURES_OUTFIELD
    cols: list[str] = []
    cols.extend(_expand_rolling("p_", req_player))
    cols.extend(_expand_rolling("t_", REQUIRED_TEAM_FEATURES))
    cols.extend(_expand_rolling("o_", REQUIRED_TEAM_FEATURES))
    cols.extend(OPENFPL_STATIC_FEATURES)
    return cols


def get_openfpl_feature_columns(df: pd.DataFrame, position: int) -> list[str]:
    """Build OpenFPL feature list for a position, enforcing required features.

    Raises ``ValueError`` if any required feature is absent from *df*.
    Optional (Understat-derived) features that are absent trigger a warning.
    """
    if position == 1:
        player_feats = OPENFPL_PLAYER_FEATURES_GK
    else:
        player_feats = OPENFPL_PLAYER_FEATURES_OUTFIELD

    all_cols: list[str] = []
    all_cols.extend(_expand_rolling("p_", player_feats))
    all_cols.extend(_expand_rolling("t_", OPENFPL_TEAM_FEATURES))
    all_cols.extend(_expand_rolling("o_", OPENFPL_OPP_FEATURES))
    all_cols.extend(OPENFPL_STATIC_FEATURES)

    required = set(_build_required_columns(position))
    missing_required = sorted(c for c in required if c not in df.columns)
    if missing_required:
        raise ValueError(
            f"Position {POSITION_NAMES.get(position, position)} missing "
            f"{len(missing_required)} required features: {missing_required[:5]}"
            + (f" ... and {len(missing_required) - 5} more" if len(missing_required) > 5 else "")
        )

    existing = [c for c in all_cols if c in df.columns]
    optional_missing = [c for c in all_cols if c not in df.columns]
    if optional_missing:
        logger.warning(
            "Position %s: %d optional features absent (Understat data not available)",
            POSITION_NAMES.get(position, position),
            len(optional_missing),
        )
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
    """Compute balanced sample weights following the OpenFPL paper methodology.

    Steps: discretize targets → sklearn balanced weighting → 95th pctl clip → unit mean.
    """
    from sklearn.utils.class_weight import compute_sample_weight

    if len(y) == 0:
        return np.array([])
    try:
        bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    except ValueError:
        bins = pd.Series([0] * len(y))
    bins = np.asarray(bins, dtype=int)

    weights = compute_sample_weight("balanced", bins)
    # Clip at 95th percentile to limit outlier influence
    cap = np.percentile(weights, 95)
    weights = np.clip(weights, 0, cap)
    # Rescale to unit mean
    mean_w = weights.mean()
    if mean_w > 0:
        weights = weights / mean_w
    return weights


def _sample_rf_params(rng: random.Random, n_jobs: int) -> dict:
    """Sample RF hyperparameters from the OpenFPL paper's discrete grid."""
    return {
        "n_estimators": rng.choice([200, 400, 800]),
        "max_depth": rng.choice([10, 20, None]),
        "min_samples_split": rng.choice([2, 5]),
        "min_samples_leaf": rng.choice([1, 2, 5]),
        "max_features": rng.choice(["sqrt", 0.2, 1.0]),
        "bootstrap": rng.choice([True, False]),
        "n_jobs": n_jobs,
    }


def _sample_xgb_params(rng: random.Random, n_jobs: int, use_gpu: bool = False) -> dict:
    """Sample XGBoost hyperparameters from the OpenFPL paper's discrete grid."""
    params = {
        "n_estimators": rng.choice([300, 600, 1200]),
        "learning_rate": rng.choice([0.01, 0.05, 0.1]),
        "max_depth": rng.choice([3, 5, 7]),
        "subsample": rng.choice([0.5, 0.75, 1.0]),
        "colsample_bytree": rng.choice([0.5, 0.75, 1.0]),
        "min_child_weight": rng.choice([1.0, 5.0]),
        "gamma": rng.choice([0.0, 0.1]),
        "reg_lambda": rng.choice([1.0, 5.0]),
        "n_jobs": n_jobs,
        "objective": "reg:squarederror",
        "verbosity": 0,
    }
    if use_gpu:
        params["device"] = "cuda"
        params["tree_method"] = "hist"
    return params


def _evaluate_and_collect(
    model_cls,
    params: dict,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    sample_weight: np.ndarray,
    random_state: int,
) -> tuple[float, list]:
    """Train model per CV fold, return (mean_mae, fold_models).

    Fold models are kept for the ensemble (paper methodology: K×n_splits models).
    """
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import MinMaxScaler

    cv = GroupKFold(n_splits=n_splits)
    maes: list[float] = []
    fold_models: list = []
    require_gpu = str(params.get("device", "")).lower() == "cuda"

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

        fold_params = dict(params)
        fold_params["random_state"] = random_state
        model = model_cls(**fold_params)
        model.fit(X_train_scaled, y_train_scaled, sample_weight=w_train)
        if require_gpu and hasattr(model, "get_booster"):
            try:
                cfg = json.loads(model.get_booster().save_config())
                actual = (
                    cfg.get("learner", {})
                    .get("generic_param", {})
                    .get("device", "")
                    .lower()
                )
            except Exception:
                actual = ""
            if not actual.startswith("cuda"):
                raise RuntimeError(
                    "GPU requested for XGBoost but training ran on CPU. "
                    "Ensure CUDA runtime is available in WSL and XGBoost can see the GPU."
                )

        preds_scaled = model.predict(X_val_scaled)
        preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()

        maes.append(mean_absolute_error(y_val, preds))
        fold_models.append(model)

    mae = float(np.mean(maes)) if maes else float("inf")
    return mae, fold_models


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
        """Predict using all ensemble models and take the median.

        Uses np.nan_to_num(0) for missing values, matching the paper's
        reference implementation (play.ipynb).
        """
        X = df[self.feature_cols].values.astype(float)
        X = np.nan_to_num(X, nan=0.0)
        X_scaled = np.nan_to_num(self.scaler_x.transform(X), nan=0.0)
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
    use_gpu: bool = False,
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

        # K-Best heap: max-heap of size k_best (negate MAE for max-heap via heapq)
        # Each entry: (-mae, seq, kind, params, fold_models)
        # seq is a tiebreaker to avoid comparing dicts
        kbest_heap: list[tuple[float, int, str, dict, list]] = []
        seq_counter = 0
        progress = tqdm(
            range(n_search),
            desc=f"OpenFPL search ({pos_name})",
            unit="trial",
            leave=False,
        )
        checkpoint = max(1, n_search // 5)

        def _maybe_insert(kind: str, params: dict, mae: float, fold_models: list) -> None:
            nonlocal seq_counter, kbest_heap
            if len(kbest_heap) < k_best:
                heapq.heappush(kbest_heap, (-mae, seq_counter, kind, params, fold_models))
                seq_counter += 1
            elif mae < -kbest_heap[0][0]:
                # New candidate beats worst in heap — replace it
                heapq.heapreplace(kbest_heap, (-mae, seq_counter, kind, params, fold_models))
                seq_counter += 1

        for i in progress:
            rf_params = _sample_rf_params(rng, n_jobs=n_jobs)
            rf_score, rf_fold_models = _evaluate_and_collect(
                RandomForestRegressor,
                rf_params,
                X,
                y,
                groups,
                n_splits,
                weights,
                random_state,
            )
            _maybe_insert("rf", rf_params, rf_score, rf_fold_models)

            xgb_params = _sample_xgb_params(rng, n_jobs=n_jobs, use_gpu=use_gpu)
            xgb_score, xgb_fold_models = _evaluate_and_collect(
                XGBRegressor,
                xgb_params,
                X,
                y,
                groups,
                n_splits,
                weights,
                random_state,
            )
            _maybe_insert("xgb", xgb_params, xgb_score, xgb_fold_models)

            if (i + 1) % 5 == 0 and kbest_heap:
                best = -max(kbest_heap)[0]
                progress.set_postfix(best_mae=f"{best:.3f}")
            if (i + 1) % checkpoint == 0 or (i + 1) == n_search:
                if kbest_heap:
                    best = -max(kbest_heap)[0]
                    logger.info(
                        "%s search progress: %d/%d trials, best_cv_mae=%.4f",
                        pos_name, i + 1, n_search, best,
                    )

        # Extract selected configs sorted by MAE (best first)
        selected = sorted(kbest_heap, key=lambda x: -x[0])
        best_mae = -selected[0][0] if selected else float("nan")
        logger.info(
            "%s search complete: selected %d configs, best_cv_mae=%.4f",
            pos_name, len(selected), best_mae,
        )

        # Collect all fold models from selected configs (K × n_splits)
        models: list = []
        rf_count = sum(1 for _, _, kind, _, _ in selected if kind == "rf")
        xgb_count = sum(1 for _, _, kind, _, _ in selected if kind == "xgb")
        for _neg_mae, _seq, _kind, _params, fold_models in selected:
            models.extend(fold_models)
        logger.info(
            "%s ensemble: %d models (%d configs × %d folds, rf=%d xgb=%d)",
            pos_name, len(models), len(selected), n_splits, rf_count, xgb_count,
        )
        if rf_count == 0 or xgb_count == 0:
            missing = "RF" if rf_count == 0 else "XGBoost"
            logger.warning(
                "%s ensemble contains no %s models — consider increasing n_search",
                pos_name, missing,
            )

        # Fit global scalers on full data for prediction-time use.
        # NOTE: Fold models were trained with fold-specific MinMaxScalers, but at
        # inference time we apply a single global scaler.  This matches the paper's
        # reference implementation (play.ipynb) which loads one shared xscaler/yscaler
        # and applies it to all fold-model predictions.  The approximation is
        # reasonable because MinMaxScaler ranges are similar across GroupKFold splits.
        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X)
        scaler_x = MinMaxScaler()
        scaler_x.fit(X_imp)
        scaler_y = MinMaxScaler()
        scaler_y.fit(y.reshape(-1, 1))

        meta = {
            "n_search": n_search,
            "k_best": k_best,
            "n_splits": n_splits,
            "n_models": len(models),
            "rf_count": rf_count,
            "xgb_count": xgb_count,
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
        del pos_df, X, y, kbest_heap, models, bundle, selected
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
    meta["n_features"] = len(bundle.feature_cols)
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

    import logging
    logger = logging.getLogger(__name__)

    model_dir = Path(model_dir)
    bundles: dict[int, OpenFPLModelBundle] = {}
    for pos, name in POSITION_NAMES.items():
        path = model_dir / f"{name}.joblib"
        if not path.exists():
            continue
        logger.info(f"Loading OpenFPL {name} bundle from {path} (size: {path.stat().st_size / 1e9:.2f} GB)")
        # Load directly into RAM - requires sufficient memory (24GB+ recommended)
        payload = joblib.load(path)

        # Force single-threaded CPU-only prediction to avoid threading deadlocks
        models = payload["models"]
        for model in models:
            # Try multiple approaches to force single-threaded CPU-only mode
            if hasattr(model, 'set_params'):
                try:
                    # XGBoost parameters
                    model.set_params(
                        n_jobs=1,
                        nthread=1,
                        tree_method='auto',  # Ensure no GPU
                        predictor='cpu_predictor',  # Force CPU predictor
                    )
                except Exception:
                    # Sklearn parameters
                    try:
                        model.set_params(n_jobs=1)
                    except Exception:
                        pass
            # Direct attribute setting as fallback
            if hasattr(model, 'n_jobs'):
                model.n_jobs = 1
            if hasattr(model, 'nthread'):
                model.nthread = 1

        bundles[pos] = OpenFPLModelBundle(
            position=payload["position"],
            feature_cols=payload["feature_cols"],
            imputer=payload["imputer"],
            scaler_x=payload["scaler_x"],
            scaler_y=payload["scaler_y"],
            models=models,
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
