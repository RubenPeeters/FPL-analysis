#!/usr/bin/env python3
"""Train LightGBM xP model from historical data."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from fpl.config import PROJECT_ROOT, load_config
from fpl.datasets import build_training_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Auto-detect feature columns from training DataFrame."""
    rolling = sorted(c for c in df.columns if "_mean_" in c and c[0] in ("p", "t", "o"))
    static = ["element_type", "was_home", "availability_bucket"]
    return rolling + [c for c in static if c in df.columns]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM xP model.")
    parser.add_argument("--seasons", nargs="*", type=int, help="Seasons to use (default: config).")
    parser.add_argument("--val-season", type=int, default=2024, help="Holdout season for validation.")
    parser.add_argument("--output", default=None, help="Model output path (default: data/models/lgbm_xp.txt).")
    parser.add_argument("--num-rounds", type=int, default=500, help="Max boosting rounds.")
    parser.add_argument("--early-stopping", type=int, default=50, help="Early stopping patience.")
    args = parser.parse_args()

    cfg = load_config()
    seasons = args.seasons or cfg.get("understat", {}).get("seasons", [])
    if not seasons:
        raise SystemExit("No seasons provided.")

    model_path = Path(args.output) if args.output else PROJECT_ROOT / "data" / "models" / "lgbm_xp.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Build dataset
    logger.info("Building training dataset for seasons %s...", seasons)
    df = build_training_dataset(seasons=[int(s) for s in seasons], config=cfg)
    logger.info("Dataset shape: %s", df.shape)

    # Identify features and target
    feature_cols = get_feature_columns(df)
    target_col = "target_points"
    logger.info("Features: %d columns", len(feature_cols))

    # Drop rows with NaN target
    df = df.dropna(subset=[target_col])

    # Train/val split by season
    train_df = df[df["season"] < args.val_season]
    val_df = df[df["season"] == args.val_season]

    if train_df.empty:
        raise SystemExit(f"No training data for seasons < {args.val_season}.")
    if val_df.empty:
        logger.warning("No validation data for season %d. Training without validation.", args.val_season)

    logger.info("Train: %d rows (%s), Val: %d rows (season %d)",
                len(train_df), sorted(train_df["season"].unique()), len(val_df), args.val_season)

    # Prepare LightGBM datasets
    categorical = ["element_type"]
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical, free_raw_data=False)

    valid_sets = [dtrain]
    valid_names = ["train"]
    if not val_df.empty:
        X_val = val_df[feature_cols]
        y_val = val_df[target_col]
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=False)
        valid_sets.append(dval)
        valid_names.append("val")

    # Train
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
    }

    callbacks = [lgb.log_evaluation(50)]
    if not val_df.empty:
        callbacks.append(lgb.early_stopping(args.early_stopping))

    logger.info("Training LightGBM (max %d rounds)...", args.num_rounds)
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=args.num_rounds,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )

    # Save model
    model.save_model(str(model_path))
    logger.info("Model saved to %s", model_path)

    # Evaluation
    if not val_df.empty:
        preds = model.predict(X_val)
        rmse = np.sqrt(np.mean((preds - y_val.values) ** 2))
        mae = np.mean(np.abs(preds - y_val.values))
        logger.info("Validation RMSE: %.3f, MAE: %.3f", rmse, mae)

    train_preds = model.predict(X_train)
    train_rmse = np.sqrt(np.mean((train_preds - y_train.values) ** 2))
    logger.info("Train RMSE: %.3f", train_rmse)

    # Feature importance
    importance = pd.DataFrame({
        "feature": model.feature_name(),
        "importance": model.feature_importance(importance_type="gain"),
    }).sort_values("importance", ascending=False)

    logger.info("Top 20 features by gain:")
    for _, row in importance.head(20).iterrows():
        logger.info("  %-40s %10.1f", row["feature"], row["importance"])


if __name__ == "__main__":
    main()
