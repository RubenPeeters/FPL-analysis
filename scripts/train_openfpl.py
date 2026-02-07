#!/usr/bin/env python3
"""Train OpenFPL-style models (per position)."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from fpl.config import PROJECT_ROOT, load_config
from fpl.datasets import build_training_dataset
from fpl.openfpl import (
    POSITION_NAMES,
    get_openfpl_candidate_feature_columns,
    train_openfpl_models,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _acquire_lock(output_dir: Path) -> Path:
    """Prevent concurrent training runs writing to the same output directory."""
    lock_path = output_dir / ".train_openfpl.lock"
    payload = f"pid={os.getpid()}\nstarted={datetime.utcnow().isoformat()}Z\ncmd={' '.join(sys.argv)}\n"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        details = lock_path.read_text() if lock_path.exists() else "<missing>"
        raise SystemExit(
            f"Another training run is active for {output_dir}.\n"
            f"Lock file: {lock_path}\n"
            f"{details}\n"
            "If no run is active, remove the lock file and retry."
        )
    with os.fdopen(fd, "w") as f:
        f.write(payload)
    return lock_path


def _release_lock(lock_path: Path) -> None:
    if lock_path.exists():
        lock_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OpenFPL models.")
    parser.add_argument("--seasons", nargs="*", type=int, help="Seasons to use (default: config).")
    parser.add_argument("--output-dir", default=None, help="Model output directory.")
    parser.add_argument("--n-search", type=int, default=100, help="Random search size per model type.")
    parser.add_argument("--k-best", type=int, default=10, help="Top-K models to keep.")
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold splits.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--positions",
        nargs="*",
        choices=list(POSITION_NAMES.values()),
        help="Positions to train (gk def mid fwd). Defaults to all.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training positions with existing model bundles.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Max parallel jobs for model training (default: 1).",
    )
    args = parser.parse_args()

    try:
        import sklearn  # noqa: F401
        import xgboost  # noqa: F401
        import joblib  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "OpenFPL training dependencies are missing. "
            "Install with: uv pip install 'fpl-analysis[openfpl]'"
        ) from exc

    cfg = load_config()
    seasons = args.seasons or cfg.get("understat", {}).get("seasons", [])
    if not seasons:
        raise SystemExit("No seasons provided.")

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / "data" / "models" / "openfpl"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = _acquire_lock(output_dir)
    logger.info("OpenFPL training started (pid=%s)", os.getpid())
    logger.info("Output dir: %s", output_dir)

    try:
        logger.info("Building training dataset for seasons %s...", seasons)
        keep_candidates = set(get_openfpl_candidate_feature_columns())
        keep_candidates.update({"element_type", "target_points", "team_id", "team"})
        frames: list[pd.DataFrame] = []
        for idx, season in enumerate(seasons, start=1):
            logger.info("Building season %s (%d/%d)...", season, idx, len(seasons))
            season_df = build_training_dataset(seasons=[int(season)], config=cfg)
            keep_cols = [c for c in season_df.columns if c in keep_candidates]
            season_df = season_df[keep_cols].copy()
            float_cols = season_df.select_dtypes(include=["float64"]).columns
            if len(float_cols):
                season_df[float_cols] = season_df[float_cols].astype("float32")
            int_cols = season_df.select_dtypes(include=["int64"]).columns
            if len(int_cols):
                season_df[int_cols] = season_df[int_cols].astype("int32")
            logger.info("Season %s reduced dataset shape: %s", season, season_df.shape)
            frames.append(season_df)
            del season_df
            gc.collect()

        df = pd.concat(frames, ignore_index=True)
        logger.info("Combined dataset shape: %s", df.shape)

        positions = None
        if args.positions:
            inv = {v: k for k, v in POSITION_NAMES.items()}
            positions = [inv[p] for p in args.positions]

        logger.info(
            "Training config: positions=%s n_search=%d k_best=%d n_splits=%d n_jobs=%d skip_existing=%s",
            args.positions or list(POSITION_NAMES.values()),
            args.n_search,
            args.k_best,
            args.n_splits,
            args.n_jobs,
            args.skip_existing,
        )

        train_openfpl_models(
            df,
            output_dir=output_dir,
            n_search=args.n_search,
            k_best=args.k_best,
            n_splits=args.n_splits,
            random_state=args.random_state,
            positions=positions,
            skip_existing=args.skip_existing,
            n_jobs=args.n_jobs,
        )
    finally:
        _release_lock(lock_path)
        logger.info("OpenFPL training finished (pid=%s)", os.getpid())


if __name__ == "__main__":
    main()
