#!/usr/bin/env python3
"""Analyze predictor calibration from strategy backtest results."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import numpy as np


def analyze_calibration(backtest_dir: Path) -> pd.DataFrame:
    """Calculate calibration metrics from backtest results."""

    # Load backtest results
    by_gw_file = backtest_dir / "strategy_by_gw.csv"
    if not by_gw_file.exists():
        print(f"Error: {by_gw_file} not found")
        sys.exit(1)

    df = pd.read_csv(by_gw_file)

    # Calculate calibration metrics by predictor/horizon/regularization
    results = []

    for (predictor, horizon, reg), group in df.groupby(
        ["predictor", "horizon", "transfer_regularization"]
    ):
        # Predicted vs Actual correlation
        corr = group[["predicted_xi_xp", "xi_points"]].corr().iloc[0, 1]

        # Mean Absolute Error
        mae = (group["predicted_xi_xp"] - group["xi_points"]).abs().mean()

        # Mean Percentage Error
        mpe = ((group["predicted_xi_xp"] - group["xi_points"]) / group["xi_points"]).mean() * 100

        # Mean prediction error (signed)
        mean_error = (group["predicted_xi_xp"] - group["xi_points"]).mean()

        # Root Mean Square Error
        rmse = np.sqrt(((group["predicted_xi_xp"] - group["xi_points"]) ** 2).mean())

        # Average predicted and actual
        avg_predicted = group["predicted_xi_xp"].mean()
        avg_actual = group["xi_points"].mean()

        results.append({
            "predictor": predictor,
            "horizon": horizon,
            "transfer_regularization": reg,
            "correlation": round(corr, 3),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mean_error": round(mean_error, 2),
            "mpe_percent": round(mpe, 2),
            "avg_predicted": round(avg_predicted, 2),
            "avg_actual": round(avg_actual, 2),
            "n_gameweeks": len(group),
        })

    return pd.DataFrame(results)


def main():
    if len(sys.argv) > 1:
        backtest_dir = Path(sys.argv[1])
    else:
        # Find most recent strategy backtest
        backtest_root = Path("data/backtests")
        strategy_dirs = sorted(
            [d for d in backtest_root.glob("strategy_*") if d.is_dir()],
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        if not strategy_dirs:
            print("Error: No strategy backtest directories found")
            sys.exit(1)
        backtest_dir = strategy_dirs[0]

    print(f"Analyzing calibration from: {backtest_dir}")

    calibration_df = analyze_calibration(backtest_dir)

    # Sort by predictor, then horizon, then regularization
    calibration_df = calibration_df.sort_values(
        ["predictor", "horizon", "transfer_regularization"]
    )

    # Save report
    output_file = backtest_dir / "calibration_report.csv"
    calibration_df.to_csv(output_file, index=False)
    print(f"\nCalibration report saved to: {output_file}")

    # Print summary
    print("\n" + "=" * 80)
    print("CALIBRATION ANALYSIS SUMMARY")
    print("=" * 80)
    print(calibration_df.to_string(index=False))

    # Highlight best performers
    print("\n" + "-" * 80)
    print("BEST PERFORMERS BY METRIC")
    print("-" * 80)

    best_corr = calibration_df.nsmallest(1, "correlation", keep="first")
    print(f"\nHighest Correlation:")
    print(f"  {best_corr.iloc[0]['predictor']} h={best_corr.iloc[0]['horizon']} reg={best_corr.iloc[0]['transfer_regularization']}: r={best_corr.iloc[0]['correlation']}")

    best_mae = calibration_df.nsmallest(1, "mae", keep="first")
    print(f"\nLowest MAE:")
    print(f"  {best_mae.iloc[0]['predictor']} h={best_mae.iloc[0]['horizon']} reg={best_mae.iloc[0]['transfer_regularization']}: MAE={best_mae.iloc[0]['mae']}")

    most_accurate = calibration_df.loc[calibration_df["mean_error"].abs().idxmin()]
    print(f"\nMost Accurate (lowest |mean_error|):")
    print(f"  {most_accurate['predictor']} h={most_accurate['horizon']} reg={most_accurate['transfer_regularization']}: error={most_accurate['mean_error']}")


if __name__ == "__main__":
    main()
