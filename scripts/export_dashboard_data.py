#!/usr/bin/env python3
"""Export backtest data to JSON for web dashboard."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


def find_latest_backtest() -> Path | None:
    """Find the most recent strategy backtest directory."""
    backtest_root = Path("data/backtests")
    if not backtest_root.exists():
        return None

    strategy_dirs = sorted(
        [d for d in backtest_root.glob("strategy_*") if d.is_dir()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )

    return strategy_dirs[0] if strategy_dirs else None


def export_backtest_data(backtest_dir: Path, output_dir: Path) -> None:
    """Export backtest CSVs to JSON format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export strategy metrics
    metrics_file = backtest_dir / "strategy_metrics.csv"
    if metrics_file.exists():
        metrics_df = pd.read_csv(metrics_file)
        metrics_json = output_dir / "strategy_metrics.json"
        metrics_df.to_json(metrics_json, orient="records", indent=2)
        print(f"✓ Exported {len(metrics_df)} strategy metrics to {metrics_json}")

    # 2. Export per-gameweek data
    by_gw_file = backtest_dir / "strategy_by_gw.csv"
    if by_gw_file.exists():
        by_gw_df = pd.read_csv(by_gw_file)
        by_gw_json = output_dir / "strategy_by_gw.json"
        by_gw_df.to_json(by_gw_json, orient="records", indent=2)
        print(f"✓ Exported {len(by_gw_df)} gameweek records to {by_gw_json}")

    # 3. Export calibration report if exists
    cal_file = backtest_dir / "calibration_report.csv"
    if cal_file.exists():
        cal_df = pd.read_csv(cal_file)
        cal_json = output_dir / "calibration_report.json"
        cal_df.to_json(cal_json, orient="records", indent=2)
        print(f"✓ Exported calibration report to {cal_json}")

    # 4. Create metadata
    metadata = {
        "last_updated": datetime.now().isoformat(),
        "source_dir": str(backtest_dir.name),
        "timestamp": backtest_dir.stat().st_mtime,
        "data_version": "1.0",
    }

    metadata_json = output_dir / "metadata.json"
    with open(metadata_json, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Created metadata at {metadata_json}")


def create_summary_stats(output_dir: Path) -> None:
    """Create summary statistics for dashboard."""
    metrics_file = output_dir / "strategy_metrics.json"
    if not metrics_file.exists():
        return

    with open(metrics_file) as f:
        metrics = json.load(f)

    if not metrics:
        return

    # Find best performing configuration
    best_config = max(metrics, key=lambda x: x["total_net_points"])

    # Calculate averages by predictor
    predictors = {}
    for m in metrics:
        pred = m["predictor"]
        if pred not in predictors:
            predictors[pred] = []
        predictors[pred].append(m["total_net_points"])

    predictor_avg = {
        pred: sum(points) / len(points) for pred, points in predictors.items()
    }

    summary = {
        "best_config": {
            "predictor": best_config["predictor"],
            "horizon": best_config["horizon"],
            "transfer_regularization": best_config["transfer_regularization"],
            "net_points": best_config["total_net_points"],
        },
        "predictor_averages": predictor_avg,
        "total_configurations": len(metrics),
    }

    summary_json = output_dir / "summary.json"
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Created summary stats at {summary_json}")


def main():
    """Main export function."""
    # Find latest backtest
    latest_backtest = find_latest_backtest()
    if not latest_backtest:
        print("Error: No strategy backtest directories found in data/backtests/")
        sys.exit(1)

    print(f"Found latest backtest: {latest_backtest.name}")

    # Output to dashboard public/data directory
    output_dir = Path("fpl-dashboard/public/data/backtests")

    # Export data
    export_backtest_data(latest_backtest, output_dir)

    # Create summary stats
    create_summary_stats(output_dir)

    print(f"\n✅ Dashboard data exported successfully to {output_dir}")
    print("Next steps:")
    print("  1. cd fpl-dashboard")
    print("  2. npm run dev")
    print("  3. Open http://localhost:3000")


if __name__ == "__main__":
    main()
