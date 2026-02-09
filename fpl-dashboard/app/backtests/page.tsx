"use client";

import { useEffect, useState } from "react";
import { loadBacktestMetrics, loadGameweekData } from "@/lib/data-loader";
import { BacktestChart } from "@/components/BacktestChart";
import { ComparisonTable } from "@/components/ComparisonTable";
import type { BacktestMetrics, GameweekData } from "@/lib/types";

export default function BacktestsPage() {
  const [metrics, setMetrics] = useState<BacktestMetrics[]>([]);
  const [gameweekData, setGameweekData] = useState<GameweekData[]>([]);

  useEffect(() => {
    loadBacktestMetrics().then(setMetrics);
    loadGameweekData().then(setGameweekData);
  }, []);

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Strategy Backtests</h1>
        <p className="mt-2 text-sm text-gray-600">
          Performance analysis across different predictors, horizons, and
          transfer regularization values
        </p>
      </div>

      {/* Performance Chart */}
      {gameweekData.length > 0 ? (
        <div className="mb-8 rounded-lg border bg-white p-6 shadow-sm">
          <h2 className="mb-4 text-xl font-semibold text-gray-900">
            Cumulative Points Over Season
          </h2>
          <BacktestChart data={gameweekData} />
        </div>
      ) : (
        <div className="mb-8 rounded-lg border bg-white p-6 shadow-sm">
          <div className="text-center">
            <p className="text-gray-500">
              No backtest data available. Run the export script to generate data:
            </p>
            <code className="mt-2 block rounded bg-gray-100 p-2 text-sm">
              python scripts/export_dashboard_data.py
            </code>
          </div>
        </div>
      )}

      {/* Comparison Table */}
      {metrics.length > 0 ? (
        <div className="rounded-lg border bg-white shadow-sm">
          <div className="border-b px-6 py-4">
            <h2 className="text-xl font-semibold text-gray-900">
              Configuration Comparison
            </h2>
            <p className="mt-1 text-sm text-gray-600">
              Click column headers to sort. Best configuration highlighted in green.
            </p>
          </div>
          <ComparisonTable data={metrics} />
        </div>
      ) : (
        <div className="rounded-lg border bg-white p-6 shadow-sm">
          <div className="text-center text-gray-500">
            No metrics data available yet.
          </div>
        </div>
      )}

      {/* Key Insights */}
      {metrics.length > 0 && (
        <div className="mt-8 grid gap-6 sm:grid-cols-3">
          <div className="rounded-lg border bg-blue-50 p-6">
            <h3 className="text-sm font-medium text-blue-900">Best Net Points</h3>
            <p className="mt-2 text-2xl font-bold text-blue-700">
              {Math.max(...metrics.map((m) => m.total_net_points))}
            </p>
          </div>
          <div className="rounded-lg border bg-green-50 p-6">
            <h3 className="text-sm font-medium text-green-900">
              Lowest Avg Pred Error
            </h3>
            <p className="mt-2 text-2xl font-bold text-green-700">
              {Math.min(...metrics.map((m) => Math.abs(m.avg_prediction_error))).toFixed(
                1
              )}
            </p>
          </div>
          <div className="rounded-lg border bg-purple-50 p-6">
            <h3 className="text-sm font-medium text-purple-900">Best Hit ROI</h3>
            <p className="mt-2 text-2xl font-bold text-purple-700">
              {Math.max(...metrics.map((m) => m.hit_roi)).toFixed(2)}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
