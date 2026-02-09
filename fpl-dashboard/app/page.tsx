"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, BarChart3, Brain, TrendingUp } from "lucide-react";
import { loadMetadata, loadSummaryStats } from "@/lib/data-loader";
import { formatPredictorName } from "@/lib/utils";
import type { DashboardMetadata, SummaryStats } from "@/lib/types";

export default function Home() {
  const [metadata, setMetadata] = useState<DashboardMetadata | null>(null);
  const [summary, setSummary] = useState<SummaryStats | null>(null);

  useEffect(() => {
    loadMetadata().then(setMetadata);
    loadSummaryStats().then(setSummary);
  }, []);

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
      {/* Hero Section */}
      <div className="text-center">
        <h1 className="text-5xl font-bold tracking-tight text-gray-900 sm:text-6xl">
          FPL Analysis Dashboard
        </h1>
        <p className="mt-6 text-lg leading-8 text-gray-600">
          Multi-Period Optimization for Fantasy Premier League using Machine
          Learning
        </p>
        <p className="text-sm text-gray-500 mt-2">
          Comparing heuristic, LightGBM, and OpenFPL prediction models
        </p>
      </div>

      {/* Quick Stats */}
      {summary && (
        <div className="mt-12 grid gap-6 sm:grid-cols-3">
          <div className="rounded-lg border bg-white p-6 shadow-sm">
            <div className="flex items-center space-x-2">
              <TrendingUp className="h-5 w-5 text-green-600" />
              <h3 className="text-sm font-medium text-gray-600">
                Best Configuration
              </h3>
            </div>
            <p className="mt-2 text-3xl font-bold text-gray-900">
              {summary.best_config.net_points}
            </p>
            <p className="mt-1 text-sm text-gray-500">
              {formatPredictorName(summary.best_config.predictor)} (h=
              {summary.best_config.horizon}, reg=
              {summary.best_config.transfer_regularization})
            </p>
          </div>

          <div className="rounded-lg border bg-white p-6 shadow-sm">
            <div className="flex items-center space-x-2">
              <BarChart3 className="h-5 w-5 text-purple-600" />
              <h3 className="text-sm font-medium text-gray-600">
                Configurations Tested
              </h3>
            </div>
            <p className="mt-2 text-3xl font-bold text-gray-900">
              {summary.total_configurations}
            </p>
            <p className="mt-1 text-sm text-gray-500">
              3 predictors × 3 horizons × 4 regularizations
            </p>
          </div>

          <div className="rounded-lg border bg-white p-6 shadow-sm">
            <div className="flex items-center space-x-2">
              <Brain className="h-5 w-5 text-blue-600" />
              <h3 className="text-sm font-medium text-gray-600">
                Predictor Averages
              </h3>
            </div>
            <div className="mt-2 space-y-1">
              {Object.entries(summary.predictor_averages)
                .sort(([, a], [, b]) => b - a)
                .map(([predictor, avg]) => (
                  <div key={predictor} className="flex justify-between text-sm">
                    <span className="text-gray-600">
                      {formatPredictorName(predictor)}
                    </span>
                    <span className="font-semibold text-gray-900">
                      {Math.round(avg)}
                    </span>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* Feature Cards */}
      <div className="mt-16 grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
        <Link
          href="/backtests"
          className="group relative overflow-hidden rounded-lg border bg-white p-6 shadow-sm transition-all hover:shadow-md"
        >
          <div className="flex items-center space-x-2">
            <BarChart3 className="h-6 w-6 text-purple-600" />
            <h3 className="text-lg font-semibold text-gray-900">Backtests</h3>
          </div>
          <p className="mt-2 text-sm text-gray-600">
            Explore strategy performance across different predictors and
            horizons
          </p>
          <div className="mt-4 flex items-center text-sm font-medium text-purple-600 group-hover:text-purple-700">
            View Analysis <ArrowRight className="ml-1 h-4 w-4" />
          </div>
        </Link>

        <Link
          href="/squad"
          className="group relative overflow-hidden rounded-lg border bg-white p-6 shadow-sm transition-all hover:shadow-md"
        >
          <div className="flex items-center space-x-2">
            <TrendingUp className="h-6 w-6 text-green-600" />
            <h3 className="text-lg font-semibold text-gray-900">Squad</h3>
          </div>
          <p className="mt-2 text-sm text-gray-600">
            View current squad, predictions, and transfer recommendations
          </p>
          <div className="mt-4 flex items-center text-sm font-medium text-green-600 group-hover:text-green-700">
            View Squad <ArrowRight className="ml-1 h-4 w-4" />
          </div>
        </Link>

        <Link
          href="/research"
          className="group relative overflow-hidden rounded-lg border bg-white p-6 shadow-sm transition-all hover:shadow-md"
        >
          <div className="flex items-center space-x-2">
            <Brain className="h-6 w-6 text-blue-600" />
            <h3 className="text-lg font-semibold text-gray-900">Research</h3>
          </div>
          <p className="mt-2 text-sm text-gray-600">
            Interactive tools for strategy simulation and parameter tuning
          </p>
          <div className="mt-4 flex items-center text-sm font-medium text-blue-600 group-hover:text-blue-700">
            Explore Tools <ArrowRight className="ml-1 h-4 w-4" />
          </div>
        </Link>

        <Link
          href="/docs"
          className="group relative overflow-hidden rounded-lg border bg-white p-6 shadow-sm transition-all hover:shadow-md"
        >
          <div className="flex items-center space-x-2">
            <svg
              className="h-6 w-6 text-orange-600"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253"
              />
            </svg>
            <h3 className="text-lg font-semibold text-gray-900">
              Documentation
            </h3>
          </div>
          <p className="mt-2 text-sm text-gray-600">
            Methodology, model details, and technical implementation
          </p>
          <div className="mt-4 flex items-center text-sm font-medium text-orange-600 group-hover:text-orange-700">
            Read Docs <ArrowRight className="ml-1 h-4 w-4" />
          </div>
        </Link>
      </div>

      {/* Metadata Footer */}
      {metadata && (
        <div className="mt-16 rounded-lg border bg-gray-50 p-4 text-center text-sm text-gray-600">
          Last updated: {new Date(metadata.last_updated).toLocaleString()} •
          Data from: {metadata.source_dir}
        </div>
      )}
    </div>
  );
}
