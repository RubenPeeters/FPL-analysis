/**
 * Data loading utilities for static backtest data and FPL API
 */

import type {
  BacktestMetrics,
  GameweekData,
  CalibrationMetric,
  DashboardMetadata,
  SummaryStats,
} from "./types";

const BASE_PATH =
  process.env.NODE_ENV === "production" ? "/FPL-analysis" : "";

/**
 * Load backtest metrics (summary level)
 */
export async function loadBacktestMetrics(): Promise<BacktestMetrics[]> {
  try {
    const res = await fetch(`${BASE_PATH}/data/backtests/strategy_metrics.json`);
    if (!res.ok) return [];
    return res.json();
  } catch (error) {
    console.error("Failed to load backtest metrics:", error);
    return [];
  }
}

/**
 * Load per-gameweek backtest data
 */
export async function loadGameweekData(): Promise<GameweekData[]> {
  try {
    const res = await fetch(`${BASE_PATH}/data/backtests/strategy_by_gw.json`);
    if (!res.ok) return [];
    return res.json();
  } catch (error) {
    console.error("Failed to load gameweek data:", error);
    return [];
  }
}

/**
 * Load calibration report
 */
export async function loadCalibrationData(): Promise<CalibrationMetric[]> {
  try {
    const res = await fetch(
      `${BASE_PATH}/data/backtests/calibration_report.json`
    );
    if (!res.ok) return [];
    return res.json();
  } catch (error) {
    console.error("Failed to load calibration data:", error);
    return [];
  }
}

/**
 * Load summary statistics
 */
export async function loadSummaryStats(): Promise<SummaryStats | null> {
  try {
    const res = await fetch(`${BASE_PATH}/data/backtests/summary.json`);
    if (!res.ok) return null;
    return res.json();
  } catch (error) {
    console.error("Failed to load summary stats:", error);
    return null;
  }
}

/**
 * Load metadata
 */
export async function loadMetadata(): Promise<DashboardMetadata | null> {
  try {
    const res = await fetch(`${BASE_PATH}/data/backtests/metadata.json`);
    if (!res.ok) return null;
    return res.json();
  } catch (error) {
    console.error("Failed to load metadata:", error);
    return null;
  }
}

/**
 * FPL API: Fetch bootstrap-static data
 */
export async function fetchFPLBootstrap() {
  try {
    const res = await fetch(
      "https://fantasy.premierleague.com/api/bootstrap-static/"
    );
    if (!res.ok) throw new Error("Failed to fetch FPL data");
    return res.json();
  } catch (error) {
    console.error("Failed to fetch FPL bootstrap:", error);
    return null;
  }
}

/**
 * FPL API: Fetch fixtures
 */
export async function fetchFPLFixtures() {
  try {
    const res = await fetch(
      "https://fantasy.premierleague.com/api/fixtures/"
    );
    if (!res.ok) throw new Error("Failed to fetch fixtures");
    return res.json();
  } catch (error) {
    console.error("Failed to fetch FPL fixtures:", error);
    return null;
  }
}

/**
 * FPL API: Fetch player details
 */
export async function fetchPlayerDetails(playerId: number) {
  try {
    const res = await fetch(
      `https://fantasy.premierleague.com/api/element-summary/${playerId}/`
    );
    if (!res.ok) throw new Error("Failed to fetch player details");
    return res.json();
  } catch (error) {
    console.error("Failed to fetch player details:", error);
    return null;
  }
}
