import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

/**
 * Utility function for merging Tailwind CSS classes
 */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * Format currency value (from £0.1m units to display)
 */
export function formatCurrency(value: number): string {
  return `£${(value / 10).toFixed(1)}m`;
}

/**
 * Format points with sign
 */
export function formatPoints(points: number): string {
  return points >= 0 ? `+${points}` : `${points}`;
}

/**
 * Format percentage
 */
export function formatPercent(value: number, decimals: number = 1): string {
  return `${value.toFixed(decimals)}%`;
}

/**
 * Get position color class
 */
export function getPositionColor(elementType: 1 | 2 | 3 | 4): string {
  const colors = {
    1: "text-yellow-600 bg-yellow-50 border-yellow-200", // GKP
    2: "text-blue-600 bg-blue-50 border-blue-200", // DEF
    3: "text-green-600 bg-green-50 border-green-200", // MID
    4: "text-red-600 bg-red-50 border-red-200", // FWD
  };
  return colors[elementType];
}

/**
 * Get position name
 */
export function getPositionName(elementType: 1 | 2 | 3 | 4): string {
  const names = {
    1: "GKP",
    2: "DEF",
    3: "MID",
    4: "FWD",
  };
  return names[elementType];
}

/**
 * Calculate cumulative points for a series
 */
export function calculateCumulative(points: number[]): number[] {
  let sum = 0;
  return points.map((p) => {
    sum += p;
    return sum;
  });
}

/**
 * Format predictor name for display
 */
export function formatPredictorName(predictor: string): string {
  const names: Record<string, string> = {
    heuristic: "Heuristic",
    lgbm: "LightGBM",
    openfpl: "OpenFPL",
  };
  return names[predictor] || predictor;
}

/**
 * Get color for predictor
 */
export function getPredictorColor(predictor: string): string {
  const colors: Record<string, string> = {
    heuristic: "#8b5cf6", // Purple
    lgbm: "#10b981", // Green
    openfpl: "#3b82f6", // Blue
  };
  return colors[predictor] || "#6b7280";
}
