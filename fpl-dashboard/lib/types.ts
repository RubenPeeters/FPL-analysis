/**
 * TypeScript type definitions for FPL data structures
 */

export interface Player {
  element_id: number;
  code: number;
  web_name: string;
  first_name: string;
  second_name: string;
  element_type: 1 | 2 | 3 | 4; // 1=GKP, 2=DEF, 3=MID, 4=FWD
  team: string;
  team_code: number;
  now_cost: number; // In £0.1m units (e.g., 75 = £7.5m)
  cost_change_start: number;
  total_points: number;
  points_per_game: number;
  minutes: number;
  goals_scored: number;
  assists: number;
  clean_sheets: number;
  goals_conceded: number;
  bonus: number;
  bps: number;
  influence: number;
  creativity: number;
  threat: number;
  ict_index: number;
  form: number;
  selected_by_percent: number;
  chance_of_playing_next_round: number | null;
  xp?: number; // Expected points (from predictor)
}

export interface BacktestMetrics {
  season: number;
  predictor: "heuristic" | "lgbm" | "openfpl";
  horizon: number;
  transfer_regularization: number;
  gws: number;
  total_raw_points: number;
  total_hit_points: number;
  total_net_points: number;
  avg_net_points: number;
  total_transfers: number;
  total_paid_transfers: number;
  avg_prediction_error: number;
  avg_transfers_per_gw: number;
  paid_transfer_rate: number;
  hit_roi: number;
}

export interface GameweekData {
  season: number;
  predictor: "heuristic" | "lgbm" | "openfpl";
  horizon: number;
  transfer_regularization: number;
  gw: number;
  raw_points: number;
  hit_points: number;
  net_points: number;
  xi_points: number;
  captain_points: number;
  predicted_xi_xp: number;
  predicted_captain_xp: number;
  prediction_error: number;
  num_transfers: number;
  paid_transfers: number;
}

export interface CalibrationMetric {
  predictor: string;
  horizon: number;
  transfer_regularization: number;
  correlation: number;
  mae: number;
  rmse: number;
  mean_error: number;
  mpe_percent: number;
  avg_predicted: number;
  avg_actual: number;
  n_gameweeks: number;
}

export interface SquadState {
  squad: SquadPlayer[];
  bank: number; // In £0.1m units
  ft_balance: number;
  chips: ChipStatus;
}

export interface SquadPlayer {
  element_id: number;
  purchase_price: number;
  selling_price: number;
}

export interface ChipStatus {
  triple_captain: ChipInfo;
  bench_boost: ChipInfo;
  wildcard: ChipInfo;
  free_hit: ChipInfo;
}

export interface ChipInfo {
  available: boolean;
  forced_gw: number | null;
  allowed_gws: number[];
}

export interface TransferPlan {
  gameweek: number;
  squad: number[];
  starting_xi: number[];
  captain: number;
  vice_captain: number;
  num_transfers: number;
  paid_transfers: number;
  net_gain: number;
  predicted_points: number;
}

export interface DashboardMetadata {
  last_updated: string;
  source_dir: string;
  timestamp: number;
  data_version: string;
}

export interface SummaryStats {
  best_config: {
    predictor: string;
    horizon: number;
    transfer_regularization: number;
    net_points: number;
  };
  predictor_averages: Record<string, number>;
  total_configurations: number;
}

export const POSITION_NAMES = {
  1: "GKP",
  2: "DEF",
  3: "MID",
  4: "FWD",
} as const;

export const POSITION_COLORS = {
  1: "bg-yellow-500", // GKP
  2: "bg-blue-500", // DEF
  3: "bg-green-500", // MID
  4: "bg-red-500", // FWD
} as const;
