"""Historical backtesting utilities for comparing xP predictors."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pulp

from fpl.config import PROJECT_ROOT, load_config
from fpl.datasets import build_training_dataset, load_fpl_historical_season, load_fpl_players_season
from fpl.features import compute_rolling_means, normalize_text
from fpl.models import POSITION_MAP, UserState
from fpl.solver import MPOSolver
from fpl.xp import HeuristicPredictor, LGBMPredictor, OpenFPLPredictor, _PLAYER_STATS

logger = logging.getLogger(__name__)


@dataclass
class BacktestOutputs:
    summary: pd.DataFrame
    by_gw: pd.DataFrame
    output_dir: Path


@dataclass
class StrategyBacktestOutputs:
    summary: pd.DataFrame
    by_gw: pd.DataFrame
    output_dir: Path


@dataclass
class ComparisonReportOutputs:
    comparison: pd.DataFrame
    backtest_summary: pd.DataFrame
    strategy_summary: pd.DataFrame
    output_dir: Path
    backtest_output_dir: Path
    strategy_output_dir: Path


def build_fixtures_from_history(fpl_hist: pd.DataFrame) -> pd.DataFrame:
    required = {"gw", "team", "opponent_team", "was_home"}
    missing = required.difference(fpl_hist.columns)
    if missing:
        raise ValueError(f"fpl_hist missing required columns: {sorted(missing)}")

    extra_cols = [c for c in ["team_h_score", "team_a_score", "date", "kickoff_time"] if c in fpl_hist.columns]
    fx = fpl_hist[["gw", "team", "opponent_team", "was_home", *extra_cols]].dropna(
        subset=["gw", "team", "opponent_team"]
    ).copy()
    if (
        not pd.api.types.is_numeric_dtype(fx["team"])
        or not pd.api.types.is_numeric_dtype(fx["opponent_team"])
    ):
        team_values = pd.concat([fx["team"], fx["opponent_team"]]).dropna()
        team_names = sorted({str(t) for t in team_values})
        team_map = {name: idx + 1 for idx, name in enumerate(team_names)}
        fx["team"] = fx["team"].map(lambda x: team_map.get(str(x)))
        fx["opponent_team"] = fx["opponent_team"].map(lambda x: team_map.get(str(x)))

    fx["gw"] = pd.to_numeric(fx["gw"], errors="coerce")
    fx["team"] = pd.to_numeric(fx["team"], errors="coerce")
    fx["opponent_team"] = pd.to_numeric(fx["opponent_team"], errors="coerce")
    fx = fx.dropna(subset=["gw", "team", "opponent_team"])
    fx["gw"] = fx["gw"].astype(int)
    fx["team"] = fx["team"].astype(int)
    fx["opponent_team"] = fx["opponent_team"].astype(int)

    if fx["was_home"].dtype == object:
        fx["was_home"] = (
            fx["was_home"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "t", "h", "home"])
        )
    else:
        fx["was_home"] = fx["was_home"].astype(bool)

    fx["event"] = fx["gw"]
    fx["team_h"] = np.where(fx["was_home"], fx["team"], fx["opponent_team"])
    fx["team_a"] = np.where(fx["was_home"], fx["opponent_team"], fx["team"])

    fixtures = (
        fx[["event", "team_h", "team_a"]]
        .drop_duplicates()
        .sort_values(["event", "team_h", "team_a"])
        .reset_index(drop=True)
    )
    fixtures["team_h_difficulty"] = 3
    fixtures["team_a_difficulty"] = 3
    if {"team_h_score", "team_a_score"}.issubset(fx.columns):
        if "kickoff_time" in fx.columns:
            kickoff_col = "kickoff_time"
        elif "date" in fx.columns:
            kickoff_col = "date"
        else:
            kickoff_col = None

        details_cols = ["event", "team_h", "team_a", "team_h_score", "team_a_score"]
        if kickoff_col is not None:
            details_cols.append(kickoff_col)
        details = fx[details_cols].copy()
        details["team_h_score"] = pd.to_numeric(details["team_h_score"], errors="coerce")
        details["team_a_score"] = pd.to_numeric(details["team_a_score"], errors="coerce")
        agg_map: dict[str, str] = {"team_h_score": "first", "team_a_score": "first"}
        if kickoff_col is not None:
            details[kickoff_col] = pd.to_datetime(details[kickoff_col], errors="coerce")
            agg_map[kickoff_col] = "first"
        details = details.groupby(["event", "team_h", "team_a"], as_index=False).agg(agg_map)
        if kickoff_col is not None:
            details = details.rename(columns={kickoff_col: "kickoff_time"})
        fixtures = fixtures.merge(details, on=["event", "team_h", "team_a"], how="left")

    if "team_h_score" not in fixtures.columns:
        fixtures["team_h_score"] = np.nan
    if "team_a_score" not in fixtures.columns:
        fixtures["team_a_score"] = np.nan
    if "kickoff_time" not in fixtures.columns:
        fixtures["kickoff_time"] = pd.NaT
    return fixtures


def _normalize_players(players: pd.DataFrame) -> pd.DataFrame:
    df = players.copy()
    if "id" in df.columns and "element_id" not in df.columns:
        df = df.rename(columns={"id": "element_id"})
    if "team_id" in df.columns and "team" not in df.columns:
        df = df.rename(columns={"team_id": "team"})

    required = {"element_id", "team", "element_type"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"players.csv missing required columns: {sorted(missing)}")

    cols = ["element_id", "team", "element_type", "web_name", "chance_of_playing", "now_cost", "points_per_game"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].copy()


def _load_team_lookup(season: int) -> dict[str, int]:
    """Load normalized team name -> team_id mapping for a historical season."""
    path = PROJECT_ROOT / "data" / "fpl_historical" / str(season) / "teams.csv"
    if not path.exists():
        return {}
    teams = pd.read_csv(path)
    if "id" not in teams.columns:
        return {}

    lookup: dict[str, int] = {}
    for _, row in teams.iterrows():
        tid = pd.to_numeric(row.get("id"), errors="coerce")
        if pd.isna(tid):
            continue
        tid_int = int(tid)
        for col in ("name", "short_name"):
            if col in teams.columns and pd.notna(row.get(col)):
                lookup[normalize_text(str(row[col]))] = tid_int
    return lookup


def _to_team_ids(series: pd.Series, lookup: dict[str, int]) -> pd.Series:
    """Convert mixed team labels (ids, strings, names) into numeric team ids."""
    out = pd.to_numeric(series, errors="coerce")
    missing = out.isna()
    if not missing.any():
        return out

    mapped = (
        series[missing]
        .astype(str)
        .map(lambda v: lookup.get(normalize_text(v)))
    )
    out.loc[missing] = mapped
    return out


def _coerce_team_columns(
    fpl_hist: pd.DataFrame, players_df: pd.DataFrame, season: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize team/opponent team ids using season team metadata."""
    lookup = _load_team_lookup(season)
    hist = fpl_hist.copy()
    hist["team"] = _to_team_ids(hist["team"], lookup)
    hist["opponent_team"] = _to_team_ids(hist["opponent_team"], lookup)
    hist = hist.dropna(subset=["team", "opponent_team"]).copy()
    hist["team"] = hist["team"].astype(int)
    hist["opponent_team"] = hist["opponent_team"].astype(int)

    players = players_df.copy()
    if "team" in players.columns:
        players["team"] = _to_team_ids(players["team"], lookup)
        players = players[players["team"].notna()].copy()
        players["team"] = players["team"].astype(int)
    return hist, players


def _validate_team_domains(
    fpl_hist: pd.DataFrame, players_df: pd.DataFrame, season: int
) -> None:
    """Assert all team IDs are in the valid EPL range (1..20) after coercion."""
    valid = set(range(1, 21))
    bad: list[str] = []
    for col in ("team", "opponent_team"):
        if col in fpl_hist.columns:
            ids = set(fpl_hist[col].dropna().astype(int).unique())
            invalid = ids - valid
            if invalid:
                bad.append(f"hist[{col}]: {sorted(invalid)}")
    if "team" in players_df.columns:
        ids = set(players_df["team"].dropna().astype(int).unique())
        invalid = ids - valid
        if invalid:
            bad.append(f"players[team]: {sorted(invalid)}")
    if bad:
        raise ValueError(
            f"Season {season}: team IDs outside valid range 1..20 after coercion: "
            + "; ".join(bad)
        )


class HistoricalHistoryProvider:
    """Provide historical player history filtered to < current_gw."""

    def __init__(self, hist_df: pd.DataFrame):
        self._hist_df = hist_df
        self._by_player = {
            int(pid): grp.copy() for pid, grp in hist_df.groupby("element_id", sort=False)
        }
        self._empty = hist_df.iloc[0:0].copy()
        self._current_gw: int | None = None

    def set_gw(self, gw: int) -> None:
        self._current_gw = gw

    def __call__(self, element_id: int) -> pd.DataFrame:
        if self._current_gw is None:
            raise RuntimeError("Current GW not set on history provider.")
        player_hist = self._by_player.get(int(element_id), self._empty)
        return player_hist[player_hist["round"] < self._current_gw]


def _precompute_player_features(fpl_hist: pd.DataFrame) -> pd.DataFrame:
    df = fpl_hist.copy()
    if "date" not in df.columns:
        raise ValueError("fpl_hist must include date column for rolling features.")

    for col in _PLAYER_STATS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = compute_rolling_means(df, ["element_id"], _PLAYER_STATS, prefix="p_")
    return df


def _build_team_fixtures_map(fixtures_df: pd.DataFrame, gw: int) -> dict[int, list[bool]]:
    gw_fx = fixtures_df[fixtures_df["event"] == gw]
    team_fixtures: dict[int, list[bool]] = {}
    for _, fx in gw_fx.iterrows():
        team_fixtures.setdefault(int(fx["team_h"]), []).append(True)
        team_fixtures.setdefault(int(fx["team_a"]), []).append(False)
    return team_fixtures


def _predict_lgbm_for_gw(
    players_df: pd.DataFrame,
    fixtures_df: pd.DataFrame,
    features_df: pd.DataFrame,
    model,
    model_features: list[str],
    gw: int,
) -> pd.DataFrame:
    snap = features_df[features_df["gw"] < gw]
    if not snap.empty:
        latest = snap.sort_values(["element_id", "gw"]).groupby("element_id").tail(1)
        feature_index = latest.set_index("element_id")
    else:
        feature_index = pd.DataFrame()

    team_fixtures = _build_team_fixtures_map(fixtures_df, gw)

    batch_rows: list[dict] = []
    batch_pids: list[int] = []
    cop_map: dict[int, float] = {}

    for _, player in players_df.iterrows():
        pid = int(player["element_id"])
        team = int(player["team"])
        fixtures = team_fixtures.get(team, [])
        if not fixtures:
            continue

        snapshot = feature_index.loc[pid] if pid in feature_index.index else pd.Series(dtype=float)
        element_type = int(player.get("element_type", 3))
        cop = float(player.get("chance_of_playing", 1.0) or 1.0)
        cop_map[pid] = cop

        for was_home in fixtures:
            feat = LGBMPredictor._make_feature_row(
                snapshot, model_features, was_home=was_home, element_type=element_type, cop=cop
            )
            batch_rows.append(feat)
            batch_pids.append(pid)

    xp_by_pid: dict[int, float] = {}
    if batch_rows:
        batch = pd.DataFrame(batch_rows)
        preds = model.predict(batch[model_features])
        for pid, pred in zip(batch_pids, preds):
            xp_by_pid[pid] = xp_by_pid.get(pid, 0.0) + max(float(pred), 0.0)

    rows = []
    for _, player in players_df.iterrows():
        pid = int(player["element_id"])
        cop = float(player.get("chance_of_playing", 1.0) or 1.0)
        xp = xp_by_pid.get(pid, 0.0) * cop
        rows.append({"element_id": pid, "event_id": gw, "xp": round(xp, 2)})

    return pd.DataFrame(rows)


def compute_metrics(pred_df: pd.DataFrame, actual_df: pd.DataFrame, top_n: int) -> dict[str, float]:
    df = pred_df.merge(actual_df, on="element_id", how="left")
    df["actual"] = df["actual"].fillna(0.0)

    errors = df["xp"] - df["actual"]
    rmse = float(np.sqrt((errors**2).mean())) if not df.empty else 0.0
    mae = float(errors.abs().mean()) if not df.empty else 0.0

    if df["xp"].nunique() > 1 and df["actual"].nunique() > 1:
        spearman = float(df["xp"].corr(df["actual"], method="spearman"))
        if np.isnan(spearman):
            spearman = 0.0
    else:
        spearman = 0.0

    top_points = float(df.sort_values("xp", ascending=False).head(top_n)["actual"].sum())
    return {
        "rmse": rmse,
        "mae": mae,
        "spearman": spearman,
        "top_n_points": top_points,
    }


def _mask_future_fixture_scores(fixtures_df: pd.DataFrame, gameweek: int) -> pd.DataFrame:
    """Hide future fixture results to avoid leakage in rolling simulation."""
    fx = fixtures_df.copy()
    if "team_h_score" in fx.columns:
        fx.loc[fx["event"] >= gameweek, "team_h_score"] = np.nan
    if "team_a_score" in fx.columns:
        fx.loc[fx["event"] >= gameweek, "team_a_score"] = np.nan
    return fx


def _validate_starting_squad(
    squad_ids: list[int],
    players_df: pd.DataFrame,
    budget: int = 1000,
    composition: dict[str, int] | None = None,
    max_per_team: int = 3,
) -> int:
    """Validate a user-provided starting squad. Returns remaining bank."""
    comp = composition or {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}

    if len(squad_ids) != 15:
        raise ValueError(f"Starting squad must have exactly 15 players, got {len(squad_ids)}")

    valid_ids = set(players_df["element_id"].astype(int))
    invalid = set(squad_ids) - valid_ids
    if invalid:
        raise ValueError(f"Unknown player IDs in starting squad: {sorted(invalid)}")

    pinfo = players_df.set_index("element_id").to_dict("index")

    # Position composition check
    pos_counts: dict[str, int] = {}
    for pid in squad_ids:
        pos_name = POSITION_MAP[int(pinfo[pid]["element_type"])]
        pos_counts[pos_name] = pos_counts.get(pos_name, 0) + 1
    for pos_name, required in comp.items():
        actual = pos_counts.get(pos_name, 0)
        if actual != required:
            raise ValueError(f"Position {pos_name}: expected {required}, got {actual}")

    # Team limit check
    team_counts: dict[int, int] = {}
    for pid in squad_ids:
        team = int(pinfo[pid]["team"])
        team_counts[team] = team_counts.get(team, 0) + 1
    for team, count in team_counts.items():
        if count > max_per_team:
            raise ValueError(f"Team {team}: {count} players exceeds max {max_per_team}")

    # Budget check
    total_cost = sum(int(pinfo[pid].get("now_cost", 0)) for pid in squad_ids)
    if total_cost > budget:
        raise ValueError(f"Squad cost {total_cost} exceeds budget {budget}")

    return int(budget - total_cost)


def _select_initial_squad(
    players_df: pd.DataFrame,
    xp_df: pd.DataFrame,
    gw_start: int,
    horizon: int,
    decay: float,
    budget: int = 1000,
    composition: dict[str, int] | None = None,
    max_per_team: int = 3,
) -> tuple[list[int], int]:
    """Build an initial 15-player squad at GW1 for a predictor/horizon."""
    comp = composition or {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
    price_col = "now_cost" if "now_cost" in players_df.columns else None
    if price_col is None:
        raise ValueError("players_df must contain now_cost for initial squad selection.")

    prob = pulp.LpProblem("FPL_Initial_Squad", pulp.LpMaximize)
    player_ids = players_df["element_id"].astype(int).tolist()
    pinfo = players_df.set_index("element_id").to_dict("index")
    xp_lookup = {
        (int(r.element_id), int(r.event_id)): float(r.xp)
        for r in xp_df.itertuples(index=False)
    }

    x = {pid: pulp.LpVariable(f"x_{pid}", cat="Binary") for pid in player_ids}
    prob += pulp.lpSum(x.values()) == 15

    # Position composition.
    for pos_code, pos_name in POSITION_MAP.items():
        required = int(comp[pos_name])
        pos_players = [pid for pid in player_ids if int(pinfo[pid]["element_type"]) == pos_code]
        prob += pulp.lpSum(x[pid] for pid in pos_players) == required

    # Team cap.
    for team in sorted(players_df["team"].dropna().astype(int).unique()):
        t_players = [pid for pid in player_ids if int(pinfo[pid]["team"]) == int(team)]
        prob += pulp.lpSum(x[pid] for pid in t_players) <= max_per_team

    # Budget.
    prob += pulp.lpSum(int(pinfo[pid][price_col]) * x[pid] for pid in player_ids) <= int(budget)

    # Horizon-weighted squad value.
    obj = []
    for pid in player_ids:
        w_sum = 0.0
        for i in range(horizon):
            gw = gw_start + i
            w_sum += (decay**i) * xp_lookup.get((pid, gw), 0.0)
        obj.append(w_sum * x[pid])
    prob += pulp.lpSum(obj)

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if prob.status != pulp.constants.LpStatusOptimal:
        raise RuntimeError(f"Initial squad selection failed: {pulp.LpStatus[prob.status]}")

    squad_ids = [pid for pid in player_ids if pulp.value(x[pid]) > 0.5]
    total_cost = int(sum(int(pinfo[pid][price_col]) for pid in squad_ids))
    return sorted(squad_ids), int(budget - total_cost)


def _pick_xi_and_captain(
    squad_ids: list[int],
    players_df: pd.DataFrame,
    xp_df: pd.DataFrame,
    gameweek: int,
) -> tuple[list[int], int]:
    """Pick XI + captain from a fixed 15-player squad for one GW."""
    prob = pulp.LpProblem("FPL_XI_Pick", pulp.LpMaximize)
    pinfo = players_df.set_index("element_id").to_dict("index")
    xp_lookup = {
        int(r.element_id): float(r.xp)
        for r in xp_df[xp_df["event_id"] == gameweek].itertuples(index=False)
    }

    xi = {pid: pulp.LpVariable(f"xi_{pid}", cat="Binary") for pid in squad_ids}
    cap = {pid: pulp.LpVariable(f"cap_{pid}", cat="Binary") for pid in squad_ids}

    prob += pulp.lpSum(xi.values()) == 11
    gk = [pid for pid in squad_ids if int(pinfo[pid]["element_type"]) == 1]
    de = [pid for pid in squad_ids if int(pinfo[pid]["element_type"]) == 2]
    mi = [pid for pid in squad_ids if int(pinfo[pid]["element_type"]) == 3]
    fw = [pid for pid in squad_ids if int(pinfo[pid]["element_type"]) == 4]

    prob += pulp.lpSum(xi[pid] for pid in gk) == 1
    prob += pulp.lpSum(xi[pid] for pid in de) >= 3
    prob += pulp.lpSum(xi[pid] for pid in de) <= 5
    prob += pulp.lpSum(xi[pid] for pid in mi) >= 2
    prob += pulp.lpSum(xi[pid] for pid in mi) <= 5
    prob += pulp.lpSum(xi[pid] for pid in fw) >= 1
    prob += pulp.lpSum(xi[pid] for pid in fw) <= 3

    prob += pulp.lpSum(cap.values()) == 1
    for pid in squad_ids:
        prob += cap[pid] <= xi[pid]

    prob += pulp.lpSum(xp_lookup.get(pid, 0.0) * xi[pid] for pid in squad_ids) + pulp.lpSum(
        xp_lookup.get(pid, 0.0) * cap[pid] for pid in squad_ids
    )
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if prob.status != pulp.constants.LpStatusOptimal:
        raise RuntimeError(f"XI selection failed: {pulp.LpStatus[prob.status]}")

    xi_ids = sorted([pid for pid in squad_ids if pulp.value(xi[pid]) > 0.5])
    cap_id = next(pid for pid in squad_ids if pulp.value(cap[pid]) > 0.5)
    return xi_ids, int(cap_id)


def _score_week(
    actual_by_gw: dict[int, pd.DataFrame],
    gw: int,
    xi_ids: list[int],
    captain_id: int,
) -> tuple[float, float, float]:
    """Return (xi_points, captain_points, total_points)."""
    actual = actual_by_gw[gw]
    xi_points = float(actual[actual["element_id"].isin(xi_ids)]["actual"].sum())
    cap_row = actual[actual["element_id"] == captain_id]["actual"]
    captain_points = float(cap_row.iloc[0]) if not cap_row.empty else 0.0
    return xi_points, captain_points, xi_points + captain_points


def _build_strategy_predictor(
    predictor_name: str,
    history_provider: HistoricalHistoryProvider,
    lgbm_model_path: Path | None = None,
    openfpl_model_dir: Path | None = None,
):
    if predictor_name == "heuristic":
        return HeuristicPredictor(player_history_fn=history_provider)
    if predictor_name == "lgbm":
        if lgbm_model_path is None:
            raise FileNotFoundError("lgbm predictor requested but no model path is configured.")
        return LGBMPredictor(lgbm_model_path, player_history_fn=history_provider)
    if predictor_name == "openfpl":
        if openfpl_model_dir is None:
            raise FileNotFoundError("openfpl predictor requested but no model directory is configured.")
        return OpenFPLPredictor(openfpl_model_dir, player_history_fn=history_provider)
    raise ValueError(f"Unsupported predictor: {predictor_name}")


def _get_completed_configs(temp_dir: Path) -> set[tuple[int, str, int, float]]:
    """Return set of (season, predictor, horizon, transfer_reg) tuples already computed.

    Parses filenames like: config_s2025_pheuristic_h3_r0.5.csv
    """
    completed = set()
    if not temp_dir.exists():
        return completed

    for csv_file in temp_dir.glob("config_*.csv"):
        try:
            parts = csv_file.stem.split("_")
            season = int(parts[1][1:])      # s2025 -> 2025
            predictor = parts[2][1:]        # pheuristic -> heuristic
            horizon = int(parts[3][1:])     # h3 -> 3
            reg = float(parts[4][1:])       # r0.5 -> 0.5
            completed.add((season, predictor, horizon, reg))
        except (IndexError, ValueError) as e:
            logger.warning(f"Could not parse temp file {csv_file.name}: {e}")

    return completed


def run_strategy_backtest(
    seasons: list[int],
    predictors: list[str],
    horizons: Iterable[int],
    transfer_regularizations: Iterable[float] | None = None,
    start_gw: int | None = None,
    end_gw: int | None = None,
    output_dir: str | Path | None = None,
    config: dict | None = None,
    starting_squad: list[int] | None = None,
) -> StrategyBacktestOutputs:
    """Backtest full weekly transfer strategy with different prediction horizons."""
    cfg = config or load_config()
    output_root = Path(output_dir) if output_dir else PROJECT_ROOT / "data" / "backtests"
    run_id = datetime.now().strftime("strategy_%Y%m%d_%H%M%S")
    out_dir = output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    predictors = [p.lower() for p in predictors]
    allowed = {"heuristic", "lgbm", "openfpl"}
    unknown = set(predictors).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown predictors: {sorted(unknown)}")

    horizon_list = sorted({int(h) for h in horizons})
    if not horizon_list or any(h <= 0 for h in horizon_list):
        raise ValueError("horizons must contain positive integers.")

    pred_cfg = cfg.get("predictor", {})
    lgbm_model_path = None
    if "lgbm" in predictors:
        model_path = Path(pred_cfg.get("lgbm_model_path", "data/models/lgbm_xp.txt"))
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        if not model_path.exists():
            raise FileNotFoundError(f"LightGBM model not found at {model_path}")
        lgbm_model_path = model_path

    openfpl_model_dir = None
    if "openfpl" in predictors:
        model_dir = Path(pred_cfg.get("openfpl_model_dir", "data/models/openfpl"))
        if not model_dir.is_absolute():
            model_dir = PROJECT_ROOT / model_dir
        if not model_dir.exists():
            raise FileNotFoundError(f"OpenFPL model directory not found at {model_dir}")
        openfpl_model_dir = model_dir

    opt_cfg = cfg["optimizer"]
    squad_cfg = cfg["squad"]
    transfer_cost = int(opt_cfg["transfer_cost"])
    decay = float(opt_cfg["decay"])
    max_ft = int(opt_cfg["max_free_transfers"])
    default_transfer_regularization = float(opt_cfg.get("transfer_regularization", 0.0))
    composition = squad_cfg["composition"]
    max_per_team = int(squad_cfg["max_per_team"])
    reg_values = (
        sorted({float(v) for v in transfer_regularizations})
        if transfer_regularizations is not None
        else [default_transfer_regularization]
    )
    if not reg_values:
        reg_values = [default_transfer_regularization]
    if any(v < 0 for v in reg_values):
        raise ValueError("transfer_regularizations must be non-negative.")

    # Create temp directory for incremental saves
    temp_dir = out_dir / "temp_results"
    temp_dir.mkdir(exist_ok=True, parents=True)
    completed_configs = _get_completed_configs(temp_dir)
    if completed_configs:
        logger.info(f"Found {len(completed_configs)} completed configurations, will resume")

    for season in seasons:
        fpl_hist = load_fpl_historical_season(int(season))
        players = load_fpl_players_season(int(season))
        players_df = _normalize_players(players)
        fpl_hist, players_df = _coerce_team_columns(fpl_hist, players_df, int(season))
        _validate_team_domains(fpl_hist, players_df, int(season))

        active_ids = set(fpl_hist["element_id"].unique())
        players_df = players_df[players_df["element_id"].isin(active_ids)].copy()
        fixtures_full = build_fixtures_from_history(fpl_hist)

        gws = sorted({int(g) for g in fpl_hist["gw"].dropna().unique()})
        if not gws:
            logger.warning("No gameweeks found for season %s", season)
            continue
        start = start_gw or min(gws)
        end = end_gw or max(gws)
        if start < min(gws):
            start = min(gws)
        if end > max(gws):
            end = max(gws)
        if start > end:
            raise ValueError(f"Invalid GW range for season {season}: start={start}, end={end}")

        actual_by_gw = {
            gw: fpl_hist[fpl_hist["gw"] == gw][["element_id", "fpl_points"]].rename(
                columns={"fpl_points": "actual"}
            )
            for gw in range(start, end + 1)
        }

        # Predictors rely on round/total_points naming.
        hist_for_predictor = fpl_hist.rename(columns={"gw": "round", "fpl_points": "total_points"}).copy()
        history_provider = HistoricalHistoryProvider(hist_for_predictor)

        for predictor_name in predictors:
            predictor = _build_strategy_predictor(
                predictor_name,
                history_provider=history_provider,
                lgbm_model_path=lgbm_model_path,
                openfpl_model_dir=openfpl_model_dir,
            )
            logger.info("Strategy backtest season=%s predictor=%s", season, predictor_name)

            for horizon in horizon_list:
                for transfer_regularization in reg_values:
                    # Check if this configuration already completed
                    config_key = (season, predictor_name, horizon, transfer_regularization)
                    if config_key in completed_configs:
                        logger.info(
                            "Skipping completed: s%s %s h%s r%s",
                            season, predictor_name, horizon, transfer_regularization
                        )
                        continue

                    # Re-initialize by_gw_rows for this configuration
                    by_gw_rows = []

                    logger.info(
                        "  Running horizon=%d transfer_regularization=%.4f",
                        horizon,
                        transfer_regularization,
                    )

                    history_provider.set_gw(start)
                    fx_asof = _mask_future_fixture_scores(fixtures_full, start)
                    xp_start = predictor.predict(players_df, fx_asof, start, horizon)

                    if starting_squad is not None:
                        bank = _validate_starting_squad(
                            squad_ids=starting_squad,
                            players_df=players_df,
                            budget=1000,
                            composition=composition,
                            max_per_team=max_per_team,
                        )
                        squad_ids = sorted(starting_squad)
                    else:
                        squad_ids, bank = _select_initial_squad(
                            players_df=players_df,
                            xp_df=xp_start,
                            gw_start=start,
                            horizon=horizon,
                            decay=decay,
                            budget=1000,
                            composition=composition,
                            max_per_team=max_per_team,
                        )
                    xi_start, cap_start = _pick_xi_and_captain(
                        squad_ids=squad_ids,
                        players_df=players_df,
                        xp_df=xp_start,
                        gameweek=start,
                    )
                    xi_pts, cap_pts, raw_pts = _score_week(actual_by_gw, start, xi_start, cap_start)
                    # Predicted xP for starting XI decomposition (filter to current GW only)
                    _xp_filtered = xp_start[xp_start["event_id"] == start] if "event_id" in xp_start.columns else xp_start
                    _xp_lookup = (
                        _xp_filtered
                        .set_index("element_id")["xp"]
                        .to_dict()
                        if "xp" in _xp_filtered.columns else {}
                    )
                    _pred_xi = sum(float(_xp_lookup.get(pid, 0)) for pid in xi_start)
                    _pred_cap = float(_xp_lookup.get(cap_start, 0))
                    by_gw_rows.append(
                        {
                            "season": season,
                            "predictor": predictor_name,
                            "horizon": horizon,
                            "transfer_regularization": transfer_regularization,
                            "gw": start,
                            "raw_points": raw_pts,
                            "hit_points": 0,
                            "net_points": raw_pts,
                            "xi_points": xi_pts,
                            "captain_points": cap_pts,
                            "predicted_xi_xp": round(_pred_xi, 2),
                            "predicted_captain_xp": round(_pred_cap, 2),
                            "prediction_error": round(xi_pts - _pred_xi, 2),
                            "num_transfers": 0,
                            "paid_transfers": 0,
                        }
                    )

                    current_squad = set(squad_ids)
                    price_lookup = (
                        players_df.set_index("element_id")["now_cost"].to_dict()
                        if "now_cost" in players_df.columns
                        else {}
                    )
                    ft_balance = min(max_ft, 2)

                    for gw in range(start + 1, end + 1):
                        history_provider.set_gw(gw)
                        fx_asof = _mask_future_fixture_scores(fixtures_full, gw)
                        xp_df = predictor.predict(players_df, fx_asof, gw, horizon)

                        bank = int(max(0, 1000 - sum(int(price_lookup.get(pid, 0)) for pid in current_squad)))
                        user_state = UserState(
                            squad=[
                                {
                                    "element_id": int(pid),
                                    "purchase_price": int(price_lookup.get(pid, 0)),
                                    "selling_price": int(price_lookup.get(pid, 0)),
                                }
                                for pid in sorted(current_squad)
                            ],
                            bank=bank,
                            ft_balance=ft_balance,
                        )

                        solver = MPOSolver(
                            horizon=horizon,
                            decay=decay,
                            transfer_cost=transfer_cost,
                            transfer_regularization=transfer_regularization,
                            max_free_transfers=max_ft,
                            composition=composition,
                            max_per_team=max_per_team,
                        )
                        plan = solver.solve(players_df, xp_df, user_state, current_gw=gw)
                        week_plan = plan[0]
                        current_squad = set(int(pid) for pid in week_plan["squad"])

                        xi_pts, cap_pts, raw_pts = _score_week(
                            actual_by_gw,
                            gw,
                            [int(pid) for pid in week_plan["starting_xi"]],
                            int(week_plan["captain"]),
                        )
                        hit_points = int(week_plan["paid_transfers"]) * transfer_cost
                        net_points = raw_pts - hit_points
                        # Predicted xP for starting XI decomposition (filter to current GW only)
                        _xp_filtered = xp_df[xp_df["event_id"] == gw] if "event_id" in xp_df.columns else xp_df
                        _xp_lookup = (
                            _xp_filtered
                            .set_index("element_id")["xp"]
                            .to_dict()
                            if "xp" in _xp_filtered.columns else {}
                        )
                        _xi_ids = [int(pid) for pid in week_plan["starting_xi"]]
                        _pred_xi = sum(float(_xp_lookup.get(pid, 0)) for pid in _xi_ids)
                        _pred_cap = float(_xp_lookup.get(int(week_plan["captain"]), 0))
                        by_gw_rows.append(
                            {
                                "season": season,
                                "predictor": predictor_name,
                                "horizon": horizon,
                                "transfer_regularization": transfer_regularization,
                                "gw": gw,
                                "raw_points": raw_pts,
                                "hit_points": hit_points,
                                "net_points": net_points,
                                "xi_points": xi_pts,
                                "captain_points": cap_pts,
                                "predicted_xi_xp": round(_pred_xi, 2),
                                "predicted_captain_xp": round(_pred_cap, 2),
                                "prediction_error": round(xi_pts - _pred_xi, 2),
                                "num_transfers": int(week_plan["num_transfers"]),
                                "paid_transfers": int(week_plan["paid_transfers"]),
                            }
                        )

                        # Free prediction DataFrame memory immediately after use
                        del xp_df, _xp_filtered, _xp_lookup

                        if int(week_plan["num_transfers"]) == 0:
                            ft_balance = min(max_ft, ft_balance + 1)
                        else:
                            ft_balance = 1

                    # Save this configuration's results to temp file
                    if by_gw_rows:
                        config_df = pd.DataFrame(by_gw_rows)
                        filename = f"config_s{season}_p{predictor_name}_h{horizon}_r{transfer_regularization}.csv"
                        config_df.to_csv(temp_dir / filename, index=False)
                        logger.info(
                            "Saved %d rows for s%s %s h%s r%s",
                            len(config_df), season, predictor_name, horizon, transfer_regularization
                        )
                        del config_df  # Explicitly free memory
                        by_gw_rows = []  # Clear for next iteration

                        # Aggressive memory cleanup for large predictors (especially OpenFPL)
                        import gc
                        gc.collect()  # Force garbage collection

    # Load and merge all configuration results from temp files
    logger.info("Merging all configuration results...")
    all_dfs = []
    for csv_file in sorted(temp_dir.glob("config_*.csv")):
        df = pd.read_csv(csv_file)
        all_dfs.append(df)
        logger.info(f"Loaded {len(df)} rows from {csv_file.name}")

    if not all_dfs:
        raise RuntimeError("Strategy backtest produced no results.")

    by_gw_df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total merged rows: {len(by_gw_df)}")

    summary = (
        by_gw_df.groupby(["season", "predictor", "horizon", "transfer_regularization"], as_index=False)
        .agg(
            gws=("gw", "nunique"),
            total_raw_points=("raw_points", "sum"),
            total_hit_points=("hit_points", "sum"),
            total_net_points=("net_points", "sum"),
            avg_net_points=("net_points", "mean"),
            total_transfers=("num_transfers", "sum"),
            total_paid_transfers=("paid_transfers", "sum"),
            avg_prediction_error=("prediction_error", "mean"),
        )
        .sort_values(["season", "predictor", "horizon", "transfer_regularization"])
        .reset_index(drop=True)
    )
    # Derived transfer churn diagnostics
    summary["avg_transfers_per_gw"] = (
        summary["total_transfers"] / summary["gws"].clip(lower=1)
    ).round(2)
    summary["paid_transfer_rate"] = (
        summary["total_paid_transfers"] / summary["total_transfers"].clip(lower=1)
    ).round(3)
    summary["hit_roi"] = (
        summary["total_raw_points"] / summary["total_hit_points"].clip(lower=1)
    ).round(2)
    summary.loc[summary["total_hit_points"] == 0, "hit_roi"] = float("inf")

    summary.to_csv(out_dir / "strategy_metrics.csv", index=False)
    by_gw_df.to_csv(out_dir / "strategy_by_gw.csv", index=False)
    return StrategyBacktestOutputs(summary=summary, by_gw=by_gw_df, output_dir=out_dir)


def run_backtest(
    seasons: list[int],
    predictors: list[str],
    start_gw: int | None = None,
    end_gw: int | None = None,
    horizon: int = 1,
    top_n: int = 11,
    output_dir: str | Path | None = None,
    config: dict | None = None,
) -> BacktestOutputs:
    if horizon != 1:
        raise ValueError("Backtesting currently supports horizon=1 only.")

    cfg = config or load_config()
    output_root = Path(output_dir) if output_dir else PROJECT_ROOT / "data" / "backtests"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    predictors = [p.lower() for p in predictors]
    allowed = {"heuristic", "lgbm", "openfpl"}
    unknown = set(predictors).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown predictors: {sorted(unknown)}")

    by_gw_rows: list[dict] = []

    lgbm_model_path = None
    openfpl_model_dir = None
    if "lgbm" in predictors:
        model_path = cfg.get("predictor", {}).get("lgbm_model_path", "data/models/lgbm_xp.txt")
        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = PROJECT_ROOT / model_file
        if not model_file.exists():
            raise FileNotFoundError(f"LightGBM model not found at {model_file}")
        lgbm_model_path = model_file
    if "openfpl" in predictors:
        model_dir = cfg.get("predictor", {}).get("openfpl_model_dir", "data/models/openfpl")
        model_path = Path(model_dir)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        openfpl_model_dir = model_path

    for season in seasons:
        fpl_hist = load_fpl_historical_season(int(season))
        players = load_fpl_players_season(int(season))
        players_df = _normalize_players(players)
        fpl_hist, players_df = _coerce_team_columns(fpl_hist, players_df, int(season))
        _validate_team_domains(fpl_hist, players_df, int(season))

        active_ids = set(fpl_hist["element_id"].unique())
        players_df = players_df[players_df["element_id"].isin(active_ids)].copy()

        fixtures_df = build_fixtures_from_history(fpl_hist)

        gws = sorted({int(g) for g in fpl_hist["gw"].dropna().unique()})
        if not gws:
            logger.warning("No gameweeks found for season %s", season)
            continue
        start = start_gw or (min(gws) + 1)
        end = end_gw or max(gws)

        actual_by_gw = {}
        for gw in range(start, end + 1):
            actual = fpl_hist[fpl_hist["gw"] == gw][["element_id", "fpl_points"]].rename(
                columns={"fpl_points": "actual"}
            )
            actual_by_gw[gw] = actual

        if "heuristic" in predictors:
            hist_heur = fpl_hist.rename(columns={"gw": "round", "fpl_points": "total_points"})
            history_provider = HistoricalHistoryProvider(hist_heur)
            heuristic = HeuristicPredictor(player_history_fn=history_provider)

            for gw in range(start, end + 1):
                history_provider.set_gw(gw)
                xp_df = heuristic.predict(players_df, fixtures_df, gw, horizon=1)
                xp_df = xp_df[xp_df["event_id"] == gw][["element_id", "xp"]]

                actual = actual_by_gw[gw]
                metrics = compute_metrics(xp_df, actual, top_n=top_n)
                by_gw_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "predictor": "heuristic",
                        **metrics,
                    }
                )

        if "lgbm" in predictors and lgbm_model_path is not None:
            lgbm = LGBMPredictor(lgbm_model_path)
            model_features = lgbm.model.feature_name()
            features_df = _precompute_player_features(fpl_hist)

            for gw in range(start, end + 1):
                xp_df = _predict_lgbm_for_gw(
                    players_df, fixtures_df, features_df, lgbm.model, model_features, gw
                )
                xp_df = xp_df[xp_df["event_id"] == gw][["element_id", "xp"]]

                actual = actual_by_gw[gw]
                metrics = compute_metrics(xp_df, actual, top_n=top_n)
                by_gw_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "predictor": "lgbm",
                        **metrics,
                    }
                )

        if "openfpl" in predictors and openfpl_model_dir is not None:
            from fpl.openfpl import load_openfpl_models, predict_openfpl_from_features

            bundles = load_openfpl_models(openfpl_model_dir)
            features_df = build_training_dataset(seasons=[int(season)], config=cfg)
            if "season" in features_df.columns:
                features_df = features_df[features_df["season"] == int(season)]

            for gw in range(start, end + 1):
                gw_df = features_df[features_df["gw"] == gw]
                if gw_df.empty:
                    continue
                preds = predict_openfpl_from_features(gw_df, bundles)
                xp_df = pd.DataFrame(
                    {
                        "element_id": gw_df["element_id"].values,
                        "event_id": gw,
                        "xp": preds.values,
                    }
                )
                actual = actual_by_gw[gw]
                metrics = compute_metrics(xp_df[["element_id", "xp"]], actual, top_n=top_n)
                by_gw_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "predictor": "openfpl",
                        **metrics,
                    }
                )

    by_gw_df = pd.DataFrame(by_gw_rows)
    if by_gw_df.empty:
        raise RuntimeError("Backtest produced no results.")

    summary = (
        by_gw_df.groupby(["season", "predictor"], as_index=False)
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            spearman=("spearman", "mean"),
            top_n_points=("top_n_points", "sum"),
        )
        .sort_values(["season", "predictor"])
        .reset_index(drop=True)
    )

    summary.to_csv(out_dir / "metrics.csv", index=False)
    by_gw_df.to_csv(out_dir / "by_gw.csv", index=False)

    return BacktestOutputs(summary=summary, by_gw=by_gw_df, output_dir=out_dir)


def run_comparison_report(
    seasons: list[int],
    predictors: list[str],
    horizons: Iterable[int],
    transfer_regularizations: Iterable[float] | None = None,
    start_gw: int | None = None,
    end_gw: int | None = None,
    top_n: int = 11,
    output_dir: str | Path | None = None,
    config: dict | None = None,
) -> ComparisonReportOutputs:
    """Run both backtest modes and produce one combined comparison report."""
    cfg = config or load_config()
    output_root = Path(output_dir) if output_dir else PROJECT_ROOT / "data" / "backtests"
    run_id = datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
    out_dir = output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    backtest_outputs = run_backtest(
        seasons=seasons,
        predictors=predictors,
        start_gw=start_gw,
        end_gw=end_gw,
        horizon=1,
        top_n=top_n,
        output_dir=out_dir / "point_backtest",
        config=cfg,
    )
    strategy_outputs = run_strategy_backtest(
        seasons=seasons,
        predictors=predictors,
        horizons=horizons,
        transfer_regularizations=transfer_regularizations,
        start_gw=start_gw,
        end_gw=end_gw,
        output_dir=out_dir / "strategy_backtest",
        config=cfg,
    )

    backtest_summary = backtest_outputs.summary.rename(
        columns={
            "rmse": "point_rmse",
            "mae": "point_mae",
            "spearman": "point_spearman",
            "top_n_points": "point_top_n_points",
        }
    ).copy()
    strategy_summary = strategy_outputs.summary.copy()

    comparison = (
        strategy_summary.merge(
            backtest_summary,
            on=["season", "predictor"],
            how="left",
        )
        .sort_values(["season", "horizon", "predictor"])
        .reset_index(drop=True)
    )
    comparison["rank_net_points"] = (
        comparison.groupby(["season", "horizon", "transfer_regularization"])["total_net_points"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    if "point_rmse" in comparison.columns:
        comparison["rank_point_rmse"] = (
            comparison.groupby(["season"])["point_rmse"]
            .rank(method="dense", ascending=True)
            .astype(int)
        )

    comparison.to_csv(out_dir / "comparison_report.csv", index=False)
    backtest_summary.to_csv(out_dir / "backtest_summary.csv", index=False)
    strategy_summary.to_csv(out_dir / "strategy_summary.csv", index=False)

    return ComparisonReportOutputs(
        comparison=comparison,
        backtest_summary=backtest_summary,
        strategy_summary=strategy_summary,
        output_dir=out_dir,
        backtest_output_dir=backtest_outputs.output_dir,
        strategy_output_dir=strategy_outputs.output_dir,
    )
