"""Expected Points (xP) prediction — pluggable interface with heuristic implementation."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Fixture difficulty multiplier: easier fixtures → higher xP
# Tuned to reduce over-optimism (prev: 1.20, 1.10, 1.00, 0.85, 0.70)
DIFFICULTY_MULTIPLIER = {
    1: 1.10,  # Very easy (reduced from 1.20)
    2: 1.05,  # Easy (reduced from 1.10)
    3: 1.00,  # Medium
    4: 0.90,  # Hard (reduced discount from 0.85)
    5: 0.80,  # Very hard (reduced discount from 0.70)
}


class BasePredictor(ABC):
    """Abstract interface for xP prediction. Subclass to add ML models."""

    @abstractmethod
    def predict(
        self,
        players_df: pd.DataFrame,
        fixtures_df: pd.DataFrame,
        gameweek: int,
        horizon: int,
    ) -> pd.DataFrame:
        """Predict xP for all players across a horizon of gameweeks.

        Returns DataFrame with columns: element_id, event_id (gameweek), xp
        """
        ...


class HeuristicPredictor(BasePredictor):
    """Simple heuristic: weighted average of recent points, adjusted for fixtures and availability."""

    def __init__(self, lookback: int = 3, player_history_fn=None):  # Reduced from 5 to 3
        self.lookback = lookback
        self._get_history = player_history_fn

    def _player_base_xp(self, history_df: pd.DataFrame, ppg: float | None = None) -> float:
        """Weighted average of last N gameweek points (more recent = heavier)."""
        if history_df.empty:
            if ppg is not None and ppg > 0:
                return ppg
            return 2.0  # Default for players with no history and no PPG

        recent = history_df.sort_values("round", ascending=False).head(self.lookback)
        points = recent["total_points"].values
        n = len(points)

        # Linearly decaying weights: most recent = n, oldest = 1
        weights = list(range(n, 0, -1))
        return sum(p * w for p, w in zip(points, weights)) / sum(weights)

    def _get_fixture_difficulties(
        self, team: int, fixtures_df: pd.DataFrame, gameweek: int,
    ) -> list[int]:
        """Return all fixture difficulties for a team in a given gameweek.

        Handles double gameweeks by returning multiple difficulties.
        """
        gw_fixtures = fixtures_df[fixtures_df["event"] == gameweek]

        home = gw_fixtures[gw_fixtures["team_h"] == team]
        away = gw_fixtures[gw_fixtures["team_a"] == team]

        diffs = []
        if not home.empty:
            diffs.extend(
                int(d) if pd.notna(d) else 3 for d in home["team_h_difficulty"].tolist()
            )
        if not away.empty:
            diffs.extend(
                int(d) if pd.notna(d) else 3 for d in away["team_a_difficulty"].tolist()
            )

        return diffs

    def predict(
        self,
        players_df: pd.DataFrame,
        fixtures_df: pd.DataFrame,
        gameweek: int,
        horizon: int,
    ) -> pd.DataFrame:
        """Generate xP predictions for all players over the horizon."""
        rows = []
        n_players = len(players_df)
        using_history = self._get_history is not None
        n_history_used = 0
        n_blanks = 0
        n_injured = 0

        logger.info("--- xP Prediction ---")
        logger.info("Predicting GW%d-GW%d for %d players (method: %s)",
                     gameweek, gameweek + horizon - 1, n_players,
                     "weighted history" if using_history else "points_per_game fallback")

        if "web_name" in players_df.columns:
            name_map = players_df.set_index("element_id")["web_name"].to_dict()
        else:
            name_map = {}
        base_xps = {}  # track for summary logging

        for _, player in tqdm(players_df.iterrows(), total=len(players_df),
                               desc="Predicting xP", unit="player"):
            pid = player["element_id"]
            team = player["team"]
            cop = player.get("chance_of_playing", 1.0)

            if cop < 1.0:
                n_injured += 1

            # Get base xP from historical performance
            if self._get_history:
                hist = self._get_history(pid)
                ppg_val = float(player.get("points_per_game", 0) or 0)
                base_xp = self._player_base_xp(hist, ppg=ppg_val if ppg_val > 0 else None)
                if not hist.empty:
                    n_history_used += 1
            else:
                ppg = float(player.get("points_per_game", 2.0) or 2.0)
                base_xp = ppg

            base_xps[pid] = base_xp

            for gw in range(gameweek, gameweek + horizon):
                diffs = self._get_fixture_difficulties(team, fixtures_df, gw)

                if not diffs:
                    xp = 0.0
                    n_blanks += 1
                else:
                    # Average multipliers for DGW instead of summing xP
                    avg_multiplier = sum(DIFFICULTY_MULTIPLIER.get(d, 1.0) for d in diffs) / len(diffs)
                    xp = base_xp * avg_multiplier * cop
                    # Cap at realistic max per gameweek
                    xp = min(xp, 15.0)

                rows.append({
                    "element_id": pid,
                    "event_id": gw,
                    "xp": round(xp, 2),
                })

        if using_history:
            logger.info("History available for %d/%d players", n_history_used, n_players)
        if n_injured:
            logger.info("Players with injury risk (CoP < 100%%): %d", n_injured)
        if n_blanks:
            logger.info("Blank GW slots (no fixture): %d", n_blanks)

        # Log top 10 by base xP
        sorted_base = sorted(base_xps.items(), key=lambda x: x[1], reverse=True)[:10]
        top_str = ", ".join(
            f"{name_map.get(p, str(p))} ({xp:.1f})" for p, xp in sorted_base
        )
        logger.info("Top 10 base xP: %s", top_str)

        result = pd.DataFrame(rows)
        logger.info("Generated %d predictions (avg xP: %.2f)",
                     len(result), result["xp"].mean())

        return result


# Stats used for rolling features — must match training pipeline in datasets.py
_PLAYER_STATS = [
    "fpl_points", "minutes", "influence", "creativity", "threat",
    "goals_scored", "assists", "clean_sheets", "goals_conceded",
    "saves", "penalties_saved", "penalties_missed",
    "yellow_cards", "red_cards", "bps", "bonus",
]


class LGBMPredictor(BasePredictor):
    """LightGBM-based xP predictor. Loads a pre-trained model file."""

    def __init__(self, model_path: Path | str, player_history_fn=None):
        self._model_path = Path(model_path)
        self._get_history = player_history_fn
        self._model = None

    @property
    def model(self):
        """Lazy-load the LightGBM model."""
        if self._model is None:
            try:
                import lightgbm as lgb
            except ImportError:
                raise ImportError(
                    "lightgbm is required for LGBMPredictor. "
                    "Install with: uv pip install 'fpl-analysis[ml]'"
                )
            self._model = lgb.Booster(model_file=str(self._model_path))
        return self._model

    def _build_live_features(self, players_df: pd.DataFrame) -> pd.DataFrame:
        """Build rolling feature snapshot from current-season player history."""
        from fpl.features import compute_rolling_means

        histories = []
        for _, player in tqdm(players_df.iterrows(), total=len(players_df),
                              desc="Loading player history", unit="player"):
            pid = player["element_id"]
            hist = self._get_history(pid) if self._get_history else pd.DataFrame()
            if hist.empty:
                continue
            hist = hist.copy()
            hist["element_id"] = pid
            hist["element_type"] = player["element_type"]
            histories.append(hist)

        if not histories:
            return pd.DataFrame()

        df = pd.concat(histories, ignore_index=True)

        # Rename to match training column names
        rename = {"round": "gw", "total_points": "fpl_points", "kickoff_time": "date"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # Ensure numeric types for rolling stats
        for col in _PLAYER_STATS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = compute_rolling_means(df, ["element_id"], _PLAYER_STATS, prefix="p_")

        # Take the latest row per player (most recent feature snapshot)
        latest = df.sort_values("date").groupby("element_id").last().reset_index()
        return latest

    def predict(
        self,
        players_df: pd.DataFrame,
        fixtures_df: pd.DataFrame,
        gameweek: int,
        horizon: int,
    ) -> pd.DataFrame:
        """Generate xP predictions using the LightGBM model."""
        logger.info("--- xP Prediction (LightGBM) ---")
        logger.info("Predicting GW%d-GW%d for %d players",
                     gameweek, gameweek + horizon - 1, len(players_df))

        # Build feature snapshot from player histories
        features_df = self._build_live_features(players_df)
        feature_index = features_df.set_index("element_id") if not features_df.empty else pd.DataFrame()

        # Get model's expected feature columns
        model_features = self.model.feature_name()

        name_map = (
            players_df.set_index("element_id")["web_name"].to_dict()
            if "web_name" in players_df.columns else {}
        )

        rows = []
        n_blanks = 0

        for _, player in players_df.iterrows():
            pid = player["element_id"]
            team = player["team"]
            cop = float(player.get("chance_of_playing", 1.0))
            etype = int(player.get("element_type", 3))

            # Get this player's feature snapshot
            if pid in feature_index.index:
                snapshot = feature_index.loc[pid]
            else:
                snapshot = pd.Series(dtype=float)

            for gw in range(gameweek, gameweek + horizon):
                gw_fixtures = fixtures_df[fixtures_df["event"] == gw]
                home_fix = gw_fixtures[gw_fixtures["team_h"] == team]
                away_fix = gw_fixtures[gw_fixtures["team_a"] == team]

                if home_fix.empty and away_fix.empty:
                    rows.append({"element_id": pid, "event_id": gw, "xp": 0.0})
                    n_blanks += 1
                    continue

                # One prediction per fixture (handles DGW)
                fixture_preds = []
                for _, fix in home_fix.iterrows():
                    feat = self._make_feature_row(snapshot, model_features,
                                                  was_home=True, element_type=etype, cop=cop)
                    fixture_preds.append(feat)
                for _, fix in away_fix.iterrows():
                    feat = self._make_feature_row(snapshot, model_features,
                                                  was_home=False, element_type=etype, cop=cop)
                    fixture_preds.append(feat)

                batch = pd.DataFrame(fixture_preds)
                preds = self.model.predict(batch[model_features])
                xp = float(np.clip(preds, 0, None).sum()) * cop

                rows.append({"element_id": pid, "event_id": gw, "xp": round(xp, 2)})

        result = pd.DataFrame(rows)

        if n_blanks:
            logger.info("Blank GW slots (no fixture): %d", n_blanks)

        # Log top 10
        top = result.groupby("element_id")["xp"].mean().nlargest(10)
        top_str = ", ".join(f"{name_map.get(p, str(p))} ({xp:.1f})" for p, xp in top.items())
        logger.info("Top 10 avg xP: %s", top_str)
        logger.info("Generated %d predictions (avg xP: %.2f)", len(result), result["xp"].mean())

        return result

    @staticmethod
    def _make_feature_row(
        snapshot: pd.Series, model_features: list[str],
        was_home: bool, element_type: int, cop: float,
    ) -> dict:
        """Build a single feature row aligned to model's expected columns."""
        from fpl.features import availability_bucket

        row = {}
        for col in model_features:
            if col == "was_home":
                row[col] = was_home
            elif col == "element_type":
                row[col] = element_type
            elif col == "availability_bucket":
                row[col] = availability_bucket(cop)
            elif col in snapshot.index:
                row[col] = snapshot[col]
            else:
                row[col] = np.nan  # LightGBM handles NaN natively
        return row


# Known FPL short-name → Understat full-name aliases (normalized).
_FPL_UNDERSTAT_ALIASES: dict[str, str] = {
    "mancity": "manchestercity",
    "manutd": "manchesterunited",
    "newcastle": "newcastleunited",
    "nottmforest": "nottinghamforest",
    "spurs": "tottenham",
    "wolves": "wolverhamptonwanderers",
}


def _build_fpl_to_understat_name_map(fpl_teams_df: pd.DataFrame, understat_names: list[str]) -> dict[int, str]:
    """Map FPL team ID → Understat team_title using name matching + aliases."""
    from fpl.features import normalize_text

    us_by_norm = {normalize_text(n): n for n in understat_names}
    mapping: dict[int, str] = {}
    for _, row in fpl_teams_df.iterrows():
        tid = int(row["id"])
        fpl_norm = normalize_text(row["name"])
        # Direct match
        if fpl_norm in us_by_norm:
            mapping[tid] = us_by_norm[fpl_norm]
        # Alias match
        elif fpl_norm in _FPL_UNDERSTAT_ALIASES:
            alias = _FPL_UNDERSTAT_ALIASES[fpl_norm]
            if alias in us_by_norm:
                mapping[tid] = us_by_norm[alias]
    return mapping


def _enrich_with_understat_team_data(team_matches: pd.DataFrame) -> pd.DataFrame:
    """Merge Understat team metrics (xG, xGA, deep, etc.) into FPL fixture-derived rows."""
    from fpl.config import PROJECT_ROOT

    data_dir = PROJECT_ROOT / "data"
    understat_dir = data_dir / "understat" / "processed"

    # Detect current season from fixture dates (Aug-May season starts in year N)
    dates = team_matches["date"].dropna()
    if dates.empty:
        return team_matches
    latest_date = dates.max()
    season_start = latest_date.year if latest_date.month >= 7 else latest_date.year - 1

    # Prefer season-specific historical teams for backtests, fallback to current teams.csv.
    hist_teams_path = data_dir / "fpl_historical" / str(season_start) / "teams.csv"
    teams_path = hist_teams_path if hist_teams_path.exists() else data_dir / "teams.csv"
    if not teams_path.exists():
        logger.warning("No teams mapping found at %s or %s", hist_teams_path, data_dir / "teams.csv")
        return team_matches

    us_path = understat_dir / str(season_start) / "team_matches.csv"
    if not us_path.exists():
        logger.warning("Understat team data not found at %s — team features will be partial", us_path)
        return team_matches

    fpl_teams = pd.read_csv(teams_path)
    us_teams = pd.read_csv(us_path)
    us_teams["date"] = pd.to_datetime(us_teams["date"], errors="coerce")

    # Strip timezone for merge compatibility
    for df in (team_matches, us_teams):
        if hasattr(df["date"].dtype, "tz") and df["date"].dtype.tz is not None:
            df["date"] = df["date"].dt.tz_localize(None)

    understat_names = us_teams["team_title"].unique().tolist()
    id_to_us_name = _build_fpl_to_understat_name_map(fpl_teams, understat_names)
    team_matches["_us_team"] = team_matches["team"].map(id_to_us_name)

    unmatched = team_matches["_us_team"].isna().sum()
    if unmatched:
        logger.warning("%d team-match rows could not be matched to Understat teams", unmatched)

    # Build lookup from (understat_name, date_str) → Understat metrics
    us_teams["_date_key"] = us_teams["date"].dt.strftime("%Y-%m-%d")
    team_matches["_date_key"] = team_matches["date"].dt.strftime("%Y-%m-%d")

    us_cols = ["team_xG", "team_xGA", "deep", "deep_allowed"]
    for col in us_cols:
        if col in us_teams.columns:
            us_teams[col] = pd.to_numeric(us_teams[col], errors="coerce")

    us_lookup = us_teams.set_index(["team_title", "_date_key"])[
        [c for c in us_cols if c in us_teams.columns]
    ]

    merged = team_matches.merge(
        us_lookup,
        left_on=["_us_team", "_date_key"],
        right_index=True,
        how="left",
    )

    # Rename to match training column names
    rename_map = {"deep": "team_deep", "deep_allowed": "team_deep_allowed"}
    merged = merged.rename(columns={k: v for k, v in rename_map.items() if k in merged.columns})

    merged = merged.drop(columns=["_us_team", "_date_key"], errors="ignore")

    n_enriched = merged["team_xG"].notna().sum()
    logger.info("Understat team enrichment: %d/%d rows matched", n_enriched, len(merged))

    return merged


class OpenFPLPredictor(BasePredictor):
    """OpenFPL-style predictor using per-position model bundles."""

    def __init__(self, model_dir: Path | str, player_history_fn=None):
        self._model_dir = Path(model_dir)
        self._get_history = player_history_fn
        self._bundles = None

    @property
    def bundles(self):
        if self._bundles is None:
            try:
                from fpl.openfpl import load_openfpl_models
            except ImportError as exc:
                raise ImportError(
                    "OpenFPL dependencies are required. Install with: "
                    "uv pip install 'fpl-analysis[openfpl]'"
                ) from exc
            self._bundles = load_openfpl_models(self._model_dir)
        return self._bundles

    def _build_live_player_features(self, players_df: pd.DataFrame) -> pd.DataFrame:
        from fpl.features import compute_rolling_means

        player_stats = [
            "fpl_points",
            "minutes",
            "influence",
            "creativity",
            "threat",
            "goals_scored",
            "assists",
            "clean_sheets",
            "goals_conceded",
            "saves",
            "penalties_saved",
            "penalties_missed",
            "yellow_cards",
            "red_cards",
            "own_goals",
            "bps",
            "bonus",
            "shots",
            "xG",
            "xA",
            "key_passes",
            "xGChain",
            "xGBuildup",
        ]

        histories = []
        for _, player in tqdm(players_df.iterrows(), total=len(players_df),
                              desc="Loading player history", unit="player"):
            pid = player["element_id"]
            hist = self._get_history(pid) if self._get_history else pd.DataFrame()
            if hist.empty:
                continue
            hist = hist.copy()
            hist["element_id"] = pid
            hist["element_type"] = player.get("element_type")
            hist["team"] = player.get("team")
            histories.append(hist)

        if not histories:
            return pd.DataFrame()

        df = pd.concat(histories, ignore_index=True)
        rename = {"round": "gw", "total_points": "fpl_points", "kickoff_time": "date"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        for col in player_stats:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = compute_rolling_means(df, ["element_id"], player_stats, prefix="p_")

        if "was_home" in df.columns:
            df["relevant_fpl_points"] = df["fpl_points"]
            df = compute_rolling_means(
                df, ["element_id", "was_home"], ["relevant_fpl_points"], prefix="p_"
            )

        latest = df.sort_values("date").groupby("element_id").last().reset_index()
        return latest

    def _build_live_team_features(self, fixtures_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, int]]:
        from fpl.features import compute_rolling_means
        from fpl.openfpl import compute_league_ranks_from_matches

        required = {"event", "team_h", "team_a", "kickoff_time"}
        if not required.issubset(fixtures_df.columns):
            logger.warning("fixtures_df missing required columns for team features: %s",
                           required - set(fixtures_df.columns))
            return pd.DataFrame(), {}
        if "team_h_score" not in fixtures_df.columns or "team_a_score" not in fixtures_df.columns:
            logger.warning("fixtures_df missing score columns — cannot build team features")
            return pd.DataFrame(), {}

        finished = fixtures_df[
            pd.notna(fixtures_df["team_h_score"])
            & pd.notna(fixtures_df["team_a_score"])
        ].copy()
        if finished.empty:
            return pd.DataFrame(), {}

        rows = []
        for _, fx in finished.iterrows():
            gw = fx["event"]
            date = fx["kickoff_time"]
            rows.append(
                {
                    "gw": gw,
                    "date": date,
                    "team": fx["team_h"],
                    "opponent_team": fx["team_a"],
                    "was_home": True,
                    "team_goals_scored": fx["team_h_score"],
                    "team_goals_conceded": fx["team_a_score"],
                }
            )
            rows.append(
                {
                    "gw": gw,
                    "date": date,
                    "team": fx["team_a"],
                    "opponent_team": fx["team_h"],
                    "was_home": False,
                    "team_goals_scored": fx["team_a_score"],
                    "team_goals_conceded": fx["team_h_score"],
                }
            )

        team_matches = pd.DataFrame(rows)
        team_matches["date"] = pd.to_datetime(team_matches["date"], errors="coerce")

        # Enrich with Understat team metrics (team_xG, team_xGA, deep, etc.)
        team_matches = _enrich_with_understat_team_data(team_matches)

        team_stats = [
            "team_goals_scored", "team_goals_conceded",
            "team_xG", "team_xGA", "team_deep", "team_deep_allowed",
        ]
        team_stats = [c for c in team_stats if c in team_matches.columns]
        team_matches = compute_rolling_means(team_matches, ["team"], team_stats, prefix="t_")

        ranks = compute_league_ranks_from_matches(team_matches)
        latest_rank = ranks.sort_values("gw").groupby("team").last()["team_league_rank"].to_dict()

        latest = team_matches.sort_values("date").groupby("team").last().reset_index()
        return latest, latest_rank

    def predict(
        self,
        players_df: pd.DataFrame,
        fixtures_df: pd.DataFrame,
        gameweek: int,
        horizon: int,
    ) -> pd.DataFrame:
        from fpl.features import availability_bucket
        from fpl.openfpl import predict_openfpl_from_features

        logger.info("--- xP Prediction (OpenFPL) ---")
        logger.info("Predicting GW%d-GW%d for %d players",
                     gameweek, gameweek + horizon - 1, len(players_df))

        player_snapshot = self._build_live_player_features(players_df)
        player_index = (
            player_snapshot.set_index("element_id")
            if not player_snapshot.empty
            else pd.DataFrame()
        )

        team_snapshot, team_ranks = self._build_live_team_features(fixtures_df)
        team_index = (
            team_snapshot.set_index("team")
            if not team_snapshot.empty
            else pd.DataFrame()
        )

        rows = []
        for _, player in players_df.iterrows():
            pid = player["element_id"]
            team = player["team"]
            cop = float(player.get("chance_of_playing", 1.0) or 1.0)
            element_type = int(player.get("element_type", 3))

            if pid in player_index.index:
                snapshot = player_index.loc[pid]
            else:
                snapshot = pd.Series(dtype=float)

            for gw in range(gameweek, gameweek + horizon):
                gw_fixtures = fixtures_df[fixtures_df["event"] == gw]
                home_fix = gw_fixtures[gw_fixtures["team_h"] == team]
                away_fix = gw_fixtures[gw_fixtures["team_a"] == team]

                if home_fix.empty and away_fix.empty:
                    rows.append({"element_id": pid, "event_id": gw, "xp": 0.0})
                    continue

                for _, fix in home_fix.iterrows():
                    row = {"element_id": pid, "event_id": gw, "element_type": element_type}
                    for col in snapshot.index:
                        if col.startswith("p_"):
                            row[col] = snapshot[col]
                    row["was_home"] = True
                    row["availability_bucket"] = availability_bucket(cop)
                    row["team_league_rank"] = team_ranks.get(int(team))
                    row["opponent_team_league_rank"] = team_ranks.get(int(fix["team_a"]))

                    if int(team) in team_index.index:
                        for col in team_index.columns:
                            if col.startswith("t_"):
                                row[col] = team_index.loc[int(team)][col]
                    if int(fix["team_a"]) in team_index.index:
                        for col in team_index.columns:
                            if col.startswith("t_"):
                                row["o_" + col[2:]] = team_index.loc[int(fix["team_a"])][col]
                    rows.append(row)

                for _, fix in away_fix.iterrows():
                    row = {"element_id": pid, "event_id": gw, "element_type": element_type}
                    for col in snapshot.index:
                        if col.startswith("p_"):
                            row[col] = snapshot[col]
                    row["was_home"] = False
                    row["availability_bucket"] = availability_bucket(cop)
                    row["team_league_rank"] = team_ranks.get(int(team))
                    row["opponent_team_league_rank"] = team_ranks.get(int(fix["team_h"]))

                    if int(team) in team_index.index:
                        for col in team_index.columns:
                            if col.startswith("t_"):
                                row[col] = team_index.loc[int(team)][col]
                    if int(fix["team_h"]) in team_index.index:
                        for col in team_index.columns:
                            if col.startswith("t_"):
                                row["o_" + col[2:]] = team_index.loc[int(fix["team_h"])][col]
                    rows.append(row)

        if not rows:
            return pd.DataFrame(columns=["element_id", "event_id", "xp"])

        features_df = pd.DataFrame(rows)
        preds = predict_openfpl_from_features(features_df, self.bundles)
        features_df["xp"] = preds
        result = (
            features_df.groupby(["element_id", "event_id"], as_index=False)["xp"]
            .sum()
            .assign(xp=lambda d: d["xp"].clip(lower=0).round(2))
        )
        logger.info("Generated %d predictions (avg xP: %.2f)",
                    len(result), result["xp"].mean())
        return result
