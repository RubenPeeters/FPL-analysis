"""Expected Points (xP) prediction — pluggable interface with heuristic implementation."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Fixture difficulty multiplier: easier fixtures → higher xP
DIFFICULTY_MULTIPLIER = {
    1: 1.20,  # Very easy
    2: 1.10,  # Easy
    3: 1.00,  # Medium
    4: 0.85,  # Hard
    5: 0.70,  # Very hard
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

    def __init__(self, lookback: int = 5, player_history_fn=None):
        self.lookback = lookback
        self._get_history = player_history_fn

    def _player_base_xp(self, history_df: pd.DataFrame) -> float:
        """Weighted average of last N gameweek points (more recent = heavier)."""
        if history_df.empty:
            return 2.0  # Default for players with no history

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
                base_xp = self._player_base_xp(hist)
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
                    xp = 0.0
                    for diff in diffs:
                        multiplier = DIFFICULTY_MULTIPLIER.get(diff, 1.0)
                        xp += base_xp * multiplier * cop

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
