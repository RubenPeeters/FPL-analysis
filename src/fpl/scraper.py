"""FPL API scraper for public endpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from fpl.config import load_config, PROJECT_ROOT
from fpl.models import POSITION_MAP
from fpl.utils import RateLimiter, retry_request

logger = logging.getLogger(__name__)

BASE_URL = "https://fantasy.premierleague.com/api"


class FPLScraper:
    """Fetches and processes data from the FPL API."""

    def __init__(self, config: dict | None = None):
        cfg = config or load_config()
        scraper_cfg = cfg["scraper"]
        self.rate_limiter = RateLimiter(scraper_cfg["rate_limit"])
        self.max_retries = scraper_cfg["max_retries"]
        self.backoff_factor = scraper_cfg["backoff_factor"]
        self.data_dir = PROJECT_ROOT / scraper_cfg["data_dir"]
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._bootstrap_cache: dict | None = None

    def _get(self, url: str) -> dict:
        resp = retry_request(
            url,
            max_retries=self.max_retries,
            backoff_factor=self.backoff_factor,
        )
        return resp.json()

    def fetch_bootstrap(self) -> dict:
        """Fetch bootstrap-static data (players, teams, events)."""
        if self._bootstrap_cache is None:
            logger.info("Fetching bootstrap-static data...")
            self._bootstrap_cache = self._get(f"{BASE_URL}/bootstrap-static/")
        return self._bootstrap_cache

    def get_players_df(self) -> pd.DataFrame:
        """Return cleaned players DataFrame from bootstrap data."""
        data = self.fetch_bootstrap()
        df = pd.DataFrame(data["elements"])

        # Map position codes to strings
        df["position"] = df["element_type"].map(POSITION_MAP)

        # Convert cost from £0.1m units to £m
        df["cost"] = df["now_cost"] / 10

        # Select and rename key columns
        cols = {
            "id": "element_id",
            "code": "code",
            "web_name": "web_name",
            "element_type": "element_type",
            "position": "position",
            "team_code": "team_code",
            "team": "team",
            "cost": "cost",
            "now_cost": "now_cost",
            "total_points": "total_points",
            "minutes": "minutes",
            "chance_of_playing_next_round": "chance_of_playing",
            "form": "form",
            "points_per_game": "points_per_game",
            "selected_by_percent": "selected_by_percent",
        }
        available = {k: v for k, v in cols.items() if k in df.columns}
        df = df.rename(columns=available)[list(available.values())]

        # Fill missing chance_of_playing with 1.0 (healthy)
        df["chance_of_playing"] = (
            pd.to_numeric(df["chance_of_playing"], errors="coerce").fillna(100) / 100
        )

        return df

    def get_teams_df(self) -> pd.DataFrame:
        """Return teams DataFrame from bootstrap data."""
        data = self.fetch_bootstrap()
        df = pd.DataFrame(data["teams"])
        return df[["id", "code", "name", "short_name"]]

    def fetch_fixtures(self) -> pd.DataFrame:
        """Fetch and return fixtures DataFrame."""
        logger.info("Fetching fixtures...")
        data = self._get(f"{BASE_URL}/fixtures/")
        df = pd.DataFrame(data)
        cols = [
            "id", "event", "team_h", "team_a",
            "team_h_difficulty", "team_a_difficulty",
            "team_h_score", "team_a_score",
            "kickoff_time",
            "finished", "started",
        ]
        available = [c for c in cols if c in df.columns]
        return df[available]

    def fetch_player_detail(self, player_id: int) -> dict:
        """Fetch detailed stats for a single player (rate-limited)."""
        self.rate_limiter.wait()
        url = f"{BASE_URL}/element-summary/{player_id}/"
        return self._get(url)

    def fetch_all_player_details(self, player_ids: list[int] | None = None) -> None:
        """Fetch and cache detailed stats for all players.

        Saves per-player JSON to data/player_details/.
        """
        if player_ids is None:
            players_df = self.get_players_df()
            player_ids = players_df["element_id"].tolist()

        details_dir = self.data_dir / "player_details"
        details_dir.mkdir(exist_ok=True)

        for pid in tqdm(player_ids, desc="Fetching player details", unit="player"):
            try:
                detail = self.fetch_player_detail(pid)
                with open(details_dir / f"{pid}.json", "w") as f:
                    json.dump(detail, f)
            except Exception as exc:
                logger.error("Failed to fetch player %d: %s", pid, exc)

    def get_player_history(self, player_id: int) -> pd.DataFrame:
        """Get a player's gameweek history from cached or fetched data."""
        cache_path = self.data_dir / "player_details" / f"{player_id}.json"
        if cache_path.exists():
            with open(cache_path) as f:
                data = json.load(f)
        else:
            data = self.fetch_player_detail(player_id)

        if "history" in data and data["history"]:
            return pd.DataFrame(data["history"])
        return pd.DataFrame()

    def save_data(self) -> None:
        """Fetch all data and save to disk."""
        players_df = self.get_players_df()
        fixtures_df = self.fetch_fixtures()
        teams_df = self.get_teams_df()

        players_df.to_csv(self.data_dir / "players.csv", index=False)
        fixtures_df.to_csv(self.data_dir / "fixtures.csv", index=False)
        teams_df.to_csv(self.data_dir / "teams.csv", index=False)

        logger.info(
            "Saved %d players, %d fixtures, %d teams to %s",
            len(players_df), len(fixtures_df), len(teams_df), self.data_dir,
        )
