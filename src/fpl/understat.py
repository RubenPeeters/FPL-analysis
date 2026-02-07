"""Understat data ingestion and caching."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from understatapi import UnderstatClient

from fpl.config import PROJECT_ROOT, load_config
from fpl.utils import RateLimiter

logger = logging.getLogger(__name__)


class UnderstatScraper:
    """Fetch and cache Understat league data by season."""

    def __init__(self, config: dict | None = None):
        cfg = config or load_config()
        under_cfg = cfg.get("understat", {})
        self.league = under_cfg.get("league", "EPL")
        self.seasons: list[int] = under_cfg.get("seasons", [])
        self.data_dir = PROJECT_ROOT / under_cfg.get("data_dir", "data/understat")
        self.raw_dir = self.data_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = RateLimiter(under_cfg.get("rate_limit", 0.25))
        self.local_repo = Path(under_cfg.get("local_repo", ""))

    def _season_dir(self, season: int) -> Path:
        return self.raw_dir / str(season)

    def fetch_league_data(self, season: int) -> dict:
        """Fetch league players, teams, and matches for a season."""
        logger.info("Fetching Understat %s season %s...", self.league, season)
        with UnderstatClient() as understat:
            league = understat.league(league=self.league)
            players = league.get_player_data(season=str(season))
            teams = league.get_team_data(season=str(season))
            matches = league.get_match_data(season=str(season))
        return {"players": players, "teams": teams, "matches": matches}

    def save_season(self, season: int, overwrite: bool = False) -> None:
        """Fetch and save raw Understat data for a season."""
        season_dir = self._season_dir(season)
        season_dir.mkdir(parents=True, exist_ok=True)

        players_path = season_dir / "players.json"
        teams_path = season_dir / "teams.json"
        matches_path = season_dir / "matches.json"
        meta_path = season_dir / "meta.json"

        if (
            not overwrite
            and players_path.exists()
            and teams_path.exists()
            and matches_path.exists()
        ):
            logger.info("Understat season %s already cached. Skipping.", season)
            return

        data = self.fetch_league_data(season)
        players_path.write_text(json.dumps(data["players"]), encoding="utf-8")
        teams_path.write_text(json.dumps(data["teams"]), encoding="utf-8")
        matches_path.write_text(json.dumps(data["matches"]), encoding="utf-8")

        meta = {
            "league": self.league,
            "season": season,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        logger.info("Saved Understat season %s to %s", season, season_dir)

    def save_all_seasons(self, seasons: list[int] | None = None, overwrite: bool = False) -> None:
        """Fetch and save Understat data for all configured seasons."""
        seasons = seasons or self.seasons
        if not seasons:
            raise ValueError("No seasons provided for Understat scraping.")

        for season in seasons:
            self.save_season(int(season), overwrite=overwrite)

    def save_player_matches(self, season: int, overwrite: bool = False) -> Path:
        """Fetch per-player match data and save a flattened CSV."""
        out_dir = self.processed_dir / str(season)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "player_matches.csv"
        if out_path.exists() and not overwrite:
            logger.info("Understat player_matches for %s already exists. Skipping.", season)
            return out_path

        with UnderstatClient() as understat:
            league = understat.league(league=self.league)
            players = league.get_player_data(season=str(season))
            rows = []
            for p in tqdm(players, desc=f"Understat player matches {season}", unit="player"):
                pid = str(p["id"])
                self.rate_limiter.wait()
                player = understat.player(player=pid)
                try:
                    matches = player.get_match_data()
                except Exception as exc:
                    logger.warning("Failed to fetch matches for player %s: %s", pid, exc)
                    continue
                for m in matches:
                    rows.append({
                        "understat_player_id": pid,
                        "player_name": p.get("player_name"),
                        "team_title": p.get("team_title"),
                        "position": p.get("position"),
                        "date": m.get("date"),
                        "season": int(m.get("season")) if m.get("season") is not None else season,
                        "match_id": m.get("id"),
                        "home_team": m.get("h_team"),
                        "away_team": m.get("a_team"),
                        "home_goals": m.get("h_goals"),
                        "away_goals": m.get("a_goals"),
                        "minutes": m.get("time"),
                        "goals": m.get("goals"),
                        "assists": m.get("assists"),
                        "shots": m.get("shots"),
                        "key_passes": m.get("key_passes"),
                        "yellow_cards": m.get("yellow_cards"),
                        "red_cards": m.get("red_cards"),
                        "xG": m.get("xG"),
                        "xA": m.get("xA"),
                        "npg": m.get("npg"),
                        "npxG": m.get("npxG"),
                        "xGChain": m.get("xGChain"),
                        "xGBuildup": m.get("xGBuildup"),
                    })

        df = pd.DataFrame(rows)
        if "ppda" in df.columns:
            df["ppda_att"] = df["ppda"].map(lambda v: v.get("att") if isinstance(v, dict) else None)
            df["ppda_def"] = df["ppda"].map(lambda v: v.get("def") if isinstance(v, dict) else None)
        if "ppda_allowed" in df.columns:
            df["ppda_allowed_att"] = df["ppda_allowed"].map(
                lambda v: v.get("att") if isinstance(v, dict) else None
            )
            df["ppda_allowed_def"] = df["ppda_allowed"].map(
                lambda v: v.get("def") if isinstance(v, dict) else None
            )
        df.to_csv(out_path, index=False)
        logger.info("Saved Understat player matches for %s to %s", season, out_path)
        return out_path

    def save_team_matches(self, season: int, overwrite: bool = False) -> Path:
        """Fetch team match data (xG, goals) and save a flattened CSV."""
        out_dir = self.processed_dir / str(season)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "team_matches.csv"
        if out_path.exists() and not overwrite:
            logger.info("Understat team_matches for %s already exists. Skipping.", season)
            return out_path

        with UnderstatClient() as understat:
            league = understat.league(league=self.league)
            teams = league.get_team_data(season=str(season))
            rows = []

            # Understat API returns a dict keyed by team id with "title" and "history".
            team_items = list(teams.values()) if isinstance(teams, dict) else teams

            for t in tqdm(team_items, desc=f"Understat team matches {season}", unit="team"):
                team_name = t.get("title") if isinstance(t, dict) else None
                history = t.get("history") if isinstance(t, dict) else None
                if not team_name or not history:
                    continue
                for m in history:
                    rows.append({
                        "team_title": team_name,
                        "date": m.get("date"),
                        "was_home": m.get("h_a") == "h",
                        "team_xG": m.get("xG"),
                        "team_xGA": m.get("xGA"),
                        "npxG": m.get("npxG"),
                        "npxGA": m.get("npxGA"),
                        "ppda": m.get("ppda"),
                        "ppda_allowed": m.get("ppda_allowed"),
                        "deep": m.get("deep"),
                        "deep_allowed": m.get("deep_allowed"),
                        "team_goals": m.get("scored"),
                        "opp_goals": m.get("missed"),
                        "result": m.get("result"),
                        "xpts": m.get("xpts"),
                        "npxGD": m.get("npxGD"),
                    })

        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        logger.info("Saved Understat team matches for %s to %s", season, out_path)
        return out_path

    def save_team_matches_from_local(self, season: int, overwrite: bool = False) -> Path | None:
        """Build team match data from a local vaastav/Fantasy-Premier-League repo."""
        if not self.local_repo:
            return None
        season_dir = self.local_repo / "data" / f"{season}-{str(season + 1)[-2:]}" / "understat"
        if not season_dir.exists():
            return None

        out_dir = self.processed_dir / str(season)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "team_matches.csv"
        if out_path.exists() and not overwrite:
            logger.info("Understat team_matches for %s already exists. Skipping.", season)
            return out_path

        rows = []
        for path in sorted(season_dir.glob("understat_*.csv")):
            team_title = path.stem.replace("understat_", "").replace("_", " ")
            df = pd.read_csv(path)
            df["team_title"] = team_title
            rows.append(df)

        if not rows:
            return None
        df = pd.concat(rows, ignore_index=True)

        # Expand PPDA dicts into numeric columns if present
        def _parse_ppda(value, key):
            import ast
            try:
                if isinstance(value, str) and value.startswith("{"):
                    data = ast.literal_eval(value)
                    return float(data.get(key)) if key in data else None
            except (ValueError, SyntaxError):
                return None
            return None

        if "ppda" in df.columns:
            df["ppda_att"] = df["ppda"].map(lambda v: _parse_ppda(v, "att"))
            df["ppda_def"] = df["ppda"].map(lambda v: _parse_ppda(v, "def"))
        if "ppda_allowed" in df.columns:
            df["ppda_allowed_att"] = df["ppda_allowed"].map(lambda v: _parse_ppda(v, "att"))
            df["ppda_allowed_def"] = df["ppda_allowed"].map(lambda v: _parse_ppda(v, "def"))

        df.to_csv(out_path, index=False)
        logger.info("Saved Understat team matches for %s to %s (local repo)", season, out_path)
        return out_path
