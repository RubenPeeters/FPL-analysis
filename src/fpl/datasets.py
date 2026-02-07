"""Dataset loading and assembly for OpenFPL-style training."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fpl.config import PROJECT_ROOT, load_config
from fpl.features import add_availability_bucket, compute_rolling_means, normalize_text

logger = logging.getLogger(__name__)


def _ensure_team_goals_from_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Populate team goals scored/conceded from FPL scores if missing."""
    if "team_goals_scored" in df.columns and "team_goals_conceded" in df.columns:
        return df
    required = {"team_h_score", "team_a_score", "was_home"}
    if not required.issubset(df.columns):
        return df
    scored = np.where(df["was_home"], df["team_h_score"], df["team_a_score"])
    conceded = np.where(df["was_home"], df["team_a_score"], df["team_h_score"])
    df = df.copy()
    df["team_goals_scored"] = pd.to_numeric(scored, errors="coerce")
    df["team_goals_conceded"] = pd.to_numeric(conceded, errors="coerce")
    return df


def _add_league_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Add team/opponent league ranks based on prior goals scored/conceded."""
    team_col = "team_id" if "team_id" in df.columns else "team"
    opp_col = "opponent_team_id" if "opponent_team_id" in df.columns else "opponent_team"
    required = {"gw", team_col, "team_goals_scored", "team_goals_conceded"}
    if not required.issubset(df.columns):
        return df

    team_matches = (
        df[["gw", team_col, "team_goals_scored", "team_goals_conceded"]]
        .dropna()
        .drop_duplicates()
        .copy()
        .rename(columns={team_col: "team_key"})
    )
    if team_matches.empty:
        return df

    team_matches["gw"] = pd.to_numeric(team_matches["gw"], errors="coerce")
    team_matches = team_matches.dropna(subset=["gw", "team_key"])
    team_matches["gw"] = team_matches["gw"].astype(int)

    team_matches = team_matches.sort_values(["team_key", "gw"])
    team_matches["gs_cum"] = (
        team_matches.groupby("team_key")["team_goals_scored"].cumsum().shift(1).fillna(0.0)
    )
    team_matches["gc_cum"] = (
        team_matches.groupby("team_key")["team_goals_conceded"].cumsum().shift(1).fillna(0.0)
    )
    team_matches["gd_cum"] = team_matches["gs_cum"] - team_matches["gc_cum"]

    ranks = team_matches.sort_values(
        ["gw", "gd_cum", "gs_cum"], ascending=[True, False, False]
    ).copy()
    ranks["team_league_rank"] = ranks.groupby("gw").cumcount() + 1
    ranks = ranks[["team_key", "gw", "team_league_rank"]]

    df = df.merge(
        ranks.rename(columns={"team_key": team_col}),
        on=[team_col, "gw"],
        how="left",
    )

    if opp_col in df.columns:
        df = df.merge(
            ranks.rename(
                columns={"team_key": opp_col, "team_league_rank": "opponent_team_league_rank"}
            ),
            on=[opp_col, "gw"],
            how="left",
        )

    return df


def _required_cols(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_fpl_historical_season(season: int, base_dir: Path | None = None) -> pd.DataFrame:
    """Load FPL historical player-match data for a season.

    Expects:
      data/fpl_historical/{season}/player_history.csv
    """
    base_dir = base_dir or PROJECT_ROOT / "data" / "fpl_historical"
    season_dir = base_dir / str(season)
    path = season_dir / "player_history.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Provide FPL historical data.")

    df = pd.read_csv(path)
    _required_cols(
        df,
        [
            "element_id",
            "round",
            "total_points",
            "minutes",
            "was_home",
            "opponent_team",
            "team",
            "kickoff_time",
        ],
        "player_history.csv",
    )

    df = df.rename(
        columns={
            "round": "gw",
            "total_points": "fpl_points",
            "kickoff_time": "date",
        }
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = season
    return df


def load_fpl_players_season(season: int, base_dir: Path | None = None) -> pd.DataFrame:
    base_dir = base_dir or PROJECT_ROOT / "data" / "fpl_historical"
    season_dir = base_dir / str(season)
    path = season_dir / "players.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Provide FPL historical data.")
    return pd.read_csv(path)


def load_understat_player_matches(season: int, base_dir: Path | None = None) -> pd.DataFrame | None:
    """Load processed Understat player match data for a season if available."""
    base_dir = base_dir or PROJECT_ROOT / "data" / "understat" / "processed"
    path = base_dir / str(season) / "player_matches.csv"
    if not path.exists():
        logger.warning("Understat player matches not found at %s", path)
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = season
    return df


def load_understat_team_matches(season: int, base_dir: Path | None = None) -> pd.DataFrame | None:
    """Load processed Understat team match data for a season if available.

    If not present, attempt to build from a local vaastav/FPL repo if configured.
    """
    base_dir = base_dir or PROJECT_ROOT / "data" / "understat" / "processed"
    path = base_dir / str(season) / "team_matches.csv"
    if not path.exists():
        cfg = load_config()
        from fpl.understat import UnderstatScraper

        scraper = UnderstatScraper(cfg)
        built = scraper.save_team_matches_from_local(season)
        if built and built.exists():
            path = built
        else:
            logger.warning("Understat team matches not found at %s", path)
            return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = season

    # Normalize column names across formats (API-scraped vs local-repo)
    rename_map = {
        "scored": "team_goals",
        "missed": "opp_goals",
        "xG": "team_xG",
        "xGA": "team_xGA",
        "h_a": "was_home",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    if "was_home" in df.columns and df["was_home"].dtype == object:
        df["was_home"] = df["was_home"] == "h"
    return df


def load_player_mapping(path: Path, season: int | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not {"understat_player_id", "element_id"}.issubset(df.columns):
        raise ValueError("Mapping file must include understat_player_id and element_id columns.")
    if season is not None and "season" in df.columns:
        df = df[df["season"] == season].copy()
    return df


def merge_fpl_understat(
    fpl_df: pd.DataFrame,
    under_df: pd.DataFrame | None,
    mapping_df: pd.DataFrame | None = None,
    season: int | None = None,
) -> pd.DataFrame:
    """Merge FPL player matches with Understat player matches.

    Matching strategy:
      1) If mapping provided, join on ids.
      2) Otherwise join by normalized player name + team + date.
    """
    if under_df is None:
        return fpl_df

    fpl = fpl_df.copy()
    under = under_df.copy()

    # Normalize timezones so merge on date works (FPL is UTC-aware, Understat naive)
    for df in (fpl, under):
        if "date" in df.columns and hasattr(df["date"].dtype, "tz") and df["date"].dtype.tz is not None:
            df["date"] = df["date"].dt.tz_localize(None)

    if mapping_df is not None:
        if season is not None and "season" in mapping_df.columns:
            mapping_df = mapping_df[mapping_df["season"] == season].copy()
        under = under.merge(mapping_df, on="understat_player_id", how="left")
        merged = fpl.merge(
            under,
            on=["element_id", "date"],
            how="left",
            suffixes=("", "_us"),
        )
        return merged

    # Name-based join (best-effort)
    fpl["player_key"] = fpl["web_name"].map(normalize_text)
    fpl["team_key"] = fpl["team_name"].map(normalize_text)
    under["player_key"] = under["player_name"].map(normalize_text)
    under["team_key"] = under["team_title"].map(normalize_text)

    merged = fpl.merge(
        under,
        on=["player_key", "team_key", "date"],
        how="left",
        suffixes=("", "_us"),
    )
    return merged


def build_training_dataset(seasons: list[int] | None = None, config: dict | None = None) -> pd.DataFrame:
    """Build training dataset with rolling features."""
    cfg = config or load_config()
    seasons = seasons or cfg.get("understat", {}).get("seasons", [])
    if not seasons:
        raise ValueError("No seasons configured for training.")

    mapping_path = PROJECT_ROOT / "data" / "mappings" / "understat_fpl_players.csv"

    rows = []
    for season in seasons:
        fpl_hist = load_fpl_historical_season(int(season))
        players = load_fpl_players_season(int(season))

        # Join to get player names and positions
        players_cols = ["id", "web_name", "element_type", "team"]
        players = players[[c for c in players_cols if c in players.columns]].rename(
            columns={"id": "element_id", "team": "team_id"}
        )
        fpl_hist = fpl_hist.merge(players, on="element_id", how="left")

        # Attach team names if available (for Understat matching)
        teams_path = PROJECT_ROOT / "data" / "fpl_historical" / str(season) / "teams.csv"
        if teams_path.exists():
            teams = pd.read_csv(teams_path)
            if {"id", "name"}.issubset(teams.columns):
                teams = teams.rename(columns={"id": "team_id", "name": "team_name"})
                fpl_hist = fpl_hist.merge(
                    teams[["team_id", "team_name"]], on="team_id", how="left"
                )
                if "opponent_team_id" in fpl_hist.columns:
                    fpl_hist = fpl_hist.merge(
                        teams[["team_id", "team_name"]].rename(
                            columns={"team_id": "opponent_team_id", "team_name": "opponent_team_name"}
                        ),
                        on="opponent_team_id",
                        how="left",
                    )
        else:
            fpl_hist["team_name"] = None

        fpl_hist = _ensure_team_goals_from_scores(fpl_hist)

        mapping_df = load_player_mapping(mapping_path, season=int(season))
        under_players = load_understat_player_matches(int(season))
        merged = merge_fpl_understat(
            fpl_hist, under_players, mapping_df=mapping_df, season=int(season)
        )

        # Merge team match stats if available
        under_teams = load_understat_team_matches(int(season))
        if under_teams is not None and "team_name" in merged.columns:
            team_matches = under_teams.copy()
            team_matches["date"] = pd.to_datetime(team_matches["date"], errors="coerce")
            # Strip timezone for merge compatibility
            for _df in (merged, team_matches):
                if "date" in _df.columns and hasattr(_df["date"].dtype, "tz") and _df["date"].dtype.tz is not None:
                    _df["date"] = _df["date"].dt.tz_localize(None)
            merged["team_key"] = merged["team_name"].map(normalize_text)
            team_matches["team_key"] = team_matches["team_title"].map(normalize_text)
            merged = merged.merge(
                team_matches,
                on=["team_key", "date"],
                how="left",
                suffixes=("", "_team"),
            )
            merged["team_goals_scored"] = merged.get("team_goals_scored", pd.Series(index=merged.index))
            merged["team_goals_conceded"] = merged.get("team_goals_conceded", pd.Series(index=merged.index))
            merged["team_goals_scored"] = merged["team_goals_scored"].fillna(
                pd.to_numeric(merged.get("team_goals"), errors="coerce")
            )
            merged["team_goals_conceded"] = merged["team_goals_conceded"].fillna(
                pd.to_numeric(merged.get("opp_goals"), errors="coerce")
            )
            merged["team_xG"] = pd.to_numeric(merged.get("team_xG"), errors="coerce")
            merged["team_xGA"] = pd.to_numeric(merged.get("team_xGA"), errors="coerce")
            merged["team_npxG"] = pd.to_numeric(merged.get("npxG"), errors="coerce")
            merged["team_npxGA"] = pd.to_numeric(merged.get("npxGA"), errors="coerce")
            merged["team_ppda"] = pd.to_numeric(merged.get("ppda"), errors="coerce")
            merged["team_ppda_allowed"] = pd.to_numeric(merged.get("ppda_allowed"), errors="coerce")
            merged["team_deep"] = pd.to_numeric(merged.get("deep"), errors="coerce")
            merged["team_deep_allowed"] = pd.to_numeric(merged.get("deep_allowed"), errors="coerce")

        rows.append(merged)

    df = pd.concat(rows, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["availability_bucket"] = add_availability_bucket(df, "chance_of_playing")
    df = _add_league_ranks(df)

    # Base features (player)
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
        # Understat player stats (if merged)
        "shots",
        "xG",
        "xA",
        "key_passes",
        "xGChain",
        "xGBuildup",
    ]
    df = compute_rolling_means(df, ["element_id"], player_stats, prefix="p_")

    # Relevant FPL points (home/away specific)
    if "was_home" in df.columns:
        df["relevant_fpl_points"] = df["fpl_points"]
        df = compute_rolling_means(
            df, ["element_id", "was_home"], ["relevant_fpl_points"], prefix="p_"
        )

    # Team features (FPL goals scored/conceded if present)
    team_stats = [
        "team_goals_scored",
        "team_goals_conceded",
        "team_xG",
        "team_xGA",
        "team_npxG",
        "team_npxGA",
        "team_ppda",
        "team_ppda_allowed",
        "team_deep",
        "team_deep_allowed",
    ]
    df = compute_rolling_means(df, ["team_id"], team_stats, prefix="t_")

    # Opponent features
    if "opponent_team" in df.columns:
        df = df.rename(columns={"opponent_team": "opponent_team_id"})
    if "opponent_team_id" in df.columns:
        opp_stats = team_stats.copy()
        opp_df = df.copy()
        opp_df["team_id"] = opp_df["opponent_team_id"]
        opp_df = compute_rolling_means(opp_df, ["team_id"], opp_stats, prefix="o_")
        opp_cols = [c for c in opp_df.columns if c.startswith("o_")]
        df[opp_cols] = opp_df[opp_cols]

    # Target
    df["target_points"] = df["fpl_points"].astype(float)

    return df
