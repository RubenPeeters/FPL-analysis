#!/usr/bin/env python3
"""Build FPL historical datasets from the vaastav/Fantasy-Premier-League repo.

Expected source layout:
  /tmp/fpl_hist/data/2020-21/merged_gw.csv
  /tmp/fpl_hist/data/2020-21/players_raw.csv
  /tmp/fpl_hist/data/2020-21/teams.csv

Outputs:
  data/fpl_historical/{season}/player_history.csv
  data/fpl_historical/{season}/players.csv
  data/fpl_historical/{season}/teams.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fpl.config import PROJECT_ROOT, load_config


def season_folder(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def build_season(src_root: Path, season: int, dst_root: Path) -> None:
    src_season = src_root / "data" / season_folder(season)
    if not src_season.exists():
        raise FileNotFoundError(f"Missing season folder: {src_season}")

    merged_path = src_season / "merged_gw.csv"
    players_path = src_season / "players_raw.csv"
    teams_path = src_season / "teams.csv"

    if not merged_path.exists():
        # Build merged_gw from individual gw files if needed
        gws_dir = src_season / "gws"
        if not gws_dir.exists():
            raise FileNotFoundError(f"Missing {merged_path} and {gws_dir}")
        gw_files = sorted(gws_dir.glob("gw*.csv"))
        if not gw_files:
            raise FileNotFoundError(f"No gw files found in {gws_dir}")
        merged = pd.concat((pd.read_csv(p) for p in gw_files), ignore_index=True)
        merged.to_csv(merged_path, index=False)
    if not players_path.exists():
        raise FileNotFoundError(f"Missing {players_path}")
    if not teams_path.exists():
        raise FileNotFoundError(f"Missing {teams_path}")

    dst_season = dst_root / str(season)
    dst_season.mkdir(parents=True, exist_ok=True)

    # Player history
    merged = pd.read_csv(merged_path)
    if "element" not in merged.columns:
        raise ValueError(f"{merged_path} missing 'element' column")
    merged = merged.rename(columns={"element": "element_id"})
    merged.to_csv(dst_season / "player_history.csv", index=False)

    # Players
    players = pd.read_csv(players_path)
    players.to_csv(dst_season / "players.csv", index=False)

    # Teams
    teams = pd.read_csv(teams_path)
    teams.to_csv(dst_season / "teams.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default="/tmp/fpl_hist",
        help="Path to cloned Fantasy-Premier-League repo (default: /tmp/fpl_hist)",
    )
    parser.add_argument(
        "--seasons",
        nargs="*",
        type=int,
        help="Start years to process (e.g., 2020 2021 2022). Defaults to config understat.seasons.",
    )
    args = parser.parse_args()

    cfg = load_config()
    seasons = args.seasons or cfg.get("understat", {}).get("seasons", [])
    if not seasons:
        raise SystemExit("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    src_root = Path(args.src)
    dst_root = PROJECT_ROOT / "data" / "fpl_historical"

    for season in seasons:
        build_season(src_root, int(season), dst_root)
        print(f"Built season {season} -> {dst_root / str(season)}")


if __name__ == "__main__":
    main()
