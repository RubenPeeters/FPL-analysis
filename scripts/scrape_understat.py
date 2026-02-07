#!/usr/bin/env python3
"""Scrape Understat data (live) and save processed match-level files."""

from __future__ import annotations

import argparse

from fpl.config import load_config
from fpl.understat import UnderstatScraper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="*", type=int, help="Start years to process.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")
    parser.add_argument("--raw-only", action="store_true", help="Only save raw league data.")
    parser.add_argument("--processed-only", action="store_true", help="Only save processed match data.")
    args = parser.parse_args()

    cfg = load_config()
    scraper = UnderstatScraper(cfg)
    seasons = args.seasons or scraper.seasons

    if not seasons:
        raise SystemExit("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    if not args.processed_only:
        scraper.save_all_seasons(seasons=seasons, overwrite=args.overwrite)

    if not args.raw_only:
        for season in seasons:
            scraper.save_player_matches(season, overwrite=args.overwrite)
            scraper.save_team_matches(season, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
