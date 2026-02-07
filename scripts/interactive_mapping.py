#!/usr/bin/env python3
"""Interactively resolve Understat -> FPL player mappings."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fpl.config import PROJECT_ROOT, load_config


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def prompt_choice(prompt: str, valid: set[str]) -> str:
    while True:
        resp = input(prompt).strip()
        if resp in valid:
            return resp
        print(f"Invalid choice. Options: {', '.join(sorted(valid))}")


def run_for_season(season: int, mapping_dir: Path, output_path: Path) -> None:
    unresolved_path = mapping_dir / f"understat_unresolved_{season}.csv"
    suggestions_path = mapping_dir / f"understat_suggestions_{season}.csv"

    unresolved = load_csv(unresolved_path)
    suggestions = load_csv(suggestions_path)

    if unresolved.empty:
        print(f"No unresolved players for season {season}.")
        return

    if suggestions.empty:
        print(f"No suggestions found for season {season}. Run scripts/review_player_mapping.py first.")
        return

    overrides = load_csv(output_path)
    rows = []

    unresolved = unresolved.reset_index(drop=True)
    for idx, up in unresolved.iterrows():
        pid = up.get("understat_player_id")
        uname = up.get("player_name")
        uteam = up.get("team_title")

        cand = suggestions[suggestions["understat_player_id"] == pid]
        if cand.empty:
            continue

        print("\n" + "=" * 60)
        print(f"[{idx + 1}/{len(unresolved)}] Understat: {uname} ({uteam}) | id={pid}")
        print("Select a candidate (or 's' to skip, 'q' to quit):")
        for i, (_, c) in enumerate(cand.iterrows(), start=1):
            name = c.get("candidate_name")
            team = c.get("candidate_team")
            minutes = c.get("candidate_minutes")
            score = c.get("score")
            eid = c.get("candidate_element_id")
            print(f"  {i}. {name} ({team}) | id={eid} | minutes={minutes} | score={score}")

        valid = {str(i) for i in range(1, len(cand) + 1)} | {"s", "q"}
        choice = prompt_choice("Choice: ", valid)
        if choice == "q":
            break
        if choice == "s":
            continue

        selected = cand.iloc[int(choice) - 1]
        rows.append({
            "season": season,
            "understat_player_id": pid,
            "element_id": selected.get("candidate_element_id"),
        })

    if rows:
        new_df = pd.DataFrame(rows)
        combined = pd.concat([overrides, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["season", "understat_player_id"], keep="last"
        )
        combined.to_csv(output_path, index=False)
        print(f"\nSaved overrides to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="*", type=int, help="Start years to process.")
    parser.add_argument(
        "--mapping-dir",
        default=str(PROJECT_ROOT / "data" / "mappings"),
        help="Directory containing mapping files.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "mappings" / "understat_overrides.csv"),
        help="Where to write overrides CSV.",
    )
    args = parser.parse_args()

    cfg = load_config()
    seasons = args.seasons or cfg.get("understat", {}).get("seasons", [])
    if not seasons:
        raise SystemExit("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    mapping_dir = Path(args.mapping_dir)
    output_path = Path(args.output)

    for season in seasons:
        run_for_season(int(season), mapping_dir, output_path)


if __name__ == "__main__":
    main()
