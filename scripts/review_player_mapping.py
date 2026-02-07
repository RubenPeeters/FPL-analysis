#!/usr/bin/env python3
"""Suggest matches for unresolved Understat players."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from fpl.config import PROJECT_ROOT, load_config
from fpl.features import normalize_text


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def season_folder(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def canon_team(name: str | None) -> str:
    if not name:
        return ""
    return normalize_text(name)


def build_candidates(season: int, unresolved_path: Path, out_dir: Path, top_k: int = 5) -> Path:
    fpl_dir = PROJECT_ROOT / "data" / "fpl_historical" / str(season)
    players_path = fpl_dir / "players.csv"
    teams_path = fpl_dir / "teams.csv"
    history_path = fpl_dir / "player_history.csv"

    players = pd.read_csv(players_path)
    teams = pd.read_csv(teams_path).rename(columns={"id": "team_id", "name": "team_name"})
    history = pd.read_csv(history_path)

    players = players.rename(columns={"id": "element_id", "team": "team_id"})
    players = players.merge(teams[["team_id", "team_name"]], on="team_id", how="left")

    players["fpl_name_full"] = (
        players.get("first_name", "").fillna("").astype(str)
        + " "
        + players.get("second_name", "").fillna("").astype(str)
    ).str.strip()
    players["fpl_name_web"] = players.get("web_name", "").fillna("").astype(str)
    players["name_key"] = players["fpl_name_full"].map(normalize_text)
    players["name_key_web"] = players["fpl_name_web"].map(normalize_text)
    players["team_key"] = players["team_name"].map(canon_team)

    minutes = history.groupby("element_id", as_index=False)["minutes"].sum().rename(
        columns={"minutes": "minutes_hist"}
    )
    players = players.merge(minutes, on="element_id", how="left")
    if "minutes" in players.columns:
        players["minutes"] = players["minutes"].fillna(players["minutes_hist"])
    else:
        players["minutes"] = players["minutes_hist"]
    players["minutes"] = players["minutes"].fillna(0)

    unresolved = pd.read_csv(unresolved_path)
    if unresolved.empty:
        out_path = out_dir / f"understat_suggestions_{season}.csv"
        pd.DataFrame().to_csv(out_path, index=False)
        return out_path

    rows = []
    for _, up in unresolved.iterrows():
        name_key = normalize_text(up.get("player_name"))
        team_key = canon_team(up.get("team_title"))

        # Candidates: same team or name overlap
        cand = players.copy()
        cand["name_score"] = cand["name_key"].apply(lambda k: _score_name(name_key, k))
        cand["team_match"] = (cand["team_key"] == team_key).astype(int)
        cand["score"] = cand["name_score"] + 2 * cand["team_match"]
        cand = cand.sort_values(["score", "minutes"], ascending=False).head(top_k)

        for _, c in cand.iterrows():
            rows.append({
                "season": season,
                "understat_player_id": up.get("understat_player_id"),
                "understat_name": up.get("player_name"),
                "understat_team": up.get("team_title"),
                "candidate_element_id": c.get("element_id"),
                "candidate_name": c.get("fpl_name_full") or c.get("fpl_name_web"),
                "candidate_team": c.get("team_name"),
                "candidate_minutes": c.get("minutes"),
                "score": c.get("score"),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"understat_suggestions_{season}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def _score_name(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 3.0
    if a in b or b in a:
        return 2.0
    # token overlap + char overlap
    token_score = fuzz.token_set_ratio(a, b) / 100.0
    partial = fuzz.partial_ratio(a, b) / 100.0
    return 0.7 * token_score + 0.3 * partial




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="*", type=int, help="Start years to process.")
    parser.add_argument(
        "--mapping-dir",
        default=str(PROJECT_ROOT / "data" / "mappings"),
        help="Directory containing unresolved mapping files.",
    )
    parser.add_argument(
        "--auto-accept",
        type=float,
        default=None,
        help="Auto-accept top candidate if score >= threshold (e.g., 0.98).",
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
    for season in seasons:
        unresolved_path = mapping_dir / f"understat_unresolved_{season}.csv"
        if not unresolved_path.exists():
            continue
        out_path = build_candidates(int(season), unresolved_path, mapping_dir)
        print(f"Wrote suggestions: {out_path}")

        if args.auto_accept is not None:
            suggestions = pd.read_csv(out_path)
            if suggestions.empty:
                continue
            overrides_path = Path(args.output)
            overrides = load_csv(overrides_path)

            suggestions = suggestions.sort_values(
                ["understat_player_id", "score", "candidate_minutes"],
                ascending=[True, False, False],
            )
            top = suggestions.groupby("understat_player_id").head(1)
            accepted = top[top["score"] >= float(args.auto_accept)].copy()
            if not accepted.empty:
                accepted = accepted.assign(
                    season=season,
                    understat_player_id=accepted["understat_player_id"],
                    element_id=accepted["candidate_element_id"],
                )[["season", "understat_player_id", "element_id"]]

                combined = pd.concat([overrides, accepted], ignore_index=True)
                combined = combined.drop_duplicates(
                    subset=["season", "understat_player_id"], keep="last"
                )
                combined.to_csv(overrides_path, index=False)
                print(
                    f"Auto-accepted {len(accepted)} mappings for season {season} "
                    f"at threshold {args.auto_accept} -> {overrides_path}"
                )


if __name__ == "__main__":
    main()
