#!/usr/bin/env python3
"""Build Understat -> FPL player mapping for each season."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from fpl.config import PROJECT_ROOT, load_config
from fpl.features import normalize_text, normalize_text_light


TEAM_ALIAS = {
    "tottenhamhotspur": "tottenham",
    "spurs": "tottenham",
    "wolverhampton": "wolverhamptonwanderers",
    "wolves": "wolverhamptonwanderers",
    "manchestercity": "manchestercity",
    "mancity": "manchestercity",
    "manchesterutd": "manchesterunited",
    "manchesterunited": "manchesterunited",
    "manutd": "manchesterunited",
    "newcastle": "newcastleunited",
    "newcastleunited": "newcastleunited",
    "sheffieldutd": "sheffieldunited",
    "sheffieldunited": "sheffieldunited",
    "nottinghamforest": "nottinghamforest",
    "nottmforest": "nottinghamforest",
    "westbrom": "westbromwichalbion",
    "westbromwich": "westbromwichalbion",
    "westbromwichalbion": "westbromwichalbion",
}


def canon_team(name: str | None) -> str:
    key = normalize_text(name)
    return TEAM_ALIAS.get(key, key)


def season_folder(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def build_mapping_for_season(season: int, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fpl_dir = PROJECT_ROOT / "data" / "fpl_historical" / str(season)
    under_dir = PROJECT_ROOT / "data" / "understat" / "processed" / str(season)

    players_path = fpl_dir / "players.csv"
    teams_path = fpl_dir / "teams.csv"
    history_path = fpl_dir / "player_history.csv"
    under_path = under_dir / "player_matches.csv"

    if not (players_path.exists() and teams_path.exists() and history_path.exists() and under_path.exists()):
        raise FileNotFoundError(
            f"Missing required files for season {season}. Ensure FPL history and Understat player_matches exist."
        )

    players = pd.read_csv(players_path)
    teams = pd.read_csv(teams_path)
    history = pd.read_csv(history_path)
    under = pd.read_csv(under_path)

    # Build FPL player table with names and team names
    teams = teams.rename(columns={"id": "team_id", "name": "team_name"})
    players = players.rename(columns={"id": "element_id", "team": "team_id"})
    players = players.merge(teams[["team_id", "team_name"]], on="team_id", how="left")

    players["fpl_name_full"] = (
        players.get("first_name", "").fillna("").astype(str)
        + " "
        + players.get("second_name", "").fillna("").astype(str)
    ).str.strip()
    players["fpl_name_web"] = players.get("web_name", "").fillna("").astype(str)
    players["name_key_full"] = players["fpl_name_full"].map(normalize_text)
    players["name_key_web"] = players["fpl_name_web"].map(normalize_text)
    players["name_light_full"] = players["fpl_name_full"].map(normalize_text_light)
    players["name_light_web"] = players["fpl_name_web"].map(normalize_text_light)
    players["team_key"] = players["team_name"].map(canon_team)

    # Minutes by element_id for tie-breaker
    history = history.rename(columns={"element_id": "element_id"})
    minutes = history.groupby("element_id", as_index=False)["minutes"].sum().rename(
        columns={"minutes": "minutes_hist"}
    )
    players = players.merge(minutes, on="element_id", how="left")
    if "minutes" in players.columns:
        players["minutes"] = players["minutes"].fillna(players["minutes_hist"])
    else:
        players["minutes"] = players["minutes_hist"]
    players["minutes"] = players["minutes"].fillna(0)

    # Understat players unique list
    under_players = (
        under[["understat_player_id", "player_name", "team_title"]]
        .drop_duplicates()
        .copy()
    )
    under_players["name_key"] = under_players["player_name"].map(normalize_text)
    under_players["name_light"] = under_players["player_name"].map(normalize_text_light)
    under_players["team_key"] = under_players["team_title"].map(canon_team)

    overrides_path = out_dir / "understat_overrides.csv"
    overrides = pd.read_csv(overrides_path) if overrides_path.exists() else pd.DataFrame()
    overrides_exact = {}
    if not overrides.empty:
        for _, row in overrides.iterrows():
            usp = str(row.get("understat_player_id"))
            oseason = row.get("season")
            eid = row.get("element_id")
            if pd.notna(oseason) and pd.notna(eid):
                overrides_exact[(int(oseason), usp)] = int(eid)

    mapping_rows = []
    unresolved_rows = []

    for _, up in under_players.iterrows():
        name_key = up["name_key"]
        team_key = up["team_key"]

        # 1) Override exact season
        override_eid = overrides_exact.get((season, str(up["understat_player_id"])))
        if override_eid is not None:
            chosen = players.loc[players["element_id"] == override_eid].iloc[0]
            mapping_rows.append({
                "season": season,
                "understat_player_id": str(up["understat_player_id"]),
                "understat_name": up["player_name"],
                "understat_team": up["team_title"],
                "element_id": int(chosen["element_id"]),
                "fpl_name": chosen["fpl_name_full"] or chosen["fpl_name_web"],
                "fpl_team": chosen["team_name"],
                "minutes": float(chosen["minutes"]),
                "method": "override_exact",
                "candidates": 1,
            })
            continue

        # Prefer match on team + name
        cand = players[
            (players["team_key"] == team_key)
            & ((players["name_key_full"] == name_key) | (players["name_key_web"] == name_key))
        ]
        method = "name_team"

        if cand.empty:
            # fallback: name only
            cand = players[
                (players["name_key_full"] == name_key) | (players["name_key_web"] == name_key)
            ]
            method = "name_only"

        if cand.empty:
            # 3) Fuzzy match within team (lower threshold — team already matches)
            name_light = up["name_light"]
            cand_team = players[players["team_key"] == team_key].copy()
            chosen = _fuzzy_pick(cand_team, name_light, scope="team", threshold=0.85)
            if chosen is None and len(name_light.split()) >= 2:
                # 4) Fuzzy match global (require multi-word names to avoid false positives)
                chosen = _fuzzy_pick(players, name_light, scope="global", threshold=0.92)
            if chosen is None:
                unresolved_rows.append(up)
                continue
            mapping_rows.append({
                "season": season,
                "understat_player_id": str(up["understat_player_id"]),
                "understat_name": up["player_name"],
                "understat_team": up["team_title"],
                "element_id": int(chosen["element_id"]),
                "fpl_name": chosen["fpl_name_full"] or chosen["fpl_name_web"],
                "fpl_team": chosen["team_name"],
                "minutes": float(chosen["minutes"]),
                "method": f"fuzzy_{chosen['_fuzzy_scope']}",
                "candidates": int(chosen["_fuzzy_candidates"]),
            })
            continue

        # If multiple, choose by max minutes
        cand = cand.sort_values("minutes", ascending=False)
        chosen = cand.iloc[0]
        mapping_rows.append({
            "season": season,
            "understat_player_id": str(up["understat_player_id"]),
            "understat_name": up["player_name"],
            "understat_team": up["team_title"],
            "element_id": int(chosen["element_id"]),
            "fpl_name": chosen["fpl_name_full"] or chosen["fpl_name_web"],
            "fpl_team": chosen["team_name"],
            "minutes": float(chosen["minutes"]),
            "method": method,
            "candidates": int(len(cand)),
        })

    mapping_df = pd.DataFrame(mapping_rows)
    unresolved_df = pd.DataFrame(unresolved_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_df.to_csv(out_dir / f"understat_fpl_players_{season}.csv", index=False)
    unresolved_df.to_csv(out_dir / f"understat_unresolved_{season}.csv", index=False)

    return mapping_df, unresolved_df


def _fuzzy_pick(players: pd.DataFrame, name_light: str, scope: str, threshold: float = 0.92):
    """Find best fuzzy match using lightly-normalized names (with spaces)."""
    if players.empty or not name_light:
        return None

    def best_score(row) -> float:
        names = [row.get("name_light_full", ""), row.get("name_light_web", "")]
        scores = [fuzz.token_set_ratio(name_light, n) for n in names if n]
        return max(scores) / 100.0 if scores else 0.0

    cand = players.copy()
    cand["fuzzy_score"] = cand.apply(best_score, axis=1)
    cand = cand.sort_values(["fuzzy_score", "minutes"], ascending=False)
    top = cand.iloc[0]
    if top["fuzzy_score"] < threshold:
        return None
    top = top.copy()
    top["_fuzzy_candidates"] = int((cand["fuzzy_score"] >= threshold).sum())
    top["_fuzzy_scope"] = scope
    return top


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="*", type=int, help="Start years to process.")
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "data" / "mappings"),
        help="Output directory for mapping files.",
    )
    args = parser.parse_args()

    cfg = load_config()
    seasons = args.seasons or cfg.get("understat", {}).get("seasons", [])
    if not seasons:
        raise SystemExit("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    out_dir = Path(args.out_dir)
    all_maps = []
    for season in seasons:
        mapping_df, _ = build_mapping_for_season(int(season), out_dir)
        all_maps.append(mapping_df)

    combined = pd.concat(all_maps, ignore_index=True)
    combined.to_csv(out_dir / "understat_fpl_players.csv", index=False)


if __name__ == "__main__":
    main()
