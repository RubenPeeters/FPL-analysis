"""CLI entry point for FPL AI Squad Selector."""

from __future__ import annotations

import logging

import click

from fpl.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _validate_chip_override_gw(chip_name: str, forced_gw: int | None, current_gw: int, horizon: int) -> None:
    """Validate that a forced chip GW falls within the optimization horizon."""
    if forced_gw is None:
        return
    max_gw = current_gw + horizon - 1
    if forced_gw < current_gw or forced_gw > max_gw:
        raise click.ClickException(
            f"{chip_name} GW {forced_gw} is outside optimization horizon "
            f"(GW{current_gw}-GW{max_gw})."
        )


def _validate_chip_override_combo(forced_chip_gws: dict[str, int | None]) -> None:
    """Validate that no two chips are forced to the same GW."""
    by_gw: dict[int, list[str]] = {}
    for chip, gw in forced_chip_gws.items():
        if gw is None:
            continue
        by_gw.setdefault(int(gw), []).append(chip)

    conflicts = [(gw, chips) for gw, chips in by_gw.items() if len(chips) > 1]
    if not conflicts:
        return

    parts = [f"GW{gw}: {', '.join(chips)}" for gw, chips in conflicts]
    raise click.ClickException(
        "Multiple chips forced to the same GW: " + "; ".join(parts)
    )


def _forced_chip_entry(gw: int) -> dict[str, object]:
    return {
        "available": True,
        "forced_gw": int(gw),
        "allowed_gws": [int(gw)],
    }


def _apply_chip_overrides(
    existing: dict[str, dict] | None,
    triple_captain_gw: int | None,
    bench_boost_gw: int | None,
    wildcard_gw: int | None,
    free_hit_gw: int | None,
) -> dict[str, dict]:
    """Apply CLI chip overrides on top of loaded squad chip config."""
    chips = {k: dict(v) for k, v in (existing or {}).items()}
    if triple_captain_gw is not None:
        chips["triple_captain"] = _forced_chip_entry(triple_captain_gw)
    if bench_boost_gw is not None:
        chips["bench_boost"] = _forced_chip_entry(bench_boost_gw)
    if wildcard_gw is not None:
        chips["wildcard"] = _forced_chip_entry(wildcard_gw)
    if free_hit_gw is not None:
        chips["free_hit"] = _forced_chip_entry(free_hit_gw)
    return chips


def _validate_transfer_regularization(value: float) -> None:
    """Validate transfer regularization option values."""
    if value < 0:
        raise click.ClickException(
            f"Transfer regularization must be non-negative (got {value})."
        )


@click.group()
def cli():
    """FPL AI Squad Selector — Multi-Period Optimization."""
    pass


@cli.command()
@click.option("--player-details", is_flag=True, help="Also fetch per-player detail data (slow).")
def scrape(player_details: bool):
    """Fetch latest data from the FPL API and save to disk."""
    from fpl.scraper import FPLScraper

    scraper = FPLScraper()
    scraper.save_data()
    click.echo("Base data saved (players, fixtures, teams).")

    if player_details:
        click.echo("Fetching per-player details (this may take a while)...")
        scraper.fetch_all_player_details()
        click.echo("Player details saved.")


@cli.command("scrape-understat")
@click.option("--seasons", multiple=True, type=int, help="Start years to process (e.g., 2020 2021).")
@click.option("--overwrite", is_flag=True, help="Overwrite existing files.")
@click.option("--raw-only", is_flag=True, help="Only save raw league data.")
@click.option("--processed-only", is_flag=True, help="Only save processed match data.")
def scrape_understat(seasons: tuple[int, ...], overwrite: bool, raw_only: bool, processed_only: bool):
    """Fetch Understat data (live) and save to disk."""
    from fpl.understat import UnderstatScraper

    scraper = UnderstatScraper()
    season_list = list(seasons) if seasons else scraper.seasons
    if not season_list:
        raise click.ClickException("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    if not processed_only:
        click.echo("Fetching Understat raw league data...")
        scraper.save_all_seasons(seasons=season_list, overwrite=overwrite)
    if not raw_only:
        click.echo("Fetching Understat match data...")
        for season in season_list:
            scraper.save_player_matches(season, overwrite=overwrite)
            scraper.save_team_matches(season, overwrite=overwrite)
    click.echo("Understat data saved.")


@cli.command()
@click.option("--seasons", multiple=True, type=int, help="Start years to process (e.g., 2020 2021).")
@click.option(
    "--predictor",
    "predictors",
    multiple=True,
    type=click.Choice(["heuristic", "lgbm", "openfpl"]),
    default=("heuristic", "lgbm"),
    show_default=True,
    help="Predictors to evaluate.",
)
@click.option("--start-gw", type=int, default=None, help="First gameweek to evaluate.")
@click.option("--end-gw", type=int, default=None, help="Last gameweek to evaluate.")
@click.option("--top-n", type=int, default=11, help="Top-N players for points metric.")
@click.option("--output-dir", default=None, help="Output directory for backtest results.")
@click.argument("extra_seasons", nargs=-1, type=int)
def backtest(
    seasons: tuple[int, ...],
    predictors: tuple[str, ...],
    start_gw: int | None,
    end_gw: int | None,
    top_n: int,
    output_dir: str | None,
    extra_seasons: tuple[int, ...],
):
    """Run historical backtests for one or more predictors."""
    from fpl.backtest import run_backtest

    cfg = load_config()
    season_list = list(seasons) + list(extra_seasons)
    if not season_list:
        season_list = cfg.get("understat", {}).get("seasons", [])
    if season_list:
        seen = set()
        season_list = [s for s in season_list if not (s in seen or seen.add(s))]
    if not season_list:
        raise click.ClickException("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    click.echo("Running backtest...")
    outputs = run_backtest(
        seasons=season_list,
        predictors=list(predictors),
        start_gw=start_gw,
        end_gw=end_gw,
        top_n=top_n,
        output_dir=output_dir,
        config=cfg,
    )

    click.echo(f"Backtest results saved to: {outputs.output_dir}")
    click.echo("\nSummary:")
    click.echo(outputs.summary.to_string(index=False))


@cli.command("strategy-backtest")
@click.option("--seasons", multiple=True, type=int, help="Start years to process (e.g., 2024 2025).")
@click.option(
    "--predictor",
    "predictors",
    multiple=True,
    type=click.Choice(["heuristic", "lgbm", "openfpl"]),
    default=("heuristic", "lgbm", "openfpl"),
    show_default=True,
    help="Predictors to evaluate.",
)
@click.option(
    "--horizon",
    "horizons",
    multiple=True,
    type=int,
    default=(1, 3, 5),
    show_default=True,
    help="Lookahead horizons to compare in weekly strategy simulation.",
)
@click.option(
    "--transfer-regularization",
    "transfer_regularizations",
    multiple=True,
    type=float,
    help="Optional per-transfer penalties to compare (can be repeated).",
)
@click.option("--start-gw", type=int, default=None, help="First gameweek to simulate (default: first GW in season).")
@click.option("--end-gw", type=int, default=None, help="Last gameweek to simulate.")
@click.option("--output-dir", default=None, help="Output directory for strategy backtest results.")
@click.option(
    "--starting-squad",
    default=None,
    help="Fixed starting squad: path to squad YAML/JSON file, or comma-separated player IDs.",
)
@click.argument("extra_seasons", nargs=-1, type=int)
def strategy_backtest(
    seasons: tuple[int, ...],
    predictors: tuple[str, ...],
    horizons: tuple[int, ...],
    transfer_regularizations: tuple[float, ...],
    start_gw: int | None,
    end_gw: int | None,
    output_dir: str | None,
    starting_squad: str | None,
    extra_seasons: tuple[int, ...],
):
    """Simulate season strategy: build GW1 squad, then re-solve weekly."""
    from fpl.backtest import run_strategy_backtest

    cfg = load_config()
    season_list = list(seasons) + list(extra_seasons)
    if not season_list:
        season_list = cfg.get("understat", {}).get("seasons", [])
    if season_list:
        seen = set()
        season_list = [s for s in season_list if not (s in seen or seen.add(s))]
    if not season_list:
        raise click.ClickException("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    # Parse starting squad if provided
    parsed_squad: list[int] | None = None
    if starting_squad is not None:
        from pathlib import Path as _Path
        squad_path = _Path(starting_squad)
        if squad_path.is_file():
            if squad_path.suffix in (".yaml", ".yml"):
                import yaml
                with open(squad_path) as f:
                    squad_data = yaml.safe_load(f)
                parsed_squad = [int(p["element_id"]) for p in squad_data["players"]]
            else:
                import json
                with open(squad_path) as f:
                    parsed_squad = [int(pid) for pid in json.load(f)]
        else:
            parsed_squad = [int(pid.strip()) for pid in starting_squad.split(",")]
        click.echo(f"Using fixed starting squad: {len(parsed_squad)} players")

    click.echo("Running strategy backtest...")
    outputs = run_strategy_backtest(
        seasons=season_list,
        predictors=list(predictors),
        horizons=list(horizons),
        transfer_regularizations=list(transfer_regularizations) if transfer_regularizations else None,
        start_gw=start_gw,
        end_gw=end_gw,
        output_dir=output_dir,
        config=cfg,
        starting_squad=parsed_squad,
    )

    click.echo(f"Strategy backtest results saved to: {outputs.output_dir}")
    click.echo("\nSummary:")
    click.echo(outputs.summary.to_string(index=False))


@cli.command("compare-report")
@click.option("--seasons", multiple=True, type=int, help="Start years to process (e.g., 2024 2025).")
@click.option(
    "--predictor",
    "predictors",
    multiple=True,
    type=click.Choice(["heuristic", "lgbm", "openfpl"]),
    default=("heuristic", "lgbm", "openfpl"),
    show_default=True,
    help="Predictors to evaluate.",
)
@click.option(
    "--horizon",
    "horizons",
    multiple=True,
    type=int,
    default=(1, 3, 5),
    show_default=True,
    help="Strategy horizons to compare.",
)
@click.option(
    "--transfer-regularization",
    "transfer_regularizations",
    multiple=True,
    type=float,
    help="Optional per-transfer penalties to compare in strategy layer.",
)
@click.option("--start-gw", type=int, default=None, help="First gameweek to evaluate.")
@click.option("--end-gw", type=int, default=None, help="Last gameweek to evaluate.")
@click.option("--top-n", type=int, default=11, help="Top-N players for point-forecast metric.")
@click.option("--output-dir", default=None, help="Output directory for combined report.")
@click.argument("extra_seasons", nargs=-1, type=int)
def compare_report(
    seasons: tuple[int, ...],
    predictors: tuple[str, ...],
    horizons: tuple[int, ...],
    transfer_regularizations: tuple[float, ...],
    start_gw: int | None,
    end_gw: int | None,
    top_n: int,
    output_dir: str | None,
    extra_seasons: tuple[int, ...],
):
    """Run point backtest + strategy backtest and write one combined report."""
    from fpl.backtest import run_comparison_report

    cfg = load_config()
    season_list = list(seasons) + list(extra_seasons)
    if not season_list:
        season_list = cfg.get("understat", {}).get("seasons", [])
    if season_list:
        seen = set()
        season_list = [s for s in season_list if not (s in seen or seen.add(s))]
    if not season_list:
        raise click.ClickException("No seasons provided. Use --seasons or set understat.seasons in config.yaml.")

    click.echo("Running combined comparison report...")
    outputs = run_comparison_report(
        seasons=season_list,
        predictors=list(predictors),
        horizons=list(horizons),
        transfer_regularizations=list(transfer_regularizations) if transfer_regularizations else None,
        start_gw=start_gw,
        end_gw=end_gw,
        top_n=top_n,
        output_dir=output_dir,
        config=cfg,
    )

    click.echo(f"Comparison report saved to: {outputs.output_dir}")
    click.echo(f"Point backtest artifacts: {outputs.backtest_output_dir}")
    click.echo(f"Strategy backtest artifacts: {outputs.strategy_output_dir}")
    click.echo("\nCombined Summary:")
    click.echo(outputs.comparison.to_string(index=False))


@cli.command()
def status():
    """Show current squad, bank balance, and free transfers."""
    from fpl.auth import load_squad
    from fpl.scraper import FPLScraper

    scraper = FPLScraper()
    players_df = scraper.get_players_df()
    user_state = load_squad(players_df=players_df)
    name_map = players_df.set_index("element_id")["web_name"].to_dict()
    pos_map = players_df.set_index("element_id")["position"].to_dict()
    cost_map = players_df.set_index("element_id")["cost"].to_dict()

    click.echo(f"\nBank: £{user_state.bank_m:.1f}m")
    click.echo(f"Free Transfers: {user_state.ft_balance}\n")
    click.echo(f"{'Player':<20} {'Pos':<5} {'Price':<8} {'Purchase':<10} {'Sell':<8}")
    click.echo("-" * 55)

    for p in user_state.squad:
        pid = p["element_id"]
        name = name_map.get(pid, f"#{pid}")
        pos = pos_map.get(pid, "?")
        cost = cost_map.get(pid, 0)
        pp = p["purchase_price"] / 10
        sp = p["selling_price"] / 10
        click.echo(f"{name:<20} {pos:<5} £{cost:<7.1f} £{pp:<9.1f} £{sp:<7.1f}")


@cli.command()
@click.option("--horizon", default=None, type=int, help="Gameweeks to look ahead (default: from config).")
@click.option("--decay", default=None, type=float, help="Discount factor (default: from config).")
@click.option("--dry-run", is_flag=True, help="Show plan without executing.")
@click.option("--offline", is_flag=True, help="Use saved data from disk instead of fetching from API.")
@click.option("--gw", default=None, type=int, help="Override current gameweek (auto-detected if omitted).")
@click.option("--predictor", "predictor_choice", type=click.Choice(["heuristic", "lgbm", "openfpl"]),
              default="lgbm", help="Prediction method (default: lgbm, falls back to heuristic).")
@click.option("--triple-captain-gw", type=int, default=None,
              help="Force Triple Captain chip in this GW (overrides squad.yaml chips).")
@click.option("--bench-boost-gw", type=int, default=None,
              help="Force Bench Boost chip in this GW (overrides squad.yaml chips).")
@click.option("--wildcard-gw", type=int, default=None,
              help="Force Wildcard chip in this GW (overrides squad.yaml chips).")
@click.option("--free-hit-gw", type=int, default=None,
              help="Force Free Hit chip in this GW (overrides squad.yaml chips).")
@click.option("--transfer-regularization", type=float, default=None,
              help="Extra per-transfer penalty to discourage churn (default from config).")
def optimize(horizon: int | None, decay: float | None, dry_run: bool, offline: bool, gw: int | None,
             predictor_choice: str, triple_captain_gw: int | None, bench_boost_gw: int | None,
             wildcard_gw: int | None, free_hit_gw: int | None, transfer_regularization: float | None):
    """Run the MPO solver and output a transfer plan."""
    import json
    import pandas as pd
    from pathlib import Path

    from fpl.auth import load_squad
    from fpl.scraper import FPLScraper
    from fpl.solver import MPOSolver, format_plan
    from fpl.xp import HeuristicPredictor, LGBMPredictor, OpenFPLPredictor
    from fpl.config import PROJECT_ROOT

    cfg = load_config()
    opt_cfg = cfg["optimizer"]
    squad_cfg = cfg["squad"]
    pred_cfg = cfg.get("predictor", {})

    h = horizon or opt_cfg["horizon"]
    d = decay or opt_cfg["decay"]
    tr = float(opt_cfg.get("transfer_regularization", 0.0)) if transfer_regularization is None else transfer_regularization
    _validate_transfer_regularization(tr)

    scraper = FPLScraper(cfg)

    # In offline mode, never fetch missing player history from network.
    def _offline_player_history(player_id: int) -> pd.DataFrame:
        cache_path = scraper.data_dir / "player_details" / f"{player_id}.json"
        if not cache_path.exists():
            return pd.DataFrame()
        with open(cache_path) as f:
            data = json.load(f)
        if "history" in data and data["history"]:
            return pd.DataFrame(data["history"])
        return pd.DataFrame()

    history_fn = _offline_player_history if offline else scraper.get_player_history

    if offline:
        click.echo("Loading saved data from disk...")
        players_df = pd.read_csv(scraper.data_dir / "players.csv")
        fixtures_df = pd.read_csv(scraper.data_dir / "fixtures.csv")
    else:
        click.echo("Fetching latest FPL data...")
        players_df = scraper.get_players_df()
        fixtures_df = scraper.fetch_fixtures()

    # Determine current gameweek
    if gw is not None:
        current_gw = gw
    elif offline:
        unfinished = fixtures_df[fixtures_df["finished"] == False]  # noqa: E712
        if not unfinished.empty:
            current_gw = int(unfinished["event"].dropna().min())
        else:
            current_gw = 1
    else:
        bootstrap = scraper.fetch_bootstrap()
        events = bootstrap["events"]
        current_gw = next(
            (e["id"] for e in events if e["is_current"] or e["is_next"]),
            1,
        )
    click.echo(f"Current gameweek: {current_gw}")
    forced_chip_gws = {
        "triple_captain": triple_captain_gw,
        "bench_boost": bench_boost_gw,
        "wildcard": wildcard_gw,
        "free_hit": free_hit_gw,
    }
    _validate_chip_override_combo(forced_chip_gws)
    _validate_chip_override_gw("Triple Captain", triple_captain_gw, current_gw, h)
    _validate_chip_override_gw("Bench Boost", bench_boost_gw, current_gw, h)
    _validate_chip_override_gw("Wildcard", wildcard_gw, current_gw, h)
    _validate_chip_override_gw("Free Hit", free_hit_gw, current_gw, h)

    # Load user squad from squad.yaml
    click.echo("Loading squad from squad.yaml...")
    user_state = load_squad(players_df=players_df)
    if any(gw is not None for gw in forced_chip_gws.values()):
        user_state.chips = _apply_chip_overrides(
            user_state.chips,
            triple_captain_gw=triple_captain_gw,
            bench_boost_gw=bench_boost_gw,
            wildcard_gw=wildcard_gw,
            free_hit_gw=free_hit_gw,
        )
        chips_msg = []
        if triple_captain_gw is not None:
            chips_msg.append(f"Triple Captain=GW{triple_captain_gw}")
        if bench_boost_gw is not None:
            chips_msg.append(f"Bench Boost=GW{bench_boost_gw}")
        if wildcard_gw is not None:
            chips_msg.append(f"Wildcard=GW{wildcard_gw}")
        if free_hit_gw is not None:
            chips_msg.append(f"Free Hit=GW{free_hit_gw}")
        click.echo(f"Chip overrides: {', '.join(chips_msg)}")
    click.echo(f"Squad: {len(user_state.squad)} players, Bank: £{user_state.bank_m:.1f}m, FT: {user_state.ft_balance}")

    # Generate xP predictions
    click.echo("Generating xP predictions...")
    predictor = None
    if predictor_choice == "lgbm":
        model_path = pred_cfg.get("lgbm_model_path", "data/models/lgbm_xp.txt")
        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = PROJECT_ROOT / model_file

        if not model_file.exists():
            click.echo(f"LightGBM model not found at {model_file}. Falling back to heuristic.")
            predictor = HeuristicPredictor(player_history_fn=history_fn)
        else:
            try:
                predictor = LGBMPredictor(model_file, player_history_fn=history_fn)
            except ImportError as exc:
                click.echo(f"{exc} Falling back to heuristic.")
                predictor = HeuristicPredictor(player_history_fn=history_fn)
    elif predictor_choice == "openfpl":
        model_dir = pred_cfg.get("openfpl_model_dir", "data/models/openfpl")
        model_path = Path(model_dir)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        if not model_path.exists():
            click.echo(f"OpenFPL model directory not found at {model_path}. Falling back to heuristic.")
            predictor = HeuristicPredictor(player_history_fn=history_fn)
        else:
            try:
                predictor = OpenFPLPredictor(model_path, player_history_fn=history_fn)
            except ImportError as exc:
                click.echo(f"{exc} Falling back to heuristic.")
                predictor = HeuristicPredictor(player_history_fn=history_fn)
    else:
        predictor = HeuristicPredictor(player_history_fn=history_fn)

    xp_df = predictor.predict(players_df, fixtures_df, current_gw, h)

    # Run solver
    click.echo(f"Running optimizer (horizon={h}, decay={d}, transfer_regularization={tr})...")
    solver = MPOSolver(
        horizon=h,
        decay=d,
        transfer_cost=opt_cfg["transfer_cost"],
        transfer_regularization=tr,
        max_free_transfers=opt_cfg["max_free_transfers"],
        composition=squad_cfg["composition"],
        max_per_team=squad_cfg["max_per_team"],
    )
    plan = solver.solve(players_df, xp_df, user_state, current_gw)

    def _format_starting_xi(plan, players_df, xp_df) -> str:
        name_map = players_df.set_index("element_id")["web_name"].to_dict()
        pos_map = players_df.set_index("element_id")["position"].to_dict()
        xp_lookup = {
            (int(r["element_id"]), int(r["event_id"])): float(r["xp"])
            for _, r in xp_df.iterrows()
        }

        lines = []
        for week in plan:
            gw = week["gameweek"]
            xi = week["starting_xi"]
            captain = week.get("captain")
            vc = week.get("vice_captain")

            rows = []
            for pid in xi:
                xp = xp_lookup.get((pid, gw), 0.0)
                tag = "C" if pid == captain else ("V" if pid == vc else "")
                rows.append((pid, xp, tag))

            rows.sort(key=lambda x: x[1], reverse=True)
            xi_xp = sum(x for _, x, _ in rows)
            cap_xp = xp_lookup.get((captain, gw), 0.0) if captain is not None else 0.0

            lines.append(f"GW{gw} — Starting XI (xP total: {xi_xp:.1f}, captain bonus: {cap_xp:.1f})")
            lines.append(f"{'Player':<20} {'Pos':<4} {'xP':<5} {'Tag':<3}")
            lines.append("-" * 36)
            for pid, xp, tag in rows:
                name = name_map.get(pid, f"#{pid}")
                pos = pos_map.get(pid, "?")
                lines.append(f"{name:<20} {pos:<4} {xp:<5.1f} {tag:<3}")
            lines.append("")

        return "\n".join(lines).rstrip()

    # Output
    click.echo("\n" + "=" * 50)
    click.echo("TRANSFER PLAN")
    click.echo("=" * 50)
    click.echo(format_plan(plan, players_df))
    click.echo("=" * 50)
    click.echo("\n" + "=" * 50)
    click.echo("STARTING XI VISUALIZATION")
    click.echo("=" * 50)
    click.echo(_format_starting_xi(plan, players_df, xp_df))
    click.echo("=" * 50)

    if dry_run:
        click.echo("\n(Dry run — no changes made)")


@cli.command("paper-fidelity")
@click.option("--model-dir", default=None, help="OpenFPL model directory (default: data/models/openfpl).")
def paper_fidelity(model_dir: str | None):
    """Check loaded OpenFPL model bundles against paper expectations."""
    import json
    from pathlib import Path
    from fpl.config import PROJECT_ROOT

    model_path = Path(model_dir) if model_dir else PROJECT_ROOT / "data" / "models" / "openfpl"
    if not model_path.exists():
        raise click.ClickException(f"Model directory not found: {model_path}")

    # Paper defaults
    PAPER_N_SEARCH = 100
    PAPER_K_BEST = 10
    PAPER_N_SPLITS = 5
    PAPER_N_MODELS = PAPER_K_BEST * PAPER_N_SPLITS  # 50

    json_files = sorted(model_path.glob("*.json"))
    if not json_files:
        raise click.ClickException(f"No model metadata files found in {model_path}")

    click.echo(f"Checking {len(json_files)} model bundles in {model_path}\n")
    click.echo(f"{'Position':<10} {'n_models':<10} {'n_feat':<8} {'RF':<5} {'XGB':<5} {'n_search':<10} {'k_best':<8} {'Status'}")
    click.echo("-" * 70)

    all_pass = True
    for jf in json_files:
        meta = json.loads(jf.read_text())
        pos = jf.stem
        n_models = meta.get("n_models", "?")
        n_feat = meta.get("n_features", len(meta.get("feature_cols", [])))
        rf = meta.get("rf_count", "?")
        xgb = meta.get("xgb_count", "?")
        n_search = meta.get("n_search", "?")
        k_best = meta.get("k_best", "?")

        issues = []
        if isinstance(n_models, int) and n_models != PAPER_N_MODELS:
            issues.append(f"n_models={n_models} (expected {PAPER_N_MODELS})")
        if isinstance(n_search, int) and n_search < PAPER_N_SEARCH:
            issues.append(f"n_search={n_search} (paper: {PAPER_N_SEARCH})")
        if isinstance(rf, int) and rf == 0:
            issues.append("no RF models")
        if isinstance(xgb, int) and xgb == 0:
            issues.append("no XGB models")

        status = "PASS" if not issues else "WARN: " + "; ".join(issues)
        if issues:
            all_pass = False
        click.echo(f"{pos:<10} {str(n_models):<10} {str(n_feat):<8} {str(rf):<5} {str(xgb):<5} {str(n_search):<10} {str(k_best):<8} {status}")

    click.echo()
    if all_pass:
        click.echo("All bundles match paper expectations.")
    else:
        click.echo("Some bundles deviate from paper defaults. Retrain with --n-search 100 --k-best 10 --n-splits 5.")


if __name__ == "__main__":
    cli()
