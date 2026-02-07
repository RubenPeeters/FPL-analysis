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
@click.option("--start-gw", type=int, default=None, help="First gameweek to simulate (default: first GW in season).")
@click.option("--end-gw", type=int, default=None, help="Last gameweek to simulate.")
@click.option("--output-dir", default=None, help="Output directory for strategy backtest results.")
@click.argument("extra_seasons", nargs=-1, type=int)
def strategy_backtest(
    seasons: tuple[int, ...],
    predictors: tuple[str, ...],
    horizons: tuple[int, ...],
    start_gw: int | None,
    end_gw: int | None,
    output_dir: str | None,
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

    click.echo("Running strategy backtest...")
    outputs = run_strategy_backtest(
        seasons=season_list,
        predictors=list(predictors),
        horizons=list(horizons),
        start_gw=start_gw,
        end_gw=end_gw,
        output_dir=output_dir,
        config=cfg,
    )

    click.echo(f"Strategy backtest results saved to: {outputs.output_dir}")
    click.echo("\nSummary:")
    click.echo(outputs.summary.to_string(index=False))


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
def optimize(horizon: int | None, decay: float | None, dry_run: bool, offline: bool, gw: int | None,
             predictor_choice: str):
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

    # Load user squad from squad.yaml
    click.echo("Loading squad from squad.yaml...")
    user_state = load_squad(players_df=players_df)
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
    click.echo(f"Running optimizer (horizon={h}, decay={d})...")
    solver = MPOSolver(
        horizon=h,
        decay=d,
        transfer_cost=opt_cfg["transfer_cost"],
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


if __name__ == "__main__":
    cli()
