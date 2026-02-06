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
def optimize(horizon: int | None, decay: float | None, dry_run: bool):
    """Run the MPO solver and output a transfer plan."""
    from fpl.auth import load_squad
    from fpl.scraper import FPLScraper
    from fpl.solver import MPOSolver, format_plan
    from fpl.xp import HeuristicPredictor

    cfg = load_config()
    opt_cfg = cfg["optimizer"]
    squad_cfg = cfg["squad"]

    h = horizon or opt_cfg["horizon"]
    d = decay or opt_cfg["decay"]

    # Fetch data
    click.echo("Fetching latest FPL data...")
    scraper = FPLScraper(cfg)
    players_df = scraper.get_players_df()
    fixtures_df = scraper.fetch_fixtures()

    # Determine current gameweek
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
    predictor = HeuristicPredictor(player_history_fn=scraper.get_player_history)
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

    # Output
    click.echo("\n" + "=" * 50)
    click.echo("TRANSFER PLAN")
    click.echo("=" * 50)
    click.echo(format_plan(plan, players_df))
    click.echo("=" * 50)

    if dry_run:
        click.echo("\n(Dry run — no changes made)")


if __name__ == "__main__":
    cli()
