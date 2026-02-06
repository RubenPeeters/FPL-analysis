"""Load user squad state from squad.yaml config file."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from fpl.config import PROJECT_ROOT
from fpl.models import UserState

logger = logging.getLogger(__name__)

SQUAD_FILE = PROJECT_ROOT / "squad.yaml"


def load_squad(squad_path: Path | None = None, players_df=None) -> UserState:
    """Load user squad from a YAML file.

    purchase_price is optional — if omitted, the player's current price from
    the API is used (assumes zero profit on sale, which is conservative).

    Expected format in squad.yaml:
        bank: 15          # £0.1m units (e.g., 15 = £1.5m)
        ft_balance: 2     # Free transfers available
        players:
          - element_id: 328
            purchase_price: 130  # optional, £0.1m units
          - element_id: 401     # purchase_price omitted = use current price
          ...
    """
    path = squad_path or SQUAD_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No squad file found at {path}. "
            "Create squad.yaml with your current squad. See squad.yaml.example."
        )

    with open(path) as f:
        data = yaml.safe_load(f)

    if not data or "players" not in data:
        raise ValueError("squad.yaml must contain a 'players' list.")

    # Build current price lookup from scraped data if available
    current_prices = {}
    if players_df is not None:
        current_prices = players_df.set_index("element_id")["now_cost"].to_dict()

    squad = []
    for p in data["players"]:
        element_id = p["element_id"]
        # Use purchase_price if provided, otherwise fall back to current price
        current_price = current_prices.get(element_id, 0)
        purchase_price = p.get("purchase_price", current_price)
        selling_price = p.get("selling_price", purchase_price)
        squad.append({
            "element_id": element_id,
            "purchase_price": purchase_price,
            "selling_price": selling_price,
        })

    bank = data.get("bank", 0)
    ft_balance = data.get("ft_balance", 1)

    logger.info("Loaded squad: %d players, bank=%d, ft=%d", len(squad), bank, ft_balance)
    return UserState(squad=squad, bank=bank, ft_balance=ft_balance)
