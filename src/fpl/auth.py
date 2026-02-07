"""Load user squad state from squad.yaml config file."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from fpl.config import PROJECT_ROOT
from fpl.models import UserState

logger = logging.getLogger(__name__)

SQUAD_FILE = PROJECT_ROOT / "squad.yaml"
SUPPORTED_CHIPS = {"triple_captain", "bench_boost", "wildcard", "free_hit"}


def _normalize_chip_config(raw_chips: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Normalize chip config into solver-friendly structure.

    Accepted value shapes per chip:
    - bool: availability (solver picks GW)
    - int: forced GW
    - list[int]: allowed GWs
    - dict: {available, gw, allowed_gws}
    """
    normalized: dict[str, dict[str, Any]] = {}
    if not raw_chips:
        return normalized

    for chip, spec in raw_chips.items():
        if chip not in SUPPORTED_CHIPS:
            logger.warning("Ignoring unsupported chip '%s' in squad.yaml", chip)
            continue

        cfg: dict[str, Any] = {"available": False}

        if isinstance(spec, bool):
            cfg["available"] = spec
        elif isinstance(spec, int):
            cfg["available"] = True
            cfg["forced_gw"] = int(spec)
        elif isinstance(spec, list):
            allowed = [int(gw) for gw in spec]
            cfg["available"] = len(allowed) > 0
            cfg["allowed_gws"] = sorted(set(allowed))
        elif isinstance(spec, dict):
            cfg["available"] = bool(spec.get("available", False))
            forced = spec.get("gw")
            if forced is not None:
                cfg["forced_gw"] = int(forced)
                cfg["available"] = True
            allowed_raw = spec.get("allowed_gws")
            if allowed_raw is not None:
                allowed = [int(gw) for gw in allowed_raw]
                cfg["allowed_gws"] = sorted(set(allowed))
                cfg["available"] = cfg["available"] or len(cfg["allowed_gws"]) > 0
        else:
            raise ValueError(
                f"Invalid chip config for '{chip}': expected bool/int/list/dict, got {type(spec).__name__}"
            )

        if "forced_gw" in cfg and "allowed_gws" in cfg and cfg["forced_gw"] not in cfg["allowed_gws"]:
            cfg["allowed_gws"] = sorted(set([*cfg["allowed_gws"], cfg["forced_gw"]]))

        normalized[chip] = cfg

    return normalized


def load_squad(squad_path: Path | None = None, players_df=None) -> UserState:
    """Load user squad from a YAML file.

    purchase_price is optional — if omitted, the player's current price from
    the API is used (assumes zero profit on sale, which is conservative).

    Expected format in squad.yaml:
        bank: 15          # £0.1m units (e.g., 15 = £1.5m)
        ft_balance: 2     # Free transfers available
        chips:            # optional (supported: triple_captain, bench_boost, wildcard, free_hit)
          triple_captain: true        # available, solver chooses GW in horizon
          bench_boost: 30             # force chip in GW30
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
    chips = _normalize_chip_config(data.get("chips"))

    logger.info(
        "Loaded squad: %d players, bank=%d, ft=%d, chips=%s",
        len(squad),
        bank,
        ft_balance,
        chips,
    )
    return UserState(squad=squad, bank=bank, ft_balance=ft_balance, chips=chips)
