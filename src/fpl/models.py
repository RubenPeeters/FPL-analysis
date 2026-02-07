"""Data models for FPL entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


POSITION_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


@dataclass
class Player:
    """Static player data (per season)."""

    element_id: int
    code: int
    web_name: str
    element_type: int  # 1=GKP, 2=DEF, 3=MID, 4=FWD
    team_code: int

    @property
    def position(self) -> str:
        return POSITION_MAP[self.element_type]


@dataclass
class Performance:
    """Dynamic per-gameweek performance data."""

    element_id: int
    event_id: int  # Gameweek number (1-38)
    xp: float  # Expected points
    cost_now: float  # Price in £m (e.g., 12.5)
    chance_of_playing: float  # 0.0 to 1.0
    difficulty: int  # Fixture Difficulty Rating (1-5)


@dataclass
class UserState:
    """Current user squad state from FPL API."""

    squad: list[dict] = field(default_factory=list)  # [{element_id, purchase_price, selling_price}]
    bank: int = 0  # In £0.1m units
    ft_balance: int = 1  # Free transfers available
    chips: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def bank_m(self) -> float:
        """Bank balance in £m."""
        return self.bank / 10
