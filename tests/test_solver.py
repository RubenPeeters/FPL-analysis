"""Tests for the MPO solver."""

import pandas as pd
import pytest

from fpl.models import UserState
from fpl.solver import MPOSolver, compute_selling_price


def test_compute_selling_price_profit():
    # Bought at 100, now 110 -> profit = floor(10/2) = 5 -> sell at 105
    assert compute_selling_price(100, 110) == 105


def test_compute_selling_price_loss():
    # Bought at 100, now 90 -> sell at current price 90
    assert compute_selling_price(100, 90) == 90


def test_compute_selling_price_no_change():
    assert compute_selling_price(100, 100) == 100


def test_compute_selling_price_odd_profit():
    # Bought at 100, now 105 -> profit = floor(5/2) = 2 -> sell at 102
    assert compute_selling_price(100, 105) == 102


def _make_test_data(n_per_pos=None):
    """Create minimal test data for solver: 2 GKP, 5 DEF, 5 MID, 3 FWD + subs."""
    if n_per_pos is None:
        n_per_pos = {"GKP": 3, "DEF": 7, "MID": 7, "FWD": 5}

    pos_code = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
    players = []
    pid = 1
    for pos, count in n_per_pos.items():
        for i in range(count):
            players.append({
                "element_id": pid,
                "code": pid,
                "web_name": f"{pos}_{i}",
                "element_type": pos_code[pos],
                "position": pos,
                "team_code": pid,  # Each player on a different team
                "team": pid,
                "cost": 5.0,
                "now_cost": 50,  # Uniform cost for test simplicity
                "chance_of_playing": 1.0,
                "points_per_game": "4.0",
                "form": "4.0",
                "total_points": 40,
                "minutes": 900,
                "selected_by_percent": "10.0",
            })
            pid += 1

    players_df = pd.DataFrame(players)

    # Current squad: first 2 GKP + first 5 DEF + first 5 MID + first 3 FWD
    squad_ids = []
    for pos, count in {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}.items():
        pos_players = players_df[players_df["position"] == pos].head(count)
        squad_ids.extend(pos_players["element_id"].tolist())

    # Budget: bank 100 + 15 players * 50 = 850 > 22 * 50 = 1100...
    # Just need enough for 15 players at 50 each = 750
    squad = [
        {"element_id": pid, "purchase_price": 50, "selling_price": 50}
        for pid in squad_ids
    ]
    user_state = UserState(squad=squad, bank=100, ft_balance=2)

    return players_df, squad_ids, user_state


def test_solver_produces_valid_squad():
    """Solver should produce a valid 15-player squad at every week."""
    players_df, squad_ids, user_state = _make_test_data()

    # Generate simple xP data
    gw = 10
    horizon = 2
    xp_rows = []
    for _, p in players_df.iterrows():
        for w in range(gw, gw + horizon):
            xp_rows.append({
                "element_id": p["element_id"],
                "event_id": w,
                "xp": 4.0,
            })
    xp_df = pd.DataFrame(xp_rows)

    solver = MPOSolver(horizon=horizon, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, gw)

    assert len(plan) == horizon
    for week in plan:
        assert len(week["squad"]) == 15


def test_solver_respects_composition():
    """Solver should maintain 2-5-5-3 composition at every week."""
    players_df, squad_ids, user_state = _make_test_data()

    gw = 10
    horizon = 2
    xp_rows = []
    for _, p in players_df.iterrows():
        for w in range(gw, gw + horizon):
            xp_rows.append({
                "element_id": p["element_id"],
                "event_id": w,
                "xp": 4.0,
            })
    xp_df = pd.DataFrame(xp_rows)

    solver = MPOSolver(horizon=horizon, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, gw)

    pos_map = players_df.set_index("element_id")["position"].to_dict()
    for week in plan:
        counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
        for pid in week["squad"]:
            counts[pos_map[pid]] += 1
        assert counts == {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}, f"GW{week['gameweek']}: {counts}"
