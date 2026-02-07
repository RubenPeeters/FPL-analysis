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


def _make_xp_df(players_df, gw, horizon, xp_overrides=None):
    """Helper: uniform xP=4.0 with optional per-player overrides."""
    overrides = xp_overrides or {}
    rows = []
    for _, p in players_df.iterrows():
        pid = p["element_id"]
        for w in range(gw, gw + horizon):
            rows.append({
                "element_id": pid,
                "event_id": w,
                "xp": overrides.get(pid, 4.0),
            })
    return pd.DataFrame(rows)


def test_solver_respects_team_limit():
    """Solver must pick at most 3 players from the same team."""
    pos_code = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
    players = []
    pid = 1

    # GKP: 3 players on teams 1-3
    for i in range(3):
        players.append({
            "element_id": pid, "code": pid, "web_name": f"GKP_{i}",
            "element_type": 1, "position": "GKP", "team_code": pid,
            "team": pid, "cost": 5.0, "now_cost": 50,
            "chance_of_playing": 1.0, "points_per_game": "4.0",
            "form": "4.0", "total_points": 40, "minutes": 900,
            "selected_by_percent": "10.0",
        })
        pid += 1

    # DEF: 7 players on teams 4-10
    for i in range(7):
        players.append({
            "element_id": pid, "code": pid, "web_name": f"DEF_{i}",
            "element_type": 2, "position": "DEF", "team_code": pid,
            "team": pid, "cost": 5.0, "now_cost": 50,
            "chance_of_playing": 1.0, "points_per_game": "4.0",
            "form": "4.0", "total_points": 40, "minutes": 900,
            "selected_by_percent": "10.0",
        })
        pid += 1

    # MID: 5 on team 99 (high xP), 2 on unique teams (low xP)
    team99_mids = []
    for i in range(5):
        players.append({
            "element_id": pid, "code": pid, "web_name": f"MID_t99_{i}",
            "element_type": 3, "position": "MID", "team_code": 99,
            "team": 99, "cost": 5.0, "now_cost": 50,
            "chance_of_playing": 1.0, "points_per_game": "4.0",
            "form": "4.0", "total_points": 40, "minutes": 900,
            "selected_by_percent": "10.0",
        })
        team99_mids.append(pid)
        pid += 1
    for i in range(2):
        players.append({
            "element_id": pid, "code": pid, "web_name": f"MID_other_{i}",
            "element_type": 3, "position": "MID", "team_code": pid,
            "team": pid, "cost": 5.0, "now_cost": 50,
            "chance_of_playing": 1.0, "points_per_game": "4.0",
            "form": "4.0", "total_points": 40, "minutes": 900,
            "selected_by_percent": "10.0",
        })
        pid += 1

    # FWD: 5 on unique teams
    for i in range(5):
        players.append({
            "element_id": pid, "code": pid, "web_name": f"FWD_{i}",
            "element_type": 4, "position": "FWD", "team_code": pid,
            "team": pid, "cost": 5.0, "now_cost": 50,
            "chance_of_playing": 1.0, "points_per_game": "4.0",
            "form": "4.0", "total_points": 40, "minutes": 900,
            "selected_by_percent": "10.0",
        })
        pid += 1

    players_df = pd.DataFrame(players)

    # Initial squad: 2 GKP, 5 DEF, 5 MID (3 from team 99 + 2 other), 3 FWD
    squad_ids = (
        players_df[players_df["position"] == "GKP"].head(2)["element_id"].tolist()
        + players_df[players_df["position"] == "DEF"].head(5)["element_id"].tolist()
        + team99_mids[:3]  # 3 from team 99
        + players_df[players_df["team"] != 99].query("position == 'MID'")["element_id"].tolist()  # 2 other MIDs
        + players_df[players_df["position"] == "FWD"].head(3)["element_id"].tolist()
    )
    squad = [
        {"element_id": p, "purchase_price": 50, "selling_price": 50}
        for p in squad_ids
    ]
    user_state = UserState(squad=squad, bank=100, ft_balance=2)

    # Give team-99 MIDs high xP to incentivize picking all 5
    xp_overrides = {mid: 10.0 for mid in team99_mids}
    xp_df = _make_xp_df(players_df, gw=10, horizon=1, xp_overrides=xp_overrides)

    solver = MPOSolver(horizon=1, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    # Count per-team in the squad
    team_map = players_df.set_index("element_id")["team"].to_dict()
    for week in plan:
        team_counts = {}
        for pid in week["squad"]:
            t = team_map[pid]
            team_counts[t] = team_counts.get(t, 0) + 1
        for t, count in team_counts.items():
            assert count <= 3, f"GW{week['gameweek']}: team {t} has {count} players"


def test_solver_respects_budget():
    """Solver must not exceed total budget even when expensive players have high xP."""
    players_df, squad_ids, user_state = _make_test_data()

    # Make 3 non-squad players expensive with high xP
    expensive_ids = []
    for pos in ["DEF", "MID", "FWD"]:
        non_squad = players_df[
            (players_df["position"] == pos) & ~players_df["element_id"].isin(squad_ids)
        ].iloc[0]["element_id"]
        expensive_ids.append(non_squad)

    players_df.loc[players_df["element_id"].isin(expensive_ids), "now_cost"] = 100

    # Budget = bank(100) + 15 * selling_price(50) = 850
    total_budget = user_state.bank + sum(p["selling_price"] for p in user_state.squad)

    xp_overrides = {pid: 15.0 for pid in expensive_ids}
    xp_df = _make_xp_df(players_df, gw=10, horizon=2, xp_overrides=xp_overrides)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    cost_map = players_df.set_index("element_id")["now_cost"].to_dict()
    for week in plan:
        squad_cost = sum(cost_map[pid] for pid in week["squad"])
        assert squad_cost <= total_budget, (
            f"GW{week['gameweek']}: cost {squad_cost} exceeds budget {total_budget}"
        )


def test_solver_ft_accumulation():
    """FT should roll over (1→2→3) when no transfers are made."""
    players_df, squad_ids, user_state = _make_test_data()
    user_state = UserState(
        squad=user_state.squad, bank=user_state.bank, ft_balance=1,
    )

    # Uniform xP → no incentive to transfer
    xp_df = _make_xp_df(players_df, gw=10, horizon=3)

    solver = MPOSolver(horizon=3, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    # No transfers should be made
    for week in plan:
        assert week["num_transfers"] == 0, f"GW{week['gameweek']}: unexpected transfers"

    # FT should accumulate: 1, 2, 3
    assert plan[0]["ft_available"] == 1
    assert plan[1]["ft_available"] == 2
    assert plan[2]["ft_available"] == 3


def test_solver_selects_starting_xi():
    """Solver should select 11 starters and 4 bench players per week."""
    players_df, squad_ids, user_state = _make_test_data()
    xp_df = _make_xp_df(players_df, gw=10, horizon=2)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    for week in plan:
        assert len(week["starting_xi"]) == 11, f"GW{week['gameweek']}: XI has {len(week['starting_xi'])}"
        assert len(week["bench"]) == 4, f"GW{week['gameweek']}: bench has {len(week['bench'])}"
        assert set(week["starting_xi"]) | set(week["bench"]) == set(week["squad"])


def test_solver_captain_and_vc_in_xi():
    """Captain and VC must both be in starting XI and be different players."""
    players_df, squad_ids, user_state = _make_test_data()
    xp_df = _make_xp_df(players_df, gw=10, horizon=2)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    for week in plan:
        assert week["captain"] in week["starting_xi"], f"GW{week['gameweek']}: captain not in XI"
        assert week["vice_captain"] in week["starting_xi"], f"GW{week['gameweek']}: VC not in XI"
        assert week["captain"] != week["vice_captain"], f"GW{week['gameweek']}: captain == VC"


def test_solver_captain_highest_xp():
    """Captain should be the player with the highest xP."""
    players_df, squad_ids, user_state = _make_test_data()

    # Give one MID player much higher xP than everyone else
    star_pid = players_df[players_df["position"] == "MID"].iloc[0]["element_id"]
    xp_overrides = {star_pid: 20.0}  # Everyone else gets 4.0
    xp_df = _make_xp_df(players_df, gw=10, horizon=1, xp_overrides=xp_overrides)

    solver = MPOSolver(horizon=1, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    assert plan[0]["captain"] == star_pid


def test_solver_xi_valid_formation():
    """Starting XI must have a valid formation: 1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD."""
    players_df, squad_ids, user_state = _make_test_data()
    xp_df = _make_xp_df(players_df, gw=10, horizon=2)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    pos_map = players_df.set_index("element_id")["position"].to_dict()
    for week in plan:
        counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
        for pid in week["starting_xi"]:
            counts[pos_map[pid]] += 1
        assert counts["GKP"] == 1, f"GW{week['gameweek']}: {counts['GKP']} GKP in XI"
        assert 3 <= counts["DEF"] <= 5, f"GW{week['gameweek']}: {counts['DEF']} DEF in XI"
        assert 2 <= counts["MID"] <= 5, f"GW{week['gameweek']}: {counts['MID']} MID in XI"
        assert 1 <= counts["FWD"] <= 3, f"GW{week['gameweek']}: {counts['FWD']} FWD in XI"


def test_solver_outputs_bench_order_with_gk_separate():
    """Bench output should expose one GK slot and ordered outfield bench."""
    players_df, _, user_state = _make_test_data()
    xp_df = _make_xp_df(players_df, gw=10, horizon=1)

    solver = MPOSolver(horizon=1, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)
    week = plan[0]

    pos_map = players_df.set_index("element_id")["position"].to_dict()
    assert len(week["bench"]) == 4
    assert len(week["bench_order"]) == 3
    assert week["bench_gk"] in week["bench"]
    assert week["bench_gk"] not in week["bench_order"]
    assert pos_map[week["bench_gk"]] == "GKP"
    assert all(pos_map[p] != "GKP" for p in week["bench_order"])


def test_solver_forced_triple_captain_week():
    """Forced triple-captain week should be reflected in plan output."""
    players_df, _, user_state = _make_test_data()
    user_state = UserState(
        squad=user_state.squad,
        bank=user_state.bank,
        ft_balance=user_state.ft_balance,
        chips={"triple_captain": {"available": True, "forced_gw": 11}},
    )
    xp_df = _make_xp_df(players_df, gw=10, horizon=2)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    chip_by_gw = {w["gameweek"]: w["chip"] for w in plan}
    assert chip_by_gw[10] is None
    assert chip_by_gw[11] == "triple_captain"


def test_solver_forced_bench_boost_week():
    """Forced bench-boost week should be reflected in plan output."""
    players_df, _, user_state = _make_test_data()
    user_state = UserState(
        squad=user_state.squad,
        bank=user_state.bank,
        ft_balance=user_state.ft_balance,
        chips={"bench_boost": {"available": True, "forced_gw": 10}},
    )
    xp_df = _make_xp_df(players_df, gw=10, horizon=2)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)
    assert plan[0]["chip"] == "bench_boost"


def test_solver_forced_wildcard_waives_hits():
    """Forced wildcard week should incur zero paid transfers despite many moves."""
    players_df, squad_ids, user_state = _make_test_data()
    user_state = UserState(
        squad=user_state.squad,
        bank=user_state.bank,
        ft_balance=1,
        chips={"wildcard": {"available": True, "forced_gw": 10}},
    )

    # Strongly favor non-squad players in GW10 to force heavy turnover.
    non_squad_ids = [pid for pid in players_df["element_id"] if pid not in set(squad_ids)]
    xp_overrides = {pid: 10.0 for pid in non_squad_ids}
    xp_df = _make_xp_df(players_df, gw=10, horizon=1, xp_overrides=xp_overrides)

    solver = MPOSolver(horizon=1, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)
    week = plan[0]
    assert week["chip"] == "wildcard"
    assert week["num_transfers"] >= 1
    assert week["paid_transfers"] == 0


def test_solver_forced_free_hit_reverts_next_week():
    """Free Hit should allow a temporary squad that reverts in the following GW."""
    players_df, squad_ids, user_state = _make_test_data()
    initial_squad = set(squad_ids)
    user_state = UserState(
        squad=user_state.squad,
        bank=user_state.bank,
        ft_balance=1,
        chips={"free_hit": {"available": True, "forced_gw": 10}},
    )

    # GW10 favors non-squad players; GW11 favors original squad.
    xp_rows = []
    for _, p in players_df.iterrows():
        pid = int(p["element_id"])
        in_initial = pid in initial_squad
        xp_rows.append({
            "element_id": pid,
            "event_id": 10,
            "xp": 0.1 if in_initial else 10.0,
        })
        xp_rows.append({
            "element_id": pid,
            "event_id": 11,
            "xp": 10.0 if in_initial else 0.1,
        })
    xp_df = pd.DataFrame(xp_rows)

    solver = MPOSolver(horizon=2, decay=0.95)
    plan = solver.solve(players_df, xp_df, user_state, 10)

    assert plan[0]["chip"] == "free_hit"
    assert set(plan[1]["squad"]) == initial_squad
    assert plan[0]["paid_transfers"] == 0
