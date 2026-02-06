"""Multi-Period Optimization solver using PuLP (MILP)."""

from __future__ import annotations

import logging
import math

import pandas as pd
import pulp

from fpl.models import POSITION_MAP, UserState

logger = logging.getLogger(__name__)


def compute_selling_price(purchase_price: int, current_price: int) -> int:
    """Compute selling price in £0.1m units.

    Profit is floor((current - purchase) / 2). If price dropped, sell at current price.
    """
    if current_price <= purchase_price:
        return current_price
    profit = math.floor((current_price - purchase_price) / 2)
    return purchase_price + profit


class MPOSolver:
    """Multi-Period Optimization solver for FPL squad selection.

    Maximizes: Z = Σ γ^w × (SquadPoints_w - TransferCost_w)
    Subject to FPL game rules at every week of the horizon.
    """

    def __init__(
        self,
        horizon: int = 5,
        decay: float = 0.95,
        transfer_cost: int = 4,
        max_free_transfers: int = 5,
        composition: dict[str, int] | None = None,
        max_per_team: int = 3,
    ):
        self.horizon = horizon
        self.decay = decay
        self.transfer_cost = transfer_cost
        self.max_ft = max_free_transfers
        self.composition = composition or {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
        self.max_per_team = max_per_team

    def solve(
        self,
        players_df: pd.DataFrame,
        xp_df: pd.DataFrame,
        user_state: UserState,
        current_gw: int,
    ) -> list[dict]:
        """Run the MPO solver.

        Args:
            players_df: Player master data (element_id, position, team, cost, now_cost, team_code).
            xp_df: Predicted xP per player per gameweek (element_id, event_id, xp).
            user_state: Current squad, bank, and FT balance.
            current_gw: The upcoming gameweek number.

        Returns:
            List of dicts per gameweek with transfers_in, transfers_out, and squad.
        """
        prob = pulp.LpProblem("FPL_MPO", pulp.LpMaximize)

        # --- Index sets ---
        player_ids = players_df["element_id"].tolist()
        weeks = list(range(current_gw, current_gw + self.horizon))

        # Build lookup dicts
        player_info = players_df.set_index("element_id").to_dict("index")
        current_squad_ids = {p["element_id"] for p in user_state.squad}
        name_map = players_df.set_index("element_id")["web_name"].to_dict()

        logger.info("--- MPO Setup ---")
        logger.info("Problem size: %d players x %d weeks (GW%d-GW%d)",
                     len(player_ids), len(weeks), weeks[0], weeks[-1])
        logger.info("Decay=%.2f, transfer_cost=%dpts, max_FT=%d",
                     self.decay, self.transfer_cost, self.max_ft)
        logger.info("Current squad (%d players): %s",
                     len(current_squad_ids),
                     ", ".join(name_map.get(p, str(p)) for p in sorted(current_squad_ids)))
        logger.info("Bank: £%.1fm | Free transfers: %d",
                     user_state.bank / 10, user_state.ft_balance)

        # Purchase prices for currently owned players
        purchase_prices = {}
        for p in user_state.squad:
            purchase_prices[p["element_id"]] = p["purchase_price"]

        # xP lookup: (element_id, event_id) -> xp
        xp_lookup = {}
        for _, row in xp_df.iterrows():
            xp_lookup[(int(row["element_id"]), int(row["event_id"]))] = float(row["xp"])

        # Log top xP players per week
        logger.info("--- Top xP predictions per GW ---")
        for w in weeks:
            week_xp = [(p, xp_lookup.get((p, w), 0.0)) for p in player_ids]
            week_xp.sort(key=lambda x: x[1], reverse=True)
            top5 = week_xp[:5]
            top_str = ", ".join(
                f"{name_map.get(p, str(p))} ({xp:.1f})" for p, xp in top5
            )
            logger.info("  GW%d: %s", w, top_str)

        # --- Decision variables ---
        # x[p][w] = 1 if player p is in squad at week w
        x = {}
        for p in player_ids:
            for w in weeks:
                x[p, w] = pulp.LpVariable(f"x_{p}_{w}", cat="Binary")

        # transfer_in[p][w] = 1 if player p is bought at week w
        t_in = {}
        # transfer_out[p][w] = 1 if player p is sold at week w
        t_out = {}
        for p in player_ids:
            for w in weeks:
                t_in[p, w] = pulp.LpVariable(f"tin_{p}_{w}", cat="Binary")
                t_out[p, w] = pulp.LpVariable(f"tout_{p}_{w}", cat="Binary")

        # num_transfers[w] = total transfers made in week w
        num_transfers = {}
        for w in weeks:
            num_transfers[w] = pulp.LpVariable(f"ntrans_{w}", lowBound=0, cat="Integer")

        # paid_transfers[w] = transfers beyond free (the ones that cost points)
        paid_transfers = {}
        for w in weeks:
            paid_transfers[w] = pulp.LpVariable(f"paid_{w}", lowBound=0, cat="Integer")

        # ft_available[w] = free transfers available at start of week w
        ft_avail = {}
        # did_transfer[w] = 1 if any transfer was made in week w (for FT rollover logic)
        did_transfer = {}
        for w in weeks:
            ft_avail[w] = pulp.LpVariable(f"ft_{w}", lowBound=1, upBound=self.max_ft, cat="Integer")
            did_transfer[w] = pulp.LpVariable(f"didtrans_{w}", cat="Binary")

        # --- Objective function ---
        # Maximize Σ γ^w × (SquadPoints_w - transfer_cost × paid_transfers_w)
        obj = []
        for i, w in enumerate(weeks):
            gamma_w = self.decay ** (i + 1)
            # Squad points for this week
            for p in player_ids:
                xp_val = xp_lookup.get((p, w), 0.0)
                if xp_val != 0:
                    obj.append(gamma_w * xp_val * x[p, w])
            # Transfer penalty
            obj.append(-gamma_w * self.transfer_cost * paid_transfers[w])

        prob += pulp.lpSum(obj)

        # --- Constraints ---
        for w in weeks:
            w_idx = weeks.index(w)

            # 1. Squad size = 15
            prob += (
                pulp.lpSum(x[p, w] for p in player_ids) == 15,
                f"squad_size_{w}",
            )

            # 2. Position composition
            for pos_code, pos_name in POSITION_MAP.items():
                required = self.composition[pos_name]
                pos_players = [
                    p for p in player_ids
                    if player_info[p]["element_type"] == pos_code
                ]
                prob += (
                    pulp.lpSum(x[p, w] for p in pos_players) == required,
                    f"pos_{pos_name}_{w}",
                )

            # 3. Max 3 per team
            teams = players_df["team"].unique()
            for team in teams:
                team_players = [
                    p for p in player_ids
                    if player_info[p]["team"] == team
                ]
                prob += (
                    pulp.lpSum(x[p, w] for p in team_players) <= self.max_per_team,
                    f"team_limit_{team}_{w}",
                )

            # 4. Transfer tracking: t_in and t_out link squad changes
            for p in player_ids:
                if w_idx == 0:
                    # First week: compare to initial squad
                    was_in = 1 if p in current_squad_ids else 0
                    prob += (
                        x[p, w] - was_in == t_in[p, w] - t_out[p, w],
                        f"flow_{p}_{w}",
                    )
                else:
                    prev_w = weeks[w_idx - 1]
                    prob += (
                        x[p, w] - x[p, prev_w] == t_in[p, w] - t_out[p, w],
                        f"flow_{p}_{w}",
                    )

                # Can't buy and sell same player in same week
                prob += (
                    t_in[p, w] + t_out[p, w] <= 1,
                    f"no_buy_sell_{p}_{w}",
                )

            # 5. Count transfers
            prob += (
                num_transfers[w] == pulp.lpSum(t_in[p, w] for p in player_ids),
                f"count_transfers_{w}",
            )

            # 6. Link did_transfer to num_transfers (big-M)
            M = 15  # Max possible transfers in a week
            prob += (
                num_transfers[w] <= M * did_transfer[w],
                f"did_trans_upper_{w}",
            )
            prob += (
                num_transfers[w] >= did_transfer[w],
                f"did_trans_lower_{w}",
            )

            # 7. Free transfer accumulation
            if w_idx == 0:
                prob += (
                    ft_avail[w] == user_state.ft_balance,
                    f"ft_init_{w}",
                )
            else:
                prev_w = weeks[w_idx - 1]
                # If no transfers last week: ft rolls over (+1, capped at max_ft)
                # If transfers last week: ft resets to 1
                # Linearized: ft[w] = min(ft[w-1] + 1, max_ft) if did_transfer[w-1]=0
                #             ft[w] = 1 if did_transfer[w-1]=1
                # => ft[w] <= max_ft
                # => ft[w] >= 1
                # => ft[w] <= ft[w-1] + 1 - did_transfer[w-1] * max_ft
                #    (if did_transfer=1, ft[w] <= ft[w-1]+1-max_ft, which is <=1 when ft<=max_ft)
                # => ft[w] >= ft[w-1] + 1 - did_transfer[w-1] * (max_ft)
                #    Nah, let's use a cleaner formulation.

                # Use auxiliary: rolled_ft[w] = ft[w-1] + 1 if no transfer, else 1
                # ft[w] = 1 * did_transfer[w-1] + min(ft[w-1]+1, max_ft) * (1-did_transfer[w-1])
                # Linearize with big-M:
                # ft[w] >= 1
                # ft[w] <= max_ft
                # ft[w] <= ft_avail[prev_w] + 1 - did_transfer[prev_w] * (self.max_ft)
                #   ^ when did_transfer=0: ft[w] <= ft[prev]+1 (rollover)
                #   ^ when did_transfer=1: ft[w] <= ft[prev]+1-max_ft <= 1
                # ft[w] >= ft_avail[prev_w] + 1 - did_transfer[prev_w] * (self.max_ft + 1)
                #   ^ when did_transfer=0: ft[w] >= ft[prev]+1 (forces equality with upper bound)
                #   ^ when did_transfer=1: ft[w] >= ft[prev]+1 - max_ft - 1 (non-binding, always true)

                prob += (
                    ft_avail[w] <= ft_avail[prev_w] + 1 - did_transfer[prev_w] * self.max_ft,
                    f"ft_rollover_upper_{w}",
                )
                prob += (
                    ft_avail[w] >= ft_avail[prev_w] + 1 - did_transfer[prev_w] * (self.max_ft + 1),
                    f"ft_rollover_lower_{w}",
                )

            # 8. Paid transfers = max(0, num_transfers - ft_available)
            prob += (
                paid_transfers[w] >= num_transfers[w] - ft_avail[w],
                f"paid_trans_{w}",
            )

            # 9. Budget constraint
            # For simplicity in v1: use current prices for all weeks
            # (full selling price tracking requires nonlinear logic; approximate here)
            budget_w = user_state.bank  # £0.1m units
            for p in current_squad_ids:
                sp = next(
                    (sq["selling_price"] for sq in user_state.squad if sq["element_id"] == p),
                    player_info.get(p, {}).get("now_cost", 0),
                )
                budget_w += sp

            if w_idx == 0:
                logger.info("--- Budget ---")
                logger.info("Total budget: £%.1fm (bank £%.1fm + squad value £%.1fm)",
                            budget_w / 10, user_state.bank / 10,
                            (budget_w - user_state.bank) / 10)

            prob += (
                pulp.lpSum(
                    player_info[p]["now_cost"] * x[p, w] for p in player_ids
                ) <= budget_w,
                f"budget_{w}",
            )

        # --- Solve ---
        n_vars = len(prob.variables())
        n_constraints = len(prob.constraints)
        logger.info("--- Solving ---")
        logger.info("Variables: %d | Constraints: %d", n_vars, n_constraints)
        logger.info("Running CBC solver...")
        prob.solve(pulp.PULP_CBC_CMD(msg=0))

        if prob.status != pulp.constants.LpStatusOptimal:
            logger.error("Solver status: %s", pulp.LpStatus[prob.status])
            raise RuntimeError(f"Solver failed with status: {pulp.LpStatus[prob.status]}")

        logger.info("Solver status: Optimal")
        logger.info("Objective value: %.2f (discounted expected points)", pulp.value(prob.objective))

        # --- Extract results ---
        logger.info("--- Results per GW ---")
        plan = []
        prev_squad = current_squad_ids.copy()
        for w in weeks:
            squad_w = {p for p in player_ids if pulp.value(x[p, w]) > 0.5}
            transfers_in = squad_w - prev_squad
            transfers_out = prev_squad - squad_w
            ft_used = int(round(pulp.value(num_transfers[w])))
            paid = int(round(pulp.value(paid_transfers[w])))
            ft = int(round(pulp.value(ft_avail[w])))

            # Log per-week details
            squad_xp = sum(xp_lookup.get((p, w), 0.0) for p in squad_w)
            squad_cost = sum(player_info[p]["now_cost"] for p in squad_w) / 10
            if transfers_in:
                in_str = ", ".join(
                    f"{name_map.get(p, str(p))} (£{player_info[p]['now_cost']/10:.1f}m)"
                    for p in transfers_in
                )
                out_str = ", ".join(
                    f"{name_map.get(p, str(p))}" for p in transfers_out
                )
                logger.info("  GW%d: IN: %s | OUT: %s | FT used: %d (free: %d, paid: %d)",
                            w, in_str, out_str, ft_used, ft, paid)
            else:
                logger.info("  GW%d: No transfers (FT banked: %d)", w, ft)
            logger.info("         Squad xP: %.1f | Squad cost: £%.1fm | Hit: -%dpts",
                        squad_xp, squad_cost, paid * self.transfer_cost)

            plan.append({
                "gameweek": w,
                "squad": sorted(squad_w),
                "transfers_in": sorted(transfers_in),
                "transfers_out": sorted(transfers_out),
                "num_transfers": ft_used,
                "paid_transfers": paid,
                "ft_available": ft,
            })
            prev_squad = squad_w

        return plan


def format_plan(plan: list[dict], players_df: pd.DataFrame) -> str:
    """Format a transfer plan as human-readable text."""
    name_map = players_df.set_index("element_id")["web_name"].to_dict()
    lines = []

    for week in plan:
        gw = week["gameweek"]
        n_trans = week["num_transfers"]
        paid = week["paid_transfers"]
        ft = week["ft_available"]

        if n_trans == 0:
            lines.append(f"GW{gw}: Roll transfer (FT: {ft})")
        else:
            out_names = [name_map.get(p, f"#{p}") for p in week["transfers_out"]]
            in_names = [name_map.get(p, f"#{p}") for p in week["transfers_in"]]
            moves = ", ".join(
                f"Sell {o} -> Buy {i}" for o, i in zip(out_names, in_names)
            )
            hit = f" (-{paid * 4}pts)" if paid > 0 else ""
            lines.append(f"GW{gw}: {moves}{hit} (FT: {ft})")

    return "\n".join(lines)
