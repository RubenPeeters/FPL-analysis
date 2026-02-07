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


def _resolve_chip_policy(
    user_state: UserState,
    chip_name: str,
    weeks: list[int],
) -> tuple[bool, int | None, set[int]]:
    """Resolve chip availability and horizon constraints for the solver."""
    raw = (user_state.chips or {}).get(chip_name, {}) or {}
    available = bool(raw.get("available", False))
    forced_gw = raw.get("forced_gw")
    if forced_gw is not None:
        forced_gw = int(forced_gw)
        available = True

    allowed_raw = raw.get("allowed_gws") or []
    allowed = {int(gw) for gw in allowed_raw}
    if forced_gw is not None:
        allowed.add(forced_gw)

    if not available:
        return False, None, set()

    if not allowed:
        allowed = set(weeks)
    else:
        allowed = {gw for gw in allowed if gw in weeks}

    if forced_gw is not None and forced_gw not in weeks:
        logger.warning(
            "Chip '%s' forced_gw=%d is outside horizon (GW%d-GW%d); ignoring forced week.",
            chip_name,
            forced_gw,
            weeks[0],
            weeks[-1],
        )
        forced_gw = None

    if not allowed:
        logger.warning(
            "Chip '%s' is available but has no allowed weeks in horizon (GW%d-GW%d).",
            chip_name,
            weeks[0],
            weeks[-1],
        )
        return False, None, set()

    return True, forced_gw, allowed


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
        transfer_regularization: float = 0.0,
        max_free_transfers: int = 5,
        composition: dict[str, int] | None = None,
        max_per_team: int = 3,
    ):
        self.horizon = horizon
        self.decay = decay
        self.transfer_cost = transfer_cost
        self.transfer_regularization = transfer_regularization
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
        logger.info("Transfer regularization: %.4f", self.transfer_regularization)
        logger.info("Current squad (%d players): %s",
                     len(current_squad_ids),
                     ", ".join(name_map.get(p, str(p)) for p in sorted(current_squad_ids)))
        logger.info("Bank: £%.1fm | Free transfers: %d",
                     user_state.bank / 10, user_state.ft_balance)
        tc_available, tc_forced_gw, tc_allowed = _resolve_chip_policy(
            user_state, "triple_captain", weeks
        )
        bb_available, bb_forced_gw, bb_allowed = _resolve_chip_policy(
            user_state, "bench_boost", weeks
        )
        wc_available, wc_forced_gw, wc_allowed = _resolve_chip_policy(
            user_state, "wildcard", weeks
        )
        fh_available, fh_forced_gw, fh_allowed = _resolve_chip_policy(
            user_state, "free_hit", weeks
        )
        logger.info(
            "Chip policy | TC: %s%s | BB: %s%s | WC: %s%s | FH: %s%s",
            f"on ({sorted(tc_allowed)})" if tc_available else "off",
            f", forced GW{tc_forced_gw}" if tc_forced_gw is not None else "",
            f"on ({sorted(bb_allowed)})" if bb_available else "off",
            f", forced GW{bb_forced_gw}" if bb_forced_gw is not None else "",
            f"on ({sorted(wc_allowed)})" if wc_available else "off",
            f", forced GW{wc_forced_gw}" if wc_forced_gw is not None else "",
            f"on ({sorted(fh_allowed)})" if fh_available else "off",
            f", forced GW{fh_forced_gw}" if fh_forced_gw is not None else "",
        )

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
        # in_xi[p][w] = 1 if player p is in starting XI at week w
        in_xi = {}
        # on_bench[p][w] = 1 if player p is on the bench at week w
        on_bench = {}
        # is_captain[p][w] = 1 if player p is captain at week w
        is_captain = {}
        # is_vc[p][w] = 1 if player p is vice-captain at week w
        is_vc = {}
        # tc_cap_extra[p][w] = 1 if triple captain is active and p is captain in week w
        tc_cap_extra = {}
        # bb_bench_points[p][w] = 1 if bench boost is active and p is on bench in week w
        bb_bench_points = {}
        for p in player_ids:
            for w in weeks:
                x[p, w] = pulp.LpVariable(f"x_{p}_{w}", cat="Binary")
                in_xi[p, w] = pulp.LpVariable(f"xi_{p}_{w}", cat="Binary")
                on_bench[p, w] = pulp.LpVariable(f"bench_{p}_{w}", cat="Binary")
                is_captain[p, w] = pulp.LpVariable(f"cap_{p}_{w}", cat="Binary")
                is_vc[p, w] = pulp.LpVariable(f"vc_{p}_{w}", cat="Binary")
                tc_cap_extra[p, w] = pulp.LpVariable(f"tc_cap_{p}_{w}", cat="Binary")
                bb_bench_points[p, w] = pulp.LpVariable(f"bb_bench_{p}_{w}", cat="Binary")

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
        # ft_is_max[w] = 1 iff ft_available[w] == max_ft
        ft_is_max = {}
        # did_transfer[w] = 1 if any transfer was made in week w (for FT rollover logic)
        did_transfer = {}
        for w in weeks:
            ft_avail[w] = pulp.LpVariable(f"ft_{w}", lowBound=1, upBound=self.max_ft, cat="Integer")
            ft_is_max[w] = pulp.LpVariable(f"ft_max_{w}", cat="Binary")
            did_transfer[w] = pulp.LpVariable(f"didtrans_{w}", cat="Binary")

        # Chip usage variables
        use_tc = {w: pulp.LpVariable(f"use_tc_{w}", cat="Binary") for w in weeks}
        use_bb = {w: pulp.LpVariable(f"use_bb_{w}", cat="Binary") for w in weeks}
        use_wc = {w: pulp.LpVariable(f"use_wc_{w}", cat="Binary") for w in weeks}
        use_fh = {w: pulp.LpVariable(f"use_fh_{w}", cat="Binary") for w in weeks}

        # --- Objective function ---
        # Maximize discounted expected points:
        # starters + baseline captain bonus (+1x) + optional chip bonuses + VC tiebreak - transfer hits
        obj = []
        for i, w in enumerate(weeks):
            gamma_w = self.decay ** (i + 1)
            for p in player_ids:
                xp_val = xp_lookup.get((p, w), 0.0)
                if xp_val != 0:
                    obj.append(gamma_w * xp_val * in_xi[p, w])               # Starter points
                    obj.append(gamma_w * xp_val * is_captain[p, w])          # Captain +1x
                    obj.append(gamma_w * xp_val * tc_cap_extra[p, w])        # Triple captain +1x
                    obj.append(gamma_w * xp_val * bb_bench_points[p, w])     # Bench boost points
                    obj.append(gamma_w * 0.1 * xp_val * is_vc[p, w])         # VC tiebreaker
            # Transfer penalty
            obj.append(-gamma_w * self.transfer_cost * paid_transfers[w])
            # Transfer regularization (optional) + tiny tie-break penalty.
            obj.append(-gamma_w * (self.transfer_regularization + 1e-6) * num_transfers[w])

        prob += pulp.lpSum(obj)

        # --- Chip constraints ---
        # At most one of each chip in horizon, optionally forced to a specific GW.
        chip_specs = [
            ("tc", use_tc, tc_available, tc_allowed, tc_forced_gw),
            ("bb", use_bb, bb_available, bb_allowed, bb_forced_gw),
            ("wc", use_wc, wc_available, wc_allowed, wc_forced_gw),
            ("fh", use_fh, fh_available, fh_allowed, fh_forced_gw),
        ]
        for chip_tag, use_chip, is_available, allowed_gws, forced_gw in chip_specs:
            if is_available:
                prob += (
                    pulp.lpSum(use_chip[w] for w in weeks) <= 1,
                    f"{chip_tag}_once",
                )
                for w in weeks:
                    if w not in allowed_gws:
                        prob += (use_chip[w] == 0, f"{chip_tag}_not_allowed_{w}")
                if forced_gw is not None:
                    prob += (use_chip[forced_gw] == 1, f"{chip_tag}_forced_{forced_gw}")
            else:
                for w in weeks:
                    prob += (use_chip[w] == 0, f"{chip_tag}_disabled_{w}")

        # --- Constraints ---
        for w in weeks:
            w_idx = weeks.index(w)

            # 0. Cannot play more than one chip in the same week
            prob += (
                use_tc[w] + use_bb[w] + use_wc[w] + use_fh[w] <= 1,
                f"one_chip_max_{w}",
            )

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
                    flow_rhs = t_in[p, w] - t_out[p, w]
                    # Standard flow (no Free Hit in previous week): compare against previous week squad.
                    expr_std = x[p, w] - x[p, prev_w] - flow_rhs
                    prob += (
                        expr_std <= 2 * use_fh[prev_w],
                        f"flow_std_upper_{p}_{w}",
                    )
                    prob += (
                        expr_std >= -2 * use_fh[prev_w],
                        f"flow_std_lower_{p}_{w}",
                    )
                    # Free Hit previous week: squad state reverts to pre-chip baseline.
                    if w_idx == 1:
                        base_prev = 1 if p in current_squad_ids else 0
                    else:
                        prev_prev_w = weeks[w_idx - 2]
                        base_prev = x[p, prev_prev_w]
                    expr_fh = x[p, w] - base_prev - flow_rhs
                    prob += (
                        expr_fh <= 2 * (1 - use_fh[prev_w]),
                        f"flow_fh_upper_{p}_{w}",
                    )
                    prob += (
                        expr_fh >= -2 * (1 - use_fh[prev_w]),
                        f"flow_fh_lower_{p}_{w}",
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
            # Wildcard / Free Hit require at least one transfer action in their week.
            prob += (
                num_transfers[w] >= use_wc[w],
                f"wc_requires_transfer_{w}",
            )
            prob += (
                num_transfers[w] >= use_fh[w],
                f"fh_requires_transfer_{w}",
            )

            # 7. Free transfer accumulation
            if w_idx == 0:
                prob += (
                    ft_avail[w] == user_state.ft_balance,
                    f"ft_init_{w}",
                )
            else:
                prev_w = weeks[w_idx - 1]
                # If previous week had transfers: FT resets to 1.
                prob += (
                    ft_avail[w] <= 1 + (1 - did_transfer[prev_w]) * (self.max_ft - 1),
                    f"ft_reset_after_transfer_{w}",
                )
                # If previous week had no transfers: FT increments by 1 (capped at max_ft).
                prob += (
                    ft_avail[w] <= ft_avail[prev_w] + 1,
                    f"ft_rollover_upper_{w}",
                )
                prob += (
                    ft_avail[w] >= (
                        ft_avail[prev_w] + 1 - ft_is_max[prev_w] - did_transfer[prev_w] * self.max_ft
                    ),
                    f"ft_rollover_lower_{w}",
                )

            # Link helper binary to ft value: ft_is_max[w] = 1 iff ft_avail[w] == max_ft.
            prob += (
                ft_avail[w] >= self.max_ft * ft_is_max[w],
                f"ft_is_max_lower_{w}",
            )
            prob += (
                ft_avail[w] <= (self.max_ft - 1) + ft_is_max[w],
                f"ft_is_max_upper_{w}",
            )

            # 8. Paid transfers = max(0, num_transfers - ft_available),
            # except Wildcard/Free Hit weeks where transfer hits are waived.
            prob += (
                paid_transfers[w] >= num_transfers[w] - ft_avail[w] - M * (use_wc[w] + use_fh[w]),
                f"paid_trans_{w}",
            )
            # Wildcard and Free Hit waive transfer-hit penalties in the chip week.
            prob += (
                paid_transfers[w] <= M * (1 - use_wc[w]),
                f"paid_trans_wc_cap_{w}",
            )
            prob += (
                paid_transfers[w] <= M * (1 - use_fh[w]),
                f"paid_trans_fh_cap_{w}",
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

            # 10. Starting XI size = 11
            prob += (
                pulp.lpSum(in_xi[p, w] for p in player_ids) == 11,
                f"xi_size_{w}",
            )

            # 11. Can only start if in squad
            for p in player_ids:
                prob += (
                    in_xi[p, w] <= x[p, w],
                    f"xi_in_squad_{p}_{w}",
                )
                # Bench indicator complements XI indicator within the 15-player squad.
                prob += (
                    in_xi[p, w] + on_bench[p, w] == x[p, w],
                    f"bench_split_{p}_{w}",
                )

            # 12. Starting XI formation
            gkp_players = [p for p in player_ids if player_info[p]["element_type"] == 1]
            def_players = [p for p in player_ids if player_info[p]["element_type"] == 2]
            fwd_players = [p for p in player_ids if player_info[p]["element_type"] == 4]

            prob += (
                pulp.lpSum(in_xi[p, w] for p in gkp_players) == 1,
                f"xi_gkp_{w}",
            )
            prob += (
                pulp.lpSum(in_xi[p, w] for p in def_players) >= 3,
                f"xi_def_min_{w}",
            )
            prob += (
                pulp.lpSum(in_xi[p, w] for p in fwd_players) >= 1,
                f"xi_fwd_min_{w}",
            )

            # 13. Exactly one captain, must be in starting XI
            prob += (
                pulp.lpSum(is_captain[p, w] for p in player_ids) == 1,
                f"one_captain_{w}",
            )
            for p in player_ids:
                prob += (
                    is_captain[p, w] <= in_xi[p, w],
                    f"captain_in_xi_{p}_{w}",
                )
                # Triple-captain extra points apply only when TC chip is active.
                prob += (
                    tc_cap_extra[p, w] <= is_captain[p, w],
                    f"tc_cap_link_cap_{p}_{w}",
                )
                prob += (
                    tc_cap_extra[p, w] <= use_tc[w],
                    f"tc_cap_link_chip_{p}_{w}",
                )
                prob += (
                    tc_cap_extra[p, w] >= is_captain[p, w] + use_tc[w] - 1,
                    f"tc_cap_link_lower_{p}_{w}",
                )

            # 14. Exactly one vice-captain, must be in starting XI, != captain
            prob += (
                pulp.lpSum(is_vc[p, w] for p in player_ids) == 1,
                f"one_vc_{w}",
            )
            for p in player_ids:
                prob += (
                    is_vc[p, w] <= in_xi[p, w],
                    f"vc_in_xi_{p}_{w}",
                )
                prob += (
                    is_captain[p, w] + is_vc[p, w] <= 1,
                    f"cap_vc_diff_{p}_{w}",
                )
                # Bench-boost points apply only to benched players in BB week.
                prob += (
                    bb_bench_points[p, w] <= on_bench[p, w],
                    f"bb_bench_link_bench_{p}_{w}",
                )
                prob += (
                    bb_bench_points[p, w] <= use_bb[w],
                    f"bb_bench_link_chip_{p}_{w}",
                )
                prob += (
                    bb_bench_points[p, w] >= on_bench[p, w] + use_bb[w] - 1,
                    f"bb_bench_link_lower_{p}_{w}",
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
        for w in weeks:
            squad_w = {p for p in player_ids if pulp.value(x[p, w]) > 0.5}
            xi_w = {p for p in player_ids if pulp.value(in_xi[p, w]) > 0.5}
            bench_w = {p for p in player_ids if pulp.value(on_bench[p, w]) > 0.5}
            captain_w = next(p for p in player_ids if pulp.value(is_captain[p, w]) > 0.5)
            vc_w = next(p for p in player_ids if pulp.value(is_vc[p, w]) > 0.5)
            transfers_in = {p for p in player_ids if pulp.value(t_in[p, w]) > 0.5}
            transfers_out = {p for p in player_ids if pulp.value(t_out[p, w]) > 0.5}
            ft_used = int(round(pulp.value(num_transfers[w])))
            paid = int(round(pulp.value(paid_transfers[w])))
            ft = int(round(pulp.value(ft_avail[w])))
            tc_active = pulp.value(use_tc[w]) > 0.5
            bb_active = pulp.value(use_bb[w]) > 0.5
            wc_active = pulp.value(use_wc[w]) > 0.5
            fh_active = pulp.value(use_fh[w]) > 0.5
            chip_w = None
            if tc_active:
                chip_w = "triple_captain"
            elif bb_active:
                chip_w = "bench_boost"
            elif wc_active:
                chip_w = "wildcard"
            elif fh_active:
                chip_w = "free_hit"

            bench_gk = next(
                (p for p in bench_w if player_info[p]["element_type"] == 1),
                None,
            )
            bench_outfield = sorted(
                [p for p in bench_w if player_info[p]["element_type"] != 1],
                key=lambda p: (xp_lookup.get((p, w), 0.0), -p),
                reverse=True,
            )
            bench_display = ([bench_gk] if bench_gk is not None else []) + bench_outfield

            # Log per-week details
            xi_xp = sum(xp_lookup.get((p, w), 0.0) for p in xi_w)
            captain_xp = xp_lookup.get((captain_w, w), 0.0)
            bench_xp = sum(xp_lookup.get((p, w), 0.0) for p in bench_w)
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
            cap_mult = 3 if tc_active else 2
            logger.info("         Captain: %s (%.1f xP x%d) | VC: %s",
                        name_map.get(captain_w, str(captain_w)), captain_xp,
                        cap_mult, name_map.get(vc_w, str(vc_w)))
            logger.info(
                "         Chip: %s | Bench: %s",
                chip_w or "none",
                ", ".join(name_map.get(p, str(p)) for p in bench_display),
            )
            chip_bonus = (captain_xp if tc_active else 0.0) + (bench_xp if bb_active else 0.0)
            logger.info("         XI xP: %.1f + baseline captain: %.1f + chip bonus: %.1f = %.1f | Cost: £%.1fm | Hit: -%dpts",
                        xi_xp, captain_xp, chip_bonus, xi_xp + captain_xp + chip_bonus, squad_cost,
                        paid * self.transfer_cost)

            plan.append({
                "gameweek": w,
                "squad": sorted(squad_w),
                "starting_xi": sorted(xi_w),
                "bench": sorted(bench_w),
                "bench_gk": bench_gk,
                "bench_order": bench_outfield,
                "captain": captain_w,
                "vice_captain": vc_w,
                "chip": chip_w,
                "transfers_in": sorted(transfers_in),
                "transfers_out": sorted(transfers_out),
                "num_transfers": ft_used,
                "paid_transfers": paid,
                "ft_available": ft,
            })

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
        captain = week.get("captain")
        vc = week.get("vice_captain")
        chip = week.get("chip")
        bench_gk = week.get("bench_gk")
        bench_order = week.get("bench_order") or []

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

        if captain is not None:
            cap_name = name_map.get(captain, f"#{captain}")
            vc_name = name_map.get(vc, f"#{vc}") if vc else "?"
            lines.append(f"      Captain: {cap_name} (C) | Vice: {vc_name} (V)")
        if chip:
            lines.append(f"      Chip: {chip}")
        if bench_gk is not None or bench_order:
            parts = []
            if bench_gk is not None:
                parts.append(f"GK: {name_map.get(bench_gk, f'#{bench_gk}')}")
            if bench_order:
                ordered = " > ".join(name_map.get(p, f"#{p}") for p in bench_order)
                parts.append(f"Outfield: {ordered}")
            lines.append(f"      Bench order: {' | '.join(parts)}")

    return "\n".join(lines)
