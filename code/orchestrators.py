"""
orchestrators.py (ver1.7)
Implements all 9 primary orchestration methods, 3 controlled same-backbone unverified
USP sensitivity baselines, privileged/high-energy upper-bound references
('Oracle-NLOS-RA', 'Exhaustive-ToAMS-RA'), q_hat-coupled stopping counterexamples
(M3), and configurable physical threshold overrides for sensitivity analysis (M4),
while preserving bit-for-bit reproducibility of all archived benchmark runs.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

import wsn_env as _wsn_env_mod
import runtime_verifier as _rv_mod
import planner_interface as _pi_mod
from wsn_env import (
    BANDIT_CPU_MS,
    MODALITIES,
    RULE_CPU_MS,
    SOLVER_CPU_MS,
    WSNScenario,
    generate_scenario,
    run_solver,
    simulate_range_measurement,
)
from runtime_verifier import (
    CERTIFY_CPU_MS,
    D_MIN_ADMISSION_MS,
    SHIELD_BASE_CPU_MS,
    SHIELD_WORST_CPU_MS,
    LocalizationPlan,
    RuntimeVerifier,
    estimate_plan_cost,
    is_covered_extended,
    select_d_optimal_anchors,
)
from planner_interface import (
    AdversarialDrainPlanner,
    CEMPlannerProfile,
    PlannerProfile,
    StochasticCEMPlanner,
    UntrustedStochasticPlanner,
    deterministic_context_plan,
)

MIN_FALLBACK_RESERVE_MS = 34.0
TRAJ_STOP_RES_M = 0.85
TRAJ_STOP_SCALE_M = 0.90
COOP_ELIGIBLE_RES_M = 0.95
COOP_ELIGIBLE_SCALE_M = 1.00


@contextmanager
def override_control_timing(t_mult: float = 1.0):
    """Temporarily scales control/parse/shield/certify/solver CPU constants and reserve budget."""
    global BANDIT_CPU_MS, RULE_CPU_MS, CERTIFY_CPU_MS, D_MIN_ADMISSION_MS
    global SHIELD_BASE_CPU_MS, SHIELD_WORST_CPU_MS, MIN_FALLBACK_RESERVE_MS
    orig_sol = dict(SOLVER_CPU_MS)
    orig_vals = (
        _wsn_env_mod.RULE_CPU_MS,
        _wsn_env_mod.BANDIT_CPU_MS,
        _wsn_env_mod.JSON_PARSE_CPU_MS,
        _rv_mod.SHIELD_BASE_CPU_MS,
        _rv_mod.SHIELD_FALLBACK_EXTRA_CPU_MS,
        _rv_mod.SHIELD_WORST_CPU_MS,
        _rv_mod.CERTIFY_CPU_MS,
        _rv_mod.D_MIN_ADMISSION_MS,
        MIN_FALLBACK_RESERVE_MS,
    )
    try:
        for k, v in orig_sol.items():
            SOLVER_CPU_MS[k] = v * t_mult
        RULE_CPU_MS = _wsn_env_mod.RULE_CPU_MS = orig_vals[0] * t_mult
        BANDIT_CPU_MS = _wsn_env_mod.BANDIT_CPU_MS = orig_vals[1] * t_mult
        _wsn_env_mod.JSON_PARSE_CPU_MS = _pi_mod.JSON_PARSE_CPU_MS = orig_vals[2] * t_mult
        SHIELD_BASE_CPU_MS = _rv_mod.SHIELD_BASE_CPU_MS = orig_vals[3] * t_mult
        _rv_mod.SHIELD_FALLBACK_EXTRA_CPU_MS = orig_vals[4] * t_mult
        SHIELD_WORST_CPU_MS = _rv_mod.SHIELD_WORST_CPU_MS = orig_vals[5] * t_mult
        CERTIFY_CPU_MS = _rv_mod.CERTIFY_CPU_MS = orig_vals[6] * t_mult
        D_MIN_ADMISSION_MS = _rv_mod.D_MIN_ADMISSION_MS = orig_vals[7] * t_mult
        # Recompute exact worst-case follow-up fallback reserve (2-anchor ToA-MS radio + scaled solver/shield/cert)
        toams_2 = MODALITIES["ToA-MS"].latency_ms * 1.65
        MIN_FALLBACK_RESERVE_MS = max(
            orig_vals[8],
            np.ceil((toams_2 + SOLVER_CPU_MS["RANSAC-NLOS"] + SHIELD_WORST_CPU_MS + CERTIFY_CPU_MS + 1.5) * 2.0) / 2.0,
        )
        yield
    finally:
        SOLVER_CPU_MS.clear()
        SOLVER_CPU_MS.update(orig_sol)
        RULE_CPU_MS = _wsn_env_mod.RULE_CPU_MS = orig_vals[0]
        BANDIT_CPU_MS = _wsn_env_mod.BANDIT_CPU_MS = orig_vals[1]
        _wsn_env_mod.JSON_PARSE_CPU_MS = _pi_mod.JSON_PARSE_CPU_MS = orig_vals[2]
        SHIELD_BASE_CPU_MS = _rv_mod.SHIELD_BASE_CPU_MS = orig_vals[3]
        _rv_mod.SHIELD_FALLBACK_EXTRA_CPU_MS = orig_vals[4]
        SHIELD_WORST_CPU_MS = _rv_mod.SHIELD_WORST_CPU_MS = orig_vals[5]
        CERTIFY_CPU_MS = _rv_mod.CERTIFY_CPU_MS = orig_vals[6]
        D_MIN_ADMISSION_MS = _rv_mod.D_MIN_ADMISSION_MS = orig_vals[7]
        MIN_FALLBACK_RESERVE_MS = orig_vals[8]


@dataclass
class RoundActionLog:
    method: str
    target_idx: int
    round_idx: int
    source: str
    raw_json: str
    parse_status: str
    shield_reason: str
    used_fallback: bool
    approved_anchors: str
    modality: str
    solver: str
    use_coop: bool
    elapsed_ms_after: float
    residual_score_m: float
    uncertainty_scale_m: float


@dataclass
class NodeOutcome:
    target_idx: int
    true_pos: np.ndarray
    est_pos: np.ndarray
    error_m: float
    uncertainty_scale_m: float
    residual_score_m: float
    has_estimate: bool
    accepted: bool
    conformal_radius_m: float
    covered: bool
    own_ranging_energy_mj: float
    relay_service_energy_mj: float
    total_node_energy_mj: float
    node_budget_violated: bool
    anchor_budget_violated_on_node: bool
    deadline_violated: bool
    total_latency_ms: float
    packets: int
    remeasurements: int
    used_coop: bool
    planner_calls: int
    planner_timeouts: int
    schema_errors: int
    edge_cpu_ms: float
    edge_energy_mj: float
    shield_interventions: int
    final_status: str


@dataclass
class TrialMetrics:
    method: str
    n_targets: int
    n_reliable: int
    n_accepted: int
    n_accepted_error: int
    rmse_all_m: float
    rmse_accepted_m: float
    p95_error_all_m: float
    p95_error_accepted_m: float
    completion_rate: float
    acceptance_rate: float
    joint_accepted_error_rate: float
    cond_accepted_error_risk: float
    coverage_rate: float
    coverage_accepted: float
    total_sensor_energy_mj: float
    energy_per_success_mj: float
    mean_max_node_energy_mj: float
    max_anchor_energy_mj: float
    total_packets: int
    avg_remeasurements: float
    coop_usage_rate: float
    entity_budget_viol_rate: float
    node_budget_viol_rate: float
    deadline_violation_rate: float
    total_planner_calls: int
    avg_planner_calls: float
    planner_timeout_rate: float
    schema_error_rate: float
    mean_latency_ms: float
    p95_latency_ms: float
    mean_edge_cpu_ms: float
    total_edge_energy_mj: float
    shield_intervention_rate: float


def _execute_plan_measurements(
    rng: np.random.Generator,
    scenario: WSNScenario,
    target_idx: int,
    plan: LocalizationPlan,
    eligible_neighbors: Dict[int, Tuple[np.ndarray, float]],
    ref_pos_list: List[np.ndarray],
    ranges_list: List[float],
    sigmas_list: List[float],
    queried_anchors: List[int],
    anchor_energy_used: np.ndarray,
    node_energy_used: np.ndarray,
    relay_energy_used: np.ndarray,
    arq_retry_prob: float = 0.0,
    arq_rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, int, bool, bool]:
    spec = MODALITIES[plan.modality]
    anc_viol = False
    extra_e_node = 0.0
    extra_t_radio = 0.0
    extra_pkts = 0
    for a in plan.anchor_indices:
        meas, sig = simulate_range_measurement(rng, scenario, target_idx, a, plan.modality)
        ref_pos_list.append(scenario.anchors[a])
        ranges_list.append(meas)
        sigmas_list.append(sig)
        queried_anchors.append(a)
        n_tx = 1 + (1 if (arq_retry_prob > 0.0 and arq_rng is not None and arq_rng.random() < arq_retry_prob) else 0)
        anchor_energy_used[a] += spec.e_anchor_mj * n_tx
        if n_tx > 1:
            extra_e_node += spec.e_node_mj * (n_tx - 1)
            extra_t_radio += 0.65 * spec.latency_ms * (n_tx - 1)
            extra_pkts += spec.packets * (n_tx - 1)
        if anchor_energy_used[a] > scenario.anchor_budgets_mj[a] + 1e-6:
            anc_viol = True

    did_coop = False
    if plan.use_coop and plan.coop_node_idx is not None and plan.coop_node_idx in eligible_neighbors:
        nb_idx = plan.coop_node_idx
        nb_est_pos, nb_unc = eligible_neighbors[nb_idx]
        nb_true_pos = scenario.targets[nb_idx]
        meas, eff_sig = simulate_range_measurement(
            rng, scenario, target_idx, -1, "Coop",
            coop_true_pos=nb_true_pos,
            coop_uncertainty_proxy_m=nb_unc,
            is_coop=True,
            coop_node_idx=nb_idx,
        )
        ref_pos_list.append(nb_est_pos)
        ranges_list.append(meas)
        sigmas_list.append(eff_sig)
        n_tx_c = 1 + (1 if (arq_retry_prob > 0.0 and arq_rng is not None and arq_rng.random() < arq_retry_prob) else 0)
        relay_e = MODALITIES["Coop"].e_anchor_mj * n_tx_c
        node_energy_used[nb_idx] += relay_e
        relay_energy_used[nb_idx] += relay_e
        if n_tx_c > 1:
            extra_e_node += MODALITIES["Coop"].e_node_mj * (n_tx_c - 1)
            extra_t_radio += MODALITIES["Coop"].latency_ms * (n_tx_c - 1)
            extra_pkts += MODALITIES["Coop"].packets * (n_tx_c - 1)
        did_coop = True

    e_node, _, _, t_radio_plus_solver, packets = estimate_plan_cost(plan, include_verifier_overhead=False)
    t_radio = t_radio_plus_solver - SOLVER_CPU_MS.get(plan.solver, SOLVER_CPU_MS["RANSAC-NLOS"]) + extra_t_radio
    e_node_tot = e_node + extra_e_node
    node_energy_used[target_idx] += e_node_tot
    return e_node_tot, t_radio, packets + extra_pkts, anc_viol, did_coop


def _trajectory_done(
    res_score: float,
    scale: float,
    stop_res_m: float = TRAJ_STOP_RES_M,
    stop_scale_m: float = TRAJ_STOP_SCALE_M,
) -> bool:
    return (res_score <= stop_res_m) and (scale <= stop_scale_m)


def run_method_on_scenario(
    method: str,
    scenario: WSNScenario,
    verifier: RuntimeVerifier,
    rng: np.random.Generator,
    planner_profile: Optional[PlannerProfile] = None,
    ablation_flags: Optional[Dict[str, bool]] = None,
    return_node_logs: bool = False,
    return_round_logs: bool = False,
    stop_res_m: float = TRAJ_STOP_RES_M,
    stop_scale_m: float = TRAJ_STOP_SCALE_M,
    pilot_q_stop_val: Optional[float] = None,
    node_order: Optional[np.ndarray] = None,
    coop_res_m: float = COOP_ELIGIBLE_RES_M,
    coop_scale_m: float = COOP_ELIGIBLE_SCALE_M,
    arq_retry_prob: float = 0.0,
    cost_reserve_mult: float = 1.0,
    cem_profile: Optional[CEMPlannerProfile] = None,
) -> Tuple[TrialMetrics, Optional[List[NodeOutcome]], Optional[List[RoundActionLog]]]:
    if planner_profile is None:
        planner_profile = PlannerProfile()
    flags = {
        "use_energy_geom_shield": True,
        "use_timeout_guard": True,
        "use_conformal": True,
        "use_fallback": True,
        "use_gating": True,
        "use_context": True,
        "coupled_q_stop": False,
        "no_early_stop": False,
    }
    if ablation_flags:
        flags.update(ablation_flags)

    def _should_stop_loop(res_val: float, scale_val: float) -> bool:
        if flags["no_early_stop"]:
            return False
        if pilot_q_stop_val is not None:
            if np.isinf(pilot_q_stop_val) and pilot_q_stop_val > 0:
                return False
            return (pilot_q_stop_val * scale_val) <= verifier.target_radius_m
        if flags["coupled_q_stop"]:
            if np.isinf(verifier.q_hat) and verifier.q_hat > 0:
                return False
            return (verifier.q_hat * scale_val) <= verifier.target_radius_m
        return _trajectory_done(res_val, scale_val, stop_res_m=stop_res_m, stop_scale_m=stop_scale_m)

    planner = UntrustedStochasticPlanner(planner_profile)
    cem_planner = StochasticCEMPlanner(cem_profile)
    adv_planner = AdversarialDrainPlanner()
    n_targets = len(scenario.targets)
    n_anchors = len(scenario.anchors)

    anchor_energy_used = np.zeros(n_anchors, dtype=float)
    node_energy_used = np.zeros(n_targets, dtype=float)
    relay_energy_used = np.zeros(n_targets, dtype=float)
    eligible_neighbors: Dict[int, Tuple[np.ndarray, float]] = {}

    bandit_A = np.eye(4) * 1.0
    bandit_b = np.zeros(4)

    outcomes: List[NodeOutcome] = []
    round_logs: List[RoundActionLog] = []

    is_verified_family = method in (
        "CIR-Heuristic-RA",
        "Context-Heuristic-RA",
        "Robust-CtxHeur-RA",
        "ProbMix-CtxHeur-RA",
        "CIR-Gated-CtxHeur-RA",
        "Context-Bandit-RA",
        "RA-LOC-Full",
        "RA-LOC-Gated",
        "Oracle-NLOS-RA",
        "Exhaustive-ToAMS-RA",
        "MultiRound-ToAMS-RA",
        "Naive-RTA-CP",
        "CEM-Naive-RTA-CP",
        "MultiParty-Abort-USP",
        "MultiParty-Abort-CEM",
        "RA-LOC-Full-CEM",
        "RA-LOC-Gated-CEM",
        "Fast-Path-Only-RA",
        "Always-Simplex-RA",
        "Gated-Simplex-RA",
        "RA-LOC-Full-AdvDrain",
        "RA-LOC-Full-Quota-AdvDrain",
        "RA-LOC-Gated-AdvDrain",
        "RA-LOC-Quota-AdvDrain",
    )

    target_iter = list(range(n_targets)) if node_order is None else [int(x) for x in node_order]
    arq_rng = np.random.default_rng(91026 + n_targets) if arq_retry_prob > 0.0 else None

    for step_ord_idx, i in enumerate(target_iter):
        budget_i = float(scenario.node_budgets_mj[i])
        deadline_i = float(scenario.deadlines_ms[i])
        approx = scenario.prior_positions[i].copy()

        own_e = 0.0
        elapsed_ms = 0.0
        packets = 0
        remeas = 0
        used_coop_i = False
        planner_calls = 0
        planner_timeouts = 0
        schema_errs = 0
        edge_cpu = 0.0
        edge_e = 0.0
        shield_hits = 0
        anc_viol_i = False
        final_status = "ABSTAINED"

        ref_pos_list: List[np.ndarray] = []
        ranges_list: List[float] = []
        sigmas_list: List[float] = []
        queried_anchors: List[int] = []

        est_pos = approx.copy()
        last_res = float("inf")
        last_scale = float("inf")
        has_est = False
        accepted = False
        conf_radius = float("inf")

        # Admission check for physically infeasible deadlines D_i < D_MIN_ADMISSION_MS
        if is_verified_family and flags["use_energy_geom_shield"] and deadline_i < D_MIN_ADMISSION_MS - 1e-9:
            err_m = float(np.linalg.norm(est_pos - scenario.targets[i]))
            cov = is_covered_extended(False, err_m, float("inf"), verifier.q_hat)
            rad = float("inf") if (np.isinf(verifier.q_hat) and verifier.q_hat > 0) else 0.0
            outcomes.append(
                NodeOutcome(
                    i, scenario.targets[i], est_pos, err_m, float("inf"), float("inf"), False,
                    False, rad, cov, 0.0, 0.0, 0.0, False, False, False,
                    0.0, 0, 0, False, 0, 0, 0, 0.0, 0.0, 0, "INFEASIBLE_DEADLINE"
                )
            )
            continue

        def _shield_and_exec(
            raw_plan: Optional[LocalizationPlan],
            rnd_idx: int,
            src_label: str,
            raw_json_str: str,
            parse_st: str,
            rule_overhead_ms: float,
            use_shield: bool,
            use_fb: bool,
            max_anchor_draw_mj: Optional[float] = None,
            count_fb_as_intervention: bool = True,
        ) -> bool:
            nonlocal own_e, elapsed_ms, packets, remeas, used_coop_i, edge_cpu, shield_hits, anc_viol_i
            nonlocal est_pos, last_res, last_scale, has_est

            if use_shield:
                needed_ctrl = rule_overhead_ms + (SHIELD_WORST_CPU_MS if use_fb else SHIELD_BASE_CPU_MS)
                if (deadline_i - elapsed_ms) < needed_ctrl - 1e-9:
                    if return_round_logs:
                        round_logs.append(RoundActionLog(
                            method, i, rnd_idx, src_label, raw_json_str, parse_st,
                            "PRE_RESERVE_TIME_ABORT", False, "", "", "", False, elapsed_ms, last_res, last_scale
                        ))
                    return False

            elapsed_ms += rule_overhead_ms
            edge_cpu += rule_overhead_ms

            if raw_plan is None:
                if (not use_shield) or (not use_fb):
                    return False
                raw_plan = LocalizationPlan([], "ToA", "Huber-IRLS")

            if use_shield:
                sh = verifier.shield_plan(
                    raw_plan, scenario, i,
                    budget_i - node_energy_used[i],
                    scenario.anchor_budgets_mj - anchor_energy_used,
                    scenario.node_budgets_mj - node_energy_used,
                    deadline_i - elapsed_ms,
                    est_pos, queried_anchors, eligible_neighbors,
                    enable_fallback=use_fb,
                    cost_reserve_mult=cost_reserve_mult,
                    max_anchor_draw_mj=max_anchor_draw_mj,
                )
                elapsed_ms += sh.verifier_cpu_ms
                edge_cpu += sh.verifier_cpu_ms
                if sh.used_fallback and count_fb_as_intervention:
                    shield_hits += 1
                if sh.approved_plan is None:
                    if return_round_logs:
                        round_logs.append(RoundActionLog(
                            method, i, rnd_idx, src_label, raw_json_str, parse_st,
                            sh.rejection_reason, sh.used_fallback, "", "", "", False, elapsed_ms, last_res, last_scale
                        ))
                    return False
                exec_plan = sh.approved_plan
                sh_reason = sh.rejection_reason
                sh_fb = sh.used_fallback
            else:
                valid_anc = [a for a in raw_plan.anchor_indices if 0 <= a < n_anchors and a not in queried_anchors]
                if not valid_anc and not (raw_plan.use_coop and raw_plan.coop_node_idx in eligible_neighbors):
                    return False
                exec_plan = LocalizationPlan(valid_anc, raw_plan.modality, raw_plan.solver, raw_plan.use_coop, raw_plan.coop_node_idx)
                sh_reason = "UNSHIELDED"
                sh_fb = False

            e_n, t_r, pkts, av, did_coop = _execute_plan_measurements(
                rng, scenario, i, exec_plan, eligible_neighbors,
                ref_pos_list, ranges_list, sigmas_list, queried_anchors,
                anchor_energy_used, node_energy_used, relay_energy_used,
                arq_retry_prob=arq_retry_prob, arq_rng=arq_rng,
            )
            anc_viol_i = anc_viol_i or av
            used_coop_i = used_coop_i or did_coop
            est_pos, res_s, _, cpu_s = run_solver(
                exec_plan.solver, np.array(ref_pos_list), np.array(ranges_list), np.array(sigmas_list), scenario.field_size
            )
            own_e += e_n
            # CERTIFY_CPU_MS covers the physical stop check + final post-trajectory scalar gate comparison
            elapsed_ms += t_r + cpu_s + CERTIFY_CPU_MS
            edge_cpu += cpu_s + CERTIFY_CPU_MS
            packets += pkts
            if rnd_idx > 0:
                remeas += 1
            last_res = res_s
            last_scale = verifier.compute_uncertainty_scale(est_pos, np.array(ref_pos_list), np.array(sigmas_list), res_s)
            has_est = True

            if return_round_logs:
                round_logs.append(RoundActionLog(
                    method, i, rnd_idx, src_label, raw_json_str, parse_st,
                    sh_reason, sh_fb, str(exec_plan.anchor_indices), exec_plan.modality,
                    exec_plan.solver, did_coop, round(elapsed_ms, 3), round(last_res, 4), round(last_scale, 4)
                ))
            return True

        if method == "Static-WLS":
            dists = np.linalg.norm(scenario.anchors - approx[None, :], axis=1)
            plan = LocalizationPlan(list(np.argsort(dists)[:4]), "ToA", "WLS")
            _shield_and_exec(plan, 0, "STATIC", "", "NA", 0.0, False, False)
            conf_radius = verifier.q_hat * last_scale if has_est else float("inf")
            accepted = has_est
            final_status = "UNVERIFIED_ACCEPT"

        elif method == "CRLB-Greedy":
            cir_w = 1.0 / (0.25 + scenario.cir_skew_matrix[i])
            for rnd in range(3):
                avail = [a for a in range(n_anchors) if a not in queried_anchors]
                k_pick = 4 if rnd == 0 else 2
                if node_energy_used[i] + k_pick * MODALITIES["ToA"].e_node_mj > budget_i * 1.08 and rnd > 0:
                    break
                if len(avail) < k_pick:
                    break
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, k_pick, link_weights=cir_w)
                solver = "RANSAC-NLOS" if len(queried_anchors) + len(ancs) >= 5 else "Huber-IRLS"
                ok = _shield_and_exec(LocalizationPlan(ancs, "ToA", solver), rnd, "CRLB", "", "NA", RULE_CPU_MS, False, False)
                if not ok or last_res <= 1.25:
                    break
            conf_radius = verifier.q_hat * last_scale if has_est else float("inf")
            accepted = has_est
            final_status = "UNVERIFIED_ACCEPT"

        elif method == "CIR-Heuristic-RA":
            cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
            for rnd in range(3):
                avail = [
                    a for a in range(n_anchors)
                    if a not in queried_anchors and (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
                ]
                if not avail:
                    break
                k_pick = 4 if rnd == 0 else 2
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(k_pick, len(avail)), link_weights=cir_w)
                solver = "RANSAC-NLOS" if len(queried_anchors) + len(ancs) >= 5 else "Huber-IRLS"
                ok = _shield_and_exec(LocalizationPlan(ancs, "ToA", solver), rnd, "CIR_RULE", "", "NA", RULE_CPU_MS, True, True)
                if not ok or _should_stop_loop(last_res, last_scale):
                    break

        elif method == "Context-Heuristic-RA":
            fused_risk = 0.72 * scenario.context_advisory_scores[i] + 0.28 * scenario.cir_skew_matrix[i]
            for rnd in range(3):
                raw_plan = deterministic_context_plan(
                    scenario, i, est_pos,
                    budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                    scenario.node_budgets_mj - node_energy_used,
                    deadline_i - elapsed_ms, queried_anchors, eligible_neighbors, fused_risk,
                )
                ok = _shield_and_exec(raw_plan, rnd, "CTX_RULE", "", "NA", RULE_CPU_MS, True, True)
                if not ok or _should_stop_loop(last_res, last_scale):
                    break

        elif method == "Robust-CtxHeur-RA":
            # M6 Deterministic Context-Reliability / Disagreement Fallback Rule (0 USP calls):
            # Checks empirical correlation between advisory vector a_i and physical CIR skew c_i;
            # falls back deterministically to pure CIR risk when |corr| < 0.22 (or post-Round-0 residual > 1.35 m).
            adv_i = scenario.context_advisory_scores[i]
            cir_i = scenario.cir_skew_matrix[i]
            std_a, std_c = float(np.std(adv_i)), float(np.std(cir_i))
            corr_ac = float(np.corrcoef(adv_i, cir_i)[0, 1]) if (std_a > 1e-6 and std_c > 1e-6) else 0.0
            trust_ctx = corr_ac >= 0.22
            for rnd in range(3):
                active_risk = (0.72 * adv_i + 0.28 * cir_i) if trust_ctx else cir_i.copy()
                raw_plan = deterministic_context_plan(
                    scenario, i, est_pos,
                    budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                    scenario.node_budgets_mj - node_energy_used,
                    deadline_i - elapsed_ms, queried_anchors, eligible_neighbors, active_risk,
                )
                ok = _shield_and_exec(raw_plan, rnd, "ROBUST_CTX_RULE", "", "NA", RULE_CPU_MS, True, True)
                if not ok or _should_stop_loop(last_res, last_scale):
                    break
                if rnd == 0 and last_res > 1.35:
                    trust_ctx = False

        elif method == "ProbMix-CtxHeur-RA":
            # M6 Non-USP Probabilistic CIR-Switching Control (0 USP calls, 0 gateway latency):
            # Matches the USP surrogate's ~28% non-nominal/fallback switching probability directly inside a 0.2 ms rule.
            adv_i = scenario.context_advisory_scores[i]
            cir_i = scenario.cir_skew_matrix[i]
            for rnd in range(3):
                use_pure_cir = bool(rng.random() < 0.28)
                active_risk = cir_i.copy() if use_pure_cir else (0.72 * adv_i + 0.28 * cir_i)
                raw_plan = deterministic_context_plan(
                    scenario, i, est_pos,
                    budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                    scenario.node_budgets_mj - node_energy_used,
                    deadline_i - elapsed_ms, queried_anchors, eligible_neighbors, active_risk,
                )
                ok = _shield_and_exec(raw_plan, rnd, "PROBMIX_CTX_RULE", "", "NA", RULE_CPU_MS, True, True)
                if not ok or _should_stop_loop(last_res, last_scale):
                    break

        elif method == "Oracle-NLOS-RA":
            # Privileged ground-truth channel oracle (M5): knows exact binary NLOS/fault indicator
            oracle_risk = np.array(
                [1.0 if bool(scenario.nlos_matrix[i, a]) else 0.0 for a in range(n_anchors)],
                dtype=float,
            )
            for rnd in range(3):
                raw_plan = deterministic_context_plan(
                    scenario, i, est_pos,
                    budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                    scenario.node_budgets_mj - node_energy_used,
                    deadline_i - elapsed_ms, queried_anchors, eligible_neighbors, oracle_risk,
                )
                ok = _shield_and_exec(raw_plan, rnd, "ORACLE_NLOS", "", "NA", RULE_CPU_MS, True, True)
                if not ok or _should_stop_loop(last_res, last_scale):
                    break

        elif method in ("Exhaustive-ToAMS-RA", "MultiRound-ToAMS-RA"):
            # High-energy high-accuracy endpoint (M5): prioritizes ToA-MS + RANSAC without early stop up to budget
            cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
            for rnd in range(3):
                rem_e_now = budget_i - node_energy_used[i]
                if rem_e_now < MODALITIES["RSSI"].e_node_mj:
                    break
                avail = [
                    a for a in range(n_anchors)
                    if a not in queried_anchors and (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA-MS"].e_anchor_mj
                ]
                if not avail:
                    avail = [
                        a for a in range(n_anchors)
                        if a not in queried_anchors and (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
                    ]
                if not avail:
                    break
                k_pick = 3 if rnd == 0 else 2
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(k_pick, len(avail)), link_weights=cir_w)
                solver = "RANSAC-NLOS" if len(queried_anchors) + len(ancs) >= 4 else "Huber-IRLS"
                ok = _shield_and_exec(LocalizationPlan(ancs, "ToA-MS", solver), rnd, "EXH_TOAMS", "", "NA", RULE_CPU_MS, True, True)
                if not ok:
                    break

        elif method == "Fast-Path-Only-RA":
            # M1 Isolation Baseline: Stage 0 fast-path ONLY (0 planner calls, no follow-up rounds)
            cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
            avail = [
                a for a in range(n_anchors)
                if (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
            ]
            if avail:
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                _shield_and_exec(LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_ONLY", "", "NA", RULE_CPU_MS, True, True)

        elif method == "Always-Simplex-RA":
            # M1 Isolation Baseline: Pure deterministic Simplex-style fallback controller across up to 3 rounds (0 planner calls)
            for rnd in range(3):
                rem_e = budget_i - node_energy_used[i]
                rem_t = deadline_i - elapsed_ms
                if rem_e < MODALITIES["RSSI"].e_node_mj or rem_t < SHIELD_WORST_CPU_MS - 1e-9:
                    break
                ok = _shield_and_exec(
                    None, rnd, "ALWAYS_SIMPLEX", "", "NA", 0.0, True, True, count_fb_as_intervention=False
                )
                if not ok or _should_stop_loop(last_res, last_scale):
                    break

        elif method == "Gated-Simplex-RA":
            # M1 Isolation Baseline: Stage 0 fast-path + deterministic Simplex-style fallback on follow-up rounds (0 planner calls)
            cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
            avail = [
                a for a in range(n_anchors)
                if (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
            ]
            if avail:
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                _shield_and_exec(LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_CIR", "", "NA", RULE_CPU_MS, True, True)
            if not (has_est and _should_stop_loop(last_res, last_scale)):
                for rnd in range(1, 3):
                    rem_e = budget_i - node_energy_used[i]
                    rem_t = deadline_i - elapsed_ms
                    if rem_e < MODALITIES["RSSI"].e_node_mj or rem_t < SHIELD_WORST_CPU_MS - 1e-9:
                        break
                    ok = _shield_and_exec(
                        None, rnd, "GATED_SIMPLEX", "", "NA", 0.0, True, True, count_fb_as_intervention=False
                    )
                    if not ok or _should_stop_loop(last_res, last_scale):
                        break

        elif method in (
            "AdvDrain-Unverified",
            "RA-LOC-Full-AdvDrain",
            "RA-LOC-Full-Quota-AdvDrain",
            "RA-LOC-Gated-AdvDrain",
            "RA-LOC-Quota-AdvDrain",
        ):
            # M2 Strategic Greedy-Anchor-Drain Adversary Evaluation
            is_unv_adv = method == "AdvDrain-Unverified"
            use_fast_path_adv = method in ("RA-LOC-Gated-AdvDrain", "RA-LOC-Quota-AdvDrain")
            use_quota_adv = method in ("RA-LOC-Full-Quota-AdvDrain", "RA-LOC-Quota-AdvDrain")
            n_rem_nodes = max(1, n_targets - step_ord_idx)
            # Progressive fair shared-anchor budget quota per target node (expressed in multiples of ToA anchor cost)
            e_toa_anc = MODALITIES["ToA"].e_anchor_mj * cost_reserve_mult
            rem_pool_mj = float(np.sum(np.maximum(scenario.anchor_budgets_mj - anchor_energy_used, 0.0)))
            node_anc_quota_total = (
                min(6.05 * e_toa_anc, max(4.05 * e_toa_anc, 0.90 * rem_pool_mj / n_rem_nodes))
                if use_quota_adv else None
            )
            anc_drawn_by_node_i = 0.0
            start_rnd = 0

            if use_fast_path_adv:
                cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
                if use_quota_adv:
                    rem_arr = np.maximum(scenario.anchor_budgets_mj - anchor_energy_used, 0.0)
                    cir_w = cir_w * (0.35 + 0.65 * (rem_arr / max(float(np.max(rem_arr)), 1e-6)))
                avail = [
                    a for a in range(n_anchors)
                    if (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj * cost_reserve_mult
                ]
                if avail:
                    anc_before = anchor_energy_used.copy()
                    ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                    q_rem = (node_anc_quota_total - anc_drawn_by_node_i) if node_anc_quota_total is not None else None
                    _shield_and_exec(
                        LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_CIR", "", "NA",
                        RULE_CPU_MS, True, True, max_anchor_draw_mj=q_rem,
                    )
                    anc_drawn_by_node_i += float(np.sum(anchor_energy_used - anc_before))
                start_rnd = 1

            if is_unv_adv or not (has_est and _should_stop_loop(last_res, last_scale)):
                for rnd in range(start_rnd, 3):
                    rem_e_true = budget_i - node_energy_used[i]
                    rem_t = deadline_i - elapsed_ms
                    if not is_unv_adv:
                        if rem_e_true < MODALITIES["RSSI"].e_node_mj or rem_t < SHIELD_WORST_CPU_MS - 1e-9:
                            break
                        timeout_b = rem_t - MIN_FALLBACK_RESERVE_MS
                        can_call = timeout_b > 35.0
                    else:
                        timeout_b = None
                        can_call = True

                    raw_plan = None
                    raw_js = ""
                    st_p = "BYPASSED"
                    if can_call:
                        raw_plan, lat_p, cpu_p, e_p, st_p, raw_js = adv_planner.propose_with_timeout(
                            rng, scenario, i, est_pos,
                            rem_e_true,
                            scenario.anchor_budgets_mj - anchor_energy_used,
                            scenario.node_budgets_mj - node_energy_used,
                            rem_t, queried_anchors, eligible_neighbors,
                            timeout_ms=timeout_b,
                            shield_compliant=(not is_unv_adv),
                        )
                        planner_calls += 1
                        elapsed_ms += lat_p
                        edge_cpu += cpu_p
                        edge_e += e_p
                        if st_p == "PLANNER_TIMEOUT":
                            planner_timeouts += 1
                        elif raw_plan is None:
                            schema_errs += 1

                    if is_unv_adv:
                        if raw_plan is None:
                            break
                        ok = _shield_and_exec(raw_plan, rnd, "ADV_UNVER", raw_js, st_p, 0.0, False, False)
                        if not ok:
                            break
                    else:
                        anc_before = anchor_energy_used.copy()
                        q_rem = max(0.0, node_anc_quota_total - anc_drawn_by_node_i) if node_anc_quota_total is not None else None
                        ok = _shield_and_exec(
                            raw_plan, rnd, "ADV_JSON", raw_js, st_p, 0.0, True, True, max_anchor_draw_mj=q_rem
                        )
                        anc_drawn_by_node_i += float(np.sum(anchor_energy_used - anc_before))
                        if not ok or _should_stop_loop(last_res, last_scale):
                            break

            if is_unv_adv:
                conf_radius = verifier.q_hat * last_scale if has_est else float("inf")
                accepted = has_est
                final_status = "UNVERIFIED_ACCEPT" if accepted else "SCHEMA_ABORT"

        elif method == "CIR-Gated-CtxHeur-RA":
            cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
            avail = [
                a for a in range(n_anchors)
                if (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
            ]
            if avail:
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                _shield_and_exec(LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_CIR", "", "NA", RULE_CPU_MS, True, True)

            if not (has_est and _should_stop_loop(last_res, last_scale)):
                fused_risk = 0.72 * scenario.context_advisory_scores[i] + 0.28 * scenario.cir_skew_matrix[i]
                for rnd in range(1, 3):
                    raw_plan = deterministic_context_plan(
                        scenario, i, est_pos,
                        budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                        scenario.node_budgets_mj - node_energy_used,
                        deadline_i - elapsed_ms, queried_anchors, eligible_neighbors, fused_risk,
                    )
                    ok = _shield_and_exec(raw_plan, rnd, "GATED_CTX_RULE", "", "NA", RULE_CPU_MS, True, True)
                    if not ok or _should_stop_loop(last_res, last_scale):
                        break

        elif method == "Context-Bandit-RA":
            A_inv = np.linalg.inv(bandit_A)
            theta = A_inv @ bandit_b
            pred_risk = np.zeros(n_anchors)
            feats_all = np.zeros((n_anchors, 4))
            for a in range(n_anchors):
                d_norm = float(np.linalg.norm(approx - scenario.anchors[a])) / scenario.field_size
                x_f = np.array([1.0, float(scenario.cir_skew_matrix[i, a]), float(scenario.context_advisory_scores[i, a]), d_norm])
                feats_all[a] = x_f
                ucb = float(theta @ x_f + 0.30 * np.sqrt(x_f @ A_inv @ x_f))
                pred_risk[a] = float(1.0 / (1.0 + np.exp(1.5 * ucb)))

            for rnd in range(3):
                raw_plan = deterministic_context_plan(
                    scenario, i, est_pos,
                    budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                    scenario.node_budgets_mj - node_energy_used,
                    deadline_i - elapsed_ms, queried_anchors, eligible_neighbors, pred_risk,
                )
                ok = _shield_and_exec(raw_plan, rnd, "BANDIT_RULE", "", "NA", BANDIT_CPU_MS, True, True)
                if not ok:
                    break
                diffs = est_pos[None, :] - np.array(ref_pos_list)
                dists = np.maximum(np.linalg.norm(diffs, axis=1), 1e-4)
                res_vec = np.array(ranges_list) - dists
                for idx_q, a_id in enumerate(queried_anchors):
                    if idx_q < len(res_vec):
                        reward = 1.0 if abs(float(res_vec[idx_q])) < 1.2 else -0.8
                        xf = feats_all[a_id]
                        bandit_A += np.outer(xf, xf)
                        bandit_b += reward * xf
                if _should_stop_loop(last_res, last_scale):
                    break

        elif method in ("Unverified-USP", "Unverified-USP-3R", "Unverified-USP-3R-DualStop", "Unverified-Gated-USP-3R"):
            prev_res = None
            start_rnd = 0
            max_rnds = 2 if method == "Unverified-USP" else 3
            use_dual_stop = method in ("Unverified-USP-3R-DualStop", "Unverified-Gated-USP-3R")

            if method == "Unverified-Gated-USP-3R":
                cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
                avail = list(range(n_anchors))
                ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                _shield_and_exec(LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_UNVER", "", "NA", RULE_CPU_MS, False, False)
                prev_res = last_res if has_est else None
                start_rnd = 1

            if not (method == "Unverified-Gated-USP-3R" and has_est and _trajectory_done(last_res, last_scale)):
                for rnd in range(start_rnd, max_rnds):
                    plan, lat_p, cpu_p, e_p, status_p, raw_js = planner.propose_with_timeout(
                        rng, scenario, i, est_pos,
                        budget_i - node_energy_used[i], scenario.anchor_budgets_mj - anchor_energy_used,
                        scenario.node_budgets_mj - node_energy_used,
                        deadline_i - elapsed_ms, queried_anchors, prev_res, eligible_neighbors,
                        timeout_ms=None, use_context=True,
                    )
                    planner_calls += 1
                    elapsed_ms += lat_p
                    edge_cpu += cpu_p
                    edge_e += e_p
                    if plan is None:
                        schema_errs += 1
                        break
                    ok = _shield_and_exec(plan, rnd, "USP_UNVER", raw_js, status_p, 0.0, False, False)
                    if not ok:
                        break
                    prev_res = last_res
                    if use_dual_stop:
                        if _trajectory_done(last_res, last_scale):
                            break
                    else:
                        if last_res <= 1.75:
                            break
            conf_radius = verifier.q_hat * last_scale if has_est else float("inf")
            accepted = has_est
            final_status = "UNVERIFIED_ACCEPT" if accepted else "SCHEMA_ABORT"

        elif method in ("RA-LOC-Full", "RA-LOC-Gated"):
            use_fast_path = (method == "RA-LOC-Gated") and flags["use_gating"]
            use_sh = flags["use_energy_geom_shield"]
            use_to = flags["use_timeout_guard"]
            use_fb = flags["use_fallback"]
            prev_res = None
            start_rnd = 0

            if use_fast_path:
                cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
                avail = [
                    a for a in range(n_anchors)
                    if (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
                ]
                if avail:
                    ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                    _shield_and_exec(LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_CIR", "", "NA", RULE_CPU_MS, use_sh, use_fb)
                    prev_res = last_res if has_est else None
                start_rnd = 1

            if not (has_est and _should_stop_loop(last_res, last_scale)):
                for rnd in range(start_rnd, 3):
                    rem_e = budget_i - node_energy_used[i]
                    rem_t = deadline_i - elapsed_ms
                    if use_sh and rem_e < MODALITIES["RSSI"].e_node_mj:
                        break
                    if use_sh and rem_t < (SHIELD_WORST_CPU_MS if use_fb else SHIELD_BASE_CPU_MS) - 1e-9:
                        break

                    timeout_budget = rem_t - MIN_FALLBACK_RESERVE_MS
                    should_call_planner = (not use_to) or (
                        timeout_budget >= min(planner_profile.latency_mean_ms, 0.75 * planner_profile.latency_mean_ms + 30.0)
                        and timeout_budget > 35.0
                    )

                    raw_plan: Optional[LocalizationPlan] = None
                    raw_js = ""
                    status_p = "BYPASSED_LATENCY_GUARD"
                    if should_call_planner:
                        eff_timeout = timeout_budget if use_to else None
                        raw_plan, lat_p, cpu_p, e_p, status_p, raw_js = planner.propose_with_timeout(
                            rng, scenario, i, est_pos,
                            rem_e, scenario.anchor_budgets_mj - anchor_energy_used,
                            scenario.node_budgets_mj - node_energy_used,
                            rem_t, queried_anchors, prev_res, eligible_neighbors,
                            timeout_ms=eff_timeout, use_context=flags["use_context"],
                        )
                        planner_calls += 1
                        elapsed_ms += lat_p
                        edge_cpu += cpu_p
                        edge_e += e_p
                        if status_p == "PLANNER_TIMEOUT":
                            planner_timeouts += 1
                        elif raw_plan is None:
                            schema_errs += 1

                    ok = _shield_and_exec(raw_plan, rnd, "USP_JSON", raw_js, status_p, 0.0, use_sh, use_fb)
                    if not ok:
                        break
                    prev_res = last_res
                    if _should_stop_loop(last_res, last_scale):
                        break

        elif method in (
            "CEM-Unverified",
            "CEM-Naive-RTA-CP",
            "Naive-RTA-CP",
            "MultiParty-Abort-USP",
            "MultiParty-Abort-CEM",
            "RA-LOC-Full-CEM",
            "RA-LOC-Gated-CEM",
        ):
            is_cem = "CEM" in method
            is_naive_rta = method in ("CEM-Naive-RTA-CP", "Naive-RTA-CP")
            is_mp_abort = method in ("MultiParty-Abort-USP", "MultiParty-Abort-CEM")
            is_unv_cem = method == "CEM-Unverified"
            use_fast_path = (method == "RA-LOC-Gated-CEM") and flags["use_gating"]
            prev_res = None
            start_rnd = 0

            if use_fast_path:
                cir_w = 1.0 / (0.20 + scenario.cir_skew_matrix[i])
                avail = [
                    a for a in range(n_anchors)
                    if (scenario.anchor_budgets_mj[a] - anchor_energy_used[a]) >= MODALITIES["ToA"].e_anchor_mj
                ]
                if avail:
                    ancs = select_d_optimal_anchors(est_pos, avail, scenario.anchors, min(4, len(avail)), link_weights=cir_w)
                    _shield_and_exec(LocalizationPlan(ancs, "ToA", "Huber-IRLS"), 0, "FASTPATH_CIR", "", "NA", RULE_CPU_MS, True, True)
                    prev_res = last_res if has_est else None
                start_rnd = 1

            if not (has_est and (not is_unv_cem) and _should_stop_loop(last_res, last_scale)):
                for rnd in range(start_rnd, 3):
                    rem_e_own = budget_i - own_e
                    rem_e_true = budget_i - node_energy_used[i]
                    rem_t = deadline_i - elapsed_ms

                    if (not is_unv_cem) and (not is_naive_rta):
                        req_ctrl_ms = SHIELD_BASE_CPU_MS if is_mp_abort else SHIELD_WORST_CPU_MS
                        if rem_e_true < MODALITIES["RSSI"].e_node_mj or rem_t < req_ctrl_ms - 1e-9:
                            break
                        timeout_b = rem_t - MIN_FALLBACK_RESERVE_MS
                        if is_cem:
                            can_call = timeout_b > 35.0
                        else:
                            can_call = (
                                timeout_b >= min(planner_profile.latency_mean_ms, 0.75 * planner_profile.latency_mean_ms + 30.0)
                                and timeout_b > 35.0
                            )
                    elif is_naive_rta:
                        # Incomplete single-node diagnostic guard: checks own-energy & unreserved remaining time only
                        if rem_e_own < MODALITIES["RSSI"].e_node_mj or rem_t <= 5.0:
                            break
                        timeout_b = max(5.0, rem_t - 10.0)
                        can_call = True
                    else:
                        timeout_b = None
                        can_call = True

                    raw_plan = None
                    raw_js = ""
                    st_p = "BYPASSED"
                    if can_call:
                        if is_cem:
                            raw_plan, lat_p, cpu_p, e_p, st_p, raw_js = cem_planner.propose_with_timeout(
                                rng, scenario, i, est_pos,
                                rem_e_own if (is_unv_cem or is_naive_rta) else rem_e_true,
                                queried_anchors, rem_t, eligible_neighbors,
                                timeout_ms=timeout_b, use_context=flags["use_context"],
                            )
                        else:
                            raw_plan, lat_p, cpu_p, e_p, st_p, raw_js = planner.propose_with_timeout(
                                rng, scenario, i, est_pos,
                                rem_e_own if is_naive_rta else rem_e_true,
                                scenario.anchor_budgets_mj - anchor_energy_used,
                                scenario.node_budgets_mj - node_energy_used,
                                rem_t, queried_anchors, prev_res, eligible_neighbors,
                                timeout_ms=timeout_b, use_context=flags["use_context"],
                            )
                        planner_calls += 1
                        elapsed_ms += lat_p
                        edge_cpu += cpu_p
                        edge_e += e_p
                        if st_p == "PLANNER_TIMEOUT":
                            planner_timeouts += 1
                        elif raw_plan is None:
                            schema_errs += 1

                    if is_unv_cem:
                        if raw_plan is None:
                            break
                        ok = _shield_and_exec(raw_plan, rnd, "CEM_UNVER", raw_js, st_p, 0.0, False, False)
                        if not ok or last_res <= 1.50:
                            break
                    elif is_naive_rta:
                        # Incomplete single-node guard: checks ONLY target own energy (ignoring relay/anchor ledgers
                        # and verifier CPU overhead) and aborts on rejection without Simplex fallback repair!
                        if raw_plan is None:
                            break
                        valid_anc = [a for a in raw_plan.anchor_indices if 0 <= a < n_anchors and a not in queried_anchors]
                        has_c = bool(raw_plan.use_coop and raw_plan.coop_node_idx in eligible_neighbors and raw_plan.coop_node_idx != i)
                        if (len(queried_anchors) + len(valid_anc) + (1 if has_c else 0)) < 3:
                            shield_hits += 1
                            break
                        cand_p = LocalizationPlan(valid_anc, raw_plan.modality, raw_plan.solver, has_c, raw_plan.coop_node_idx if has_c else None)
                        e_own_est, _, _, t_rs, _ = estimate_plan_cost(cand_p, include_verifier_overhead=False)
                        if (e_own_est > (budget_i - own_e) + 1e-9) or (t_rs > (deadline_i - elapsed_ms) + 1e-9):
                            shield_hits += 1
                            break
                        elapsed_ms += SHIELD_BASE_CPU_MS
                        edge_cpu += SHIELD_BASE_CPU_MS
                        ok = _shield_and_exec(cand_p, rnd, "NAIVE_RTA", raw_js, st_p, 0.0, False, False)
                        if not ok or _should_stop_loop(last_res, last_scale):
                            break
                    elif is_mp_abort:
                        # Complete multi-party pre-reserved shield WITHOUT Simplex fallback (aborts on rejection)
                        ok = _shield_and_exec(raw_plan, rnd, "MP_ABORT", raw_js, st_p, 0.0, True, False)
                        if not ok or _should_stop_loop(last_res, last_scale):
                            break
                    else:
                        ok = _shield_and_exec(raw_plan, rnd, "CEM_RALOC", raw_js, st_p, 0.0, True, True)
                        if not ok or _should_stop_loop(last_res, last_scale):
                            break
                    prev_res = last_res
            if is_unv_cem:
                conf_radius = verifier.q_hat * last_scale if has_est else float("inf")
                accepted = has_est
                final_status = "UNVERIFIED_ACCEPT" if accepted else "SCHEMA_ABORT"
        else:
            raise ValueError(f"Unknown method: {method}")

        if has_est and last_res <= coop_res_m and last_scale <= coop_scale_m:
            eligible_neighbors[i] = (est_pos.copy(), last_scale)

        if is_verified_family:
            cert = verifier.certify_estimate(
                est_pos if has_est else None,
                np.array(ref_pos_list) if has_est else None,
                np.array(sigmas_list) if has_est else None,
                last_res,
                use_conformal=flags["use_conformal"],
                has_estimate=has_est,
            )
            conf_radius = cert.conformal_radius_m
            accepted = cert.accepted
            final_status = cert.reason

        err_m = float(np.linalg.norm(est_pos - scenario.targets[i]))
        covered = is_covered_extended(has_est, err_m, last_scale, verifier.q_hat) if flags["use_conformal"] else bool(has_est and err_m <= conf_radius)
        deadline_viol = elapsed_ms > deadline_i + 1e-6

        outcomes.append(
            NodeOutcome(
                target_idx=i,
                true_pos=scenario.targets[i],
                est_pos=est_pos,
                error_m=err_m,
                uncertainty_scale_m=last_scale,
                residual_score_m=last_res,
                has_estimate=has_est,
                accepted=accepted,
                conformal_radius_m=conf_radius,
                covered=covered,
                own_ranging_energy_mj=own_e,
                relay_service_energy_mj=0.0,
                total_node_energy_mj=0.0,
                node_budget_violated=False,
                anchor_budget_violated_on_node=anc_viol_i,
                deadline_violated=deadline_viol,
                total_latency_ms=elapsed_ms,
                packets=packets,
                remeasurements=remeas,
                used_coop=used_coop_i,
                planner_calls=planner_calls,
                planner_timeouts=planner_timeouts,
                schema_errors=schema_errs,
                edge_cpu_ms=edge_cpu,
                edge_energy_mj=edge_e,
                shield_interventions=shield_hits,
                final_status=final_status,
            )
        )

    if node_order is not None:
        outcomes.sort(key=lambda x: x.target_idx)
    for o in outcomes:
        idx = o.target_idx
        o.relay_service_energy_mj = float(relay_energy_used[idx])
        o.total_node_energy_mj = float(node_energy_used[idx])
        o.node_budget_violated = o.total_node_energy_mj > float(scenario.node_budgets_mj[idx]) + 1e-6

    metrics = _aggregate_trial_metrics(method, scenario, outcomes, anchor_energy_used, verifier.target_radius_m)
    return (
        metrics,
        (outcomes if return_node_logs else None),
        (round_logs if return_round_logs else None),
    )


def calibrate_policy_dtm_cp(
    method: str,
    cal_rng: np.random.Generator,
    n_cal_scenarios: int = 80,
    n_targets: int = 80,
    alpha: float = 0.10,
    target_radius_m: float = 2.6,
    planner_profile: Optional[PlannerProfile] = None,
    ablation_flags: Optional[Dict[str, bool]] = None,
    nlos_severity: float = 0.65,
    context_richness: float = 0.85,
    node_budget_mj: float = 11.5,
    anchor_budget_mj: float = 140.0,
    deadline_ms: float = 480.0,
    prior_std_m: float = 11.0,
    stop_res_m: float = TRAJ_STOP_RES_M,
    stop_scale_m: float = TRAJ_STOP_SCALE_M,
    max_residual_score_m: float = 1.65,
    cem_profile: Optional[CEMPlannerProfile] = None,
) -> Tuple[RuntimeVerifier, np.ndarray]:
    """
    M3 FIX: Uses float('inf') for no-estimate scores and exact order-statistic quantile.
    """
    dummy_v = RuntimeVerifier(alpha=alpha, target_radius_m=target_radius_m, max_residual_score_m=max_residual_score_m)
    scores = []

    for _ in range(n_cal_scenarios):
        sc = generate_scenario(
            cal_rng, n_targets=n_targets, n_anchors=16,
            nlos_severity=nlos_severity, context_richness=context_richness,
            node_budget_mj=node_budget_mj, anchor_budget_mj=anchor_budget_mj,
            deadline_ms=deadline_ms, prior_std_m=prior_std_m,
        )
        run_rng = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
        _, outcomes, _ = run_method_on_scenario(
            method, sc, dummy_v, run_rng,
            planner_profile=planner_profile, ablation_flags=ablation_flags,
            return_node_logs=True, stop_res_m=stop_res_m, stop_scale_m=stop_scale_m,
            cem_profile=cem_profile,
        )
        assert outcomes is not None
        pick = int(cal_rng.integers(0, n_targets))
        o = outcomes[pick]
        score = (o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf")
        scores.append(score)

    scores_arr = np.array(scores, dtype=float)
    verifier = RuntimeVerifier(alpha=alpha, target_radius_m=target_radius_m, max_residual_score_m=max_residual_score_m)
    verifier.set_calibration_scores(scores_arr, alpha=alpha)
    return verifier, scores_arr


def _aggregate_trial_metrics(
    method: str,
    scenario: WSNScenario,
    outcomes: List[NodeOutcome],
    anchor_energy_used: np.ndarray,
    target_radius_m: float,
) -> TrialMetrics:
    errs_all = np.array([o.error_m for o in outcomes], dtype=float)
    acc_mask = np.array([o.accepted for o in outcomes], dtype=bool)
    n_acc = int(np.sum(acc_mask))
    errs_acc = errs_all[acc_mask] if n_acc > 0 else np.array([], dtype=float)

    rmse_all = float(np.sqrt(np.mean(errs_all**2)))
    rmse_acc = float(np.sqrt(np.mean(errs_acc**2))) if n_acc > 0 else float("nan")
    p95_all = float(np.percentile(errs_all, 95))
    p95_acc = float(np.percentile(errs_acc, 95)) if n_acc > 0 else float("nan")

    reliable_ok = [
        o.accepted
        and (o.error_m <= target_radius_m)
        and (not o.node_budget_violated)
        and (not o.anchor_budget_violated_on_node)
        and (not o.deadline_violated)
        for o in outcomes
    ]
    n_reliable = int(sum(reliable_ok))
    completion_rate = float(n_reliable / len(outcomes))
    acceptance_rate = float(n_acc / len(outcomes))

    n_acc_err = int(np.sum(errs_acc > target_radius_m)) if n_acc > 0 else 0
    joint_acc_err = float(n_acc_err / len(outcomes))
    cond_acc_risk = float(n_acc_err / n_acc) if n_acc > 0 else float("nan")

    cov_all = float(np.mean([o.covered for o in outcomes]))
    cov_acc = float(np.mean([o.covered for o in outcomes if o.accepted])) if n_acc > 0 else float("nan")

    node_energies = np.array([o.total_node_energy_mj for o in outcomes], dtype=float)
    total_sensor_e = float(np.sum(node_energies) + np.sum(anchor_energy_used))
    e_per_succ = float(total_sensor_e / n_reliable) if n_reliable > 0 else float("nan")
    max_node_e = float(np.max(node_energies))
    max_anc_e = float(np.max(anchor_energy_used))

    node_viol_cnt = sum(1 for o in outcomes if o.node_budget_violated)
    anc_viol_cnt = int(np.sum(anchor_energy_used > scenario.anchor_budgets_mj + 1e-6))
    entity_viol_rate = float((node_viol_cnt + anc_viol_cnt) / (len(outcomes) + len(anchor_energy_used)))
    node_viol_rate = float(node_viol_cnt / len(outcomes))
    deadline_viol_rate = float(np.mean([o.deadline_violated for o in outcomes]))

    latencies = np.array([o.total_latency_ms for o in outcomes], dtype=float)
    total_pkts = int(sum(o.packets for o in outcomes))
    avg_remeas = float(np.mean([o.remeasurements for o in outcomes]))
    coop_rate = float(np.mean([o.used_coop for o in outcomes]))
    total_calls = int(sum(o.planner_calls for o in outcomes))
    avg_calls = float(total_calls / len(outcomes))
    timeout_rate = float(sum(o.planner_timeouts for o in outcomes) / max(1, total_calls)) if total_calls > 0 else 0.0
    schema_err_rate = float(sum(o.schema_errors for o in outcomes) / max(1, total_calls)) if total_calls > 0 else 0.0
    mean_edge_cpu = float(np.mean([o.edge_cpu_ms for o in outcomes]))
    total_edge_e = float(sum(o.edge_energy_mj for o in outcomes))
    shield_rate = float(np.mean([o.shield_interventions > 0 for o in outcomes]))

    return TrialMetrics(
        method=method,
        n_targets=len(outcomes),
        n_reliable=n_reliable,
        n_accepted=n_acc,
        n_accepted_error=n_acc_err,
        rmse_all_m=rmse_all,
        rmse_accepted_m=rmse_acc,
        p95_error_all_m=p95_all,
        p95_error_accepted_m=p95_acc,
        completion_rate=completion_rate,
        acceptance_rate=acceptance_rate,
        joint_accepted_error_rate=joint_acc_err,
        cond_accepted_error_risk=cond_acc_risk,
        coverage_rate=cov_all,
        coverage_accepted=cov_acc,
        total_sensor_energy_mj=total_sensor_e,
        energy_per_success_mj=e_per_succ,
        mean_max_node_energy_mj=max_node_e,
        max_anchor_energy_mj=max_anc_e,
        total_packets=total_pkts,
        avg_remeasurements=avg_remeas,
        coop_usage_rate=coop_rate,
        entity_budget_viol_rate=entity_viol_rate,
        node_budget_viol_rate=node_viol_rate,
        deadline_violation_rate=deadline_viol_rate,
        total_planner_calls=total_calls,
        avg_planner_calls=avg_calls,
        planner_timeout_rate=timeout_rate,
        schema_error_rate=schema_err_rate,
        mean_latency_ms=float(np.mean(latencies)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        mean_edge_cpu_ms=mean_edge_cpu,
        total_edge_energy_mj=total_edge_e,
        shield_intervention_rate=shield_rate,
    )
