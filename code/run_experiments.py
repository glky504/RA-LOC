"""
run_experiments.py (ver1.7)
Deterministic parallelized experimental harness addressing ALL review items up to ver1.7:
  - M1: Terminology & operational clarity for Untrusted Stochastic Planner (USP) surrogate.
  - M2: Exports NLOS signal separability diagnostics (`exp0b_signal_separability.csv`).
  - M3: Exports q_hat-coupled stopping counterexamples (`exp2b_coupled_stopping.csv` + raw cal scores).
  - M4: Exports held-out validation + recalibrated threshold sensitivity sweeps (`exp2c_threshold_sensitivity.csv`).
  - M5: Exports `Oracle-NLOS-RA` & `Exhaustive-ToAMS-RA` upper bounds (`exp1d_upper_bounds.csv`)
        and online ACI / matched CRC shifted-regime baselines (`exp3e_aci_crc_shift.csv`).
  - M7-1: Exports 200-scenario (1 node/scenario) fresh i.i.d. marginal coverage check (`exp1e_iid_marginal_coverage.csv`).
  - M7-2 & m10: Aligns Exp 4 to the exact 20 shared benchmark scenarios (matching Table IV at alpha=0.10)
        and aligns Exp 2 `w/o Event Gating (Recal.)` to the exact `RA-LOC-Full` RNG stream (+7).
  - F1: Safe single-read schema fallback `extract_prev_full_runtime_sec` verified across repeated runs.
"""

from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import os
import platform
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import scipy
from scipy import stats

from wsn_env import (
    UWB_RANGING_PROXY_MODALITIES,
    generate_scenario,
    generate_uwb_ranging_proxy_scenario,
    override_modalities,
)
from runtime_verifier import (
    LocalizationPlan,
    RuntimeVerifier,
    conditional_finite_conformal_quantile,
    exact_split_conformal_quantile,
    is_covered_domain_abstain,
    is_covered_extended,
)
from planner_interface import (
    PlannerProfile,
    StochasticCEMPlanner,
    SubprocessWatchdogExecutor,
    parse_and_validate_plan_json,
)
from orchestrators import (
    NodeOutcome,
    TrialMetrics,
    calibrate_policy_dtm_cp,
    run_method_on_scenario,
)
from supplements_v17 import (
    run_exp0b_signal_separability,
    run_exp1d_upper_bounds,
    run_exp2c_threshold_sensitivity,
)
from supplements_v18 import (
    exact_strict_crc_threshold,
    export_parameter_provenance_manifest,
    run_exp1e_v18_marginal_coverage_audit,
    run_exp1f_naive_rta_and_cem_planner,
    run_exp2b_v18_pilot_frozen_and_coupled,
    run_exp3e_v18_sequence_aci_and_exact_crc,
    run_exp5b_corrupted_context_attribution,
    run_exp6a_scale_density_contention,
    run_exp6b_cost_and_constant_perturbations,
    run_exp6c_ieee802154a_dw3000_benchmark,
)
from supplements_v110 import (
    augment_exp1b_full_20split_audit,
    run_all_v110_supplements,
    run_exp1g_multiseed_and_variance_decomp,
    run_exp1h_cem_hyperparameter_sensitivity,
    run_exp6d_adversarial_drain,
)

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(DATA_DIR, exist_ok=True)
N_WORKERS = min(os.cpu_count() or 4, 8)


def crossed_bootstrap_mean_ci(
    mat: np.ndarray, seed: int = 32626, n_boot: int = 20000
) -> Tuple[float, float]:
    """
    Two-source crossed cluster bootstrap diagnostic over (n_scenarios, n_splits).
    Resamples scenario rows and calibration-split columns independently with replacement.
    Reported as a descriptive two-source uncertainty diagnostic (not an exact coverage CI
    when n_splits = 5).
    """
    n_sc, n_sp = mat.shape
    rng = np.random.default_rng(seed)
    r_idx = rng.integers(0, n_sc, size=(n_boot, n_sc))
    c_idx = rng.integers(0, n_sp, size=(n_boot, n_sp))
    # Row-sum first, then column-mean for vectorized speed
    boot_means = np.empty(n_boot, dtype=float)
    chunk = 2500
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        sub_r = r_idx[start:end]  # (B, n_sc)
        sub_c = c_idx[start:end]  # (B, n_sp)
        row_picked = mat[sub_r, :]  # (B, n_sc, n_sp)
        row_avg = row_picked.mean(axis=1)  # (B, n_sp)
        picked = np.take_along_axis(row_avg, sub_c, axis=1)  # (B, n_sp)
        boot_means[start:end] = picked.mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def crossed_bootstrap_paired_diff_ci(
    mat_ref: np.ndarray,
    mat_base: np.ndarray,
    independent_cal_splits: bool = True,
    seed: int = 32626,
    n_boot: int = 20000,
) -> Tuple[float, float]:
    """
    Two-source crossed bootstrap diagnostic for paired scenario comparisons:
    - Resamples shared scenario indices (rows) jointly to preserve scenario pairing.
    - Resamples calibration splits independently per policy when policies have
      independently generated calibration splits.
    """
    n_sc, n_sp_r = mat_ref.shape
    _, n_sp_b = mat_base.shape
    rng = np.random.default_rng(seed)
    r_idx = rng.integers(0, n_sc, size=(n_boot, n_sc))
    c_ref = rng.integers(0, n_sp_r, size=(n_boot, n_sp_r))
    c_base = rng.integers(0, n_sp_b, size=(n_boot, n_sp_b)) if independent_cal_splits else c_ref

    diffs = np.empty(n_boot, dtype=float)
    chunk = 2500
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        sr = r_idx[start:end]
        m_r = np.take_along_axis(mat_ref[sr, :].mean(axis=1), c_ref[start:end], axis=1).mean(axis=1)
        m_b = np.take_along_axis(mat_base[sr, :].mean(axis=1), c_base[start:end], axis=1).mean(axis=1)
        diffs[start:end] = m_r - m_b
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def crossed_bootstrap_pooled_ratio_ci(
    num_mat: np.ndarray, den_mat: np.ndarray, seed: int = 32626, n_boot: int = 20000
) -> Tuple[float, float]:
    """
    Two-source crossed bootstrap diagnostic for pooled ratio Sigma(num)/Sigma(den),
    e.g., pooled conditional accepted risk Sigma(N_acc_err) / Sigma(N_acc).
    """
    n_sc, n_sp = num_mat.shape
    rng = np.random.default_rng(seed)
    r_idx = rng.integers(0, n_sc, size=(n_boot, n_sc))
    c_idx = rng.integers(0, n_sp, size=(n_boot, n_sp))
    ratios = np.empty(n_boot, dtype=float)
    chunk = 2500
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        sr = r_idx[start:end]
        sc = c_idx[start:end]
        num_s = np.take_along_axis(num_mat[sr, :].sum(axis=1), sc, axis=1).sum(axis=1)
        den_s = np.take_along_axis(den_mat[sr, :].sum(axis=1), sc, axis=1).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios[start:end] = np.where(den_s > 0, num_s / den_s, np.nan)
    valid = ratios[np.isfinite(ratios)]
    if len(valid) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))


def extract_prev_full_runtime_sec(snapshot: dict, default_sec: float = 2250.31) -> float:
    """F1 FIX: Safely reads full-suite runtime from new or legacy env snapshot schemas."""
    if "full_suite_runtime_sec" in snapshot:
        return float(snapshot["full_suite_runtime_sec"])
    if "runtime_sec" in snapshot:
        return float(snapshot["runtime_sec"])
    return float(default_sec)


def run_all_unit_tests() -> float:
    t0 = time.time()
    # 1. Exact order-statistic rank check: n=80, alpha=0.10 -> 73rd order statistic (index 72)
    arr = np.arange(1.0, 81.0)
    q73 = exact_split_conformal_quantile(arr, 0.10)
    assert q73 == 73.0, f"Expected 73.0, got {q73}"
    q_inf = exact_split_conformal_quantile(arr, 0.01)
    assert np.isinf(q_inf) and q_inf > 0, f"Expected +inf, got {q_inf}"

    # 2. Full-scale M3 all-no-estimate test (80 N=80 calibration scenarios + 80 test nodes at D=0.85 ms)
    v_ne, scores_ne = calibrate_policy_dtm_cp(
        "RA-LOC-Gated", np.random.default_rng(908),
        n_cal_scenarios=80, n_targets=80, alpha=0.10, deadline_ms=0.85
    )
    assert len(scores_ne) == 80 and np.all(np.isinf(scores_ne)) and np.isinf(v_ne.q_hat), (
        f"Expected 80 +inf scores and +inf quantile, got {v_ne.q_hat}"
    )
    sc_ne = generate_scenario(np.random.default_rng(909), n_targets=80, deadline_ms=0.85)
    met_ne, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_ne, v_ne, np.random.default_rng(910))
    assert met_ne.coverage_rate == 1.0 and met_ne.acceptance_rate == 0.0 and met_ne.deadline_violation_rate == 0.0, (
        f"Full-scale M3 no-estimate test failed: {met_ne}"
    )

    # 3. Shield & JSON & RNG decoupling checks
    sc = generate_scenario(np.random.default_rng(12345), n_targets=10, n_anchors=16)
    v = RuntimeVerifier()
    sh = v.shield_plan(
        LocalizationPlan([0, 1, 5, 6], "ToA", "RANSAC-NLOS"), sc, 0,
        20.0, np.full(16, 100.0), np.full(10, 20.0), 28.05, sc.targets[0], enable_fallback=False,
    )
    assert sh.approved_plan is None and sh.rejection_reason == "DEADLINE_VIOLATION"

    sc2 = generate_scenario(np.random.default_rng(3), n_targets=1, nlos_severity=0.65)
    sc2.deadlines_ms[:] = 28.4
    v2 = RuntimeVerifier()
    v2.q_hat = 1.5242148620557534
    _, logs2, _ = run_method_on_scenario("RA-LOC-Gated", sc2, v2, np.random.default_rng(42), return_node_logs=True)
    assert logs2 is not None and (not logs2[0].deadline_violated) and logs2[0].total_latency_ms <= 28.4 + 1e-9

    sc3 = generate_scenario(np.random.default_rng(3), n_targets=1, nlos_severity=0.65)
    sc3.deadlines_ms[:] = 0.5
    _, logs3, _ = run_method_on_scenario("RA-LOC-Gated", sc3, v2, np.random.default_rng(42), return_node_logs=True)
    assert logs3 is not None and (not logs3[0].deadline_violated) and logs3[0].final_status == "INFEASIBLE_DEADLINE"

    for bp in [
        '{"anchor_indices": [0, 1, 2], "modality": [], "solver": "WLS", "use_coop": false}',
        '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": {}, "use_coop": false}',
        '{"anchor_indices": [true, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": false}',
        '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": true}',
        '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": false, "extra": 1}',
    ]:
        p, st = parse_and_validate_plan_json(bp, n_anchors=16, n_targets=80)
        assert p is None and st != "VALID_JSON"

    all_rem = np.full(10, 20.0)
    all_rem[3] = 0.50
    sh_c = v.shield_plan(
        LocalizationPlan([0, 1, 5], "ToA", "Huber-IRLS", use_coop=True, coop_node_idx=3),
        sc, 0, 20.0, np.full(16, 100.0), all_rem, 200.0, sc.targets[0],
        certified_neighbors={3: (sc.targets[3].copy(), 0.6)}, enable_fallback=False,
    )
    assert sh_c.approved_plan is None and sh_c.rejection_reason == "COOP_NEIGHBOR_ENERGY_VIOLATION"

    sc_p11 = generate_scenario(np.random.default_rng(6126), n_targets=80, prior_std_m=11.0)
    sc_p0 = generate_scenario(np.random.default_rng(6126), n_targets=80, prior_std_m=0.0)
    assert np.allclose(sc_p11.node_budgets_mj, sc_p0.node_budgets_mj)
    assert np.allclose(sc_p11.deadlines_ms, sc_p0.deadlines_ms)

    # 9. F1 env snapshot compatibility check (new key only, legacy key only, empty dict)
    assert extract_prev_full_runtime_sec({"full_suite_runtime_sec": 2250.31}) == 2250.31
    assert extract_prev_full_runtime_sec({"runtime_sec": 1963.6}) == 1963.6
    assert extract_prev_full_runtime_sec({}, default_sec=2250.31) == 2250.31

    # 10. ver1.7 checks: PlannerProfile heuristic_hit_rate sync + DTM-CP trajectory invariance vs Coupled-Stop drift
    prof_test = PlannerProfile(heuristic_hit_rate=0.75)
    assert prof_test.semantic_accuracy == 0.75 and prof_test.heuristic_hit_rate == 0.75
    sc_cs = generate_scenario(np.random.default_rng(3026), n_targets=40, n_anchors=16, nlos_severity=0.65)
    vq_lo = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    vq_lo.q_hat = 1.05
    vq_hi = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    vq_hi.q_hat = 2.60
    m_dec_lo, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_cs, vq_lo, np.random.default_rng(7034))
    m_dec_hi, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_cs, vq_hi, np.random.default_rng(7034))
    assert abs(m_dec_lo.total_sensor_energy_mj - m_dec_hi.total_sensor_energy_mj) < 1e-12, "DTM-CP trajectory must be strictly q-invariant!"
    m_cpl_lo, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_cs, vq_lo, np.random.default_rng(7034), ablation_flags={"coupled_q_stop": True})
    m_cpl_hi, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_cs, vq_hi, np.random.default_rng(7034), ablation_flags={"coupled_q_stop": True})
    assert abs(m_cpl_lo.total_sensor_energy_mj - m_cpl_hi.total_sensor_energy_mj) > 1e-3, "Coupled-Stop trajectory must vary with q_hat!"

    # 11. ver1.8 M3 & M5 checks: Pilot-Frozen q_cert invariance & exact right-continuous strict CRC
    m_pf_lo, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_cs, vq_lo, np.random.default_rng(7034), pilot_q_stop_val=1.60)
    m_pf_hi, _, _ = run_method_on_scenario("RA-LOC-Gated", sc_cs, vq_hi, np.random.default_rng(7034), pilot_q_stop_val=1.60)
    assert abs(m_pf_lo.total_sensor_energy_mj - m_pf_hi.total_sensor_energy_mj) < 1e-12, "Frozen q_pilot must decouple physical trajectory from q_cert!"
    # Synthetic 80-item CRC test with 10 candidate errors at scales s_i = 1.0/(1 + 0.1*k) => breakpoints b_k = 2.6*(1 + 0.1*k)
    crc_syn = [(True, 3.5, 1.0 / (1.0 + 0.1 * k), 1.0) for k in range(1, 11)] + [(True, 1.2, 0.8, 0.7) for _ in range(70)]
    lam_syn = exact_strict_crc_threshold(crc_syn, alpha=0.10, r_req=2.6, tau_r_max=1.65, lambda_min=0.50)
    n_loss_at_lam = sum(1 for h, e, s, r in crc_syn if h and (lam_syn * s < 2.6) and (r <= 1.65) and (e > 2.6))
    assert n_loss_at_lam <= 7, f"Strict right-continuous CRC violated risk bound at breakpoint: {n_loss_at_lam} > 7"

    # 12. ver1.9 M1, M2, M3 checks: Multi-gen CEM planner, UWB proxy symmetric coop NLOS, and MultiParty-Abort zero violations
    with override_modalities(UWB_RANGING_PROXY_MODALITIES):
        sc_uwb = generate_uwb_ranging_proxy_scenario(np.random.default_rng(80215), n_targets=30, n_anchors=16)
        assert sc_uwb.coop_nlos_matrix is not None and np.all(sc_uwb.coop_nlos_matrix == sc_uwb.coop_nlos_matrix.T)
        assert 0.25 < float(sc_uwb.coop_nlos_matrix.mean()) < 0.98
        v_uwb = RuntimeVerifier(alpha=0.10, target_radius_m=1.50, max_residual_score_m=1.20)
        for m_test in ("RA-LOC-Gated", "RA-LOC-Gated-CEM", "Robust-CtxHeur-RA", "MultiParty-Abort-USP", "MultiParty-Abort-CEM"):
            bm_uwb, _, _ = run_method_on_scenario(
                m_test, sc_uwb, v_uwb, np.random.default_rng(9912),
                stop_res_m=0.55, stop_scale_m=0.55, coop_res_m=0.65, coop_scale_m=0.65,
            )
            assert bm_uwb.entity_budget_viol_rate == 0.0 and bm_uwb.deadline_violation_rate == 0.0, (
                f"{m_test} violated UWB proxy constraints: {bm_uwb}"
            )

    # 13. ver1.9 M4 check: Bounded JSON parser rejects deep brackets, oversized payloads, and NaN/Infinity without raising
    for adv_payload in [
        "[" * 5000 + "0" + "]" * 5000,
        "{" * 3000 + "}" * 3000,
        "[" * 400 + "0" + "]" * 400,
        "X" * 10000,
        '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": false, "x": NaN}',
        '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": false, "x": Infinity}',
        None,
        12345,
    ]:
        p_adv, st_adv = parse_and_validate_plan_json(adv_payload, n_anchors=16, n_targets=80)
        assert p_adv is None and st_adv != "VALID_JSON", f"Failed to safely reject {st_adv}"

    # 14. ver1.9 M1 check: Genuine multi-generation CEM elite selection & monotone cumulative best loss
    cem_test = StochasticCEMPlanner()
    _, _, _, _, st_cem, _, g_trace = cem_test.propose_with_timeout(
        np.random.default_rng(202609), sc, 0, sc.prior_positions[0], 10.0, [], 350.0,
        {1: (sc.targets[1].copy(), 0.5)}, return_gen_trace=True,
    )
    assert st_cem == "CEM_VALID_JSON" and len(g_trace) == 3
    assert g_trace[2]["cum_best_loss"] <= g_trace[1]["cum_best_loss"] <= g_trace[0]["cum_best_loss"] + 1e-12

    # 15. ver1.9 M3 check: Conditional Finite Split-CP + Domain Abstention exact order-statistic & coverage semantics
    arr_mix = np.array([0.5 + 0.1 * k for k in range(50)] + [float("inf")] * 30)
    q_cf = conditional_finite_conformal_quantile(arr_mix, 0.10)
    assert abs(q_cf - (0.5 + 0.1 * (int(np.ceil(51 * 0.90)) - 1))) < 1e-12
    assert is_covered_domain_abstain(False, 25.0, float("inf"), q_cf) is True
    assert is_covered_domain_abstain(True, 0.5, 1.0, q_cf) is True
    assert is_covered_domain_abstain(True, 99.0, 1.0, q_cf) is False

    # 16. ver1.10 M1 check: Zero-call deterministic isolation baselines (`Fast-Path-Only-RA`, `Always-Simplex-RA`, `Gated-Simplex-RA`)
    sc_iso = generate_scenario(np.random.default_rng(11016), n_targets=25, n_anchors=16)
    v_iso = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v_iso.q_hat = 1.65
    for m_iso in ("Fast-Path-Only-RA", "Always-Simplex-RA", "Gated-Simplex-RA"):
        bm_iso, _, _ = run_method_on_scenario(m_iso, sc_iso, v_iso, np.random.default_rng(77))
        assert bm_iso.total_planner_calls == 0 and bm_iso.entity_budget_viol_rate == 0.0 and bm_iso.deadline_violation_rate == 0.0

    # 17. ver1.10 M2 check: Adversarial Greedy-Anchor-Drain safety invariants & progressive fair-quota enforcement
    sc_adv = generate_scenario(np.random.default_rng(11017), n_targets=40, n_anchors=16, anchor_budget_mj=42.0)
    bm_adv_u, _, _ = run_method_on_scenario("AdvDrain-Unverified", sc_adv, v_iso, np.random.default_rng(88))
    assert bm_adv_u.entity_budget_viol_rate > 0.25, "Unverified adversary must cause budget violations"
    for m_adv_s in ("RA-LOC-Full-AdvDrain", "RA-LOC-Full-Quota-AdvDrain", "RA-LOC-Gated-AdvDrain", "RA-LOC-Quota-AdvDrain"):
        bm_s, _, rl_s = run_method_on_scenario(m_adv_s, sc_adv, v_iso, np.random.default_rng(88), return_round_logs=True)
        assert bm_s.entity_budget_viol_rate == 0.0 and bm_s.deadline_violation_rate == 0.0
        if "Quota" in m_adv_s:
            assert any(r.shield_reason == "ANCHOR_FAIR_QUOTA_EXCEEDED" for r in rl_s)

    # 18. ver1.13 M1, M2 & M3 checks: Full-critical-path OS watchdog timing parity, bounded 2KiB binary ingress, & split-plot ANOVA negative control
    from supplements_v110 import compute_shared_trajectory_variance_components
    rng_syn = np.random.default_rng(20261399)
    # 18a. Calibrator-invariant negative control (`Y_{s,c,r} == Y_{s,r}`): must recover exact within-scenario & between-scenario variances
    a_syn = rng_syn.normal(0.0, 0.06, size=(200, 1, 1))
    t_syn = rng_syn.normal(0.0, 0.09, size=(200, 1, 4))
    Y_inv = np.broadcast_to(0.80 + a_syn + t_syn, (200, 5, 4)).copy()
    vc_inv = compute_shared_trajectory_variance_components(Y_inv)
    ms_w_direct = float(np.sum((Y_inv[:, 0, :] - Y_inv[:, 0, :].mean(axis=1, keepdims=True)) ** 2) / (200 * 3))
    var_s_direct = float(np.var(Y_inv[:, 0, :].mean(axis=1), ddof=1) - ms_w_direct / 4.0)
    assert vc_inv["sd_calibrator"] < 1e-14 and vc_inv["sd_scen_cal_inter"] < 1e-14 and vc_inv["sd_exec_cal_res"] < 1e-14
    assert abs(vc_inv["sd_exec_seed"] ** 2 - ms_w_direct) < 1e-13
    assert abs(vc_inv["sd_scenario"] ** 2 - var_s_direct) < 1e-13

    # 18b. Live OS watchdog external-vs-reported timing parity & 6-class bounded binary ingress probes
    wd = SubprocessWatchdogExecutor(use_warm_standby=True, standby_pool_size=3)
    try:
        plan_ok = {"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": False, "coop_node_idx": None}
        t_c0 = time.perf_counter()
        p_ok, w_ok, _, st_ok, _, k_ok = wd.invoke(
            {"mode": "normal", "delay_ms": 6.0, "plan_obj": plan_ok},
            timeout_ms=80.0, n_anchors=16, n_targets=80,
        )
        ext_ok = (time.perf_counter() - t_c0) * 1000.0
        assert p_ok is not None and st_ok == "VALID_JSON" and (not k_ok) and abs(ext_ok - w_ok) < 2.0

        t_h0 = time.perf_counter()
        p_hg, w_hg, _, st_hg, _, k_hg = wd.invoke({"mode": "cpu_hang", "delay_ms": 0.0, "plan_obj": {}}, timeout_ms=65.0, n_anchors=16, n_targets=80)
        ext_hg = (time.perf_counter() - t_h0) * 1000.0
        assert p_hg is None and k_hg and st_hg == "PLANNER_TIMEOUT_OS_KILLED" and abs(ext_hg - w_hg) < 2.0

        for probe_mode, exp_status in [
            ("deep_nested_inbounds", "JSON_DEPTH_OR_BRACKET_ERROR"),
            ("oversize_newline", "IPC_FRAME_TOO_LARGE"),
            ("oversize_no_newline", "IPC_FRAME_TOO_LARGE"),
            ("multiline_flood", "IPC_PROTOCOL_MULTILINE_FLOOD"),
            ("forged_req_id", "IPC_REQUEST_ID_MISMATCH"),
            ("invalid_utf8", "INVALID_UTF8_ENCODING"),
            ("unexpected_eof", "IPC_EOF"),
        ]:
            p_pr, _, _, st_pr, _, _ = wd.invoke({"mode": probe_mode, "delay_ms": 0.0, "plan_obj": plan_ok}, timeout_ms=80.0, n_anchors=16, n_targets=80)
            assert p_pr is None and st_pr == exp_status, f"Probe {probe_mode} returned {st_pr}, expected {exp_status}"
            assert int(wd.last_call_telemetry["peak_buffered_bytes"]) <= 2049
            time.sleep(0.015)

        # 19. ver1.14 R2 check: Per-invocation 64-bit CSPRNG request-reply binding & staggered cross-request reply isolation
        plan_b = {"anchor_indices": [3, 4, 5], "modality": "ToA", "solver": "WLS", "use_coop": False, "coop_node_idx": None}
        plan_c = {"anchor_indices": [6, 7, 8], "modality": "ToA", "solver": "WLS", "use_coop": False, "coop_node_idx": None}
        # 19a. Immediate call 2 while delayed extra frame B (+35 ms) from call 1 is in flight -> MUST reject B and rotate worker!
        p_r1, _, _, st_r1, _, _ = wd.invoke(
            {"mode": "staggered_extra_reply", "plan_obj": plan_ok, "extra_plan_obj": plan_b, "stagger_ms": 35.0, "hold_after_extra_ms": 110.0, "echo_stale_req_id": True},
            timeout_ms=95.0, n_anchors=16, n_targets=80,
        )
        assert p_r1 is not None and p_r1.anchor_indices == [0, 1, 2] and st_r1 == "VALID_JSON"
        p_r2, _, _, st_r2, _, _ = wd.invoke({"mode": "normal", "delay_ms": 5.0, "plan_obj": plan_c}, timeout_ms=95.0, n_anchors=16, n_targets=80)
        assert p_r2 is None and st_r2 == "IPC_REQUEST_ID_MISMATCH" and wd.last_call_telemetry["worker_rotated"] is True
        # 19b. Delayed extra frame B arrives during idle window -> pre-call taint check rotates worker and returns TRUE plan C!
        p_i1, _, _, st_i1, _, _ = wd.invoke(
            {"mode": "staggered_extra_reply", "plan_obj": plan_ok, "extra_plan_obj": plan_b, "stagger_ms": 20.0, "hold_after_extra_ms": 90.0, "echo_stale_req_id": True},
            timeout_ms=95.0, n_anchors=16, n_targets=80,
        )
        assert p_i1 is not None and st_i1 == "VALID_JSON"
        time.sleep(0.045)
        p_i2, _, _, st_i2, _, _ = wd.invoke({"mode": "normal", "delay_ms": 5.0, "plan_obj": plan_c}, timeout_ms=95.0, n_anchors=16, n_targets=80)
        assert p_i2 is not None and p_i2.anchor_indices == [6, 7, 8] and st_i2 == "VALID_JSON" and wd.last_call_telemetry["pre_call_rotated"] is True
        # 19c. Split-chunk legitimate frame reassembles and verifies req_id cleanly
        p_sp, _, _, st_sp, _, _ = wd.invoke({"mode": "split_chunk_valid", "delay_ms": 6.0, "plan_obj": plan_c}, timeout_ms=95.0, n_anchors=16, n_targets=80)
        assert p_sp is not None and p_sp.anchor_indices == [6, 7, 8] and st_sp == "VALID_JSON" and wd.last_call_telemetry["req_id_verified"] is True
    finally:
        wd.close()

    dt = round(time.time() - t0, 3)
    print(f"[Unit Tests] ALL 19 verification suites (including R2 CSPRNG-ReqID-Binding, M1 Timing-Parity, M2 Bounded-2KiB-Ingress & M3 Split-Plot-ANOVA) PASSED in {dt:.2f}s.")
    return dt


def _cal_worker(args):
    method, s_idx, cal_seed, n_cal, n_targets, alpha, ab_flags, nlos, bud, anc_bud = args
    v, scores = calibrate_policy_dtm_cp(
        method, np.random.default_rng(cal_seed),
        n_cal_scenarios=n_cal, n_targets=n_targets, alpha=alpha,
        planner_profile=PlannerProfile(), ablation_flags=ab_flags,
        nlos_severity=nlos, node_budget_mj=bud, anchor_budget_mj=anc_bud,
    )
    return method, s_idx, cal_seed, v.q_hat, scores


def _sim_worker(args):
    """Generic deterministic worker for parallel scenario trajectory execution."""
    (
        tag, sc_seed, sc_kwargs, method, run_seed, prof_kwargs,
        ab_flags, dummy_q, want_outcomes, want_rlogs
    ) = args
    sc = generate_scenario(np.random.default_rng(sc_seed), **sc_kwargs)
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v.q_hat = dummy_q
    prof = PlannerProfile(**prof_kwargs) if prof_kwargs else PlannerProfile()
    bm, out, rlogs = run_method_on_scenario(
        method, sc, v, np.random.default_rng(run_seed),
        planner_profile=prof, ablation_flags=ab_flags,
        return_node_logs=want_outcomes, return_round_logs=want_rlogs,
    )
    return tag, bm, out, rlogs


def evaluate_frozen_outcomes(
    method: str,
    base_metrics: TrialMetrics,
    outcomes: List[NodeOutcome],
    q_hat: float,
    is_verified: bool = True,
    use_conformal: bool = True,
    target_radius_m: float = 2.6,
    max_res: float = 1.65,
) -> TrialMetrics:
    updated: List[NodeOutcome] = []
    for o in outcomes:
        if is_verified:
            if not o.has_estimate:
                rad = float("inf") if (np.isinf(q_hat) and q_hat > 0) else 0.0
                acc = False
            elif use_conformal:
                if np.isinf(q_hat) and q_hat > 0:
                    rad = float("inf")
                    acc = False
                else:
                    rad = q_hat * o.uncertainty_scale_m
                    acc = (rad <= target_radius_m) and (o.residual_score_m <= max_res)
            else:
                rad = 2.0 * o.uncertainty_scale_m
                acc = o.residual_score_m <= 1.80
        else:
            rad = q_hat * o.uncertainty_scale_m if o.has_estimate else float("inf")
            acc = o.accepted
        cov = (
            is_covered_extended(o.has_estimate, o.error_m, o.uncertainty_scale_m, q_hat)
            if use_conformal
            else bool(o.has_estimate and o.error_m <= rad)
        )
        updated.append(dataclasses.replace(o, accepted=acc, conformal_radius_m=rad, covered=cov))

    errs_all = np.array([o.error_m for o in updated], dtype=float)
    acc_mask = np.array([o.accepted for o in updated], dtype=bool)
    n_acc = int(np.sum(acc_mask))
    errs_acc = errs_all[acc_mask] if n_acc > 0 else np.array([], dtype=float)

    rmse_acc = float(np.sqrt(np.mean(errs_acc**2))) if n_acc > 0 else float("nan")
    p95_acc = float(np.percentile(errs_acc, 95)) if n_acc > 0 else float("nan")

    reliable_ok = [
        o.accepted and (o.error_m <= target_radius_m)
        and (not o.node_budget_violated) and (not o.anchor_budget_violated_on_node)
        and (not o.deadline_violated)
        for o in updated
    ]
    n_rel = int(sum(reliable_ok))
    comp_rate = float(n_rel / len(updated))
    acc_rate = float(n_acc / len(updated))
    n_acc_err = int(np.sum(errs_acc > target_radius_m)) if n_acc > 0 else 0
    joint_err = float(n_acc_err / len(updated))
    cond_risk = float(n_acc_err / n_acc) if n_acc > 0 else float("nan")
    cov_all = float(np.mean([o.covered for o in updated]))
    cov_acc = float(np.mean([o.covered for o in updated if o.accepted])) if n_acc > 0 else float("nan")
    e_per_succ = float(base_metrics.total_sensor_energy_mj / n_rel) if n_rel > 0 else float("nan")

    return dataclasses.replace(
        base_metrics,
        n_reliable=n_rel,
        n_accepted=n_acc,
        n_accepted_error=n_acc_err,
        rmse_accepted_m=rmse_acc,
        p95_error_accepted_m=p95_acc,
        completion_rate=comp_rate,
        acceptance_rate=acc_rate,
        joint_accepted_error_rate=joint_err,
        cond_accepted_error_risk=cond_risk,
        coverage_rate=cov_all,
        coverage_accepted=cov_acc,
        energy_per_success_mj=e_per_succ,
    )


def save_calibration_archive(
    results_list: list, splits_csv: str, raw_scores_csv: str
) -> pd.DataFrame:
    split_rows = []
    raw_rows = []
    for m, s_idx, cseed, q_val, scores in results_list:
        fin = scores[np.isfinite(scores)]
        split_rows.append({
            "method": m,
            "cal_split": s_idx,
            "cal_seed": cseed,
            "n_cal_scores": len(scores),
            "n_inf_scores": int(np.sum(~np.isfinite(scores))),
            "q_hat_090": float(q_val),
            "score_median": float(np.median(scores)),
            "score_mean_finite": float(np.mean(fin)) if len(fin) > 0 else float("nan"),
        })
        for sc_i, sc_val in enumerate(scores):
            raw_rows.append({
                "method": m,
                "cal_split": s_idx,
                "cal_seed": cseed,
                "cal_scenario_idx": sc_i,
                "nonconformity_score": float(sc_val),
            })
    df_sp = pd.DataFrame(split_rows).sort_values(["method", "cal_split"]).reset_index(drop=True)
    df_sp.to_csv(os.path.join(DATA_DIR, splits_csv), index=False)
    pd.DataFrame(raw_rows).sort_values(["method", "cal_split", "cal_scenario_idx"]).to_csv(
        os.path.join(DATA_DIR, raw_scores_csv), index=False
    )
    return df_sp


def build_per_policy_calibration(
    verified_methods: List[str],
    cal_seeds: List[int],
    n_cal_scenarios: int = 80,
    n_targets: int = 80,
    alpha: float = 0.10,
) -> Tuple[Dict[str, List[RuntimeVerifier]], pd.DataFrame]:
    tasks = []
    for m_idx, m in enumerate(verified_methods):
        for s_idx, cseed in enumerate(cal_seeds):
            tasks.append((m, s_idx, cseed + m_idx * 10000, n_cal_scenarios, n_targets, alpha, None, 0.65, 11.5, 140.0))

    print(f"[Calibration] Running {len(tasks)} primary splits in parallel on {N_WORKERS} workers...")
    verifiers_by_method: Dict[str, List[RuntimeVerifier]] = {m: [None] * len(cal_seeds) for m in verified_methods}
    res_list = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for item in ex.map(_cal_worker, tasks):
            m, s_idx, cseed, q_val, scores = item
            v = RuntimeVerifier(alpha=alpha, target_radius_m=2.6)
            v.set_calibration_scores(scores, alpha=alpha)
            verifiers_by_method[m][s_idx] = v
            res_list.append(item)

    df_splits = save_calibration_archive(
        res_list, "exp0_calibration_splits.csv", "exp0_calibration_scores_raw.csv"
    )
    print("\n--- Per-Policy DTM-CP Calibration Summary (5 splits x 80 scenarios = 400/policy) ---")
    print(df_splits.groupby("method", sort=False)["q_hat_090"].agg(["mean", "std"]).to_string())
    return verifiers_by_method, df_splits


def compute_paired_stats(
    df_raw: pd.DataFrame, ref_method: str, baselines: List[str], metrics: List[str], verified_set: set
) -> pd.DataFrame:
    scen_df = df_raw.groupby(["trial", "method"], as_index=False)[metrics].mean()
    rows = []
    for base in baselines:
        sub_ref = scen_df[scen_df["method"] == ref_method].sort_values("trial")
        sub_base = scen_df[scen_df["method"] == base].sort_values("trial")
        for met in metrics:
            diff = sub_ref[met].values - sub_base[met].values
            diff = diff[np.isfinite(diff)]
            n = len(diff)
            mean_d = float(np.mean(diff))
            sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
            se_d = sd_d / np.sqrt(n) if n > 0 else 0.0
            t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1)))
            p_raw = float(stats.ttest_1samp(diff, 0.0)[1]) if sd_d > 1e-12 else (1.0 if abs(mean_d) < 1e-12 else 0.0)

            # Two-source crossed bootstrap diagnostic for completion_rate & sensor energy
            b_lo, b_hi = float("nan"), float("nan")
            if met in ("completion_rate", "total_sensor_energy_mj"):
                piv_r = df_raw[df_raw["method"] == ref_method].pivot(index="trial", columns="cal_split", values=met).sort_index().values
                piv_b = df_raw[df_raw["method"] == base].pivot(index="trial", columns="cal_split", values=met).sort_index().values
                indep_sp = base in verified_set
                b_lo, b_hi = crossed_bootstrap_paired_diff_ci(piv_r, piv_b, independent_cal_splits=indep_sp)

            rows.append({
                "ref_method": ref_method,
                "baseline": base,
                "metric": met,
                "n_scenarios": n,
                "mean_diff": mean_d,
                "ci95_low": mean_d - t_crit * se_d,
                "ci95_high": mean_d + t_crit * se_d,
                "boot2_low": b_lo,
                "boot2_high": b_hi,
                "p_raw": p_raw,
            })

    df_p = pd.DataFrame(rows)
    df_p["p_holm"] = 1.0
    for met in metrics:
        idx = df_p[df_p["metric"] == met].index
        pvals = df_p.loc[idx, "p_raw"].values
        order = np.argsort(pvals)
        m = len(pvals)
        adj = np.empty(m, dtype=float)
        rmax = 0.0
        for rank, o_i in enumerate(order):
            rmax = max(rmax, min(1.0, (m - rank) * pvals[o_i]))
            adj[o_i] = rmax
        df_p.loc[idx, "p_holm"] = adj
    df_p.to_csv(os.path.join(DATA_DIR, "exp1_paired_stats.csv"), index=False)
    return df_p


def run_exp1_and_exp2(verifiers_by_method: Dict[str, List[RuntimeVerifier]], seed: int = 2026) -> None:
    n_trials = 20
    sc_kwargs_base = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    methods = [
        "Static-WLS", "CRLB-Greedy", "CIR-Heuristic-RA", "Context-Heuristic-RA",
        "CIR-Gated-CtxHeur-RA", "Context-Bandit-RA", "Unverified-USP", "RA-LOC-Full", "RA-LOC-Gated",
    ]
    verified_set = set(verifiers_by_method.keys())

    print("\n[Exp 1] Running 9 methods x 20 shared scenarios x 5 DTM-CP splits in parallel...")
    sim_tasks = []
    for t in range(n_trials):
        sc_seed = seed + 1000 + t
        for m_idx, m in enumerate(methods):
            run_seed = seed + 5000 + t * 43 + m_idx
            v0_q = (verifiers_by_method[m][0] if m in verified_set else verifiers_by_method["RA-LOC-Gated"][0]).q_hat
            want_rlogs = (t == 0 and m in ("CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "Unverified-USP", "RA-LOC-Gated"))
            sim_tasks.append(((t, m), sc_seed, sc_kwargs_base, m, run_seed, None, None, v0_q, True, want_rlogs))

    traj_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, rlogs in ex.map(_sim_worker, sim_tasks):
            traj_map[tag] = (bm, out, rlogs)

    # Generate Scenario 0 once for node log budget/deadline reference
    sc0 = generate_scenario(np.random.default_rng(seed + 1000), **sc_kwargs_base)
    raw_rows, node_log_rows, round_log_rows = [], [], []
    cached_gated_trajs = {}

    for t in range(n_trials):
        for m in methods:
            base_met, outcomes, rlogs = traj_map[(t, m)]
            if m == "RA-LOC-Gated":
                cached_gated_trajs[t] = (base_met, outcomes)
            if t == 0 and m in ("CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "Unverified-USP", "RA-LOC-Gated"):
                for nl in outcomes:
                    node_log_rows.append({
                        "method": m, "target_idx": nl.target_idx, "error_m": round(nl.error_m, 4),
                        "accepted": nl.accepted, "conformal_radius_m": round(nl.conformal_radius_m, 4),
                        "covered": nl.covered, "own_energy_mj": round(nl.own_ranging_energy_mj, 3),
                        "relay_energy_mj": round(nl.relay_service_energy_mj, 3),
                        "total_node_energy_mj": round(nl.total_node_energy_mj, 3),
                        "budget_mj": round(float(sc0.node_budgets_mj[nl.target_idx]), 3),
                        "node_budget_viol": nl.node_budget_violated,
                        "deadline_ms": round(float(sc0.deadlines_ms[nl.target_idx]), 2),
                        "latency_ms": round(nl.total_latency_ms, 2),
                        "deadline_viol": nl.deadline_violated, "used_coop": nl.used_coop,
                        "planner_calls": nl.planner_calls, "schema_errors": nl.schema_errors,
                        "final_status": nl.final_status,
                    })
                if rlogs is not None:
                    for rl in rlogs:
                        round_log_rows.append(dataclasses.asdict(rl))

            v_list = verifiers_by_method[m] if m in verified_set else verifiers_by_method["RA-LOC-Gated"]
            for s_idx, v in enumerate(v_list):
                met_s = evaluate_frozen_outcomes(m, base_met, outcomes, v.q_hat, is_verified=(m in verified_set))
                row = dataclasses.asdict(met_s)
                row["trial"] = t
                row["cal_split"] = s_idx
                row["q_hat"] = v.q_hat
                raw_rows.append(row)

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(os.path.join(DATA_DIR, "exp1_trials_raw.csv"), index=False)
    pd.DataFrame(node_log_rows).to_csv(os.path.join(DATA_DIR, "exp1_node_logs_trial0.csv"), index=False)
    pd.DataFrame(round_log_rows).to_csv(os.path.join(DATA_DIR, "exp1_round_action_logs_trial0.csv"), index=False)

    num_cols = [c for c in df_raw.columns if c not in ("method", "trial", "cal_split", "q_hat")]
    scen_means = df_raw.groupby(["method", "trial"], sort=False)[num_cols].mean().reset_index()
    agg_mean = scen_means.groupby("method", sort=False)[num_cols].mean()
    agg_std = scen_means.groupby("method", sort=False)[num_cols].std()
    split_means = df_raw.groupby(["method", "cal_split"], sort=False)[num_cols].mean().reset_index()
    split_std = split_means.groupby("method", sort=False)[num_cols].std()

    sum_rows = []
    t_crit_20 = float(stats.t.ppf(0.975, df=n_trials - 1))
    for m in methods:
        sub_m = df_raw[df_raw["method"] == m]
        tot_e_all = float(sub_m["total_sensor_energy_mj"].sum())
        tot_rel_all = int(sub_m["n_reliable"].sum())
        tot_acc_all = int(sub_m["n_accepted"].sum())
        tot_acc_err_all = int(sub_m["n_accepted_error"].sum())
        pooled_e_per_succ = (tot_e_all / tot_rel_all) if tot_rel_all > 0 else float("nan")
        pooled_cond_risk = (tot_acc_err_all / tot_acc_all) if tot_acc_all > 0 else float("nan")
        zero_succ_rate = float((sub_m["n_reliable"] == 0).mean())
        zero_acc_rate = float((sub_m["n_accepted"] == 0).mean())

        cov_mat = sub_m.pivot(index="trial", columns="cal_split", values="coverage_rate").sort_index().values
        comp_mat = sub_m.pivot(index="trial", columns="cal_split", values="completion_rate").sort_index().values
        n_err_mat = sub_m.pivot(index="trial", columns="cal_split", values="n_accepted_error").sort_index().values
        n_acc_mat = sub_m.pivot(index="trial", columns="cal_split", values="n_accepted").sort_index().values

        cov_scen_vec = cov_mat.mean(axis=1)
        cov_half_ci = t_crit_20 * float(np.std(cov_scen_vec, ddof=1)) / np.sqrt(n_trials)
        cov_b2_lo, cov_b2_hi = crossed_bootstrap_mean_ci(cov_mat, seed=32626, n_boot=20000)
        comp_b2_lo, comp_b2_hi = crossed_bootstrap_mean_ci(comp_mat, seed=32626, n_boot=20000)
        risk_b2_lo, risk_b2_hi = crossed_bootstrap_pooled_ratio_ci(n_err_mat, n_acc_mat, seed=32626, n_boot=20000)

        r = {
            "method": m,
            "pooled_energy_per_success_mj": pooled_e_per_succ,
            "pooled_cond_accepted_risk": pooled_cond_risk,
            "total_accepted_count": tot_acc_all,
            "total_accepted_error_count": tot_acc_err_all,
            "zero_accept_rate": zero_acc_rate,
            "zero_success_rate": zero_succ_rate,
            "coverage_scen_ci95_low": float(cov_scen_vec.mean() - cov_half_ci),
            "coverage_scen_ci95_high": float(cov_scen_vec.mean() + cov_half_ci),
            "coverage_boot2_low": cov_b2_lo,
            "coverage_boot2_high": cov_b2_hi,
            "completion_boot2_low": comp_b2_lo,
            "completion_boot2_high": comp_b2_hi,
            "pooled_risk_boot2_low": risk_b2_lo,
            "pooled_risk_boot2_high": risk_b2_hi,
        }
        for sp_i in range(5):
            r[f"coverage_split{sp_i}"] = float(cov_mat[:, sp_i].mean())
        for c in num_cols:
            r[f"{c}_mean"] = float(agg_mean.loc[m, c])
            r[f"{c}_scen_std"] = float(agg_std.loc[m, c])
            r[f"{c}_cal_std"] = float(split_std.loc[m, c])
        sum_rows.append(r)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(DATA_DIR, "exp1_main_comparison.csv"), index=False)

    compute_paired_stats(
        df_raw, "RA-LOC-Gated",
        ["CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "Context-Bandit-RA", "Unverified-USP", "RA-LOC-Full", "CRLB-Greedy"],
        ["completion_rate", "cond_accepted_error_risk", "p95_error_accepted_m", "total_sensor_energy_mj"],
        verified_set,
    )

    g_row = df_sum[df_sum["method"] == "RA-LOC-Gated"].iloc[0]
    print(
        f"[R1 Check] RA-LOC-Gated Coverage: mean={g_row['coverage_rate_mean']*100:.3f}%, "
        f"95% scen CI=[{g_row['coverage_scen_ci95_low']*100:.2f}%, {g_row['coverage_scen_ci95_high']*100:.2f}%], "
        f"2-source boot=[{g_row['coverage_boot2_low']*100:.2f}%, {g_row['coverage_boot2_high']*100:.2f}%]"
    )

    # Exp 1B (R1 & ver1.11 M1 FIX): Expanded 20-Split Independent Calibration Audit for CIR-Gated, RA-LOC-Full, & RA-LOC-Gated
    print("\n[Exp 1B] Running expanded 20-split independent calibration audit (15 extra splits x 3 key policies)...")
    audit_methods = ["CIR-Gated-CtxHeur-RA", "RA-LOC-Full", "RA-LOC-Gated"]
    m_offset = {"CIR-Gated-CtxHeur-RA": 20000, "RA-LOC-Full": 40000, "RA-LOC-Gated": 50000}
    extra_tasks = []
    for m in audit_methods:
        for s_idx in range(5, 20):
            cseed = 2026 + s_idx * 100 + m_offset[m]
            extra_tasks.append((m, s_idx, cseed, 80, 80, 0.10, None, 0.65, 11.5, 140.0))

    extra_res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for item in ex.map(_cal_worker, extra_tasks):
            extra_res.append(item)

    # Combine primary 5 splits + 15 extra splits = 20 splits per audited policy
    df_p0_raw = pd.read_csv(os.path.join(DATA_DIR, "exp0_calibration_scores_raw.csv"))
    df_p0_sp = pd.read_csv(os.path.join(DATA_DIR, "exp0_calibration_splits.csv"))
    audit_rows, audit_raw_scores = [], []

    for m in audit_methods:
        trajs_m = [traj_map[(t, m)][:2] for t in range(n_trials)]
        # Collect all 20 splits
        q_by_s = {}
        for _, r0 in df_p0_sp[df_p0_sp["method"] == m].iterrows():
            s_i = int(r0["cal_split"])
            q_by_s[s_i] = (int(r0["cal_seed"]), float(r0["q_hat_090"]))
            sub_sc = df_p0_raw[(df_p0_raw["method"] == m) & (df_p0_raw["cal_split"] == s_i)]
            for _, sr in sub_sc.iterrows():
                audit_raw_scores.append({
                    "method": m, "cal_split": s_i, "cal_seed": int(r0["cal_seed"]),
                    "cal_scenario_idx": int(sr["cal_scenario_idx"]),
                    "nonconformity_score": float(sr["nonconformity_score"]),
                })
        for m_e, s_i, cseed, q_val, sc_arr in extra_res:
            if m_e == m:
                q_by_s[s_i] = (cseed, float(q_val))
                for sc_i, sv in enumerate(sc_arr):
                    audit_raw_scores.append({
                        "method": m, "cal_split": s_i, "cal_seed": cseed,
                        "cal_scenario_idx": sc_i, "nonconformity_score": float(sv),
                    })

        for s_i in range(20):
            cseed, q_v = q_by_s[s_i]
            mets_20 = [evaluate_frozen_outcomes(m, bm, out, q_v, is_verified=True) for bm, out in trajs_m]
            tot_acc = sum(x.n_accepted for x in mets_20)
            tot_err = sum(x.n_accepted_error for x in mets_20)
            audit_rows.append({
                "method": m, "cal_split": s_i, "cal_seed": cseed, "q_hat_090": q_v,
                "coverage_rate": float(np.mean([x.coverage_rate for x in mets_20])),
                "acceptance_rate": float(np.mean([x.acceptance_rate for x in mets_20])),
                "completion_rate": float(np.mean([x.completion_rate for x in mets_20])),
                "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            })

    df_1b = pd.DataFrame(audit_rows)
    df_1b.to_csv(os.path.join(DATA_DIR, "exp1b_repeated_calibration_20splits.csv"), index=False)
    pd.DataFrame(audit_raw_scores).to_csv(os.path.join(DATA_DIR, "exp1b_repeated_calibration_scores_raw.csv"), index=False)
    unv_vec_20 = np.array([traj_map[(t, "Unverified-USP")][0].completion_rate for t in range(n_trials)], dtype=float)
    export_exp1b_20x20_diagnostics(
        {m: [traj_map[(t, m)][:2] for t in range(n_trials)] for m in audit_methods},
        unv_vec_20,
        df_1b,
    )

    # Exp 1C (R4 FIX): Controlled Unverified Backbone Sensitivity on the shared 20 scenarios
    print("\n[Exp 1C] Running R4 same-backbone unverified USP sensitivity audit...")
    sens_tasks = []
    for t in range(n_trials):
        sc_seed = seed + 1000 + t
        for m_s, seed_off in [
            ("Unverified-USP-3R", 6),
            ("Unverified-USP-3R-DualStop", 6),
            ("Unverified-Gated-USP-3R", 8),
        ]:
            run_seed = seed + 5000 + t * 43 + seed_off
            sens_tasks.append(((t, m_s), sc_seed, sc_kwargs_base, m_s, run_seed, None, None, 1.45, True, False))

    sens_trajs = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, sens_tasks):
            sens_trajs[tag] = (bm, out)

    sens_rows = []
    for label, m_key, is_ver in [
        ("Unverified-USP (2R, r<=1.75)", "Unverified-USP", False),
        ("Unverified-USP (3R, r<=1.75)", "Unverified-USP-3R", False),
        ("Unverified-USP (3R, Dual-Stop)", "Unverified-USP-3R-DualStop", False),
        ("Unverified-Gated-USP (FastPath+3R, Dual-Stop)", "Unverified-Gated-USP-3R", False),
        ("RA-LOC-Full (3R, Dual-Stop, Verified)", "RA-LOC-Full", True),
        ("RA-LOC-Gated (FastPath+3R, Dual-Stop, Verified)", "RA-LOC-Gated", True),
    ]:
        v_list = verifiers_by_method[m_key] if is_ver else verifiers_by_method["RA-LOC-Gated"]
        run_mets = []
        for t in range(n_trials):
            bm, out = traj_map[(t, m_key)][:2] if m_key in methods else sens_trajs[(t, m_key)]
            for v in v_list:
                run_mets.append(evaluate_frozen_outcomes(m_key, bm, out, v.q_hat, is_verified=is_ver))
        tot_acc = sum(x.n_accepted for x in run_mets)
        tot_err = sum(x.n_accepted_error for x in run_mets)
        sens_rows.append({
            "backbone_variant": label,
            "completion_rate": float(np.mean([x.completion_rate for x in run_mets])),
            "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "node_budget_viol_rate": float(np.mean([x.node_budget_viol_rate for x in run_mets])),
            "deadline_violation_rate": float(np.mean([x.deadline_violation_rate for x in run_mets])),
            "avg_planner_calls": float(np.mean([x.avg_planner_calls for x in run_mets])),
            "mean_latency_ms": float(np.mean([x.mean_latency_ms for x in run_mets])),
        })
    df_1c = pd.DataFrame(sens_rows)
    df_1c.to_csv(os.path.join(DATA_DIR, "exp1c_backbone_sensitivity.csv"), index=False)
    print(df_1c.to_string(index=False))

    # Exp 2: Ablation study + full archival of 'w/o Sem. Context (Recal.)' raw calibration scores (R2 FIX)
    print("\n[Exp 2] Running ablation study + archiving w/o Sem. Context recalibration scores...")
    no_ctx_flags = {"use_energy_geom_shield": True, "use_timeout_guard": True, "use_conformal": True, "use_fallback": True, "use_gating": True, "use_context": False}
    v_no_ctx_recal: List[RuntimeVerifier] = [None] * 5
    no_ctx_cal_res = []
    cal_tasks = [("RA-LOC-Gated", s_idx, 2026 + 90000 + s_idx * 100, 80, 80, 0.10, no_ctx_flags, 0.65, 11.5, 140.0) for s_idx in range(5)]
    with ProcessPoolExecutor(max_workers=min(N_WORKERS, 5)) as ex:
        for _, s_idx, cseed, q_v, sc_arr in ex.map(_cal_worker, cal_tasks):
            v_tmp = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
            v_tmp.set_calibration_scores(sc_arr, alpha=0.10)
            v_no_ctx_recal[s_idx] = v_tmp
            no_ctx_cal_res.append(("w/o Sem. Context (Recal.)", s_idx, cseed, v_tmp.q_hat, sc_arr))

    save_calibration_archive(
        no_ctx_cal_res, "exp2_noctx_calibration_splits.csv", "exp2_noctx_calibration_scores_raw.csv"
    )

    v_gated = verifiers_by_method["RA-LOC-Gated"]
    v_full = verifiers_by_method["RA-LOC-Full"]
    ab_sim_variants = [
        ("w/o Shield & Fallback", {"use_energy_geom_shield": False, "use_timeout_guard": True, "use_conformal": True, "use_fallback": False, "use_gating": True, "use_context": True}),
        ("w/o Timeout Guard", {"use_energy_geom_shield": True, "use_timeout_guard": False, "use_conformal": True, "use_fallback": True, "use_gating": True, "use_context": True}),
        ("w/o Simplex Fallback", {"use_energy_geom_shield": True, "use_timeout_guard": True, "use_conformal": True, "use_fallback": False, "use_gating": True, "use_context": True}),
        ("w/o Conformal Gate", {"use_energy_geom_shield": True, "use_timeout_guard": True, "use_conformal": False, "use_fallback": True, "use_gating": True, "use_context": True}),
        ("w/o Sem. Context (Fixed-q)", no_ctx_flags),
    ]
    ab_tasks = []
    for t in range(n_trials):
        sc_seed = seed + 1000 + t
        run_seed = seed + 5000 + t * 43 + 8
        for v_name, v_flags in ab_sim_variants:
            q0 = v_gated[0].q_hat
            ab_tasks.append(((t, v_name), sc_seed, sc_kwargs_base, "RA-LOC-Gated", run_seed, None, v_flags, q0, True, False))

    ab_trajs = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, ab_tasks):
            ab_trajs[tag] = (bm, out)

    variants = [
        ("RA-LOC-Gated (Full)", {"use_conformal": True}, v_gated, "Matched"),
        ("w/o Shield & Fallback", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Timeout Guard", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Simplex Fallback", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Conformal Gate", {"use_conformal": False}, v_gated, "Heuristic"),
        ("w/o Event Gating (Recal.)", {"use_conformal": True}, v_full, "Matched"),
        ("w/o Sem. Context (Fixed-q)", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Sem. Context (Recal.)", {"use_conformal": True}, v_no_ctx_recal, "Matched"),
    ]
    ab_raw = []
    for t in range(n_trials):
        for v_name, v_flags, v_use, cal_mode in variants:
            if v_name == "RA-LOC-Gated (Full)":
                base_met, outcomes = cached_gated_trajs[t]
            elif v_name == "w/o Event Gating (Recal.)":
                # m10 FIX: Reuse exact RA-LOC-Full trajectory (seed +7) so Table VII matches Table IV identically!
                base_met, outcomes = traj_map[(t, "RA-LOC-Full")][:2]
            elif v_name == "w/o Sem. Context (Recal.)":
                base_met, outcomes = ab_trajs[(t, "w/o Sem. Context (Fixed-q)")]
            else:
                base_met, outcomes = ab_trajs[(t, v_name)]
            for s_idx, v in enumerate(v_use):
                met_s = evaluate_frozen_outcomes("RA-LOC-Gated", base_met, outcomes, v.q_hat, is_verified=True, use_conformal=v_flags["use_conformal"])
                r = dataclasses.asdict(met_s)
                r["variant"] = v_name
                r["cal_mode"] = cal_mode
                r["trial"] = t
                r["cal_split"] = s_idx
                r["q_hat"] = v.q_hat
                ab_raw.append(r)

    df_ab_raw = pd.DataFrame(ab_raw)
    df_ab_raw.to_csv(os.path.join(DATA_DIR, "exp2_ablation_raw.csv"), index=False)
    ab_scen = df_ab_raw.groupby(["variant", "cal_mode", "trial"], sort=False)[num_cols].mean().reset_index()
    ab_m = ab_scen.groupby(["variant", "cal_mode"], sort=False)[num_cols].mean()
    ab_s = ab_scen.groupby(["variant", "cal_mode"], sort=False)[num_cols].std()
    ab_sp = df_ab_raw.groupby(["variant", "cal_mode", "cal_split"], sort=False)[num_cols].mean().reset_index()
    ab_cal_s = ab_sp.groupby(["variant", "cal_mode"], sort=False)[num_cols].std()

    ab_rows = []
    for v_name, _, _, cal_mode in variants:
        sub_v = df_ab_raw[(df_ab_raw["variant"] == v_name) & (df_ab_raw["cal_mode"] == cal_mode)]
        tot_acc = int(sub_v["n_accepted"].sum())
        tot_err = int(sub_v["n_accepted_error"].sum())
        r = {
            "variant": v_name,
            "cal_mode": cal_mode,
            "pooled_cond_accepted_risk": (tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "zero_accept_rate": float((sub_v["n_accepted"] == 0).mean()),
        }
        for c in num_cols:
            r[f"{c}_mean"] = float(ab_m.loc[(v_name, cal_mode), c])
            r[f"{c}_std"] = float(ab_s.loc[(v_name, cal_mode), c])
            r[f"{c}_cal_std"] = float(ab_cal_s.loc[(v_name, cal_mode), c])
        ab_rows.append(r)
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(os.path.join(DATA_DIR, "exp2_ablation.csv"), index=False)


def run_exp3_operating_regimes(verifiers_by_method: Dict[str, List[RuntimeVerifier]], seed: int = 4026) -> None:
    n_trials = 10
    v_gated_all = verifiers_by_method["RA-LOC-Gated"]
    v_cir_all = verifiers_by_method["CIR-Heuristic-RA"]
    v_cgate_all = verifiers_by_method["CIR-Gated-CtxHeur-RA"]

    print("\n[Exp 3A] Parallelized NLOS x Budget across ALL 5 splits + archiving raw matrix...")
    nlos_vals = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    budget_vals = [6.0, 8.0, 10.0, 12.0, 15.0, 20.0]
    tasks_3a = []
    for nlos in nlos_vals:
        for bud in budget_vals:
            sc_kw = dict(n_targets=60, n_anchors=16, nlos_severity=nlos, context_richness=0.85, node_budget_mj=bud, anchor_budget_mj=160.0, deadline_ms=480.0)
            for t in range(n_trials):
                bseed = seed + int(nlos * 100) * 100 + t
                tasks_3a.append(((nlos, bud, t, "RA-LOC-Gated"), bseed, sc_kw, "RA-LOC-Gated", seed + 10000 + t, None, None, v_gated_all[0].q_hat, True, False))
                tasks_3a.append(((nlos, bud, t, "CIR-Heuristic-RA"), bseed, sc_kw, "CIR-Heuristic-RA", seed + 20000 + t, None, None, v_cir_all[0].q_hat, True, False))
                tasks_3a.append(((nlos, bud, t, "CIR-Gated-CtxHeur-RA"), bseed, sc_kw, "CIR-Gated-CtxHeur-RA", seed + 30000 + t, None, None, v_cgate_all[0].q_hat, True, False))

    map_3a = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, tasks_3a):
            map_3a[tag] = (bm, out)

    rows_3a, raw_3a = [], []
    v_map_3a = {"RA-LOC-Gated": v_gated_all, "CIR-Heuristic-RA": v_cir_all, "CIR-Gated-CtxHeur-RA": v_cgate_all}
    for nlos in nlos_vals:
        for bud in budget_vals:
            mats_comp, mats_cov = {}, {}
            for m_name, v_list in v_map_3a.items():
                c_mat = np.zeros((n_trials, 5), dtype=float)
                v_mat = np.zeros((n_trials, 5), dtype=float)
                for t in range(n_trials):
                    bm, out = map_3a[(nlos, bud, t, m_name)]
                    for s_i, v in enumerate(v_list):
                        ms = evaluate_frozen_outcomes(m_name, bm, out, v.q_hat)
                        c_mat[t, s_i] = ms.completion_rate
                        v_mat[t, s_i] = ms.coverage_rate
                        raw_3a.append({
                            "nlos_severity": nlos, "node_budget_mj": bud, "trial": t, "cal_split": s_i,
                            "method": m_name, "completion_rate": ms.completion_rate, "coverage_rate": ms.coverage_rate,
                            "n_accepted": ms.n_accepted, "n_accepted_error": ms.n_accepted_error,
                        })
                mats_comp[m_name] = c_mat
                mats_cov[m_name] = v_mat

            ra_arr, cir_arr, cg_arr = mats_comp["RA-LOC-Gated"], mats_comp["CIR-Heuristic-RA"], mats_comp["CIR-Gated-CtxHeur-RA"]
            d_cir_scen = ra_arr.mean(axis=1) - cir_arr.mean(axis=1)
            d_cg_scen = ra_arr.mean(axis=1) - cg_arr.mean(axis=1)
            se_cir = float(np.std(d_cir_scen, ddof=1) / np.sqrt(n_trials))
            se_cg = float(np.std(d_cg_scen, ddof=1) / np.sqrt(n_trials))
            row = {
                "nlos_severity": nlos, "node_budget_mj": bud,
                "ra_completion": float(ra_arr.mean()), "ra_scen_std": float(ra_arr.mean(axis=1).std(ddof=1)), "ra_cal_std": float(ra_arr.mean(axis=0).std(ddof=1)),
                "cir_completion": float(cir_arr.mean()), "cir_scen_std": float(cir_arr.mean(axis=1).std(ddof=1)), "cir_cal_std": float(cir_arr.mean(axis=0).std(ddof=1)),
                "cgate_completion": float(cg_arr.mean()), "cgate_scen_std": float(cg_arr.mean(axis=1).std(ddof=1)), "cgate_cal_std": float(cg_arr.mean(axis=0).std(ddof=1)),
                "ra_coverage": float(mats_cov["RA-LOC-Gated"].mean()),
                "cir_coverage": float(mats_cov["CIR-Heuristic-RA"].mean()),
                "cgate_coverage": float(mats_cov["CIR-Gated-CtxHeur-RA"].mean()),
                "delta_vs_cir": float(np.mean(d_cir_scen)), "delta_vs_cir_se": se_cir, "sig_vs_cir": bool(abs(np.mean(d_cir_scen)) > 2.262 * se_cir),
                "delta_vs_cgate": float(np.mean(d_cg_scen)), "delta_vs_cgate_se": se_cg, "sig_vs_cgate": bool(abs(np.mean(d_cg_scen)) > 2.262 * se_cg),
            }
            for s_i in range(5):
                row[f"ra_split{s_i}"] = float(ra_arr[:, s_i].mean())
                row[f"cir_split{s_i}"] = float(cir_arr[:, s_i].mean())
                row[f"cgate_split{s_i}"] = float(cg_arr[:, s_i].mean())
            rows_3a.append(row)

    pd.DataFrame(rows_3a).to_csv(os.path.join(DATA_DIR, "exp3_boundary_nlos_budget.csv"), index=False)
    pd.DataFrame(raw_3a).to_csv(os.path.join(DATA_DIR, "exp3a_nlos_budget_raw.csv"), index=False)

    print("[Exp 3B] Parallelized Deadline x Planner Latency across ALL 5 splits + archiving raw matrix...")
    deadlines = [120.0, 200.0, 300.0, 450.0, 700.0, 1100.0]
    lats = [60.0, 150.0, 280.0, 450.0, 700.0, 1000.0]
    tasks_3b = []
    for dl in deadlines:
        sc_kw = dict(n_targets=60, n_anchors=16, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, deadline_ms=dl)
        for lat in lats:
            p_kw = dict(name=f"USP-{int(lat)}ms", latency_mean_ms=lat, latency_std_ms=max(10.0, 0.15 * lat), edge_compute_ms=0.8 * lat, edge_energy_mj=0.25 * lat, semantic_accuracy=0.88, hallucination_rate=0.16)
            for t in range(n_trials):
                sc_seed = seed + 40000 + t
                tasks_3b.append(((dl, lat, t, "RA"), sc_seed, sc_kw, "RA-LOC-Gated", seed + 50000 + t, p_kw, None, v_gated_all[0].q_hat, True, False))
                tasks_3b.append(((dl, lat, t, "UNV"), sc_seed, sc_kw, "Unverified-USP", seed + 60000 + t, p_kw, None, v_gated_all[0].q_hat, False, False))

    map_3b = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, tasks_3b):
            map_3b[tag] = (bm, out)

    rows_3b, raw_3b = [], []
    for dl in deadlines:
        for lat in lats:
            ra_mat = np.zeros((n_trials, 5), dtype=float)
            unv_vec = np.zeros(n_trials, dtype=float)
            dv_ra, dv_unv = [], []
            for t in range(n_trials):
                bm_ra, out_ra = map_3b[(dl, lat, t, "RA")]
                bm_unv, _ = map_3b[(dl, lat, t, "UNV")]
                unv_vec[t] = bm_unv.completion_rate
                dv_ra.append(bm_ra.deadline_violation_rate)
                dv_unv.append(bm_unv.deadline_violation_rate)
                for s_i, v in enumerate(v_gated_all):
                    ms = evaluate_frozen_outcomes("RA-LOC-Gated", bm_ra, out_ra, v.q_hat)
                    ra_mat[t, s_i] = ms.completion_rate
                    raw_3b.append({
                        "deadline_ms": dl, "planner_latency_ms": lat, "trial": t, "cal_split": s_i,
                        "ra_completion": ms.completion_rate, "unv_completion": bm_unv.completion_rate,
                        "ra_deadline_viol": bm_ra.deadline_violation_rate, "unv_deadline_viol": bm_unv.deadline_violation_rate,
                    })
            d_unv = ra_mat.mean(axis=1) - unv_vec
            se_u = float(np.std(d_unv, ddof=1) / np.sqrt(n_trials))
            b_lo, b_hi = crossed_bootstrap_paired_diff_ci(ra_mat, np.repeat(unv_vec[:, None], 5, axis=1), independent_cal_splits=False, n_boot=5000)
            rows_3b.append({
                "deadline_ms": dl, "planner_latency_ms": lat,
                "ra_completion": float(ra_mat.mean()), "ra_scen_std": float(ra_mat.mean(axis=1).std(ddof=1)), "ra_cal_std": float(ra_mat.mean(axis=0).std(ddof=1)),
                "unv_completion": float(unv_vec.mean()),
                "delta_vs_unv": float(np.mean(d_unv)), "delta_vs_unv_se": se_u,
                "delta_boot2_low": b_lo, "delta_boot2_high": b_hi,
                "sig_vs_unv": bool(abs(np.mean(d_unv)) > 2.262 * se_u),
                "ra_deadline_viol": float(np.mean(dv_ra)), "unv_deadline_viol": float(np.mean(dv_unv)),
            })
    df_3b = pd.DataFrame(rows_3b)
    df_3b.to_csv(os.path.join(DATA_DIR, "exp3_boundary_deadline_latency.csv"), index=False)
    pd.DataFrame(raw_3b).to_csv(os.path.join(DATA_DIR, "exp3b_deadline_latency_raw.csv"), index=False)

    print("[Exp 3C] Parallelized Hallucination x Semantic Acc across ALL 5 splits + archiving raw matrix...")
    halls = [0.00, 0.08, 0.16, 0.25, 0.35]
    sems = [0.50, 0.65, 0.78, 0.88, 0.96]
    sc_kw_3c = dict(n_targets=60, n_anchors=16, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, deadline_ms=480.0)
    tasks_3c = []
    for h_rate in halls:
        for s_acc in sems:
            p_kw = dict(semantic_accuracy=s_acc, hallucination_rate=h_rate)
            for t in range(n_trials):
                sc_seed = seed + 80000 + t
                tasks_3c.append(((h_rate, s_acc, t, "RA"), sc_seed, sc_kw_3c, "RA-LOC-Gated", seed + 90000 + t, p_kw, None, v_gated_all[0].q_hat, True, False))
                tasks_3c.append(((h_rate, s_acc, t, "UNV"), sc_seed, sc_kw_3c, "Unverified-USP", seed + 92000 + t, p_kw, None, v_gated_all[0].q_hat, False, False))
                tasks_3c.append(((h_rate, s_acc, t, "CG"), sc_seed, sc_kw_3c, "CIR-Gated-CtxHeur-RA", seed + 94000 + t, p_kw, None, v_cgate_all[0].q_hat, True, False))

    map_3c = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, tasks_3c):
            map_3c[tag] = (bm, out)

    rows_3c, raw_3c = [], []
    for h_rate in halls:
        for s_acc in sems:
            ra_mat = np.zeros((n_trials, 5), dtype=float)
            cg_mat = np.zeros((n_trials, 5), dtype=float)
            unv_vec = np.zeros(n_trials, dtype=float)
            bv_ra, bv_unv = [], []
            for t in range(n_trials):
                bm_ra, out_ra = map_3c[(h_rate, s_acc, t, "RA")]
                bm_unv, _ = map_3c[(h_rate, s_acc, t, "UNV")]
                bm_cg, out_cg = map_3c[(h_rate, s_acc, t, "CG")]
                unv_vec[t] = bm_unv.completion_rate
                bv_ra.append(bm_ra.node_budget_viol_rate)
                bv_unv.append(bm_unv.node_budget_viol_rate)
                for s_i in range(5):
                    ms_ra = evaluate_frozen_outcomes("RA-LOC-Gated", bm_ra, out_ra, v_gated_all[s_i].q_hat)
                    ms_cg = evaluate_frozen_outcomes("CIR-Gated-CtxHeur-RA", bm_cg, out_cg, v_cgate_all[s_i].q_hat)
                    ra_mat[t, s_i] = ms_ra.completion_rate
                    cg_mat[t, s_i] = ms_cg.completion_rate
                    raw_3c.append({
                        "hallucination_rate": h_rate, "semantic_accuracy": s_acc, "trial": t, "cal_split": s_i,
                        "ra_completion": ms_ra.completion_rate, "cgate_completion": ms_cg.completion_rate,
                        "unv_completion": bm_unv.completion_rate,
                        "ra_budget_viol": bm_ra.node_budget_viol_rate, "unv_budget_viol": bm_unv.node_budget_viol_rate,
                    })
            d_unv = ra_mat.mean(axis=1) - unv_vec
            d_cg = ra_mat.mean(axis=1) - cg_mat.mean(axis=1)
            se_u = float(np.std(d_unv, ddof=1) / np.sqrt(n_trials))
            se_cg = float(np.std(d_cg, ddof=1) / np.sqrt(n_trials))
            b_lo, b_hi = crossed_bootstrap_paired_diff_ci(ra_mat, cg_mat, independent_cal_splits=True, n_boot=5000)
            rows_3c.append({
                "hallucination_rate": h_rate, "semantic_accuracy": s_acc,
                "ra_completion": float(ra_mat.mean()), "ra_scen_std": float(ra_mat.mean(axis=1).std(ddof=1)), "ra_cal_std": float(ra_mat.mean(axis=0).std(ddof=1)),
                "cgate_completion": float(cg_mat.mean()), "cgate_scen_std": float(cg_mat.mean(axis=1).std(ddof=1)), "cgate_cal_std": float(cg_mat.mean(axis=0).std(ddof=1)),
                "unv_completion": float(unv_vec.mean()),
                "delta_vs_unv": float(np.mean(d_unv)), "delta_vs_unv_se": se_u, "sig_vs_unv": bool(abs(np.mean(d_unv)) > 2.262 * se_u),
                "delta_vs_cgate": float(np.mean(d_cg)), "delta_vs_cgate_se": se_cg,
                "delta_cgate_boot2_low": b_lo, "delta_cgate_boot2_high": b_hi,
                "sig_vs_cgate": bool(abs(np.mean(d_cg)) > 2.262 * se_cg),
                "ra_budget_viol": float(np.mean(bv_ra)), "unv_budget_viol": float(np.mean(bv_unv)),
            })
    df_3c = pd.DataFrame(rows_3c)
    df_3c.to_csv(os.path.join(DATA_DIR, "exp3_boundary_hallucination_semantic.csv"), index=False)
    pd.DataFrame(raw_3c).to_csv(os.path.join(DATA_DIR, "exp3c_hallucination_semantic_raw.csv"), index=False)

    # Exp 3D (R2 & R3 FIX): Full calibration score archival + 20 shared scenarios + two-source uncertainty + pooled risk!
    print("[Exp 3D] Matched-Recalibration vs Fixed-Calibrator at shifted regime (20 scenarios x 5 splits + full archival)...")
    shift_methods = ["CIR-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "RA-LOC-Gated"]
    shift_tasks = []
    for m_i, m_name in enumerate(shift_methods):
        for s_i in range(5):
            shift_tasks.append((m_name, s_i, 77000 + m_i * 1000 + s_i * 100, 80, 60, 0.10, None, 0.80, 12.0, 160.0))

    v_shift: Dict[str, List[RuntimeVerifier]] = {m: [None] * 5 for m in shift_methods}
    shift_cal_res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for item in ex.map(_cal_worker, shift_tasks):
            m, s_i, cseed, q_val, sc_arr = item
            vt = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
            vt.set_calibration_scores(sc_arr, alpha=0.10)
            v_shift[m][s_i] = vt
            shift_cal_res.append(item)

    save_calibration_archive(
        shift_cal_res, "exp3d_shift_calibration_splits.csv", "exp3d_shift_calibration_scores_raw.csv"
    )

    n_shift_trials = 20
    sc_kw_shift = dict(n_targets=60, n_anchors=16, nlos_severity=0.80, context_richness=0.85, node_budget_mj=12.0, anchor_budget_mj=160.0, deadline_ms=480.0)
    sim_3d_tasks = []
    for m_name in shift_methods:
        for t in range(n_shift_trials):
            sim_3d_tasks.append(((m_name, t), seed + 8000 + t, sc_kw_shift, m_name, seed + 99000 + t, None, None, verifiers_by_method[m_name][0].q_hat, True, False))

    map_3d = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, sim_3d_tasks):
            map_3d[tag] = (bm, out)

    rows_3d, raw_3d = [], []
    for m_name in shift_methods:
        for mode_label, v_list in [("Fixed-Default-Cal", verifiers_by_method[m_name]), ("Matched-Recalibrated", v_shift[m_name])]:
            qs = [v.q_hat for v in v_list]
            comp_mat = np.zeros((n_shift_trials, 5), dtype=float)
            cov_mat = np.zeros((n_shift_trials, 5), dtype=float)
            n_acc_mat = np.zeros((n_shift_trials, 5), dtype=float)
            n_err_mat = np.zeros((n_shift_trials, 5), dtype=float)
            run_risks = []
            for t in range(n_shift_trials):
                bm, out = map_3d[(m_name, t)]
                for s_i, v in enumerate(v_list):
                    ms = evaluate_frozen_outcomes(m_name, bm, out, v.q_hat)
                    comp_mat[t, s_i] = ms.completion_rate
                    cov_mat[t, s_i] = ms.coverage_rate
                    n_acc_mat[t, s_i] = ms.n_accepted
                    n_err_mat[t, s_i] = ms.n_accepted_error
                    if np.isfinite(ms.cond_accepted_error_risk):
                        run_risks.append(ms.cond_accepted_error_risk)
                    raw_3d.append({
                        "method": m_name, "cal_mode": mode_label, "trial": t, "cal_split": s_i,
                        "q_hat": v.q_hat, "completion_rate": ms.completion_rate, "coverage_rate": ms.coverage_rate,
                        "n_accepted": ms.n_accepted, "n_accepted_error": ms.n_accepted_error,
                        "cond_accepted_error_risk": ms.cond_accepted_error_risk,
                    })
            tot_acc = int(n_acc_mat.sum())
            tot_err = int(n_err_mat.sum())
            c_lo, c_hi = crossed_bootstrap_mean_ci(comp_mat, seed=32626, n_boot=10000)
            v_lo, v_hi = crossed_bootstrap_mean_ci(cov_mat, seed=32626, n_boot=10000)
            r_lo, r_hi = crossed_bootstrap_pooled_ratio_ci(n_err_mat, n_acc_mat, seed=32626, n_boot=10000)
            rows_3d.append({
                "method": m_name, "cal_mode": mode_label, "n_scenarios": n_shift_trials,
                "q_hat_mean": float(np.mean(qs)), "q_hat_std": float(np.std(qs, ddof=1)),
                "completion_rate": float(comp_mat.mean()),
                "completion_scen_std": float(comp_mat.mean(axis=1).std(ddof=1)),
                "completion_cal_std": float(comp_mat.mean(axis=0).std(ddof=1)),
                "completion_boot2_low": c_lo, "completion_boot2_high": c_hi,
                "coverage_rate": float(cov_mat.mean()),
                "coverage_scen_std": float(cov_mat.mean(axis=1).std(ddof=1)),
                "coverage_cal_std": float(cov_mat.mean(axis=0).std(ddof=1)),
                "coverage_boot2_low": v_lo, "coverage_boot2_high": v_hi,
                "pooled_cond_accepted_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
                "pooled_risk_boot2_low": r_lo, "pooled_risk_boot2_high": r_hi,
                "run_mean_cond_risk": float(np.mean(run_risks)) if run_risks else float("nan"),
                "zero_accept_rate": float((n_acc_mat == 0).mean()),
            })
    df_3d = pd.DataFrame(rows_3d)
    df_3d.to_csv(os.path.join(DATA_DIR, "exp3d_matched_vs_transfer.csv"), index=False)
    pd.DataFrame(raw_3d).to_csv(os.path.join(DATA_DIR, "exp3d_matched_vs_transfer_raw.csv"), index=False)
    print(df_3d[["method", "cal_mode", "q_hat_mean", "completion_rate", "coverage_rate", "coverage_boot2_low", "coverage_boot2_high", "pooled_cond_accepted_risk", "zero_accept_rate"]].to_string(index=False))


def run_exp4_conformal_sweep(verifiers_by_method: Dict[str, List[RuntimeVerifier]], seed: int = 2026) -> pd.DataFrame:
    """
    M7-2 FIX: Evaluates the monotone DTM-CP alpha-sweep on the EXACT 20 shared primary
    benchmark scenarios (`seed + 1000 + t`, `seed + 5000 + t * 43 + m_idx`) so alpha=0.10
    matches Table IV (`exp1_main_comparison.csv`) to full floating-point precision!
    """
    print("\n[Exp 4 / M7-2] Parallelized fixed-score monotone DTM-CP alpha sweep on shared 20 scenarios...")
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25]
    eval_methods = ["RA-LOC-Gated", "RA-LOC-Full", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "CIR-Heuristic-RA", "Unverified-USP"]
    m_idx_map = {
        "CIR-Heuristic-RA": 2,
        "Context-Heuristic-RA": 3,
        "CIR-Gated-CtxHeur-RA": 4,
        "Unverified-USP": 6,
        "RA-LOC-Full": 7,
        "RA-LOC-Gated": 8,
    }
    sc_kw = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )

    tasks_4 = []
    for m in eval_methods:
        q0 = (verifiers_by_method[m][0] if m in verifiers_by_method else verifiers_by_method["RA-LOC-Gated"][0]).q_hat
        for t in range(20):
            sc_seed = seed + 1000 + t
            run_seed = seed + 5000 + t * 43 + m_idx_map[m]
            tasks_4.append(((m, t), sc_seed, sc_kw, m, run_seed, None, None, q0, True, False))

    cached = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, tasks_4):
            cached[tag] = (bm, out)

    rows, raw_4 = [], []
    for alpha in alphas:
        for m in eval_methods:
            v_list = verifiers_by_method[m] if m in verifiers_by_method else verifiers_by_method["RA-LOC-Gated"]
            is_ver = m in verifiers_by_method
            qs = [v.clone_with_alpha(alpha).q_hat for v in v_list]
            cov_mat = np.zeros((20, 5), dtype=float)
            acc_mat = np.zeros((20, 5), dtype=float)
            jnt_mat = np.zeros((20, 5), dtype=float)
            cmp_mat = np.zeros((20, 5), dtype=float)
            n_acc_mat = np.zeros((20, 5), dtype=float)
            n_err_mat = np.zeros((20, 5), dtype=float)
            run_conds = []
            for t in range(20):
                base_met, outcomes = cached[(m, t)]
                for s_i, q_v in enumerate(qs):
                    met = evaluate_frozen_outcomes(m, base_met, outcomes, q_v, is_verified=is_ver)
                    cov_mat[t, s_i] = met.coverage_rate
                    acc_mat[t, s_i] = met.acceptance_rate
                    jnt_mat[t, s_i] = met.joint_accepted_error_rate
                    cmp_mat[t, s_i] = met.completion_rate
                    n_acc_mat[t, s_i] = met.n_accepted
                    n_err_mat[t, s_i] = met.n_accepted_error
                    if np.isfinite(met.cond_accepted_error_risk):
                        run_conds.append(met.cond_accepted_error_risk)
                    raw_4.append({
                        "alpha": alpha, "method": m, "trial": t, "cal_split": s_i, "q_hat": q_v,
                        "coverage_rate": met.coverage_rate, "acceptance_rate": met.acceptance_rate,
                        "completion_rate": met.completion_rate, "joint_accepted_error": met.joint_accepted_error_rate,
                        "n_accepted": met.n_accepted, "n_accepted_error": met.n_accepted_error,
                    })
            tot_acc = int(n_acc_mat.sum())
            tot_err = int(n_err_mat.sum())
            rows.append({
                "alpha": alpha, "nominal_coverage": 1.0 - alpha,
                "q_hat_mean": float(np.mean(qs)), "q_hat_std": float(np.std(qs, ddof=1)),
                "method": m,
                "empirical_coverage": float(cov_mat.mean()),
                "empirical_coverage_scen_std": float(cov_mat.mean(axis=1).std(ddof=1)),
                "empirical_coverage_cal_std": float(cov_mat.mean(axis=0).std(ddof=1)),
                "acceptance_rate": float(acc_mat.mean()),
                "joint_accepted_error": float(jnt_mat.mean()),
                "pooled_cond_accepted_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
                "cond_accepted_risk": float(np.mean(run_conds)) if run_conds else float("nan"),
                "zero_accept_rate": float((n_acc_mat == 0).mean()),
                "completion_rate": float(cmp_mat.mean()),
                "completion_cal_std": float(cmp_mat.mean(axis=0).std(ddof=1)),
            })
    df_4 = pd.DataFrame(rows)
    df_4.to_csv(os.path.join(DATA_DIR, "exp4_conformal_calibration.csv"), index=False)
    pd.DataFrame(raw_4).to_csv(os.path.join(DATA_DIR, "exp4_conformal_calibration_raw.csv"), index=False)
    return df_4


def run_exp5_robustness(verifiers_by_method: Dict[str, List[RuntimeVerifier]], seed: int = 6026) -> pd.DataFrame:
    print("\n[Exp 5] Parallelized Prior & Context Robustness across ALL 5 splits + two-source uncertainty...")
    configs = [
        ("Prior=5m, Ctx=0.85", 5.0, 0.85),
        ("Prior=11m (Default), Ctx=0.85", 11.0, 0.85),
        ("Prior=25m, Ctx=0.85", 25.0, 0.85),
        ("No Prior (Center), Ctx=0.85", 0.0, 0.85),
        ("Prior=11m, Ctx=0.40 (Noisy)", 11.0, 0.40),
        ("Prior=11m, Ctx=0.00 (Corrupt)", 11.0, 0.00),
    ]
    eval_methods = ["CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "RA-LOC-Gated", "Unverified-USP"]
    tasks_5 = []
    for label, p_std, c_rich in configs:
        sc_kw = dict(n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=c_rich, prior_std_m=p_std, node_budget_mj=11.5, deadline_ms=480.0)
        for m in eval_methods:
            q0 = (verifiers_by_method[m][0] if m in verifiers_by_method else verifiers_by_method["RA-LOC-Gated"][0]).q_hat
            for t in range(10):
                tasks_5.append(((label, m, t), seed + 100 + t, sc_kw, m, seed + 500 + t, None, None, q0, True, False))

    map_5 = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, tasks_5):
            map_5[tag] = (bm, out)

    rows, raw_5 = [], []
    for label, p_std, c_rich in configs:
        for m in eval_methods:
            v_list = verifiers_by_method[m] if m in verifiers_by_method else verifiers_by_method["RA-LOC-Gated"]
            is_ver = m in verifiers_by_method
            comp_mat = np.zeros((10, 5), dtype=float)
            n_acc_mat = np.zeros((10, 5), dtype=float)
            n_err_mat = np.zeros((10, 5), dtype=float)
            lats, bv, dv, run_risks = [], [], [], []
            for t in range(10):
                bm, out = map_5[(label, m, t)]
                lats.append(bm.mean_latency_ms)
                bv.append(bm.node_budget_viol_rate)
                dv.append(bm.deadline_violation_rate)
                for s_i, v in enumerate(v_list):
                    ms = evaluate_frozen_outcomes(m, bm, out, v.q_hat, is_verified=is_ver)
                    comp_mat[t, s_i] = ms.completion_rate
                    n_acc_mat[t, s_i] = ms.n_accepted
                    n_err_mat[t, s_i] = ms.n_accepted_error
                    if np.isfinite(ms.cond_accepted_error_risk):
                        run_risks.append(ms.cond_accepted_error_risk)
                    raw_5.append({
                        "regime": label, "prior_std_m": p_std, "context_richness": c_rich,
                        "method": m, "trial": t, "cal_split": s_i, "q_hat": v.q_hat,
                        "completion_rate": ms.completion_rate, "coverage_rate": ms.coverage_rate,
                        "n_accepted": ms.n_accepted, "n_accepted_error": ms.n_accepted_error,
                        "cond_accepted_error_risk": ms.cond_accepted_error_risk,
                    })
            tot_acc = int(n_acc_mat.sum())
            tot_err = int(n_err_mat.sum())
            c_lo, c_hi = crossed_bootstrap_mean_ci(comp_mat, seed=32626, n_boot=10000)
            r_lo, r_hi = crossed_bootstrap_pooled_ratio_ci(n_err_mat, n_acc_mat, seed=32626, n_boot=10000)
            rows.append({
                "regime": label, "prior_std_m": p_std, "context_richness": c_rich, "method": m,
                "completion_rate": float(comp_mat.mean()),
                "completion_scen_std": float(comp_mat.mean(axis=1).std(ddof=1)),
                "completion_cal_std": float(comp_mat.mean(axis=0).std(ddof=1)),
                "completion_boot2_low": c_lo, "completion_boot2_high": c_hi,
                "pooled_cond_accepted_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
                "pooled_risk_boot2_low": r_lo, "pooled_risk_boot2_high": r_hi,
                "cond_accepted_risk": float(np.mean(run_risks)) if run_risks else float("nan"),
                "zero_accept_rate": float((n_acc_mat == 0).mean()),
                "mean_latency_ms": float(np.mean(lats)),
                "node_budget_viol": float(np.mean(bv)), "deadline_viol": float(np.mean(dv)),
            })
    df_5 = pd.DataFrame(rows)
    df_5.to_csv(os.path.join(DATA_DIR, "exp5_robustness.csv"), index=False)
    pd.DataFrame(raw_5).to_csv(os.path.join(DATA_DIR, "exp5_robustness_raw.csv"), index=False)
    return df_5


def export_exp1b_20x20_diagnostics(
    trajs_by_method: Dict[str, list],
    unv_comp_vec: np.ndarray,
    df_1b: pd.DataFrame,
) -> pd.DataFrame:
    """Exports full 20-scenario x 20-split matrix + overall pooled risk + 20-split 2-source paired diagnostics."""
    audit_methods = [m for m in ("CIR-Gated-CtxHeur-RA", "RA-LOC-Full", "RA-LOC-Gated") if m in trajs_by_method and m in set(df_1b["method"])]
    raw_20x20 = []
    comp_mats, cov_mats, acc_mats, err_mats = {}, {}, {}, {}

    for m in audit_methods:
        sub_sp = df_1b[df_1b["method"] == m].sort_values("cal_split")
        qs = sub_sp["q_hat_090"].values
        c_mat = np.zeros((20, 20), dtype=float)
        v_mat = np.zeros((20, 20), dtype=float)
        a_mat = np.zeros((20, 20), dtype=int)
        e_mat = np.zeros((20, 20), dtype=int)
        for t, (bm, out) in enumerate(trajs_by_method[m]):
            for s_i, q_v in enumerate(qs):
                ms = evaluate_frozen_outcomes(m, bm, out, float(q_v), is_verified=True)
                c_mat[t, s_i] = ms.completion_rate
                v_mat[t, s_i] = ms.coverage_rate
                a_mat[t, s_i] = ms.n_accepted
                e_mat[t, s_i] = ms.n_accepted_error
                raw_20x20.append({
                    "method": m, "trial": t, "cal_split": s_i, "q_hat_090": float(q_v),
                    "completion_rate": ms.completion_rate, "coverage_rate": ms.coverage_rate,
                    "acceptance_rate": ms.acceptance_rate,
                    "n_accepted": ms.n_accepted, "n_accepted_error": ms.n_accepted_error,
                })
        comp_mats[m] = c_mat
        cov_mats[m] = v_mat
        acc_mats[m] = a_mat
        err_mats[m] = e_mat

        # Assert exact consistency with per-split summary df_1b
        assert np.max(np.abs(c_mat.mean(axis=0) - sub_sp["completion_rate"].values)) < 1e-14
        assert np.max(np.abs(v_mat.mean(axis=0) - sub_sp["coverage_rate"].values)) < 1e-14

    pd.DataFrame(raw_20x20).to_csv(os.path.join(DATA_DIR, "exp1b_repeated_calibration_20x20_raw.csv"), index=False)

    unv_mat_20 = np.repeat(unv_comp_vec[:, None], 20, axis=1)
    du_lo, du_hi = crossed_bootstrap_paired_diff_ci(
        comp_mats["RA-LOC-Gated"], unv_mat_20, independent_cal_splits=False, seed=32626, n_boot=20000
    )
    dc_lo, dc_hi = crossed_bootstrap_paired_diff_ci(
        comp_mats["RA-LOC-Gated"], comp_mats["CIR-Gated-CtxHeur-RA"], independent_cal_splits=True, seed=32626, n_boot=20000
    )
    df_lo, df_hi = (float("nan"), float("nan"))
    if "RA-LOC-Full" in comp_mats:
        df_lo, df_hi = crossed_bootstrap_paired_diff_ci(
            comp_mats["RA-LOC-Gated"], comp_mats["RA-LOC-Full"], independent_cal_splits=True, seed=32626, n_boot=20000
        )

    sum_rows = []
    for m in audit_methods:
        sub_sp = df_1b[df_1b["method"] == m].sort_values("cal_split")
        c_mat, v_mat = comp_mats[m], cov_mats[m]
        tot_acc = int(acc_mats[m].sum())
        tot_err = int(err_mats[m].sum())
        c_lo, c_hi = crossed_bootstrap_mean_ci(c_mat, seed=32626, n_boot=20000)
        v_lo, v_hi = crossed_bootstrap_mean_ci(v_mat, seed=32626, n_boot=20000)
        sum_rows.append({
            "method": m,
            "n_calibrators": 20,
            "n_scenarios": 20,
            "q_hat_mean": float(sub_sp["q_hat_090"].mean()),
            "q_hat_std": float(sub_sp["q_hat_090"].std(ddof=1)),
            "completion_mean": float(c_mat.mean()),
            "completion_cal_std": float(c_mat.mean(axis=0).std(ddof=1)),
            "completion_min_calibrator": float(c_mat.mean(axis=0).min()),
            "completion_max_calibrator": float(c_mat.mean(axis=0).max()),
            "completion_boot2_low": c_lo,
            "completion_boot2_high": c_hi,
            "coverage_mean": float(v_mat.mean()),
            "coverage_cal_std": float(v_mat.mean(axis=0).std(ddof=1)),
            "coverage_min_calibrator": float(v_mat.mean(axis=0).min()),
            "coverage_max_calibrator": float(v_mat.mean(axis=0).max()),
            "coverage_boot2_low": v_lo,
            "coverage_boot2_high": v_hi,
            "per_calibrator_pooled_risk_mean": float(sub_sp["pooled_cond_risk"].mean()),
            "per_calibrator_pooled_risk_std": float(sub_sp["pooled_cond_risk"].std(ddof=1)),
            "overall_20split_accepted_count": tot_acc,
            "overall_20split_error_count": tot_err,
            "overall_20split_pooled_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "delta_gated_minus_unv": float(comp_mats["RA-LOC-Gated"].mean() - unv_comp_vec.mean()) if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_unv_boot2_low": du_lo if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_unv_boot2_high": du_hi if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_cgate": float(comp_mats["RA-LOC-Gated"].mean() - comp_mats["CIR-Gated-CtxHeur-RA"].mean()) if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_cgate_boot2_low": dc_lo if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_cgate_boot2_high": dc_hi if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_full": float(comp_mats["RA-LOC-Gated"].mean() - comp_mats["RA-LOC-Full"].mean()) if (m == "RA-LOC-Gated" and "RA-LOC-Full" in comp_mats) else float("nan"),
            "delta_gated_minus_full_boot2_low": df_lo if m == "RA-LOC-Gated" else float("nan"),
            "delta_gated_minus_full_boot2_high": df_hi if m == "RA-LOC-Gated" else float("nan"),
        })
    df_sum20 = pd.DataFrame(sum_rows)
    df_sum20.to_csv(os.path.join(DATA_DIR, "exp1b_repeated_calibration_summary.csv"), index=False)
    print("--- Exp 1B 20-Split Calibration Audit Summary (including 20x20 diagnostics) ---")
    print(df_sum20.to_string(index=False))
    return df_sum20


def _load_verifiers_from_archive(raw_csv: str, methods: List[str], n_splits: int = 5) -> Dict[str, List[RuntimeVerifier]]:
    df_raw = pd.read_csv(os.path.join(DATA_DIR, raw_csv))
    out: Dict[str, List[RuntimeVerifier]] = {m: [None] * n_splits for m in methods}
    for m in methods:
        for s_i in range(n_splits):
            sc_arr = df_raw[(df_raw["method"] == m) & (df_raw["cal_split"] == s_i)].sort_values("cal_scenario_idx")["nonconformity_score"].values
            vt = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
            vt.set_calibration_scores(sc_arr, alpha=0.10)
            out[m][s_i] = vt
    return out


def _refresh_aligned_exp2_ablation(verifiers_by_method: Dict[str, List[RuntimeVerifier]], seed: int = 2026) -> pd.DataFrame:
    """Recomputes Exp 2 ablation table with m10 exact seed (+7) alignment for w/o Event Gating (Recal.)."""
    n_trials = 20
    sc_kwargs_base = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    df_nc_raw = pd.read_csv(os.path.join(DATA_DIR, "exp2_noctx_calibration_scores_raw.csv"))
    v_no_ctx_recal: List[RuntimeVerifier] = [None] * 5
    for s_i in range(5):
        sc_arr = df_nc_raw[df_nc_raw["cal_split"] == s_i].sort_values("cal_scenario_idx")["nonconformity_score"].values
        vt = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
        vt.set_calibration_scores(sc_arr, alpha=0.10)
        v_no_ctx_recal[s_i] = vt

    v_gated = verifiers_by_method["RA-LOC-Gated"]
    v_full = verifiers_by_method["RA-LOC-Full"]
    no_ctx_flags = {"use_energy_geom_shield": True, "use_timeout_guard": True, "use_conformal": True, "use_fallback": True, "use_gating": True, "use_context": False}
    ab_sim_variants = [
        ("RA-LOC-Gated (Full)", None, "RA-LOC-Gated", 8, v_gated[0].q_hat),
        ("RA-LOC-Full-Ref", None, "RA-LOC-Full", 7, v_full[0].q_hat),
        ("w/o Shield & Fallback", {"use_energy_geom_shield": False, "use_timeout_guard": True, "use_conformal": True, "use_fallback": False, "use_gating": True, "use_context": True}, "RA-LOC-Gated", 8, v_gated[0].q_hat),
        ("w/o Timeout Guard", {"use_energy_geom_shield": True, "use_timeout_guard": False, "use_conformal": True, "use_fallback": True, "use_gating": True, "use_context": True}, "RA-LOC-Gated", 8, v_gated[0].q_hat),
        ("w/o Simplex Fallback", {"use_energy_geom_shield": True, "use_timeout_guard": True, "use_conformal": True, "use_fallback": False, "use_gating": True, "use_context": True}, "RA-LOC-Gated", 8, v_gated[0].q_hat),
        ("w/o Conformal Gate", {"use_energy_geom_shield": True, "use_timeout_guard": True, "use_conformal": False, "use_fallback": True, "use_gating": True, "use_context": True}, "RA-LOC-Gated", 8, v_gated[0].q_hat),
        ("w/o Sem. Context (Fixed-q)", no_ctx_flags, "RA-LOC-Gated", 8, v_gated[0].q_hat),
    ]
    tasks = []
    for t in range(n_trials):
        sc_seed = seed + 1000 + t
        for v_name, v_flags, m_call, m_off, q0 in ab_sim_variants:
            run_seed = seed + 5000 + t * 43 + m_off
            tasks.append(((t, v_name), sc_seed, sc_kwargs_base, m_call, run_seed, None, v_flags, q0, True, False))

    ab_trajs = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out, _ in ex.map(_sim_worker, tasks):
            ab_trajs[tag] = (bm, out)

    variants = [
        ("RA-LOC-Gated (Full)", {"use_conformal": True}, v_gated, "Matched"),
        ("w/o Shield & Fallback", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Timeout Guard", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Simplex Fallback", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Conformal Gate", {"use_conformal": False}, v_gated, "Heuristic"),
        ("w/o Event Gating (Recal.)", {"use_conformal": True}, v_full, "Matched"),
        ("w/o Sem. Context (Fixed-q)", {"use_conformal": True}, v_gated, "Fixed-q"),
        ("w/o Sem. Context (Recal.)", {"use_conformal": True}, v_no_ctx_recal, "Matched"),
    ]
    ab_raw = []
    for t in range(n_trials):
        for v_name, v_flags, v_use, cal_mode in variants:
            if v_name == "w/o Event Gating (Recal.)":
                base_met, outcomes = ab_trajs[(t, "RA-LOC-Full-Ref")]
            elif v_name == "w/o Sem. Context (Recal.)":
                base_met, outcomes = ab_trajs[(t, "w/o Sem. Context (Fixed-q)")]
            else:
                base_met, outcomes = ab_trajs[(t, v_name)]
            for s_idx, v in enumerate(v_use):
                met_s = evaluate_frozen_outcomes("RA-LOC-Gated", base_met, outcomes, v.q_hat, is_verified=True, use_conformal=v_flags["use_conformal"])
                r = dataclasses.asdict(met_s)
                r["variant"] = v_name
                r["cal_mode"] = cal_mode
                r["trial"] = t
                r["cal_split"] = s_idx
                r["q_hat"] = v.q_hat
                ab_raw.append(r)

    df_ab_raw = pd.DataFrame(ab_raw)
    df_ab_raw.to_csv(os.path.join(DATA_DIR, "exp2_ablation_raw.csv"), index=False)
    num_cols = [c for c in df_ab_raw.columns if c not in ("method", "variant", "cal_mode", "trial", "cal_split", "q_hat")]
    ab_scen = df_ab_raw.groupby(["variant", "cal_mode", "trial"], sort=False)[num_cols].mean().reset_index()
    ab_m = ab_scen.groupby(["variant", "cal_mode"], sort=False)[num_cols].mean()
    ab_s = ab_scen.groupby(["variant", "cal_mode"], sort=False)[num_cols].std()
    ab_sp = df_ab_raw.groupby(["variant", "cal_mode", "cal_split"], sort=False)[num_cols].mean().reset_index()
    ab_cal_s = ab_sp.groupby(["variant", "cal_mode"], sort=False)[num_cols].std()

    ab_rows = []
    for v_name, _, _, cal_mode in variants:
        sub_v = df_ab_raw[(df_ab_raw["variant"] == v_name) & (df_ab_raw["cal_mode"] == cal_mode)]
        tot_acc = int(sub_v["n_accepted"].sum())
        tot_err = int(sub_v["n_accepted_error"].sum())
        r = {
            "variant": v_name,
            "cal_mode": cal_mode,
            "pooled_cond_accepted_risk": (tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "zero_accept_rate": float((sub_v["n_accepted"] == 0).mean()),
        }
        for c in num_cols:
            r[f"{c}_mean"] = float(ab_m.loc[(v_name, cal_mode), c])
            r[f"{c}_std"] = float(ab_s.loc[(v_name, cal_mode), c])
            r[f"{c}_cal_std"] = float(ab_cal_s.loc[(v_name, cal_mode), c])
        ab_rows.append(r)
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(os.path.join(DATA_DIR, "exp2_ablation.csv"), index=False)
    return df_ab


def _run_all_v19_supplements(seed: int = 2026) -> float:
    t_s0 = time.time()
    # Populate val10_calls_per_node in exp2c_threshold_sensitivity.csv using cached calibration splits
    run_exp2c_threshold_sensitivity(DATA_DIR, evaluate_frozen_outcomes, save_calibration_archive, seed=seed, reuse_cached_cal=True)
    run_exp1e_v18_marginal_coverage_audit(DATA_DIR, crossed_bootstrap_mean_ci)
    run_exp1f_naive_rta_and_cem_planner(
        DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci,
        crossed_bootstrap_pooled_ratio_ci, save_calibration_archive, seed=seed,
    )
    run_exp2b_v18_pilot_frozen_and_coupled(DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci, seed=seed)
    run_exp3e_v18_sequence_aci_and_exact_crc(
        DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci,
        crossed_bootstrap_pooled_ratio_ci, seed=4026,
    )
    run_exp5b_corrupted_context_attribution(DATA_DIR, evaluate_frozen_outcomes, seed=8026)
    run_exp6a_scale_density_contention(DATA_DIR, evaluate_frozen_outcomes)
    run_exp6b_cost_and_constant_perturbations(DATA_DIR)
    run_exp6c_ieee802154a_dw3000_benchmark(
        DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci,
        crossed_bootstrap_pooled_ratio_ci, save_calibration_archive,
    )
    export_parameter_provenance_manifest(DATA_DIR)
    return round(time.time() - t_s0, 2)


def verify_cross_table_consistency() -> None:
    """Asserts exact floating-point consistency, RFC-8259 strict JSON compliance, and full raw-archive completeness."""
    df1 = pd.read_csv(os.path.join(DATA_DIR, "exp1_main_comparison.csv")).set_index("method")
    df2 = pd.read_csv(os.path.join(DATA_DIR, "exp2_ablation.csv")).set_index("variant")
    df4 = pd.read_csv(os.path.join(DATA_DIR, "exp4_conformal_calibration.csv"))
    df4_10 = df4[np.isclose(df4["alpha"], 0.10)].set_index("method")
    df2b = pd.read_csv(os.path.join(DATA_DIR, "exp2b_coupled_stopping.csv")).set_index("variant")

    # 1. RA-LOC-Gated: Exp 1 == Exp 2 == Exp 4 (alpha=0.10)
    assert abs(df1.loc["RA-LOC-Gated", "completion_rate_mean"] - df2.loc["RA-LOC-Gated (Full)", "completion_rate_mean"]) < 1e-14
    assert abs(df1.loc["RA-LOC-Gated", "pooled_cond_accepted_risk"] - df2.loc["RA-LOC-Gated (Full)", "pooled_cond_accepted_risk"]) < 1e-14
    assert abs(df1.loc["RA-LOC-Gated", "completion_rate_mean"] - df4_10.loc["RA-LOC-Gated", "completion_rate"]) < 1e-14
    assert abs(df1.loc["RA-LOC-Gated", "coverage_rate_mean"] - df4_10.loc["RA-LOC-Gated", "empirical_coverage"]) < 1e-14

    # 2. RA-LOC-Full == Exp 2 `w/o Event Gating (Recal.)` == Exp 4 (alpha=0.10)
    assert abs(df1.loc["RA-LOC-Full", "completion_rate_mean"] - df2.loc["w/o Event Gating (Recal.)", "completion_rate_mean"]) < 1e-14
    assert abs(df1.loc["RA-LOC-Full", "pooled_cond_accepted_risk"] - df2.loc["w/o Event Gating (Recal.)", "pooled_cond_accepted_risk"]) < 1e-14
    assert abs(df1.loc["RA-LOC-Full", "avg_planner_calls_mean"] - df2.loc["w/o Event Gating (Recal.)", "avg_planner_calls_mean"]) < 1e-14

    # 3. Decoupled DTM-CP vs Subsampled n=40 vs Pilot-Frozen (40+40 & 40+80) vs Coupled-Stop (M6)
    assert df2b.loc["RA-LOC-Gated (Decoupled DTM-CP)", "split_energy_drift_mj_sd"] < 1e-9
    assert df2b.loc["RA-LOC-Gated (DTM-CP, Subsampled n=40)", "split_energy_drift_mj_sd"] < 1e-9
    assert df2b.loc["RA-LOC-Full (Decoupled DTM-CP)", "split_energy_drift_mj_sd"] < 1e-9
    assert "Pilot-Frozen Two-Stage CP (40+40)" in df2b.index
    assert "Pilot-Frozen Two-Stage CP (40+80)" in df2b.index
    assert df2b.loc["Coupled-Stop (3R-Cal -> q-Stop)", "split_energy_drift_mj_sd"] > 1.0
    assert df2b.loc["Coupled-Stop (Split-Half q-Stop)", "split_energy_drift_mj_sd"] > 1.0

    # 4. Shifted regime Exp 3D == Exp 3E exact seed alignment + 160-row ACI episode auditability (M7)
    df3d = pd.read_csv(os.path.join(DATA_DIR, "exp3d_matched_vs_transfer.csv"))
    df3e = pd.read_csv(os.path.join(DATA_DIR, "exp3e_aci_crc_shift.csv")).set_index("mechanism")
    r3d_fix = df3d[(df3d["method"] == "RA-LOC-Gated") & (df3d["cal_mode"] == "Fixed-Default-Cal")].iloc[0]
    r3d_rec = df3d[(df3d["method"] == "RA-LOC-Gated") & (df3d["cal_mode"] == "Matched-Recalibrated")].iloc[0]
    assert abs(r3d_fix["completion_rate"] - df3e.loc["Fixed Default DTM-CP (Source N=80)", "completion_rate"]) < 1e-14
    assert abs(r3d_rec["completion_rate"] - df3e.loc["Matched Target DTM-CP (Recalibrated N=60)", "completion_rate"]) < 1e-14
    assert abs(r3d_rec["coverage_rate"] - df3e.loc["Matched Target DTM-CP (Recalibrated N=60)", "coverage_rate"]) < 1e-14

    df_aci_ep = pd.read_csv(os.path.join(DATA_DIR, "exp3e_aci_per_episode_raw.csv"))
    assert len(df_aci_ep) == 160, f"Expected 160 per-episode ACI rows, got {len(df_aci_ep)}"
    ns_sub = df_aci_ep[df_aci_ep["mechanism"] == "Online ACI (Node-Stream, gamma=0.02)"]
    assert len(ns_sub) == 20
    assert abs(float(ns_sub["coverage_rate"].mean()) - df3e.loc["Online ACI (Node-Stream, gamma=0.02)", "coverage_rate"]) < 1e-14
    assert abs(float(ns_sub["n_accepted_error"].sum() / ns_sub["n_accepted"].sum()) - df3e.loc["Online ACI (Node-Stream, gamma=0.02)", "pooled_cond_risk"]) < 1e-14

    # 5. Complexity bound check on trial0 round logs: K_tot <= M + R_max = 19 (Section 6.2)
    df_r0 = pd.read_csv(os.path.join(DATA_DIR, "exp1_round_action_logs_trial0.csv"))
    for _, grp in df_r0.groupby(["method", "target_idx"]):
        k_tot = sum(len(eval(s)) + (1 if c else 0) for s, c in zip(grp["approved_anchors"], grp["use_coop"]) if isinstance(s, str) and s.startswith("["))
        assert k_tot <= 16 + 3, f"Cumulative links {k_tot} exceeded M + R_max = 19"

    # 6. Strict RFC-8259 JSON compliance check on parameter_provenance_manifest.json (Section 6.5)
    with open(os.path.join(DATA_DIR, "parameter_provenance_manifest.json"), "r", encoding="utf-8") as mf:
        parsed_mf = json.load(mf, parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token: {tok}")))
    assert parsed_mf["schema_version"] == "ver1.15"

    # 7. ver1.10--ver1.13 M1, M2, M3, M4, M5 assertions
    from supplements_v110 import compute_shared_trajectory_variance_components
    df_1g_gen = pd.read_csv(os.path.join(DATA_DIR, "exp1g_multiseed_generalization.csv")).set_index("method")
    df_1g_braw = pd.read_csv(os.path.join(DATA_DIR, "exp1g_multiseed_banks_raw.csv"))
    assert "entity_viol_mean" in df_1g_gen.columns and "deadline_viol_mean" in df_1g_gen.columns
    assert "global_pooled_risk" in df_1g_gen.columns and "global_energy_per_success_mj" in df_1g_gen.columns
    assert "n_accepted" in df_1g_braw.columns and "n_accepted_error" in df_1g_braw.columns and "n_reliable" in df_1g_braw.columns
    for m_chk, grp_b in df_1g_braw.groupby("method"):
        assert int(grp_b["n_targets"].sum()) == 32000
        assert abs(float(grp_b["n_accepted_error"].sum() / grp_b["n_accepted"].sum()) - float(df_1g_gen.loc[m_chk, "global_pooled_risk"])) < 1e-14
        assert abs(float(grp_b["total_sensor_energy_mj"].sum() / grp_b["n_reliable"].sum()) - float(df_1g_gen.loc[m_chk, "global_energy_per_success_mj"])) < 1e-12
    assert np.allclose(
        df_1g_braw["entity_budget_viol_rate"] + df_1g_braw["deadline_violation_rate"],
        df_1g_braw["total_viol_rate"],
        atol=1e-14,
    )
    assert np.allclose(
        df_1g_gen["entity_viol_mean"] + df_1g_gen["deadline_viol_mean"],
        df_1g_gen["total_viol_rate"],
        atol=1e-14,
    )
    df_sum20 = pd.read_csv(os.path.join(DATA_DIR, "exp1b_repeated_calibration_summary.csv")).set_index("method")
    assert "RA-LOC-Full" in df_sum20.index and int(df_sum20.loc["RA-LOC-Full", "n_calibrators"]) == 20

    # Assert 8,000-row full ANOVA raw archive & exact split-plot shared-trajectory recomputability (ver1.13 M3)
    df_vd_raw = pd.read_csv(os.path.join(DATA_DIR, "exp1g_vardecomp_raw.csv"))
    df_vd_sum = pd.read_csv(os.path.join(DATA_DIR, "exp1g_variance_decomposition.csv"))
    assert len(df_vd_raw) == 8000, f"Expected 8,000 ANOVA raw rows, got {len(df_vd_raw)}"
    assert set(df_vd_raw["scenario_idx"].unique()) == set(range(100))
    for m_vd in ("Unverified-USP", "RA-LOC-Full", "RA-LOC-Gated", "RA-LOC-Gated-CEM"):
        sub_r = df_vd_raw[df_vd_raw["method"] == m_vd].sort_values(["scenario_idx", "cal_idx", "planner_seed_idx"])
        Y = sub_r["completion_rate"].values.reshape(100, 5, 4)
        vc = compute_shared_trajectory_variance_components(Y)
        row_s = df_vd_sum[(df_vd_sum["method"] == m_vd) & (df_vd_sum["metric"] == "completion_rate")].iloc[0]
        assert abs(vc["grand_mean"] - float(row_s["grand_mean"])) < 1e-13
        assert abs(vc["sd_scenario"] - float(row_s["sd_scenario"])) < 1e-13
        assert abs(vc["sd_calibrator"] - float(row_s["sd_calibrator"])) < 1e-13
        assert abs(vc["sd_exec_seed"] - float(row_s["sd_exec_seed"])) < 1e-13
        if m_vd == "Unverified-USP":
            assert vc["sd_calibrator"] < 1e-14 and vc["sd_scen_cal_inter"] < 1e-14 and vc["sd_exec_cal_res"] < 1e-14

    # Assert exact CEM Default identity between Exp 1F (Table VI(a)) and Exp 1H (Table X) (ver1.11 M2)
    df_1f = pd.read_csv(os.path.join(DATA_DIR, "exp1f_cem_and_naive_summary.csv")).set_index("label")
    df_1h = pd.read_csv(os.path.join(DATA_DIR, "exp1h_cem_sensitivity.csv"))
    d1h_def = df_1h[df_1h["cem_config"] == "Default (G=3, N=20, rho=0.25, Fixed)"].set_index("method")
    assert abs(float(df_1f.loc["RA-LOC-Gated (CEM Planner)", "completion_rate"]) - float(d1h_def.loc["RA-LOC-Gated-CEM", "completion_rate"])) < 1e-14
    assert abs(float(df_1f.loc["RA-LOC-Full (CEM Planner)", "completion_rate"]) - float(d1h_def.loc["RA-LOC-Full-CEM", "completion_rate"])) < 1e-14
    assert abs(float(df_1f.loc["CEM-Unverified", "completion_rate"]) - float(d1h_def.loc["CEM-Unverified", "completion_rate"])) < 1e-14
    for m_iso in ("Fast-Path-Only-RA", "Always-Simplex-RA", "Gated-Simplex-RA"):
        assert m_iso in df1.index and abs(df1.loc[m_iso, "avg_planner_calls_mean"]) < 1e-12

    df2c = pd.read_csv(os.path.join(DATA_DIR, "exp2c_threshold_sensitivity.csv"))
    sub_sr = df2c[df2c["sweep_parameter"] == "stop_res_m"].copy()
    sub_sr["pval_str"] = sub_sr["parameter_value"].map(lambda x: "inf" if np.isinf(float(x)) else f"{float(x):.2f}")
    sub_sr = sub_sr.set_index("pval_str")
    assert abs(sub_sr.loc["0.65", "val10_completion"] - sub_sr.loc["0.85", "val10_completion"]) < 1e-12
    assert abs(sub_sr.loc["0.85", "val10_completion"] - sub_sr.loc["1.35", "val10_completion"]) < 1e-12

    df6a = pd.read_csv(os.path.join(DATA_DIR, "exp6a_scale_density_contention.csv"))
    assert "abstention_rate" in df6a.columns and "acceptance_rate" in df6a.columns
    m9_row = df6a[(df6a["regime"].str.contains("M=9")) & (df6a["cal_mode"] == "Matched-Recalibrated")].iloc[0]
    assert abs((m9_row["acceptance_rate"] + m9_row["abstention_rate"]) - 1.0) < 1e-12
    assert abs(m9_row["abstention_rate"] - 0.8969) < 0.005  # ~89.7% true abstention vs 91.0% non-completion

    df6b = pd.read_csv(os.path.join(DATA_DIR, "exp6b_cost_and_constant_perturbations.csv"))
    assert any("9.2mJ" in str(x) for x in df6b["perturbation"]) and any("13.8mJ" in str(x) for x in df6b["perturbation"])

    df6d = pd.read_csv(os.path.join(DATA_DIR, "exp6d_adversarial_drain.csv"))
    sh_adv = df6d[df6d["method"] != "AdvDrain-Unverified"]
    assert float(sh_adv["entity_budget_viol_rate"].max()) == 0.0 and float(sh_adv["deadline_violation_rate"].max()) == 0.0

    df6e_e2e = pd.read_csv(os.path.join(DATA_DIR, "exp6e_end2end_os_watchdog.csv"))
    df6e_sess = pd.read_csv(os.path.join(DATA_DIR, "exp6e_sessions_raw.csv"))
    df6e_nodes = pd.read_csv(os.path.join(DATA_DIR, "exp6e_per_node_audit.csv"))
    df6e_calls = pd.read_csv(os.path.join(DATA_DIR, "exp6e_per_call_events.csv"))
    df1b_tail = pd.read_csv(os.path.join(DATA_DIR, "exp1b_calibrator_tail_diagnostics.csv"))
    assert "sd_diff_full_minus_gated" in df1b_tail.columns and "fisher_two_sided_p_full_vs_gated" in df1b_tail.columns
    assert "wall_clock_deadline_viol_rate" not in df6e_e2e.columns, "Deprecated ambiguous alias must not remain in ver1.14"
    assert len(df6e_e2e) == 5 and len(df6e_sess) == 25 and len(df6e_nodes) == 10000
    assert int(df6e_nodes["peak_buffered_bytes"].max()) <= 2049
    assert int(df6e_calls["peak_buffered_bytes"].max()) <= 2049
    assert "exogenous_mode" not in df6e_calls.columns, "Ambiguous exogenous_mode replaced by scheduled_fault_mode + effective_injected_mode in ver1.15"
    assert {"scheduled_fault_mode", "proposal_missing", "effective_injected_mode"}.issubset(df6e_calls.columns)
    diff_mask = df6e_calls["scheduled_fault_mode"] != df6e_calls["effective_injected_mode"]
    assert bool((diff_mask == df6e_calls["proposal_missing"]).all())
    assert bool((df6e_calls.loc[diff_mask, "scheduled_fault_mode"] == "normal").all())
    assert bool((df6e_calls.loc[diff_mask, "effective_injected_mode"] == "oversize_no_newline").all())
    assert bool(df6e_calls[df6e_calls["status"] == "VALID_JSON"]["req_id_verified"].all())
    assert "round_status_trace" in df6e_nodes.columns and "stage0_host_ms" in df6e_nodes.columns
    assert float(df6e_e2e["entity_budget_viol_rate"].max()) == 0.0
    cold_unpad = df6e_e2e[(df6e_e2e["use_warm_standby"] == False) & (df6e_e2e["extra_os_pad_ms"] == 0)].iloc[0]
    warm_padded_paced = df6e_e2e[
        (df6e_e2e["use_warm_standby"] == True)
        & (df6e_e2e["extra_os_pad_ms"] > 0)
        & (df6e_e2e["inter_node_gap_ms"] > 0)
    ].iloc[0]
    assert float(cold_unpad["hybrid_deadline_viol_rate"]) > 0.10, "Cold synchronous respawn without pad must expose deadline overruns!"
    assert float(warm_padded_paced["hybrid_deadline_viol_rate"]) <= 0.025, f"Warm-standby paced padded overrun too high: {warm_padded_paced['hybrid_deadline_viol_rate']}"
    assert float(warm_padded_paced["os_subprocess_calls_per_session"]) > 100, "Warm-standby padded policy must actively invoke external planner!"

    # 8. Verify all required summary & raw archives exist
    for req_file in [
        "exp0b_signal_separability.csv",
        "exp1_paired_stats_v110.csv",
        "exp1b_calibrator_tail_diagnostics.csv",
        "exp1d_upper_bounds.csv",
        "exp1e_iid_marginal_coverage.csv",
        "exp1e_fresh_nodes_raw.csv",
        "exp1e_fresh_200x20_matrix_raw.csv",
        "exp1e_independent_batches_raw.csv",
        "exp1f_cem_and_naive_summary.csv",
        "exp1f_cem_and_naive_raw.csv",
        "exp1g_multiseed_generalization.csv",
        "exp1g_multiseed_banks_raw.csv",
        "exp1g_variance_decomposition.csv",
        "exp1g_vardecomp_raw.csv",
        "exp1h_cem_sensitivity.csv",
        "exp1h_cem_trials_raw.csv",
        "exp2b_coupled_stopping.csv",
        "exp2b_coupled_stopping_raw.csv",
        "exp2b_pilot_scores_raw.csv",
        "exp2c_threshold_sensitivity.csv",
        "exp3e_aci_crc_shift.csv",
        "exp3e_aci_per_episode_raw.csv",
        "exp3e_aci_episodes_summary.csv",
        "exp3e_aci_step_logs_raw.csv",
        "exp3e_same20ep_comparison.csv",
        "exp3e_crc_cal_nodes_raw.csv",
        "exp5b_corrupted_context_attribution.csv",
        "exp5b_cal_scores_raw.csv",
        "exp6a_scale_density_contention.csv",
        "exp6a_cal_scores_raw.csv",
        "exp6b_cost_and_constant_perturbations.csv",
        "exp6b_cal_scores_raw.csv",
        "exp6b_trials_raw.csv",
        "exp6c_uwb_proxy_benchmark.csv",
        "exp6c_uwb_proxy_raw.csv",
        "exp6c_uwb_proxy_cal_scores_raw.csv",
        "exp6d_adversarial_drain.csv",
        "exp6d_adversarial_trials_raw.csv",
        "exp6e_os_watchdog_microbench.csv",
        "exp6e_os_watchdog_raw.csv",
        "exp6e_end2end_os_watchdog.csv",
        "exp6e_sessions_raw.csv",
        "exp6e_per_node_audit.csv",
        "exp6e_per_call_events.csv",
        "parameter_provenance_manifest.json",
    ]:
        assert os.path.exists(os.path.join(DATA_DIR, req_file)), f"Missing {req_file}"


def run_verify_and_augment(
    unit_test_sec: float,
    supp_runtime_sec: Optional[float] = None,
    v110_supp_sec: Optional[float] = None,
) -> None:
    """Fast deterministic replay of 20x20 audit, separability, manifest export & cross-CSV assertions."""
    t_start = time.time()
    seed = 2026
    sc_kwargs_base = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    df_1b = pd.read_csv(os.path.join(DATA_DIR, "exp1b_repeated_calibration_20splits.csv"))
    df_e1 = pd.read_csv(os.path.join(DATA_DIR, "exp1_trials_raw.csv"))
    unv_vec = df_e1[(df_e1["method"] == "Unverified-USP") & (df_e1["cal_split"] == 0)].sort_values("trial")["completion_rate"].values

    tasks = []
    for t in range(20):
        sc_seed = seed + 1000 + t
        tasks.append(((t, "CIR-Gated-CtxHeur-RA"), sc_seed, sc_kwargs_base, "CIR-Gated-CtxHeur-RA", seed + 5000 + t * 43 + 4, None, None, 1.5, True, False))
        tasks.append(((t, "RA-LOC-Full"), sc_seed, sc_kwargs_base, "RA-LOC-Full", seed + 5000 + t * 43 + 7, None, None, 1.5, True, False))
        tasks.append(((t, "RA-LOC-Gated"), sc_seed, sc_kwargs_base, "RA-LOC-Gated", seed + 5000 + t * 43 + 8, None, None, 1.5, True, False))

    trajs = {"CIR-Gated-CtxHeur-RA": [None] * 20, "RA-LOC-Full": [None] * 20, "RA-LOC-Gated": [None] * 20}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for (t, m), bm, out, _ in ex.map(_sim_worker, tasks):
            trajs[m][t] = (bm, out)

    export_exp1b_20x20_diagnostics(trajs, unv_vec, df_1b)
    run_exp0b_signal_separability(DATA_DIR, seed=seed)
    export_parameter_provenance_manifest(DATA_DIR)
    verify_cross_table_consistency()

    import matplotlib
    replay_sec = round(time.time() - t_start, 2)
    env_path = os.path.join(DATA_DIR, "env_versions.json")
    prev_full_sec = 2250.31
    prev_supp_sec = None
    prev_v110_sec = None
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            prev_env = json.load(f)
        prev_full_sec = extract_prev_full_runtime_sec(prev_env, default_sec=prev_full_sec)
        prev_supp_sec = prev_env.get("supplement_suite_runtime_sec", None)
        prev_v110_sec = prev_env.get("v110_supplement_runtime_sec", None)
    eff_supp_sec = supp_runtime_sec if supp_runtime_sec is not None else prev_supp_sec
    eff_v110_sec = v110_supp_sec if v110_supp_sec is not None else prev_v110_sec
    env_info = {
        "version": "ver1.15",
        "full_suite_runtime_sec": prev_full_sec,
        "supplement_suite_runtime_sec": eff_supp_sec,
        "v110_supplement_runtime_sec": eff_v110_sec,
        "unit_test_sec": unit_test_sec,
        "audit_20x20_replay_sec": replay_sec,
        "n_workers": N_WORKERS,
        "cpu_count_logical": os.cpu_count(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, allow_nan=False)
    print(f"[ver1.15] Unit tests ({unit_test_sec:.2f}s) + 20x20 replay & cross-CSV verification ({replay_sec:.2f}s) PASSED.")


def main():
    t0 = time.time()
    unit_test_sec = run_all_unit_tests()
    verified_methods = [
        "CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA",
        "Context-Bandit-RA", "RA-LOC-Full", "RA-LOC-Gated",
    ]
    if "--run-v115-schema-enrich" in sys.argv:
        from supplements_v110 import enrich_exp6e_call_events_schema_v115
        enrich_exp6e_call_events_schema_v115(DATA_DIR, seed=2026)
        run_verify_and_augment(unit_test_sec)
        return
    if "--run-v114-refresh" in sys.argv:
        from supplements_v110 import run_v114_refresh
        run_v114_refresh(DATA_DIR)
        run_verify_and_augment(unit_test_sec)
        return
    if "--run-v113-refresh" in sys.argv:
        from supplements_v110 import run_v113_refresh
        run_v113_refresh(DATA_DIR)
        run_verify_and_augment(unit_test_sec)
        return
    if "--run-v112-refresh" in sys.argv:
        from supplements_v110 import refresh_exp1g_bank_violation_split
        refresh_exp1g_bank_violation_split(DATA_DIR)
        run_verify_and_augment(unit_test_sec)
        return
    if "--run-v111-refresh" in sys.argv:
        t_v111 = time.time()
        augment_exp1b_full_20split_audit(DATA_DIR, evaluate_frozen_outcomes, seed=2026)
        run_exp1g_multiseed_and_variance_decomp(DATA_DIR, evaluate_frozen_outcomes, reuse_cached_bank_cal=True)
        run_exp1h_cem_hyperparameter_sensitivity(DATA_DIR, evaluate_frozen_outcomes, seed=2026)
        run_exp6d_adversarial_drain(DATA_DIR, evaluate_frozen_outcomes)
        v111_sec = round(time.time() - t_v111, 2)
        run_verify_and_augment(unit_test_sec, v110_supp_sec=v111_sec)
        return
    if "--generate-v110-supplements" in sys.argv:
        v110_sec = run_all_v110_supplements(
            DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci,
            crossed_bootstrap_pooled_ratio_ci, compute_paired_stats, seed=2026,
        )
        run_verify_and_augment(unit_test_sec, v110_supp_sec=v110_sec)
        return
    if ("--generate-v19-supplements" in sys.argv) or ("--generate-v18-supplements" in sys.argv):
        supp_sec = _run_all_v19_supplements(seed=2026)
        v110_sec = run_all_v110_supplements(
            DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci,
            crossed_bootstrap_pooled_ratio_ci, compute_paired_stats, seed=2026,
        )
        run_verify_and_augment(unit_test_sec, supp_runtime_sec=supp_sec, v110_supp_sec=v110_sec)
        return
    if "--verify-and-augment" in sys.argv:
        run_verify_and_augment(unit_test_sec)
        return

    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    verifiers_by_method, _ = build_per_policy_calibration(verified_methods, cal_seeds, n_cal_scenarios=80, n_targets=80, alpha=0.10)

    run_exp1_and_exp2(verifiers_by_method)
    run_exp3_operating_regimes(verifiers_by_method)
    run_exp4_conformal_sweep(verifiers_by_method)
    run_exp5_robustness(verifiers_by_method)
    run_exp0b_signal_separability(DATA_DIR, seed=2026)
    run_exp1d_upper_bounds(
        DATA_DIR, evaluate_frozen_outcomes, crossed_bootstrap_mean_ci,
        crossed_bootstrap_pooled_ratio_ci, save_calibration_archive, seed=2026,
    )
    run_exp2c_threshold_sensitivity(DATA_DIR, evaluate_frozen_outcomes, save_calibration_archive, seed=2026)
    supp_sec = _run_all_v19_supplements(seed=2026)
    verify_cross_table_consistency()

    import matplotlib
    total_sec = round(time.time() - t0, 2)
    env_info = {
        "version": "ver1.9",
        "full_suite_runtime_sec": total_sec,
        "supplement_suite_runtime_sec": supp_sec,
        "unit_test_sec": unit_test_sec,
        "n_workers": N_WORKERS,
        "cpu_count_logical": os.cpu_count(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    with open(os.path.join(DATA_DIR, "env_versions.json"), "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, allow_nan=False)
    print(f"\nAll ver1.9 experiments completed cleanly in {total_sec:.1f}s (workers={N_WORKERS}).")


if __name__ == "__main__":
    main()
