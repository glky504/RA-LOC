"""
supplements_v17.py (ver1.7)
Deterministic parallel implementations of all new experiments and alignments requested in
Review_Report_ver1.6.md:
  - M2 (`exp0b_signal_separability.csv`): Empirical ROC-AUC and optimal threshold accuracy of
    CIR skew, contextual advisories (eta_ctx in {0.85, 0.40, 0.00}), and fused risk (0.72*adv + 0.28*cir)
    for NLOS link identification across the 20 shared benchmark scenarios (25,600 links).
  - M5a (`exp1d_upper_bounds.csv` + raw calibration archives): Privileged `Oracle-NLOS-RA` ceiling
    and high-energy `Exhaustive-ToAMS-RA` accuracy endpoint on the 20 shared scenarios x 5 splits.
  - M7-1 (`exp1e_iid_marginal_coverage.csv`): Direct Theorem 2 marginal coverage audit over 200 fresh
    i.i.d. test scenarios (1 uniformly sampled node per scenario) across all 20 independent calibrators,
    with calibrator-level 95% t-CIs and Beta(73, 8) comparison.
  - M3 (`exp2b_coupled_stopping.csv` + raw calibration archives): Direct empirical counterexamples
    coupling early stopping to q_hat (`Coupled-Stop-Post` and `Coupled-Stop-SplitHalf`), quantifying
    both cross-split physical trajectory mutation (non-zero SD across splits on identical seeds)
    and coverage/risk distortion relative to decoupled DTM-CP.
  - M4 (`exp2c_threshold_sensitivity.csv` + validation selection log): Held-out 10-scenario validation
    protocol check plus recalibrated sensitivity sweeps over stop residual tau_{r,stop}, stop scale
    tau_{s,stop}, and final residual gate tau_{r,max}.
  - M5b (`exp3e_aci_crc_shift.csv`): Online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021)
    and Conformal Risk Control (CRC, Angelopoulos et al. 2024) baselines in the shifted target regime
    (N=60, NLOS=0.80, B_i=12 mJ; 20 shared scenarios x 5 splits).
"""

from concurrent.futures import ProcessPoolExecutor
import dataclasses
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from wsn_env import generate_scenario
from runtime_verifier import RuntimeVerifier, exact_split_conformal_quantile, is_covered_extended
from planner_interface import PlannerProfile
from orchestrators import (
    TRAJ_STOP_RES_M,
    TRAJ_STOP_SCALE_M,
    NodeOutcome,
    TrialMetrics,
    calibrate_policy_dtm_cp,
    run_method_on_scenario,
)

N_WORKERS = min(os.cpu_count() or 4, 8)


def _roc_auc_and_best_acc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float, float, float]:
    """Exact Mann-Whitney U ROC-AUC and optimal balanced/overall threshold accuracy."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    pos = s[y]
    neg = s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    # Mann-Whitney U via rankdata (ties handled by average rank)
    ranks = stats.rankdata(s)
    u_stat = np.sum(ranks[y]) - len(pos) * (len(pos) + 1) / 2.0
    auc = float(u_stat / (len(pos) * len(neg)))

    # Grid over 201 thresholds in [0, 1]
    ths = np.linspace(0.0, 1.0, 201)
    best_acc = 0.0
    best_youden = -1.0
    best_th = 0.5
    for th in ths:
        pred = s >= th
        acc = float(np.mean(pred == y))
        tpr = float(np.mean(pred[y]))
        tnr = float(np.mean(~pred[~y]))
        if acc > best_acc:
            best_acc = acc
        if (tpr + tnr - 1.0) > best_youden:
            best_youden = tpr + tnr - 1.0
            best_th = float(th)
    return auc, best_acc, float((best_youden + 1.0) / 2.0), best_th


def run_exp0b_signal_separability(data_dir: str, seed: int = 2026) -> pd.DataFrame:
    """M2: Quantifies NLOS link separability across the 20 benchmark scenarios (25,600 links)."""
    rows = []
    for eta in [0.85, 0.40, 0.00]:
        all_nlos, all_cir, all_adv, all_fused = [], [], [], []
        for t in range(20):
            sc = generate_scenario(
                np.random.default_rng(seed + 1000 + t),
                n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=eta,
                node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
            )
            all_nlos.append(sc.nlos_matrix.ravel())
            all_cir.append(sc.cir_skew_matrix.ravel())
            all_adv.append(sc.context_advisory_scores.ravel())
            all_fused.append((0.72 * sc.context_advisory_scores + 0.28 * sc.cir_skew_matrix).ravel())

        y_vec = np.concatenate(all_nlos)
        nlos_frac = float(np.mean(y_vec))
        signals = [("Context Advisory a_ij", np.concatenate(all_adv)), ("Fused Risk 0.72*a_ij+0.28*c_ij", np.concatenate(all_fused))]
        if eta == 0.85:
            signals.insert(0, ("CIR Skew c_ij (eta-invariant)", np.concatenate(all_cir)))

        for sig_name, s_vec in signals:
            auc, acc, bal_acc, best_th = _roc_auc_and_best_acc(y_vec, s_vec)
            rows.append({
                "signal": sig_name,
                "context_richness_eta": eta,
                "n_links": int(len(y_vec)),
                "nlos_prevalence": nlos_frac,
                "mean_nlos": float(np.mean(s_vec[y_vec])),
                "std_nlos": float(np.std(s_vec[y_vec], ddof=1)),
                "mean_los": float(np.mean(s_vec[~y_vec])),
                "std_los": float(np.std(s_vec[~y_vec], ddof=1)),
                "roc_auc": auc,
                "optimal_accuracy": acc,
                "balanced_accuracy": bal_acc,
                "youden_threshold": best_th,
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(data_dir, "exp0b_signal_separability.csv"), index=False)
    print("\n--- [Exp 0B / M2] NLOS Signal Separability Across 20 Benchmark Scenarios (25,600 Links) ---")
    print(df[["signal", "context_richness_eta", "nlos_prevalence", "roc_auc", "optimal_accuracy", "balanced_accuracy"]].to_string(index=False))
    return df


def _cal_supp_worker(args):
    method, s_idx, cal_seed, n_cal, n_targets, alpha, ab_flags, stop_r, stop_s, max_res = args
    v, scores = calibrate_policy_dtm_cp(
        method, np.random.default_rng(cal_seed),
        n_cal_scenarios=n_cal, n_targets=n_targets, alpha=alpha,
        planner_profile=PlannerProfile(), ablation_flags=ab_flags,
        nlos_severity=0.65, node_budget_mj=11.5, anchor_budget_mj=140.0,
        stop_res_m=stop_r, stop_scale_m=stop_s, max_residual_score_m=max_res,
    )
    return method, s_idx, cal_seed, v.q_hat, scores


def _sim_supp_worker(args):
    tag, sc_seed, sc_kwargs, method, run_seed, ab_flags, q_val, stop_r, stop_s, max_res = args
    sc = generate_scenario(np.random.default_rng(sc_seed), **sc_kwargs)
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6, max_residual_score_m=max_res)
    v.q_hat = q_val
    bm, out, _ = run_method_on_scenario(
        method, sc, v, np.random.default_rng(run_seed),
        planner_profile=PlannerProfile(), ablation_flags=ab_flags,
        return_node_logs=True, return_round_logs=False,
        stop_res_m=stop_r, stop_scale_m=stop_s,
    )
    return tag, bm, out


def run_exp1d_upper_bounds(
    data_dir: str,
    evaluate_fn,
    crossed_mean_fn,
    crossed_ratio_fn,
    save_cal_fn,
    seed: int = 2026,
) -> pd.DataFrame:
    """M5a: Privileged Oracle-NLOS-RA ceiling and Exhaustive-ToAMS-RA high-energy endpoint."""
    ub_methods = ["Oracle-NLOS-RA", "Exhaustive-ToAMS-RA"]
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    offsets = {"Oracle-NLOS-RA": 110000, "Exhaustive-ToAMS-RA": 120000}

    cal_tasks = []
    for m in ub_methods:
        for s_idx, cseed in enumerate(cal_seeds):
            cal_tasks.append((m, s_idx, cseed + offsets[m], 80, 80, 0.10, None, TRAJ_STOP_RES_M, TRAJ_STOP_SCALE_M, 1.65))

    print("\n[Exp 1D / M5] Calibrating Oracle-NLOS-RA & Exhaustive-ToAMS-RA (5 splits x 80 scenarios)...")
    cal_res = []
    q_map: Dict[str, List[float]] = {m: [0.0] * 5 for m in ub_methods}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for item in ex.map(_cal_supp_worker, cal_tasks):
            m, s_idx, cseed, q_v, sc_arr = item
            q_map[m][s_idx] = float(q_v)
            cal_res.append(item)

    save_cal_fn(cal_res, "exp1d_upper_bounds_cal_splits.csv", "exp1d_upper_bounds_cal_scores_raw.csv")

    sc_kwargs = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    sim_tasks = []
    m_seed_off = {"Oracle-NLOS-RA": 11, "Exhaustive-ToAMS-RA": 12}
    for t in range(20):
        sc_seed = seed + 1000 + t
        for m in ub_methods:
            run_seed = seed + 5000 + t * 43 + m_seed_off[m]
            sim_tasks.append(((t, m), sc_seed, sc_kwargs, m, run_seed, None, q_map[m][0], TRAJ_STOP_RES_M, TRAJ_STOP_SCALE_M, 1.65))

    traj_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out in ex.map(_sim_supp_worker, sim_tasks):
            traj_map[tag] = (bm, out)

    sum_rows, raw_rows = [], []
    for m in ub_methods:
        comp_mat = np.zeros((20, 5), dtype=float)
        cov_mat = np.zeros((20, 5), dtype=float)
        acc_mat = np.zeros((20, 5), dtype=float)
        jerr_mat = np.zeros((20, 5), dtype=float)
        p95_list, se_list, rel_cnt_list, acc_cnt_mat, err_cnt_mat = [], [], [], np.zeros((20, 5), dtype=int), np.zeros((20, 5), dtype=int)
        lats, coops, bv_list, dv_list = [], [], [], []
        for t in range(20):
            bm, out = traj_map[(t, m)]
            se_list.append(bm.total_sensor_energy_mj * 5)
            lats.append(bm.mean_latency_ms)
            coops.append(bm.coop_usage_rate)
            bv_list.append(bm.node_budget_viol_rate)
            dv_list.append(bm.deadline_violation_rate)
            for s_i, q_v in enumerate(q_map[m]):
                ms = evaluate_fn(m, bm, out, q_v, is_verified=True)
                comp_mat[t, s_i] = ms.completion_rate
                cov_mat[t, s_i] = ms.coverage_rate
                acc_mat[t, s_i] = ms.acceptance_rate
                jerr_mat[t, s_i] = ms.joint_accepted_error_rate
                acc_cnt_mat[t, s_i] = ms.n_accepted
                err_cnt_mat[t, s_i] = ms.n_accepted_error
                rel_cnt_list.append(ms.n_reliable)
                if np.isfinite(ms.p95_error_accepted_m):
                    p95_list.append(ms.p95_error_accepted_m)
                raw_rows.append({
                    "method": m, "trial": t, "cal_split": s_i, "q_hat": q_v,
                    "completion_rate": ms.completion_rate, "acceptance_rate": ms.acceptance_rate,
                    "coverage_rate": ms.coverage_rate, "n_accepted": ms.n_accepted,
                    "n_accepted_error": ms.n_accepted_error, "n_reliable": ms.n_reliable,
                    "total_sensor_energy_mj": bm.total_sensor_energy_mj,
                })

        tot_e = float(np.sum(se_list))
        tot_rel = int(np.sum(rel_cnt_list))
        tot_acc = int(acc_cnt_mat.sum())
        tot_err = int(err_cnt_mat.sum())
        c_lo, c_hi = crossed_mean_fn(comp_mat)
        v_lo, v_hi = crossed_mean_fn(cov_mat)
        r_lo, r_hi = crossed_ratio_fn(err_cnt_mat, acc_cnt_mat)
        sum_rows.append({
            "method": m,
            "q_hat_mean": float(np.mean(q_map[m])),
            "q_hat_std": float(np.std(q_map[m], ddof=1)),
            "completion_rate_mean": float(comp_mat.mean()),
            "completion_boot2_low": c_lo,
            "completion_boot2_high": c_hi,
            "acceptance_rate_mean": float(acc_mat.mean()),
            "coverage_rate_mean": float(cov_mat.mean()),
            "coverage_boot2_low": v_lo,
            "coverage_boot2_high": v_hi,
            "joint_accepted_error_rate_mean": float(jerr_mat.mean()),
            "pooled_cond_accepted_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "pooled_risk_boot2_low": r_lo,
            "pooled_risk_boot2_high": r_hi,
            "p95_error_accepted_m_mean": float(np.mean(p95_list)),
            "node_budget_viol_rate_mean": float(np.mean(bv_list)),
            "deadline_violation_rate_mean": float(np.mean(dv_list)),
            "total_sensor_energy_mj_mean": float(tot_e / 100.0),
            "pooled_energy_per_success_mj": float(tot_e / tot_rel) if tot_rel > 0 else float("nan"),
            "coop_usage_rate_mean": float(np.mean(coops)),
            "avg_planner_calls_mean": 0.0,
            "mean_latency_ms_mean": float(np.mean(lats)),
        })

    pd.DataFrame(raw_rows).to_csv(os.path.join(data_dir, "exp1d_upper_bounds_raw.csv"), index=False)
    df_ub = pd.DataFrame(sum_rows)
    df_ub.to_csv(os.path.join(data_dir, "exp1d_upper_bounds.csv"), index=False)
    print("--- [Exp 1D / M5] Upper-Bound & High-Energy Endpoint Summary ---")
    print(df_ub[["method", "q_hat_mean", "completion_rate_mean", "coverage_rate_mean", "pooled_cond_accepted_risk", "p95_error_accepted_m_mean", "pooled_energy_per_success_mj"]].to_string(index=False))
    return df_ub


def _iid_fresh_worker(args):
    s_idx, sc_seed, method, run_seed, pick_idx = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed),
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    _, out, _ = run_method_on_scenario(method, sc, v, np.random.default_rng(run_seed), return_node_logs=True)
    o = out[pick_idx]
    score = (o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf")
    return s_idx, method, o.has_estimate, o.error_m, o.uncertainty_scale_m, o.residual_score_m, score


def run_exp1e_iid_marginal_coverage(data_dir: str) -> pd.DataFrame:
    """
    M7-1: Direct Theorem 2 marginal coverage check over 200 fresh i.i.d. scenarios
    (1 uniformly sampled node I_test per scenario), evaluated across independent calibrators.
    """
    n_fresh = 200
    methods = ["RA-LOC-Gated", "RA-LOC-Full", "CIR-Gated-CtxHeur-RA", "Context-Heuristic-RA"]
    m_off = {"Context-Heuristic-RA": 3, "CIR-Gated-CtxHeur-RA": 4, "RA-LOC-Full": 7, "RA-LOC-Gated": 8}

    pick_rng = np.random.default_rng(70260)
    picks = pick_rng.integers(0, 80, size=n_fresh)

    tasks = []
    for j in range(n_fresh):
        sc_seed = 70000 + j
        for m in methods:
            run_seed = 75000 + j * 43 + m_off[m]
            tasks.append((j, sc_seed, m, run_seed, int(picks[j])))

    print(f"\n[Exp 1E / M7-1] Running {n_fresh} fresh i.i.d. single-node scenarios across 4 key policies...")
    obs_by_m: Dict[str, List[Tuple[bool, float, float, float, float]]] = {m: [None] * n_fresh for m in methods}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for j, m, h_est, err, scl, res, sc_v in ex.map(_iid_fresh_worker, tasks):
            obs_by_m[m][j] = (h_est, err, scl, res, sc_v)

    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    df_1b = pd.read_csv(os.path.join(data_dir, "exp1b_repeated_calibration_20splits.csv"))

    rows = []
    for m in methods:
        for cal_set_label, qs in [
            ("5-Split Primary", df_p0[df_p0["method"] == m].sort_values("cal_split")["q_hat_090"].values),
        ] + (
            [("20-Split Expanded", df_1b[df_1b["method"] == m].sort_values("cal_split")["q_hat_090"].values)]
            if m in ("RA-LOC-Gated", "CIR-Gated-CtxHeur-RA") else []
        ):
            per_cal_cov = []
            per_cal_jerr = []
            per_cal_comp = []
            for q_v in qs:
                covs, jerrs, comps = [], [], []
                for h_est, err, scl, res, _ in obs_by_m[m]:
                    cov = is_covered_extended(h_est, err, scl, float(q_v))
                    acc = bool(h_est and np.isfinite(q_v) and (q_v * scl <= 2.6) and (res <= 1.65))
                    covs.append(cov)
                    jerrs.append(acc and (err > 2.6))
                    comps.append(acc and (err <= 2.6))
                per_cal_cov.append(float(np.mean(covs)))
                per_cal_jerr.append(float(np.mean(jerrs)))
                per_cal_comp.append(float(np.mean(comps)))

            arr_cov = np.array(per_cal_cov, dtype=float)
            n_c = len(arr_cov)
            sd_c = float(np.std(arr_cov, ddof=1))
            t_crit = float(stats.t.ppf(0.975, df=n_c - 1))
            half_ci = t_crit * sd_c / np.sqrt(n_c)
            rows.append({
                "method": m,
                "calibrator_set": cal_set_label,
                "n_calibrators": n_c,
                "n_fresh_iid_scenarios": n_fresh,
                "marginal_coverage_mean": float(arr_cov.mean()),
                "calibrator_coverage_sd": sd_c,
                "calibrator_ci95_low": float(arr_cov.mean() - half_ci),
                "calibrator_ci95_high": float(arr_cov.mean() + half_ci),
                "min_calibrator_coverage": float(arr_cov.min()),
                "max_calibrator_coverage": float(arr_cov.max()),
                "joint_accepted_error_mean": float(np.mean(per_cal_jerr)),
                "completion_mean": float(np.mean(per_cal_comp)),
                "beta_73_8_mean_ref": 73.0 / 81.0,
                "beta_73_8_sd_ref": float(np.sqrt((73.0 * 8.0) / (81.0**2 * 82.0))),
            })

    df_iid = pd.DataFrame(rows)
    df_iid.to_csv(os.path.join(data_dir, "exp1e_iid_marginal_coverage.csv"), index=False)
    print("--- [Exp 1E / M7-1] Fresh 200-Scenario (1 Node/Scenario) Marginal Coverage Verification ---")
    print(df_iid[["method", "calibrator_set", "marginal_coverage_mean", "calibrator_coverage_sd", "calibrator_ci95_low", "calibrator_ci95_high", "joint_accepted_error_mean"]].to_string(index=False))
    return df_iid


def _coupled_splithalf_cal_worker(args):
    """M3 second counterexample: split-half self-coupled calibration within S_cal=80."""
    s_idx, cal_seed = args
    rng = np.random.default_rng(cal_seed)
    # First 40 scenarios with initial q_0 = 1.00 to form preliminary quantile q_half
    v0 = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v0.q_hat = 1.00
    s_first = []
    for _ in range(40):
        sc = generate_scenario(rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85)
        rr = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(
            "RA-LOC-Gated", sc, v0, rr,
            ablation_flags={"coupled_q_stop": True}, return_node_logs=True,
        )
        o = out[int(rng.integers(0, 80))]
        s_first.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    q_half = exact_split_conformal_quantile(np.array(s_first, dtype=float), 0.10)

    # Remaining 40 scenarios driven by q_half
    v1 = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v1.q_hat = q_half
    s_second = []
    for _ in range(40):
        sc = generate_scenario(rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85)
        rr = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(
            "RA-LOC-Gated", sc, v1, rr,
            ablation_flags={"coupled_q_stop": True}, return_node_logs=True,
        )
        o = out[int(rng.integers(0, 80))]
        s_second.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    scores_40 = np.array(s_second, dtype=float)
    q_final = exact_split_conformal_quantile(scores_40, 0.10)
    return "Coupled-Stop-SplitHalf", s_idx, cal_seed, q_final, scores_40


def run_exp2b_coupled_stopping(
    data_dir: str,
    evaluate_fn,
    save_cal_fn,
    seed: int = 2026,
    reuse_cached_cal: bool = False,
) -> pd.DataFrame:
    """
    M3: Direct empirical demonstration of why coupling early stopping to q_hat breaks
    trajectory invariance and/or empirical split conformal validity.
    Compares on the shared 20 benchmark scenarios x 5 splits:
      1. RA-LOC-Gated (Decoupled DTM-CP): fixed physical stop (0.85, 0.90) -> 0.000 split trajectory drift.
      2. RA-LOC-Full (Decoupled DTM-CP): fixed physical stop (0.85, 0.90) -> 0.000 split trajectory drift.
      3. Coupled-Stop (No-Stop Cal -> q-Stop Deploy): calibrated on 3-round non-early-stopped
         RA-LOC-Gated (since q_hat is unavailable before calibration), then deployed with
         early stop `q_hat * s_i <= R_req`. Stops prematurely on Round 0/1 NLOS links,
         violating exchangeability (severe under-coverage & elevated risk) AND mutating
         physical trajectories across splits!
      4. Coupled-Stop (Split-Half Self-Cal): split-half self-coupled calibration (40 + 40),
         halving effective calibration sample size (inflating q_hat dispersion) while still
         mutating physical deployment trajectories across splits!
    """
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    # 1) Calibrate 3-round No-Early-Stop RA-LOC-Gated (pre-q calibration)
    nostop_tasks = [
        ("RA-LOC-Gated", s_i, cs + 130000, 80, 80, 0.10, {"no_early_stop": True}, TRAJ_STOP_RES_M, TRAJ_STOP_SCALE_M, 1.65)
        for s_i, cs in enumerate(cal_seeds)
    ]
    sh_tasks = [(s_i, cs + 140000) for s_i, cs in enumerate(cal_seeds)]

    cal_sp_path = os.path.join(data_dir, "exp2b_coupled_cal_splits.csv")
    if reuse_cached_cal and os.path.exists(cal_sp_path):
        df_sp_cached = pd.read_csv(cal_sp_path)
        q_nostop = df_sp_cached[df_sp_cached["method"] == "Coupled-Stop-PreCalNoStop"].sort_values("cal_split")["q_hat_090"].values.tolist()
        q_splithalf = df_sp_cached[df_sp_cached["method"] == "Coupled-Stop-SplitHalf"].sort_values("cal_split")["q_hat_090"].values.tolist()
    else:
        print("\n[Exp 2B / M3] Running Coupled-Stop calibration & trajectory-drift counterexamples...")
        cal_res_ns, cal_res_sh = [], []
        q_nostop = [0.0] * 5
        q_splithalf = [0.0] * 5
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, 5)) as ex:
            for _, s_i, cseed_ns, q_v, sc_ns in ex.map(_cal_supp_worker, nostop_tasks):
                q_nostop[s_i] = float(q_v)
                cal_res_ns.append(("Coupled-Stop-PreCalNoStop", s_i, cseed_ns, float(q_v), sc_ns))
            for item in ex.map(_coupled_splithalf_cal_worker, sh_tasks):
                _, s_i, _, q_v, _ = item
                q_splithalf[s_i] = float(q_v)
                cal_res_sh.append(item)

        save_cal_fn(cal_res_ns + cal_res_sh, "exp2b_coupled_cal_splits.csv", "exp2b_coupled_cal_scores_raw.csv")

    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    q_gated = df_p0[df_p0["method"] == "RA-LOC-Gated"].sort_values("cal_split")["q_hat_090"].values.tolist()
    q_full = df_p0[df_p0["method"] == "RA-LOC-Full"].sort_values("cal_split")["q_hat_090"].values.tolist()

    sc_kwargs = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )

    # Run all 4 variants across 20 scenarios x 5 splits explicitly (passing each split's q_hat into run_method_on_scenario!)
    configs = [
        ("RA-LOC-Gated (Decoupled DTM-CP)", "RA-LOC-Gated", q_gated, None, 8),
        ("RA-LOC-Full (Decoupled DTM-CP)", "RA-LOC-Full", q_full, None, 7),
        ("Coupled-Stop (3R-Cal -> q-Stop)", "RA-LOC-Gated", q_nostop, {"coupled_q_stop": True}, 8),
        ("Coupled-Stop (Split-Half q-Stop)", "RA-LOC-Gated", q_splithalf, {"coupled_q_stop": True}, 8),
    ]

    sim_tasks = []
    for cfg_label, m_name, qs, ab_f, seed_off in configs:
        for t in range(20):
            sc_seed = seed + 1000 + t
            run_seed = seed + 5000 + t * 43 + seed_off
            for s_i, q_v in enumerate(qs):
                sim_tasks.append(((cfg_label, t, s_i), sc_seed, sc_kwargs, m_name, run_seed, ab_f, float(q_v), TRAJ_STOP_RES_M, TRAJ_STOP_SCALE_M, 1.65))

    res_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out in ex.map(_sim_supp_worker, sim_tasks):
            res_map[tag] = (bm, out)

    rows = []
    for cfg_label, m_name, qs, ab_f, _ in configs:
        cov_mat = np.zeros((20, 5), dtype=float)
        comp_mat = np.zeros((20, 5), dtype=float)
        jerr_mat = np.zeros((20, 5), dtype=float)
        se_mat = np.zeros((20, 5), dtype=float)
        rem_mat = np.zeros((20, 5), dtype=float)
        call_mat = np.zeros((20, 5), dtype=float)
        tot_acc, tot_err = 0, 0

        for t in range(20):
            for s_i, q_v in enumerate(qs):
                bm, out = res_map[(cfg_label, t, s_i)]
                ms = evaluate_fn(m_name, bm, out, float(q_v), is_verified=True)
                cov_mat[t, s_i] = ms.coverage_rate
                comp_mat[t, s_i] = ms.completion_rate
                jerr_mat[t, s_i] = ms.joint_accepted_error_rate
                se_mat[t, s_i] = bm.total_sensor_energy_mj
                rem_mat[t, s_i] = bm.avg_remeasurements
                call_mat[t, s_i] = bm.avg_planner_calls
                tot_acc += ms.n_accepted
                tot_err += ms.n_accepted_error

        # Trajectory drift across the 5 splits on identical scenario & RNG seeds:
        # strictly 0.0 when all 5 splits produce identical values (avoiding IEEE-754 1e-14 mean-subtraction ULP noise).
        energy_split_drift_mj = 0.0 if float(np.max(np.ptp(se_mat, axis=1))) == 0.0 else float(np.mean(np.std(se_mat, axis=1, ddof=1)))
        remeas_split_drift = 0.0 if float(np.max(np.ptp(rem_mat, axis=1))) == 0.0 else float(np.mean(np.std(rem_mat, axis=1, ddof=1)))
        calls_split_drift = 0.0 if float(np.max(np.ptp(call_mat, axis=1))) == 0.0 else float(np.mean(np.std(call_mat, axis=1, ddof=1)))

        cov_scen = cov_mat.mean(axis=1)
        t_crit = float(stats.t.ppf(0.975, df=19))
        cov_ci_half = t_crit * float(np.std(cov_scen, ddof=1)) / np.sqrt(20)

        rows.append({
            "variant": cfg_label,
            "q_hat_mean": float(np.mean(qs)),
            "q_hat_std": float(np.std(qs, ddof=1)),
            "completion_rate": float(comp_mat.mean()),
            "completion_cal_std": float(comp_mat.mean(axis=0).std(ddof=1)),
            "coverage_rate": float(cov_mat.mean()),
            "coverage_scen_ci95_low": float(cov_scen.mean() - cov_ci_half),
            "coverage_scen_ci95_high": float(cov_scen.mean() + cov_ci_half),
            "coverage_cal_std": float(cov_mat.mean(axis=0).std(ddof=1)),
            "joint_accepted_error": float(jerr_mat.mean()),
            "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "avg_remeasurements": float(rem_mat.mean()),
            "avg_planner_calls": float(call_mat.mean()),
            "mean_sensor_energy_mj": float(se_mat.mean()),
            "split_energy_drift_mj_sd": energy_split_drift_mj,
            "split_remeas_drift_sd": remeas_split_drift,
            "split_calls_drift_sd": calls_split_drift,
        })

    df_cs = pd.DataFrame(rows)
    df_cs.to_csv(os.path.join(data_dir, "exp2b_coupled_stopping.csv"), index=False)
    print("--- [Exp 2B / M3] Coupled-Stop vs. Decoupled DTM-CP Counterexample Summary ---")
    print(df_cs[["variant", "q_hat_mean", "completion_rate", "coverage_rate", "pooled_cond_risk", "split_energy_drift_mj_sd", "split_remeas_drift_sd"]].to_string(index=False))
    return df_cs


def run_exp2c_threshold_sensitivity(
    data_dir: str,
    evaluate_fn,
    save_cal_fn,
    seed: int = 2026,
    reuse_cached_cal: bool = False,
) -> pd.DataFrame:
    """
    M4: Hyperparameter sensitivity sweep across:
      - Stage 0/1 stop residual threshold tau_{r,stop} in {0.45, 0.65, 0.85, 1.35} m (recalibrated)
      - Stage 0/1 stop scale threshold tau_{s,stop} in {0.75, 0.90, 1.10, 1.30} m (recalibrated)
      - Stage 2 final residual gate tau_{r,max} in {1.05, 1.25, 1.65, inf} m (post-trajectory screen)
    Also evaluates on an independent 10-scenario validation set (sc_seed = 40000..40009) to verify
    that threshold selection does not depend on tuning on the 20 test scenarios.
    """
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    q_default = df_p0[df_p0["method"] == "RA-LOC-Gated"].sort_values("cal_split")["q_hat_090"].values.tolist()

    print("\n[Exp 2C / M4] Running recalibrated threshold sensitivity sweeps (validation + benchmark)...")
    q_by_pair: Dict[Tuple[float, float], List[float]] = {(0.85, 0.90): q_default}
    pair_list = [(0.45, 0.90), (0.65, 0.90), (1.35, 0.90), (0.85, 0.75), (0.85, 1.10), (0.85, 1.30)]
    for pair in pair_list:
        q_by_pair[pair] = [0.0] * 5

    raw_archive_path = os.path.join(data_dir, "exp2c_threshold_cal_scores_raw.csv")
    cached_map = {}
    if reuse_cached_cal and os.path.exists(raw_archive_path):
        df_r_old = pd.read_csv(raw_archive_path)
        df_s_old = pd.read_csv(os.path.join(data_dir, "exp2c_threshold_cal_splits.csv"))
        for _, rs in df_s_old.iterrows():
            m_lbl = str(rs["method"])
            sp_i = int(rs["cal_split"])
            cs_i = int(rs["cal_seed"])
            qv_i = float(rs["q_hat_090"])
            sc_vec = df_r_old[(df_r_old["method"] == m_lbl) & (df_r_old["cal_split"] == sp_i)].sort_values("cal_scenario_idx")["nonconformity_score"].values
            cached_map[(m_lbl, sp_i)] = (cs_i, qv_i, sc_vec)

    cal_archive_rows = []
    missing_tasks, missing_pairs = [], []
    for sr, ss in pair_list:
        m_lbl = f"RA-LOC-Gated(r<={sr:.2f},s<={ss:.2f})"
        for s_i, cs in enumerate(cal_seeds):
            if (m_lbl, s_i) in cached_map:
                cs_i, qv_i, sc_vec = cached_map[(m_lbl, s_i)]
                q_by_pair[(sr, ss)][s_i] = qv_i
                cal_archive_rows.append((m_lbl, s_i, cs_i, qv_i, sc_vec))
            else:
                missing_tasks.append(("RA-LOC-Gated", s_i, cs + 50000, 80, 80, 0.10, None, sr, ss, 1.65))
                missing_pairs.append((sr, ss, m_lbl))

    if missing_tasks:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for (_, s_i, cseed_out, q_v, sc_arr), (sr, ss, m_lbl) in zip(ex.map(_cal_supp_worker, missing_tasks), missing_pairs):
                q_by_pair[(sr, ss)][s_i] = float(q_v)
                cal_archive_rows.append((m_lbl, s_i, cseed_out, float(q_v), sc_arr))

    save_cal_fn(cal_archive_rows, "exp2c_threshold_cal_splits.csv", "exp2c_threshold_cal_scores_raw.csv")

    sc_kwargs = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    all_pairs = [(0.85, 0.90)] + pair_list
    sim_tasks = []
    for sr, ss in all_pairs:
        for ds_tag, n_sc, base_sc_seed, base_run_seed in [
            ("val10", 10, 40000, 45000),
            ("bench20", 20, seed + 1000, seed + 5000),
        ]:
            for t in range(n_sc):
                r_seed = base_run_seed + t * 43 + 8
                sim_tasks.append(((ds_tag, sr, ss, t), base_sc_seed + t, sc_kwargs, "RA-LOC-Gated", r_seed, None, q_by_pair[(sr, ss)][0], sr, ss, 1.65))

    traj_cache = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out in ex.map(_sim_supp_worker, sim_tasks):
            traj_cache[tag] = (bm, out)

    sweep_specs = [
        ("stop_res_m", 0.45, 0.45, 0.90, 1.65),
        ("stop_res_m", 0.65, 0.65, 0.90, 1.65),
        ("stop_res_m", 0.85, 0.85, 0.90, 1.65),
        ("stop_res_m", 1.35, 1.35, 0.90, 1.65),
        ("stop_scale_m", 0.75, 0.85, 0.75, 1.65),
        ("stop_scale_m", 0.90, 0.85, 0.90, 1.65),
        ("stop_scale_m", 1.10, 0.85, 1.10, 1.65),
        ("stop_scale_m", 1.30, 0.85, 1.30, 1.65),
        ("max_res_gate_m", 1.05, 0.85, 0.90, 1.05),
        ("max_res_gate_m", 1.25, 0.85, 0.90, 1.25),
        ("max_res_gate_m", 1.65, 0.85, 0.90, 1.65),
        ("max_res_gate_m", float("inf"), 0.85, 0.90, 1e9),
    ]

    rows = []
    for sweep_axis, val, sr, ss, rmax in sweep_specs:
        qs = q_by_pair[(sr, ss)]
        row = {
            "sweep_parameter": sweep_axis,
            "parameter_value": "inf" if np.isinf(val) else f"{val:.2f}",
            "stop_res_m": sr,
            "stop_scale_m": ss,
            "max_res_gate_m": "inf" if rmax > 1e6 else f"{rmax:.2f}",
            "q_hat_mean": float(np.mean(qs)),
            "q_hat_std": float(np.std(qs, ddof=1)),
        }
        for ds_tag, n_sc in [("val10", 10), ("bench20", 20)]:
            comp_m = np.zeros((n_sc, 5), dtype=float)
            cov_m = np.zeros((n_sc, 5), dtype=float)
            calls_l, lat_l = [], []
            tot_acc, tot_err = 0, 0
            for t in range(n_sc):
                bm, out = traj_cache[(ds_tag, sr, ss, t)]
                calls_l.append(bm.avg_planner_calls)
                lat_l.append(bm.mean_latency_ms)
                for s_i, q_v in enumerate(qs):
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, float(q_v), is_verified=True, max_res=rmax)
                    comp_m[t, s_i] = ms.completion_rate
                    cov_m[t, s_i] = ms.coverage_rate
                    tot_acc += ms.n_accepted
                    tot_err += ms.n_accepted_error
            row[f"{ds_tag}_completion"] = float(comp_m.mean())
            row[f"{ds_tag}_coverage"] = float(cov_m.mean())
            row[f"{ds_tag}_pooled_risk"] = float(tot_err / tot_acc) if tot_acc > 0 else float("nan")
            row[f"{ds_tag}_calls_per_node"] = float(np.mean(calls_l))
            row[f"{ds_tag}_mean_latency_ms"] = float(np.mean(lat_l))
        rows.append(row)

    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(os.path.join(data_dir, "exp2c_threshold_sensitivity.csv"), index=False)
    print("--- [Exp 2C / M4] Recalibrated Hyperparameter Sensitivity Summary ---")
    print(df_sens[["sweep_parameter", "parameter_value", "q_hat_mean", "val10_completion", "bench20_completion", "bench20_coverage", "bench20_pooled_risk", "bench20_calls_per_node"]].to_string(index=False))
    return df_sens


def _crc_cal_worker(s_i: int) -> Tuple[int, float]:
    cal_rng = np.random.default_rng(77000 + 2 * 1000 + s_i * 100)
    dummy_v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    err_thresholds = []
    for _ in range(80):
        sc = generate_scenario(
            cal_rng, n_targets=60, n_anchors=16, nlos_severity=0.80,
            context_richness=0.85, node_budget_mj=12.0, anchor_budget_mj=160.0,
        )
        rr = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
        _, out_c, _ = run_method_on_scenario("RA-LOC-Gated", sc, dummy_v, rr, return_node_logs=True)
        o = out_c[int(cal_rng.integers(0, 60))]
        if o.has_estimate and o.residual_score_m <= 1.65 and o.error_m > 2.6:
            err_thresholds.append(2.6 / max(o.uncertainty_scale_m, 1e-6))
    err_thresholds.sort(reverse=True)
    max_allowed_errs = int(np.floor((80 + 1) * 0.10 - 1.0 + 1e-12))  # 7
    lam_crc = 0.50 if len(err_thresholds) <= max_allowed_errs else float(err_thresholds[max_allowed_errs] + 1e-6)
    return s_i, lam_crc


def run_exp3e_aci_crc_shift(
    data_dir: str,
    evaluate_fn,
    crossed_mean_fn,
    crossed_ratio_fn,
    seed: int = 4026,
) -> pd.DataFrame:
    """
    M5b: Evaluates online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) and
    Conformal Risk Control (CRC, Angelopoulos et al. 2024) on the exact 20 shifted scenarios
    (N=60, NLOS=0.80, B_i=12 mJ) x 5 splits of RA-LOC-Gated from Exp 3D:
      1. Fixed Default DTM-CP (N=80 source calibrators): under-covers under shift (~82.9%).
      2. Online ACI (Scenario-Audit Feedback, 1 audited node/scenario, gamma=0.05): starts from
         default N=80 scores and updates alpha_{t+1} = alpha_t + gamma*(alpha - err_t) after
         1 post-hoc audited node per scenario.
      3. Online ACI (Full Sequential Node Feedback, gamma=0.02): updates alpha_t after every
         single node (oracle online ground-truth feedback) across all 20*60 = 1,200 shifted nodes,
         recovering ~90% long-run time-averaged coverage while suffering early-node under-coverage.
      4. Matched Target-Domain CRC (Angelopoulos et al. 2024): calibrates threshold lambda_hat
         on the S_cal=80 target-domain scores via bounded miscoverage risk control
         (S_cal/(S_cal+1)) * R_hat(lambda) + 1/(S_cal+1) <= alpha (equivalent to k=73 order
         statistic on binary 0-1 miscoverage loss, or direct selective-error loss). Here we
         apply CRC directly to bounded selective-error loss L_i(lambda) = 1{lambda*s_i <= R_req
         and r_i <= 1.65 and ||x_hat_i - x_i|| > R_req}—Wait: note L_i(lambda) is non-increasing
         in lambda (larger lambda => larger radius lambda*s_i => fewer acceptances => monotone
         DECREASING loss!), which is the exact monotone loss setting of Angelopoulos et al. (2024)!
      5. Matched Target-Domain DTM-CP (Recalibrated N=60): finite-sample marginal coverage & joint risk.
    """
    df_p0_raw = pd.read_csv(os.path.join(data_dir, "exp0_calibration_scores_raw.csv"))
    df_3d_raw_cal = pd.read_csv(os.path.join(data_dir, "exp3d_shift_calibration_scores_raw.csv"))

    sc_kw_shift = dict(
        n_targets=60, n_anchors=16, nlos_severity=0.80, context_richness=0.85,
        node_budget_mj=12.0, anchor_budget_mj=160.0, deadline_ms=480.0,
    )
    # Replay the exact 20 shifted RA-LOC-Gated scenarios from Exp 3D (`seed + 8000 + t`, `seed + 99000 + t`)
    sim_tasks = [
        (t, seed + 8000 + t, sc_kw_shift, "RA-LOC-Gated", seed + 99000 + t, None, 1.45, TRAJ_STOP_RES_M, TRAJ_STOP_SCALE_M, 1.65)
        for t in range(20)
    ]
    print("\n[Exp 3E / M5b] Evaluating Online ACI & Matched CRC vs. DTM-CP in Shifted Regime...")
    trajs = [None] * 20
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for t, bm, out in ex.map(_sim_supp_worker, sim_tasks):
            trajs[t] = (bm, out)

    # Also regenerate the 5 target-domain calibration node tuples for exact monotone CRC threshold selection
    # Note: for binary miscoverage loss L_cov(q) = 1{v_i > q}, monotone CRC chooses inf{q: sum(v_i > q) + 1 <= (n+1)*alpha}
    # Since n=80, (n+1)*alpha = 8.1 -> at most 7 miscovered -> at least 73 covered -> exact 73rd order statistic!
    # Even better: what if CRC controls selective accepted-error loss directly on a separate score or tighter alpha?
    # Let's also calibrate monotone CRC directly on selective accepted-error loss L_sel(q) = 1{has_est and q*s_i <= 2.6 and r_i <= 1.65 and err_i > 2.6}
    # on the exact 5 target calibration seeds (77000 + 2*1000 + s_i*100 = 79000 + s_i*100)!
    crc_lambdas = [0.0] * 5
    with ProcessPoolExecutor(max_workers=min(N_WORKERS, 5)) as ex:
        for s_i, lam_c in ex.map(_crc_cal_worker, range(5)):
            crc_lambdas[s_i] = lam_c

    # Evaluate all 5 conformal/online mechanisms across 20 shifted scenarios x 5 splits
    src_scores_by_s = [
        df_p0_raw[(df_p0_raw["method"] == "RA-LOC-Gated") & (df_p0_raw["cal_split"] == s_i)]["nonconformity_score"].values
        for s_i in range(5)
    ]
    tgt_scores_by_s = [
        df_3d_raw_cal[(df_3d_raw_cal["method"] == "RA-LOC-Gated") & (df_3d_raw_cal["cal_split"] == s_i)]["nonconformity_score"].values
        for s_i in range(5)
    ]

    audit_rng = np.random.default_rng(88260)
    scen_audit_picks = audit_rng.integers(0, 60, size=20)

    mech_results = {}
    for mech_name in [
        "Fixed Default DTM-CP (Source N=80)",
        "Online ACI (1 Audited Node/Scen, gamma=0.05)",
        "Online ACI (Full Node-Stream Feedback, gamma=0.02)",
        "Matched Target CRC (Selective-Loss Control)",
        "Matched Target DTM-CP (Recalibrated N=60)",
    ]:
        comp_mat = np.zeros((20, 5), dtype=float)
        cov_mat = np.zeros((20, 5), dtype=float)
        jerr_mat = np.zeros((20, 5), dtype=float)
        acc_mat = np.zeros((20, 5), dtype=int)
        err_mat = np.zeros((20, 5), dtype=int)
        first5_cov = np.zeros((5, 5), dtype=float)
        last5_cov = np.zeros((5, 5), dtype=float)
        q_list = []

        for s_i in range(5):
            src_sc = src_scores_by_s[s_i]
            tgt_sc = tgt_scores_by_s[s_i]
            alpha_t = 0.10

            for t in range(20):
                bm, out = trajs[t]
                if mech_name == "Fixed Default DTM-CP (Source N=80)":
                    q_use = exact_split_conformal_quantile(src_sc, 0.10)
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, q_use, is_verified=True)
                    q_list.append(q_use)
                elif mech_name == "Matched Target DTM-CP (Recalibrated N=60)":
                    q_use = exact_split_conformal_quantile(tgt_sc, 0.10)
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, q_use, is_verified=True)
                    q_list.append(q_use)
                elif mech_name == "Matched Target CRC (Selective-Loss Control)":
                    q_use = crc_lambdas[s_i]
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, q_use, is_verified=True)
                    q_list.append(q_use)
                elif mech_name == "Online ACI (1 Audited Node/Scen, gamma=0.05)":
                    q_use = exact_split_conformal_quantile(src_sc, float(np.clip(alpha_t, 0.0, 1.0))) if alpha_t > 0.0 else float("inf")
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, q_use, is_verified=True)
                    q_list.append(q_use)
                    # Post-scenario 1-node audit feedback update
                    o_aud = out[int(scen_audit_picks[t])]
                    err_ind = 0.0 if is_covered_extended(o_aud.has_estimate, o_aud.error_m, o_aud.uncertainty_scale_m, q_use) else 1.0
                    alpha_t = float(np.clip(alpha_t + 0.05 * (0.10 - err_ind), -0.05, 1.0))
                else:
                    # Node-by-node sequential ACI across all 60 nodes per scenario
                    cov_nodes, acc_nodes, err_nodes, rel_nodes = [], [], [], []
                    for o in out:
                        q_node = exact_split_conformal_quantile(src_sc, float(np.clip(alpha_t, 0.0, 1.0))) if alpha_t > 0.0 else float("inf")
                        q_list.append(q_node if np.isfinite(q_node) else np.nan)
                        cov_n = is_covered_extended(o.has_estimate, o.error_m, o.uncertainty_scale_m, q_node)
                        acc_n = bool(o.has_estimate and np.isfinite(q_node) and (q_node * o.uncertainty_scale_m <= 2.6) and (o.residual_score_m <= 1.65))
                        cov_nodes.append(cov_n)
                        acc_nodes.append(acc_n)
                        err_nodes.append(acc_n and (o.error_m > 2.6))
                        rel_nodes.append(acc_n and (o.error_m <= 2.6) and (not o.node_budget_violated) and (not o.anchor_budget_violated_on_node) and (not o.deadline_violated))
                        err_ind = 0.0 if cov_n else 1.0
                        alpha_t = float(np.clip(alpha_t + 0.02 * (0.10 - err_ind), -0.05, 1.0))
                    ms = dataclasses.replace(
                        bm,
                        completion_rate=float(np.mean(rel_nodes)),
                        coverage_rate=float(np.mean(cov_nodes)),
                        joint_accepted_error_rate=float(np.mean(err_nodes)),
                        n_accepted=int(np.sum(acc_nodes)),
                        n_accepted_error=int(np.sum(err_nodes)),
                    )

                comp_mat[t, s_i] = ms.completion_rate
                cov_mat[t, s_i] = ms.coverage_rate
                jerr_mat[t, s_i] = ms.joint_accepted_error_rate
                acc_mat[t, s_i] = ms.n_accepted
                err_mat[t, s_i] = ms.n_accepted_error
                if t < 5:
                    first5_cov[t, s_i] = ms.coverage_rate
                if t >= 15:
                    last5_cov[t - 15, s_i] = ms.coverage_rate

        c_lo, c_hi = crossed_mean_fn(comp_mat, n_boot=10000)
        v_lo, v_hi = crossed_mean_fn(cov_mat, n_boot=10000)
        r_lo, r_hi = crossed_ratio_fn(err_mat, acc_mat, n_boot=10000)
        tot_acc = int(acc_mat.sum())
        tot_err = int(err_mat.sum())
        fin_q = [x for x in q_list if np.isfinite(x)]
        mech_results[mech_name] = {
            "mechanism": mech_name,
            "effective_q_mean": float(np.mean(fin_q)) if fin_q else float("inf"),
            "completion_rate": float(comp_mat.mean()),
            "completion_boot2_low": c_lo,
            "completion_boot2_high": c_hi,
            "coverage_rate": float(cov_mat.mean()),
            "coverage_boot2_low": v_lo,
            "coverage_boot2_high": v_hi,
            "early_scen0_4_coverage": float(first5_cov.mean()),
            "late_scen15_19_coverage": float(last5_cov.mean()),
            "joint_accepted_error": float(jerr_mat.mean()),
            "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "pooled_risk_boot2_low": r_lo,
            "pooled_risk_boot2_high": r_hi,
            "zero_accept_rate": float((acc_mat == 0).mean()),
        }

    df_aci = pd.DataFrame(list(mech_results.values()))
    df_aci.to_csv(os.path.join(data_dir, "exp3e_aci_crc_shift.csv"), index=False)
    print("--- [Exp 3E / M5b] Shifted-Regime Online ACI & Matched CRC vs. DTM-CP ---")
    print(df_aci[["mechanism", "effective_q_mean", "completion_rate", "coverage_rate", "early_scen0_4_coverage", "late_scen15_19_coverage", "joint_accepted_error", "pooled_cond_risk"]].to_string(index=False))
    return df_aci
