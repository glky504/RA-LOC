"""
supplements_v18.py (upgraded in ver1.9)
Complete deterministic, parallelized experiment and raw-data archival suite addressing
all methodological, statistical, attribution, and auditability items from both ver1.7
and ver1.8 EI journal peer-review reports:
  - ver1.9 M1 (`exp1f_cem_and_naive_summary.csv`):
    Evaluates genuine 3-generation Cross-Entropy Method (`StochasticCEMPlanner` with top-25%
    elite selection and smoothed categorical updates, zero Gumbel/Boltzmann misnomers).
  - ver1.9 M2 (`exp6c_uwb_proxy_benchmark.csv` + raw & cal CSVs):
    Evaluates the UWB-Inspired Ranging-Level Proxy Benchmark with symmetric peer-to-peer
    cooperative NLOS physics (`coop_nlos_matrix`) and explicit 3-tier parameter provenance.
  - ver1.9 M3 (`exp1f_cem_and_naive_summary.csv`):
    Adds valid Conditional Finite Split-CP + Trivial Domain Abstention (`Cond-Finite-CP + D-Abstain`)
    and complete Multi-Party Pre-Reserved Guard + Abort + `Cond-Finite-CP (D-Abstain)`, framing
    Single-Node Guard explicitly as an incomplete diagnostic control (not 'off-the-shelf RTA')
    and verifying exact numerical equivalence between `Cond-Finite-CP (D-Abstain)` and `DTM-CP`
    whenever Simplex fallback prevents aborts.
  - ver1.9 M5 (`exp6a_scale_density_contention.csv` + `exp6a_cal_*_raw.csv`):
    Adds true Random-Order Matched-Recalibration (calibrating on i.i.d. random permutations)
    alongside Canon-Cal -> Random-Order Transfer, scenario-clustered t-CIs across 12 scenarios,
    and explicit `Ext. DTM-CP` vs `Cond-Finite-CP` single-node guard rows under contention.
  - ver1.9 M6 (`exp2b_coupled_stopping.csv` + `exp2b_pilot_scores_raw.csv`):
    Separates certification sample-size effect (`n_cert = 40` vs `80` on identical physical
    trajectories) from acquisition stopping-policy effect (`DTM-CP (80)`, `DTM-CP Subsampled (40)`,
    `Pilot-Frozen (40+40)`, `Pilot-Frozen (40+80)`), archiving all 40 pilot scores per split.
  - ver1.9 M7 & Section 6.5:
    Exports all `8 x 20 = 160` per-episode Online ACI records (`exp3e_aci_per_episode_raw.csv`),
    episode-clustered paired-count bootstrap CIs for pooled risk, same-20-episode offline baselines
    (`exp3e_same20ep_comparison.csv`), full raw calibration/trial CSVs for `Exp 6A` & `Exp 6B`,
    `val10_calls_per_node` + tie-breaking rule, and strict RFC-8259 JSON (`allow_nan=False`).
"""

from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from wsn_env import (
    BANDIT_CPU_MS,
    DEFAULT_MODALITIES,
    JSON_PARSE_CPU_MS,
    RULE_CPU_MS,
    SOLVER_CPU_MS,
    UWB_RANGING_PROXY_MODALITIES,
    generate_scenario,
    generate_uwb_ranging_proxy_scenario,
    make_scaled_modalities,
    override_modalities,
)
from runtime_verifier import (
    CERTIFY_CPU_MS,
    SHIELD_BASE_CPU_MS,
    SHIELD_FALLBACK_EXTRA_CPU_MS,
    RuntimeVerifier,
    conditional_finite_conformal_quantile,
    exact_split_conformal_quantile,
    is_covered_domain_abstain,
    is_covered_extended,
)
from planner_interface import (
    CEMPlannerProfile,
    MAX_JSON_NESTING_DEPTH,
    MAX_JSON_PAYLOAD_CHARS,
    PlannerProfile,
)
from orchestrators import (
    COOP_ELIGIBLE_RES_M,
    COOP_ELIGIBLE_SCALE_M,
    MIN_FALLBACK_RESERVE_MS,
    TRAJ_STOP_RES_M,
    TRAJ_STOP_SCALE_M,
    NodeOutcome,
    TrialMetrics,
    calibrate_policy_dtm_cp,
    override_control_timing,
    run_method_on_scenario,
)

N_WORKERS = min(os.cpu_count() or 4, 8)


def _jains_fairness(vals: np.ndarray) -> float:
    arr = np.asarray(vals, dtype=float)
    s2 = float(np.sum(arr**2))
    if len(arr) == 0 or s2 <= 1e-12:
        return 1.0
    return float((np.sum(arr) ** 2) / (len(arr) * s2))


def _t_ci95(vals: np.ndarray) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    m = float(np.mean(arr))
    if n <= 1:
        return m, m, m
    sd = float(np.std(arr, ddof=1))
    half = float(stats.t.ppf(0.975, df=n - 1)) * sd / np.sqrt(n)
    return m, m - half, m + half


def _episode_bootstrap_ratio_ci(
    num_arr: np.ndarray, den_arr: np.ndarray, seed: int = 88926, n_boot: int = 10000
) -> Tuple[float, float]:
    """
    ver1.9 M7 FIX: Episode-clustered paired-count bootstrap 95% CI for pooled ratio
    `sum(ep_err) / sum(ep_acc)`, matching the pooled conditional risk estimand.
    """
    nums = np.asarray(num_arr, dtype=float)
    dens = np.asarray(den_arr, dtype=float)
    n_ep = len(nums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ep, size=(n_boot, n_ep))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(b_den > 0, b_num / b_den, np.nan)
    fin = ratios[np.isfinite(ratios)]
    if len(fin) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))


def evaluate_conformal_semantics(
    outcomes: List[NodeOutcome],
    q_hat: float,
    semantics: str = "dtm_cp",
    target_radius_m: float = 2.6,
    max_res: float = 1.65,
) -> Dict[str, float]:
    """
    Evaluates node outcomes under explicit conformal set semantics:
      - `unverified`: accepts whenever `has_estimate` is True (no conformal region).
      - `empty_abort`: returns empty set `C = empty` on `not has_estimate` (`covered = False`
        when `q_hat < +inf`), illustrating naive empty-set omission bias.
      - `cond_finite_domain_abstain`: returns trivial full-domain set `C = D` (`covered = True`,
        `accepted = False`) on `not has_estimate` or `q_hat == +inf`, and finite ball
        `B(x_hat, q_cond * s_i)` on `has_estimate == True` (reviewer M3 valid reference!).
      - `dtm_cp`: extended-real score (`+inf` on `not has_estimate`), returning `C = D` if
        `q_hat == +inf`, `C = empty` if `not has_estimate` and `q_hat < +inf`, and ball otherwise.
    """
    n_tot = len(outcomes)
    cov_l, acc_l, err_l, rel_l, dom_abs_l, acc_errs = [], [], [], [], [], []
    for o in outcomes:
        no_viol = (not o.node_budget_violated) and (not o.anchor_budget_violated_on_node) and (not o.deadline_violated)
        if semantics == "unverified":
            acc = bool(o.has_estimate)
            cov = False
            dom_abs = not o.has_estimate
        elif semantics == "cond_finite_domain_abstain":
            cov = is_covered_domain_abstain(o.has_estimate, o.error_m, o.uncertainty_scale_m, q_hat)
            dom_abs = (not o.has_estimate) or (np.isinf(q_hat) and q_hat > 0)
            acc = bool(o.has_estimate and np.isfinite(q_hat) and (q_hat * o.uncertainty_scale_m <= target_radius_m) and (o.residual_score_m <= max_res))
        else:
            # Both `empty_abort` and `dtm_cp` use `x_i in C_{1-alpha} <=> v_i <= q_hat`
            cov = is_covered_extended(o.has_estimate, o.error_m, o.uncertainty_scale_m, q_hat)
            dom_abs = bool(np.isinf(q_hat) and q_hat > 0)
            acc = bool(o.has_estimate and np.isfinite(q_hat) and (q_hat * o.uncertainty_scale_m <= target_radius_m) and (o.residual_score_m <= max_res))

        cov_l.append(cov)
        acc_l.append(acc)
        err_l.append(acc and (o.error_m > target_radius_m))
        rel_l.append(acc and (o.error_m <= target_radius_m) and no_viol)
        dom_abs_l.append(dom_abs)
        if acc:
            acc_errs.append(o.error_m)

    n_acc = int(sum(acc_l))
    n_err = int(sum(err_l))
    return {
        "completion_rate": float(sum(rel_l) / n_tot),
        "acceptance_rate": float(n_acc / n_tot),
        "coverage_rate": float("nan") if semantics == "unverified" else float(sum(cov_l) / n_tot),
        "joint_accepted_error": float(n_err / n_tot),
        "n_accepted": n_acc,
        "n_accepted_error": n_err,
        "trivial_domain_abstain_rate": float(sum(dom_abs_l) / n_tot),
        "p95_accepted_m": float(np.percentile(acc_errs, 95)) if n_acc > 0 else float("nan"),
    }


# ==============================================================================
# Exp 1E: Full Node-Level Archival, Multi-Estimand CIs & Uncrossed Joint Batches
# ==============================================================================
def _exp1e_worker(args):
    j, sc_seed, method, run_seed, pick_idx = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed),
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    _, out, _ = run_method_on_scenario(method, sc, v, np.random.default_rng(run_seed), return_node_logs=True)
    o = out[pick_idx]
    score = (o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf")
    return (
        j, sc_seed, run_seed, method, pick_idx,
        bool(o.has_estimate), float(o.error_m), float(o.uncertainty_scale_m),
        float(o.residual_score_m), float(score),
        bool(o.node_budget_violated or o.anchor_budget_violated_on_node or o.deadline_violated),
    )


def run_exp1e_v18_marginal_coverage_audit(
    data_dir: str,
    crossed_mean_fn,
) -> pd.DataFrame:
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

    print(f"\n[Exp 1E] Running & archiving {n_fresh} fresh single-node scenarios across 4 policies...")
    obs_by_m: Dict[str, List[Any]] = {m: [None] * n_fresh for m in methods}
    raw_node_rows = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for item in ex.map(_exp1e_worker, tasks):
            j, sc_seed, run_seed, m, pick_idx, h_est, err, scl, res, sc_v, any_viol = item
            obs_by_m[m][j] = (h_est, err, scl, res, sc_v, any_viol)
            raw_node_rows.append({
                "scenario_idx": j,
                "sc_seed": sc_seed,
                "run_seed": run_seed,
                "method": m,
                "sampled_node_idx": pick_idx,
                "has_estimate": h_est,
                "error_m": err,
                "uncertainty_scale_m": scl,
                "residual_score_m": res,
                "nonconformity_score": sc_v,
                "any_safety_violation": any_viol,
            })

    pd.DataFrame(raw_node_rows).sort_values(["method", "scenario_idx"]).to_csv(
        os.path.join(data_dir, "exp1e_fresh_nodes_raw.csv"), index=False
    )

    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    df_1b = pd.read_csv(os.path.join(data_dir, "exp1b_repeated_calibration_20splits.csv"))

    cell_200x20_rows = []
    uncrossed_batch_rows = []
    summary_rows = []

    for m in methods:
        cal_sets = [
            ("5-Split Primary", df_p0[df_p0["method"] == m].sort_values("cal_split")["q_hat_090"].values),
        ]
        if m in ("RA-LOC-Gated", "CIR-Gated-CtxHeur-RA"):
            cal_sets.append(
                ("20-Split Expanded", df_1b[df_1b["method"] == m].sort_values("cal_split")["q_hat_090"].values)
            )

        for cal_set_label, qs in cal_sets:
            n_c = len(qs)
            cov_mat = np.zeros((n_fresh, n_c), dtype=float)
            acc_mat = np.zeros((n_fresh, n_c), dtype=float)
            jerr_mat = np.zeros((n_fresh, n_c), dtype=float)
            comp_mat = np.zeros((n_fresh, n_c), dtype=float)

            for c_i, q_v in enumerate(qs):
                qv = float(q_v)
                for j, (h_est, err, scl, res, _, any_viol) in enumerate(obs_by_m[m]):
                    cov = is_covered_extended(h_est, err, scl, qv)
                    acc = bool(h_est and np.isfinite(qv) and (qv * scl <= 2.6) and (res <= 1.65))
                    jerr = bool(acc and (err > 2.6))
                    comp = bool(acc and (err <= 2.6) and (not any_viol))
                    cov_mat[j, c_i] = 1.0 if cov else 0.0
                    acc_mat[j, c_i] = 1.0 if acc else 0.0
                    jerr_mat[j, c_i] = 1.0 if jerr else 0.0
                    comp_mat[j, c_i] = 1.0 if comp else 0.0
                    if n_c == 20:
                        cell_200x20_rows.append({
                            "method": m,
                            "scenario_idx": j,
                            "cal_split": c_i,
                            "q_hat_090": qv,
                            "covered": int(cov),
                            "accepted": int(acc),
                            "joint_accepted_error": int(jerr),
                            "reliable_completed": int(comp),
                        })

            cal_means = cov_mat.mean(axis=0)
            _, cal_ci_lo, cal_ci_hi = _t_ci95(cal_means)
            sd_cal_emp = float(np.std(cal_means, ddof=1))

            scen_means = cov_mat.mean(axis=1)
            _, scen_ci_lo, scen_ci_hi = _t_ci95(scen_means)

            boot2_lo, boot2_hi = crossed_mean_fn(cov_mat, n_boot=10000, seed=71026 + n_c)

            batch_size = n_fresh // n_c
            uncrossed_cov, uncrossed_jerr, uncrossed_comp, uncrossed_1node = [], [], [], []
            for b in range(n_c):
                sl = slice(b * batch_size, (b + 1) * batch_size)
                b_cov = float(cov_mat[sl, b].mean())
                b_jerr = float(jerr_mat[sl, b].mean())
                b_comp = float(comp_mat[sl, b].mean())
                b_1n = float(cov_mat[b * batch_size, b])
                uncrossed_cov.append(b_cov)
                uncrossed_jerr.append(b_jerr)
                uncrossed_comp.append(b_comp)
                uncrossed_1node.append(b_1n)
                if n_c == 20:
                    uncrossed_batch_rows.append({
                        "method": m,
                        "batch_idx": b,
                        "cal_split": b,
                        "q_hat_090": float(qs[b]),
                        "scen_start": b * batch_size,
                        "scen_end_incl": (b + 1) * batch_size - 1,
                        "batch_size": batch_size,
                        "batch_coverage": b_cov,
                        "batch_joint_accepted_error": b_jerr,
                        "batch_completion": b_comp,
                        "single_first_node_covered": int(b_1n),
                    })

            uc_mean, uc_lo, uc_hi = _t_ci95(np.array(uncrossed_cov))
            jerr_boot_lo, jerr_boot_hi = crossed_mean_fn(jerr_mat, n_boot=10000, seed=72026 + n_c)

            summary_rows.append({
                "method": m,
                "calibrator_set": cal_set_label,
                "n_calibrators": n_c,
                "n_fresh_iid_scenarios": n_fresh,
                "marginal_coverage_mean": float(cov_mat.mean()),
                "calibrator_coverage_sd": sd_cal_emp,
                "calibrator_ci95_low": cal_ci_lo,
                "calibrator_ci95_high": cal_ci_hi,
                "scenario_ci95_low": scen_ci_lo,
                "scenario_ci95_high": scen_ci_hi,
                "two_source_boot_low": boot2_lo,
                "two_source_boot_high": boot2_hi,
                "uncrossed_batch_size": batch_size,
                "uncrossed_joint_mean": uc_mean,
                "uncrossed_joint_ci95_low": uc_lo,
                "uncrossed_joint_ci95_high": uc_hi,
                "uncrossed_1node_mean": float(np.mean(uncrossed_1node)),
                "min_calibrator_coverage": float(cal_means.min()),
                "max_calibrator_coverage": float(cal_means.max()),
                "joint_accepted_error_mean": float(jerr_mat.mean()),
                "joint_accepted_error_boot2_low": jerr_boot_lo,
                "joint_accepted_error_boot2_high": jerr_boot_hi,
                "completion_mean": float(comp_mat.mean()),
                "beta_73_8_mean_ref": 73.0 / 81.0,
                "beta_73_8_sd_ref": float(np.sqrt((73.0 * 8.0) / (81.0**2 * 82.0))),
            })

    pd.DataFrame(cell_200x20_rows).to_csv(os.path.join(data_dir, "exp1e_fresh_200x20_matrix_raw.csv"), index=False)
    pd.DataFrame(uncrossed_batch_rows).to_csv(os.path.join(data_dir, "exp1e_independent_batches_raw.csv"), index=False)
    df_iid = pd.DataFrame(summary_rows)
    df_iid.to_csv(os.path.join(data_dir, "exp1e_iid_marginal_coverage.csv"), index=False)
    return df_iid


# ==============================================================================
# M1 & M3: Exp 1F Stepwise Interface Composition Ladder & Genuine Multi-Gen CEM
# ==============================================================================
def _cal_m1f_worker(args):
    m_run, s_idx, cal_seed = args
    cal_rng = np.random.default_rng(cal_seed)
    dummy_v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    scores_ext = []
    for _ in range(80):
        sc = generate_scenario(
            cal_rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
            node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
        )
        rr = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(m_run, sc, dummy_v, rr, return_node_logs=True)
        o = out[int(cal_rng.integers(0, 80))]
        if o.has_estimate:
            scores_ext.append(float(o.error_m / max(o.uncertainty_scale_m, 1e-4)))
        else:
            scores_ext.append(float("inf"))
    arr_ext = np.array(scores_ext, dtype=float)
    q_ext = exact_split_conformal_quantile(arr_ext, 0.10)
    q_cond_fin = conditional_finite_conformal_quantile(arr_ext, 0.10)
    return m_run, s_idx, cal_seed, q_ext, q_cond_fin, arr_ext


def _sim_m1f_worker(args):
    t, sc_seed, m_run, run_seed = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed),
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    bm, out, _ = run_method_on_scenario(m_run, sc, v, np.random.default_rng(run_seed), return_node_logs=True)
    return (t, m_run), bm, out


def run_exp1f_naive_rta_and_cem_planner(
    data_dir: str,
    evaluate_fn,
    crossed_mean_fn,
    crossed_ratio_fn,
    save_cal_fn,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    ver1.9 M1 & M3 FIX:
      1) Evaluates genuine 3-generation Cross-Entropy Method (`StochasticCEMPlanner`).
      2) Includes valid `Cond-Finite-CP + Domain Abstention` (`C = D` on no-estimate) AND
         complete `Multi-Party Guard (Abort) + Cond-Finite-CP (D-Abstain)` across both USP and CEM,
         separating (a) empty-set selection bias, (b) missing multi-party/time guards, and
         (c) Simplex fallback utility lift. Also asserts exact equivalence between `DTM-CP` and
         `Cond-Finite-CP (D-Abstain)` on `RA-LOC-Full` / `RA-LOC-Gated` when aborts = 0%.
    """
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    cal_methods = [
        ("Naive-RTA-CP", 210000),
        ("MultiParty-Abort-USP", 215000),
        ("CEM-Naive-RTA-CP", 220000),
        ("MultiParty-Abort-CEM", 225000),
        ("RA-LOC-Full-CEM", 230000),
        ("RA-LOC-Gated-CEM", 240000),
    ]
    cal_tasks = [
        (m_run, s_i, cs + off)
        for m_run, off in cal_methods
        for s_i, cs in enumerate(cal_seeds)
    ]

    print("\n[Exp 1F / M1 & M3] Calibrating Composable Guard Ladder & Multi-Gen CEM Policies (5 splits x 80 scenarios)...")
    q_ext_map: Dict[str, List[float]] = {m: [0.0] * 5 for m, _ in cal_methods}
    q_fin_map: Dict[str, List[float]] = {m: [0.0] * 5 for m, _ in cal_methods}
    sp_rows, raw_sc_rows = [], []

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for m_run, s_i, cseed, q_ext, q_fin, arr_ext in ex.map(_cal_m1f_worker, cal_tasks):
            q_ext_map[m_run][s_i] = float(q_ext)
            q_fin_map[m_run][s_i] = float(q_fin)
            n_fin = int(np.sum(np.isfinite(arr_ext)))
            sp_rows.append({
                "method": m_run,
                "cal_split": s_i,
                "cal_seed": cseed,
                "n_cal_total": len(arr_ext),
                "n_cal_finite": n_fin,
                "q_hat_ext_090": float(q_ext),
                "q_hat_cond_finite_090": float(q_fin),
            })
            for idx_s, sv in enumerate(arr_ext):
                raw_sc_rows.append({
                    "method": m_run,
                    "cal_split": s_i,
                    "cal_seed": cseed,
                    "cal_scenario_idx": idx_s,
                    "nonconformity_score": float(sv),
                })

    pd.DataFrame(sp_rows).to_csv(os.path.join(data_dir, "exp1f_cem_and_naive_cal_splits.csv"), index=False)
    pd.DataFrame(raw_sc_rows).to_csv(os.path.join(data_dir, "exp1f_cem_and_naive_cal_scores_raw.csv"), index=False)

    df_p0_raw = pd.read_csv(os.path.join(data_dir, "exp0_calibration_scores_raw.csv"))
    for m_p0 in ("RA-LOC-Full", "RA-LOC-Gated"):
        q_ext_map[m_p0] = []
        q_fin_map[m_p0] = []
        for s_i in range(5):
            arr_p0 = df_p0_raw[(df_p0_raw["method"] == m_p0) & (df_p0_raw["cal_split"] == s_i)].sort_values("cal_scenario_idx")["nonconformity_score"].values
            q_ext_map[m_p0].append(exact_split_conformal_quantile(arr_p0, 0.10))
            q_fin_map[m_p0].append(conditional_finite_conformal_quantile(arr_p0, 0.10))

    sim_methods = [
        ("Unverified-USP-3R-DualStop", 6),
        ("Naive-RTA-CP", 6),
        ("MultiParty-Abort-USP", 6),
        ("RA-LOC-Full", 7),
        ("RA-LOC-Gated", 8),
        ("CEM-Unverified", 15),
        ("CEM-Naive-RTA-CP", 15),
        ("MultiParty-Abort-CEM", 15),
        ("RA-LOC-Full-CEM", 15),
        ("RA-LOC-Gated-CEM", 16),
    ]
    sim_tasks = [
        (t, seed + 1000 + t, m_r, seed + 5000 + t * 43 + m_off)
        for t in range(20)
        for m_r, m_off in sim_methods
    ]

    traj_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for key, bm, out in ex.map(_sim_m1f_worker, sim_tasks):
            traj_map[key] = (bm, out)

    eval_table = [
        ("USP-Unverified (3R, Dual-Stop)", "USP", "Unverified-USP-3R-DualStop", "unverified", [np.nan] * 5),
        ("USP + Single-Node Guard + Empty-Abort CP", "USP", "Naive-RTA-CP", "empty_abort", q_fin_map["Naive-RTA-CP"]),
        ("USP + Single-Node Guard + Cond-Finite-CP (D-Abstain)", "USP", "Naive-RTA-CP", "cond_finite_domain_abstain", q_fin_map["Naive-RTA-CP"]),
        ("USP + Single-Node Guard + Ext. DTM-CP", "USP", "Naive-RTA-CP", "dtm_cp", q_ext_map["Naive-RTA-CP"]),
        ("USP + Multi-Party Guard (Abort) + Cond-Finite-CP", "USP", "MultiParty-Abort-USP", "cond_finite_domain_abstain", q_fin_map["MultiParty-Abort-USP"]),
        ("RA-LOC-Full (USP Planner)", "USP", "RA-LOC-Full", "dtm_cp", q_ext_map["RA-LOC-Full"]),
        ("RA-LOC-Gated (USP Planner)", "USP", "RA-LOC-Gated", "dtm_cp", q_ext_map["RA-LOC-Gated"]),
        ("CEM-Unverified", "CEM", "CEM-Unverified", "unverified", [np.nan] * 5),
        ("CEM + Single-Node Guard + Empty-Abort CP", "CEM", "CEM-Naive-RTA-CP", "empty_abort", q_fin_map["CEM-Naive-RTA-CP"]),
        ("CEM + Single-Node Guard + Cond-Finite-CP (D-Abstain)", "CEM", "CEM-Naive-RTA-CP", "cond_finite_domain_abstain", q_fin_map["CEM-Naive-RTA-CP"]),
        ("CEM + Multi-Party Guard (Abort) + Cond-Finite-CP", "CEM", "MultiParty-Abort-CEM", "cond_finite_domain_abstain", q_fin_map["MultiParty-Abort-CEM"]),
        ("RA-LOC-Full (CEM Planner)", "CEM", "RA-LOC-Full-CEM", "dtm_cp", q_ext_map["RA-LOC-Full-CEM"]),
        ("RA-LOC-Gated (CEM Planner)", "CEM", "RA-LOC-Gated-CEM", "dtm_cp", q_ext_map["RA-LOC-Gated-CEM"]),
    ]

    raw_rows, sum_rows = [], []
    for lbl, fam, m_run, sem, qs in eval_table:
        is_ver = sem != "unverified"
        comp_mat = np.zeros((20, 5), dtype=float)
        cov_mat = np.zeros((20, 5), dtype=float)
        jerr_mat = np.zeros((20, 5), dtype=float)
        dom_mat = np.zeros((20, 5), dtype=float)
        acc_cnt = np.zeros((20, 5), dtype=int)
        err_cnt = np.zeros((20, 5), dtype=int)
        ent_v, node_v, dl_v, se_l, lat_l, call_l, p95_l, no_est_l = [], [], [], [], [], [], [], []

        for t in range(20):
            bm, out = traj_map[(t, m_run)]
            ent_v.append(bm.entity_budget_viol_rate)
            node_v.append(bm.node_budget_viol_rate)
            dl_v.append(bm.deadline_violation_rate)
            se_l.append(bm.total_sensor_energy_mj)
            lat_l.append(bm.mean_latency_ms)
            call_l.append(bm.avg_planner_calls)
            no_est_l.append(float(np.mean([not o.has_estimate for o in out])))
            for s_i, q_v in enumerate(qs):
                ev = evaluate_conformal_semantics(out, float(q_v), semantics=sem, target_radius_m=2.6, max_res=1.65)
                comp_mat[t, s_i] = ev["completion_rate"]
                cov_mat[t, s_i] = ev["coverage_rate"]
                jerr_mat[t, s_i] = ev["joint_accepted_error"]
                dom_mat[t, s_i] = ev["trivial_domain_abstain_rate"]
                acc_cnt[t, s_i] = ev["n_accepted"]
                err_cnt[t, s_i] = ev["n_accepted_error"]
                if np.isfinite(ev["p95_accepted_m"]):
                    p95_l.append(ev["p95_accepted_m"])
                raw_rows.append({
                    "label": lbl,
                    "planner_family": fam,
                    "conformal_semantics": sem,
                    "trial": t,
                    "cal_split": s_i,
                    "q_hat": float(q_v),
                    "completion_rate": ev["completion_rate"],
                    "coverage_rate": ev["coverage_rate"],
                    "trivial_domain_abstain_rate": ev["trivial_domain_abstain_rate"],
                    "n_accepted": ev["n_accepted"],
                    "n_accepted_error": ev["n_accepted_error"],
                    "entity_budget_viol_rate": bm.entity_budget_viol_rate,
                    "node_budget_viol_rate": bm.node_budget_viol_rate,
                    "deadline_violation_rate": bm.deadline_violation_rate,
                })

        # Verify exact equivalence between DTM-CP and Cond-Finite-CP on zero-abort RA-LOC rows
        equiv_diff = 0.0
        if lbl in ("RA-LOC-Full (USP Planner)", "RA-LOC-Gated (USP Planner)", "RA-LOC-Full (CEM Planner)", "RA-LOC-Gated (CEM Planner)"):
            qs_cf = q_fin_map[m_run]
            cf_comp = []
            for t in range(20):
                _, out = traj_map[(t, m_run)]
                for s_i, q_cf in enumerate(qs_cf):
                    cf_comp.append(evaluate_conformal_semantics(out, float(q_cf), semantics="cond_finite_domain_abstain")["completion_rate"])
            equiv_diff = float(np.max(np.abs(comp_mat.ravel() - np.array(cf_comp))))

        c_lo, c_hi = crossed_mean_fn(comp_mat)
        v_lo, v_hi = crossed_mean_fn(cov_mat) if is_ver else (float("nan"), float("nan"))
        tot_acc, tot_err = int(acc_cnt.sum()), int(err_cnt.sum())
        r_lo, r_hi = crossed_ratio_fn(err_cnt, acc_cnt) if tot_acc > 0 else (float("nan"), float("nan"))
        fin_qs = [x for x in qs if np.isfinite(x)]

        sum_rows.append({
            "label": lbl,
            "planner_family": fam,
            "conformal_semantics": sem,
            "q_hat_mean": float(np.mean(fin_qs)) if (is_ver and fin_qs) else (float("inf") if is_ver else float("nan")),
            "q_hat_std": float(np.std(fin_qs, ddof=1)) if (is_ver and len(fin_qs) > 1) else float("nan"),
            "completion_rate": float(comp_mat.mean()),
            "completion_boot2_low": c_lo,
            "completion_boot2_high": c_hi,
            "coverage_rate": float(cov_mat.mean()) if is_ver else float("nan"),
            "coverage_boot2_low": v_lo,
            "coverage_boot2_high": v_hi,
            "joint_accepted_error": float(jerr_mat.mean()),
            "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "pooled_risk_boot2_low": r_lo,
            "pooled_risk_boot2_high": r_hi,
            "p95_accepted_m": float(np.mean(p95_l)) if p95_l else float("nan"),
            "no_estimate_abort_rate": float(np.mean(no_est_l)),
            "trivial_domain_abstain_rate": float(dom_mat.mean()),
            "entity_budget_viol_rate": float(np.mean(ent_v)),
            "node_budget_viol_rate": float(np.mean(node_v)),
            "deadline_violation_rate": float(np.mean(dl_v)),
            "sensor_energy_mj": float(np.mean(se_l)),
            "avg_planner_calls": float(np.mean(call_l)),
            "mean_latency_ms": float(np.mean(lat_l)),
            "dtm_vs_cond_finite_max_diff": equiv_diff,
        })

    pd.DataFrame(raw_rows).to_csv(os.path.join(data_dir, "exp1f_cem_and_naive_raw.csv"), index=False)
    df_1f = pd.DataFrame(sum_rows)
    df_1f.to_csv(os.path.join(data_dir, "exp1f_cem_and_naive_summary.csv"), index=False)
    print("--- [Exp 1F / M1 & M3] Stepwise Composable Guard Ladder & Multi-Gen CEM Summary ---")
    print(df_1f[["label", "completion_rate", "coverage_rate", "pooled_cond_risk", "entity_budget_viol_rate", "deadline_violation_rate", "no_estimate_abort_rate", "trivial_domain_abstain_rate"]].to_string(index=False))
    return df_1f


# ==============================================================================
# M6 & M7: Exp 2B Pilot-Frozen Sample-Size vs. Stopping-Policy Separation
# ==============================================================================
def _pilot_frozen_cal_worker_v19(args):
    """
    ver1.9 M6 & M7 FIX:
      - Stage A (40 pilot scenarios): freezes `q_pilot` at `alpha_pilot = 0.10`, AND returns all
        40 raw pilot scores (`scores_pilot_40`) for complete auditability (`exp2b_pilot_scores_raw.csv`).
      - Stage B (80 independent certification scenarios under frozen `q_pilot`):
        - First 40 scenarios give `Pilot-Frozen (40 Pilot + 40 Cert, total S_cal = 80)`.
        - Full 80 scenarios give `Pilot-Frozen (40 Pilot + 80 Cert, total S_cal = 120)` on the
          EXACT SAME frozen physical trajectory!
    """
    s_idx, cal_seed = args
    rng = np.random.default_rng(cal_seed)
    v_dummy = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)

    s_pilot = []
    for _ in range(40):
        sc = generate_scenario(rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85)
        rr = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(
            "RA-LOC-Gated", sc, v_dummy, rr,
            ablation_flags={"no_early_stop": True}, return_node_logs=True,
        )
        o = out[int(rng.integers(0, 80))]
        s_pilot.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    scores_pilot_40 = np.array(s_pilot, dtype=float)
    q_pilot = exact_split_conformal_quantile(scores_pilot_40, 0.10)

    s_cert_80 = []
    for _ in range(80):
        sc = generate_scenario(rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85)
        rr = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(
            "RA-LOC-Gated", sc, v_dummy, rr,
            pilot_q_stop_val=q_pilot, return_node_logs=True,
        )
        o = out[int(rng.integers(0, 80))]
        s_cert_80.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    scores_cert_80 = np.array(s_cert_80, dtype=float)
    scores_cert_40 = scores_cert_80[:40]
    q_cert_40 = exact_split_conformal_quantile(scores_cert_40, 0.10)
    q_cert_80 = exact_split_conformal_quantile(scores_cert_80, 0.10)
    return s_idx, cal_seed, q_pilot, q_cert_40, q_cert_80, scores_pilot_40, scores_cert_80


def _coupled_splithalf_worker_v18(args):
    s_idx, cal_seed = args
    rng = np.random.default_rng(cal_seed)
    v0 = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v0.q_hat = 1.00
    s_first = []
    for _ in range(40):
        sc = generate_scenario(rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85)
        rr = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(
            "RA-LOC-Gated", sc, v0, rr, ablation_flags={"coupled_q_stop": True}, return_node_logs=True,
        )
        o = out[int(rng.integers(0, 80))]
        s_first.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    q_half = exact_split_conformal_quantile(np.array(s_first, dtype=float), 0.10)

    v1 = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v1.q_hat = q_half
    s_second = []
    for _ in range(40):
        sc = generate_scenario(rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85)
        rr = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, out, _ = run_method_on_scenario(
            "RA-LOC-Gated", sc, v1, rr, ablation_flags={"coupled_q_stop": True}, return_node_logs=True,
        )
        o = out[int(rng.integers(0, 80))]
        s_second.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    scores_40 = np.array(s_second, dtype=float)
    q_final = exact_split_conformal_quantile(scores_40, 0.10)
    return "Coupled-Stop-SplitHalf", s_idx, cal_seed, q_half, q_final, scores_40


def _nostop_cal_worker_v18(args):
    s_idx, cal_seed = args
    v, scores = calibrate_policy_dtm_cp(
        "RA-LOC-Gated", np.random.default_rng(cal_seed),
        n_cal_scenarios=80, n_targets=80, alpha=0.10,
        ablation_flags={"no_early_stop": True},
    )
    return "Coupled-Stop-PreCalNoStop", s_idx, cal_seed, float("nan"), float(v.q_hat), scores


def _sim_m3_worker(args):
    tag, sc_seed, m_name, run_seed, ab_flags, q_cert, q_pilot_stop = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed),
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v.q_hat = q_cert
    bm, out, _ = run_method_on_scenario(
        m_name, sc, v, np.random.default_rng(run_seed),
        ablation_flags=ab_flags, pilot_q_stop_val=q_pilot_stop, return_node_logs=True,
    )
    return tag, bm, out


def run_exp2b_v18_pilot_frozen_and_coupled(
    data_dir: str,
    evaluate_fn,
    crossed_mean_fn,
    seed: int = 2026,
) -> pd.DataFrame:
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    print("\n[Exp 2B / M6 & M7] Calibrating DTM-CP (80 vs 40) & Pilot-Frozen (40+40 vs 40+80)...")

    ns_tasks = [(s_i, cs + 130000) for s_i, cs in enumerate(cal_seeds)]
    sh_tasks = [(s_i, cs + 140000) for s_i, cs in enumerate(cal_seeds)]
    pf_tasks = [(s_i, cs + 150000) for s_i, cs in enumerate(cal_seeds)]

    q_nostop = [0.0] * 5
    q_splithalf = [0.0] * 5
    q_pf_pilot = [0.0] * 5
    q_pf_cert40 = [0.0] * 5
    q_pf_cert80 = [0.0] * 5
    sp_rows, raw_score_rows, pilot_raw_rows = [], [], []

    with ProcessPoolExecutor(max_workers=min(N_WORKERS, 5)) as ex:
        ns_res = list(ex.map(_nostop_cal_worker_v18, ns_tasks))
        sh_res = list(ex.map(_coupled_splithalf_worker_v18, sh_tasks))
        pf_res = list(ex.map(_pilot_frozen_cal_worker_v19, pf_tasks))

    for m_lbl, s_i, cseed, q_pil, q_crt, sc_arr in ns_res + sh_res:
        if m_lbl == "Coupled-Stop-PreCalNoStop":
            q_nostop[s_i] = q_crt
        else:
            q_splithalf[s_i] = q_crt
        sp_rows.append({
            "method": m_lbl, "cal_split": s_i, "cal_seed": cseed,
            "q_pilot_stop": q_pil, "q_hat_090": q_crt, "n_cal": len(sc_arr),
        })
        for idx_s, sv in enumerate(sc_arr):
            raw_score_rows.append({
                "method": m_lbl, "cal_split": s_i, "cal_seed": cseed,
                "cal_scenario_idx": idx_s, "nonconformity_score": float(sv),
            })

    for s_i, cseed, q_pil, q_c40, q_c80, sc_pil40, sc_crt80 in pf_res:
        q_pf_pilot[s_i] = q_pil
        q_pf_cert40[s_i] = q_c40
        q_pf_cert80[s_i] = q_c80
        sp_rows.append({
            "method": "Pilot-Frozen-CP (40+40)", "cal_split": s_i, "cal_seed": cseed,
            "q_pilot_stop": q_pil, "q_hat_090": q_c40, "n_cal": 40,
        })
        sp_rows.append({
            "method": "Pilot-Frozen-CP (40+80)", "cal_split": s_i, "cal_seed": cseed,
            "q_pilot_stop": q_pil, "q_hat_090": q_c80, "n_cal": 80,
        })
        for idx_p, sv_p in enumerate(sc_pil40):
            pilot_raw_rows.append({
                "method": "Pilot-Frozen-StageA-Pilot40", "cal_split": s_i, "cal_seed": cseed,
                "pilot_scenario_idx": idx_p, "nonconformity_score": float(sv_p),
            })
        for idx_c, sv_c in enumerate(sc_crt80):
            raw_score_rows.append({
                "method": "Pilot-Frozen-CP (40+80)", "cal_split": s_i, "cal_seed": cseed,
                "cal_scenario_idx": idx_c, "nonconformity_score": float(sv_c),
            })
            if idx_c < 40:
                raw_score_rows.append({
                    "method": "Pilot-Frozen-CP (40+40)", "cal_split": s_i, "cal_seed": cseed,
                    "cal_scenario_idx": idx_c, "nonconformity_score": float(sv_c),
                })

    pd.DataFrame(sp_rows).to_csv(os.path.join(data_dir, "exp2b_coupled_cal_splits.csv"), index=False)
    pd.DataFrame(raw_score_rows).to_csv(os.path.join(data_dir, "exp2b_coupled_cal_scores_raw.csv"), index=False)
    pd.DataFrame(pilot_raw_rows).to_csv(os.path.join(data_dir, "exp2b_pilot_scores_raw.csv"), index=False)

    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    df_p0_raw = pd.read_csv(os.path.join(data_dir, "exp0_calibration_scores_raw.csv"))
    q_gated_80 = df_p0[df_p0["method"] == "RA-LOC-Gated"].sort_values("cal_split")["q_hat_090"].values.tolist()
    q_full_80 = df_p0[df_p0["method"] == "RA-LOC-Full"].sort_values("cal_split")["q_hat_090"].values.tolist()
    # Subsampled n_cert = 40 on IDENTICAL physical DTM-CP trajectories (first 40 scores per split)
    q_gated_40 = [
        exact_split_conformal_quantile(
            df_p0_raw[(df_p0_raw["method"] == "RA-LOC-Gated") & (df_p0_raw["cal_split"] == s_i)]
            .sort_values("cal_scenario_idx")["nonconformity_score"].values[:40],
            0.10,
        )
        for s_i in range(5)
    ]

    configs = [
        ("RA-LOC-Gated (Decoupled DTM-CP)", "RA-LOC-Gated", q_gated_80, [None] * 5, None, 8, 80),
        ("RA-LOC-Gated (DTM-CP, Subsampled n=40)", "RA-LOC-Gated", q_gated_40, [None] * 5, None, 8, 40),
        ("RA-LOC-Full (Decoupled DTM-CP)", "RA-LOC-Full", q_full_80, [None] * 5, None, 7, 80),
        ("Pilot-Frozen Two-Stage CP (40+40)", "RA-LOC-Gated", q_pf_cert40, q_pf_pilot, None, 8, 40),
        ("Pilot-Frozen Two-Stage CP (40+80)", "RA-LOC-Gated", q_pf_cert80, q_pf_pilot, None, 8, 80),
        ("Coupled-Stop (3R-Cal -> q-Stop)", "RA-LOC-Gated", q_nostop, [None] * 5, {"coupled_q_stop": True}, 8, 80),
        ("Coupled-Stop (Split-Half q-Stop)", "RA-LOC-Gated", q_splithalf, [None] * 5, {"coupled_q_stop": True}, 8, 40),
    ]

    sim_tasks = []
    for cfg_label, m_name, qs_cert, qs_pil, ab_f, seed_off, _ in configs:
        for t in range(20):
            sc_seed = seed + 1000 + t
            run_seed = seed + 5000 + t * 43 + seed_off
            for s_i in range(5):
                sim_tasks.append((
                    (cfg_label, t, s_i), sc_seed, m_name, run_seed, ab_f,
                    float(qs_cert[s_i]), (None if qs_pil[s_i] is None else float(qs_pil[s_i]))
                ))

    res_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out in ex.map(_sim_m3_worker, sim_tasks):
            res_map[tag] = (bm, out)

    rows, raw_trial_rows = [], []
    for cfg_label, m_name, qs_cert, qs_pil, _, _, n_cert_sz in configs:
        cov_mat = np.zeros((20, 5), dtype=float)
        comp_mat = np.zeros((20, 5), dtype=float)
        jerr_mat = np.zeros((20, 5), dtype=float)
        se_mat = np.zeros((20, 5), dtype=float)
        rem_mat = np.zeros((20, 5), dtype=float)
        call_mat = np.zeros((20, 5), dtype=float)
        tot_acc, tot_err = 0, 0

        for t in range(20):
            for s_i, q_v in enumerate(qs_cert):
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
                raw_trial_rows.append({
                    "variant": cfg_label, "n_cert": n_cert_sz, "trial": t, "cal_split": s_i,
                    "q_pilot_stop": float("nan") if qs_pil[s_i] is None else float(qs_pil[s_i]),
                    "q_cert_090": float(q_v),
                    "completion_rate": ms.completion_rate,
                    "coverage_rate": ms.coverage_rate,
                    "joint_accepted_error": ms.joint_accepted_error_rate,
                    "n_accepted": ms.n_accepted,
                    "n_accepted_error": ms.n_accepted_error,
                    "total_sensor_energy_mj": bm.total_sensor_energy_mj,
                    "avg_remeasurements": bm.avg_remeasurements,
                    "avg_planner_calls": bm.avg_planner_calls,
                })

        energy_split_drift_mj = 0.0 if float(np.max(np.ptp(se_mat, axis=1))) == 0.0 else float(np.mean(np.std(se_mat, axis=1, ddof=1)))
        remeas_split_drift = 0.0 if float(np.max(np.ptp(rem_mat, axis=1))) == 0.0 else float(np.mean(np.std(rem_mat, axis=1, ddof=1)))
        calls_split_drift = 0.0 if float(np.max(np.ptp(call_mat, axis=1))) == 0.0 else float(np.mean(np.std(call_mat, axis=1, ddof=1)))

        _, cov_scen_lo, cov_scen_hi = _t_ci95(cov_mat.mean(axis=1))
        cov_b2_lo, cov_b2_hi = crossed_mean_fn(cov_mat)
        comp_b2_lo, comp_b2_hi = crossed_mean_fn(comp_mat)

        rows.append({
            "variant": cfg_label,
            "n_cert": n_cert_sz,
            "q_pilot_mean": float(np.mean([x for x in qs_pil if x is not None])) if qs_pil[0] is not None else float("nan"),
            "q_hat_mean": float(np.mean(qs_cert)),
            "q_hat_std": float(np.std(qs_cert, ddof=1)),
            "completion_rate": float(comp_mat.mean()),
            "completion_boot2_low": comp_b2_lo,
            "completion_boot2_high": comp_b2_hi,
            "completion_cal_std": float(comp_mat.mean(axis=0).std(ddof=1)),
            "coverage_rate": float(cov_mat.mean()),
            "coverage_scen_ci95_low": cov_scen_lo,
            "coverage_scen_ci95_high": cov_scen_hi,
            "coverage_boot2_low": cov_b2_lo,
            "coverage_boot2_high": cov_b2_hi,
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

    pd.DataFrame(raw_trial_rows).to_csv(os.path.join(data_dir, "exp2b_coupled_stopping_raw.csv"), index=False)
    df_cs = pd.DataFrame(rows)
    df_cs.to_csv(os.path.join(data_dir, "exp2b_coupled_stopping.csv"), index=False)
    print("--- [Exp 2B / M6] Sample-Size vs. Policy Separation Summary ---")
    print(df_cs[["variant", "n_cert", "q_hat_mean", "q_hat_std", "completion_rate", "coverage_rate", "pooled_cond_risk", "split_energy_drift_mj_sd"]].to_string(index=False))
    return df_cs


# ==============================================================================
# M7: Exp 3E Complete Per-Episode ACI Archive, Episode-Clustered Ratio CIs, & Same-20-Ep Offline
# ==============================================================================
def exact_strict_crc_threshold(
    cal_tuples: List[Tuple[bool, float, float, float]],
    alpha: float = 0.10,
    r_req: float = 2.6,
    tau_r_max: float = 1.65,
    lambda_min: float = 0.50,
) -> float:
    n = len(cal_tuples)
    max_allowed_errs = int(np.floor((n + 1) * alpha - 1.0 + 1e-12))
    if max_allowed_errs < 0:
        return float("inf")
    breakpoints = []
    for has_est, err_m, scale_m, res_m in cal_tuples:
        if has_est and (res_m <= tau_r_max) and (err_m > r_req):
            breakpoints.append(float(r_req / max(scale_m, 1e-6)))
    breakpoints.sort(reverse=True)
    if len(breakpoints) <= max_allowed_errs:
        return float(lambda_min)
    return float(max(lambda_min, breakpoints[max_allowed_errs]))


def _crc_cal_worker_v18(s_i: int):
    cal_rng = np.random.default_rng(77000 + 2 * 1000 + s_i * 100)
    dummy_v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    cal_tuples = []
    node_rows = []
    for sc_idx in range(80):
        sc = generate_scenario(
            cal_rng, n_targets=60, n_anchors=16, nlos_severity=0.80,
            context_richness=0.85, node_budget_mj=12.0, anchor_budget_mj=160.0,
        )
        rr = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
        _, out_c, _ = run_method_on_scenario("RA-LOC-Gated", sc, dummy_v, rr, return_node_logs=True)
        pick = int(cal_rng.integers(0, 60))
        o = out_c[pick]
        cal_tuples.append((bool(o.has_estimate), float(o.error_m), float(o.uncertainty_scale_m), float(o.residual_score_m)))
        node_rows.append({
            "cal_split": s_i,
            "cal_scenario_idx": sc_idx,
            "sampled_node_idx": pick,
            "has_estimate": bool(o.has_estimate),
            "error_m": float(o.error_m),
            "uncertainty_scale_m": float(o.uncertainty_scale_m),
            "residual_score_m": float(o.residual_score_m),
            "critical_breakpoint": float(2.6 / max(o.uncertainty_scale_m, 1e-6)) if (o.has_estimate and o.residual_score_m <= 1.65 and o.error_m > 2.6) else float("nan"),
        })
    lam_crc = exact_strict_crc_threshold(cal_tuples, alpha=0.10, r_req=2.6, tau_r_max=1.65, lambda_min=0.50)
    return s_i, lam_crc, node_rows


def _shifted_episode_worker(args):
    ep, t, sc_seed, run_seed = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed),
        n_targets=60, n_anchors=16, nlos_severity=0.80,
        context_richness=0.85, node_budget_mj=12.0, anchor_budget_mj=160.0,
    )
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    bm, out, _ = run_method_on_scenario("RA-LOC-Gated", sc, v, np.random.default_rng(run_seed), return_node_logs=True)
    return ep, t, bm, out


def _evaluate_strict_crc_outcomes(bm: TrialMetrics, out: List[NodeOutcome], lam: float, r_req: float = 2.6, max_res: float = 1.65):
    cov_l, acc_l, err_l, rel_l = [], [], [], []
    for o in out:
        cov = is_covered_extended(o.has_estimate, o.error_m, o.uncertainty_scale_m, lam)
        acc = bool(o.has_estimate and np.isfinite(lam) and (lam * o.uncertainty_scale_m < r_req) and (o.residual_score_m <= max_res))
        err = bool(acc and (o.error_m > r_req))
        rel = bool(acc and (o.error_m <= r_req) and (not o.node_budget_violated) and (not o.anchor_budget_violated_on_node) and (not o.deadline_violated))
        cov_l.append(cov)
        acc_l.append(acc)
        err_l.append(err)
        rel_l.append(rel)
    n = len(out)
    return float(sum(rel_l) / n), float(sum(cov_l) / n), float(sum(err_l) / n), int(sum(acc_l)), int(sum(err_l))


def run_exp3e_v18_sequence_aci_and_exact_crc(
    data_dir: str,
    evaluate_fn,
    crossed_mean_fn,
    crossed_ratio_fn,
    seed: int = 4026,
) -> pd.DataFrame:
    df_p0_raw = pd.read_csv(os.path.join(data_dir, "exp0_calibration_scores_raw.csv"))
    df_1b_raw = pd.read_csv(os.path.join(data_dir, "exp1b_repeated_calibration_scores_raw.csv"))
    df_3d_raw_cal = pd.read_csv(os.path.join(data_dir, "exp3d_shift_calibration_scores_raw.csv"))

    print("\n[Exp 3E / M7] Calibrating Exact Strict-Inequality CRC & Running 20-Episode Online ACI...")
    crc_lambdas = [0.0] * 5
    all_crc_nodes = []
    with ProcessPoolExecutor(max_workers=min(N_WORKERS, 5)) as ex:
        for s_i, lam, n_rows in ex.map(_crc_cal_worker_v18, range(5)):
            crc_lambdas[s_i] = lam
            for nr in n_rows:
                nr["lambda_crc_split"] = lam
                all_crc_nodes.append(nr)
    pd.DataFrame(all_crc_nodes).to_csv(os.path.join(data_dir, "exp3e_crc_cal_nodes_raw.csv"), index=False)

    m_seq = 20
    ep_tasks = []
    for ep in range(m_seq):
        for t in range(20):
            if ep == 0:
                sc_s, rn_s = seed + 8000 + t, seed + 99000 + t
            else:
                sc_s = 300000 + ep * 100 + t
                rn_s = 350000 + ep * 100 + t
            ep_tasks.append((ep, t, sc_s, rn_s))

    ep_trajs: List[List[Any]] = [[None] * 20 for _ in range(m_seq)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for ep, t, bm, out in ex.map(_shifted_episode_worker, ep_tasks):
            ep_trajs[ep][t] = (bm, out)

    src20_scores = [
        df_1b_raw[(df_1b_raw["method"] == "RA-LOC-Gated") & (df_1b_raw["cal_split"] == ep)].sort_values("cal_scenario_idx")["nonconformity_score"].values
        for ep in range(m_seq)
    ]

    ep_summary_rows = []
    per_episode_raw_rows = []
    step_log_rows = []
    aci_configs = [
        ("Online ACI (1 Audit/Scen, gamma=0.01)", "scen_audit", 0.01),
        ("Online ACI (1 Audit/Scen, gamma=0.02)", "scen_audit", 0.02),
        ("Online ACI (1 Audit/Scen, gamma=0.05)", "scen_audit", 0.05),
        ("Online ACI (1 Audit/Scen, gamma=0.10)", "scen_audit", 0.10),
        ("Online ACI (Node-Stream, gamma=0.01)", "node_stream", 0.01),
        ("Online ACI (Node-Stream, gamma=0.02)", "node_stream", 0.02),
        ("Online ACI (Node-Stream, gamma=0.05)", "node_stream", 0.05),
        ("Online ACI (Node-Stream, gamma=0.10)", "node_stream", 0.10),
    ]

    aci_ep_stats: Dict[str, Dict[str, Any]] = {}
    for cfg_name, mode, gamma in aci_configs:
        ep_comp, ep_cov, ep_early, ep_late, ep_jerr, ep_acc, ep_err, ep_q = [], [], [], [], [], [], [], []
        for ep in range(m_seq):
            src_sc = src20_scores[ep]
            aud_seed = 88260 + ep * 17
            aud_rng = np.random.default_rng(aud_seed)
            aud_picks = aud_rng.integers(0, 60, size=20)
            alpha_t = 0.10
            sc_seed_0 = (seed + 8000) if ep == 0 else (300000 + ep * 100)
            rn_seed_0 = (seed + 99000) if ep == 0 else (350000 + ep * 100)

            sc_comp, sc_cov, sc_jerr = [], [], []
            sc_acc_cnt, sc_err_cnt = 0, 0
            qs_ep = []

            for t in range(20):
                bm, out = ep_trajs[ep][t]
                if mode == "scen_audit":
                    q_use = exact_split_conformal_quantile(src_sc, float(np.clip(alpha_t, 0.0, 1.0))) if alpha_t > 0.0 else float("inf")
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, q_use, is_verified=True)
                    qs_ep.append(q_use if np.isfinite(q_use) else np.nan)
                    o_aud = out[int(aud_picks[t])]
                    cov_aud = is_covered_extended(o_aud.has_estimate, o_aud.error_m, o_aud.uncertainty_scale_m, q_use)
                    err_ind = 0.0 if cov_aud else 1.0
                    if gamma in (0.02, 0.05):
                        step_log_rows.append({
                            "mechanism": cfg_name, "gamma": gamma, "episode": ep, "scenario_step": t,
                            "node_step": int(aud_picks[t]), "alpha_t": alpha_t,
                            "q_t": q_use if np.isfinite(q_use) else float("inf"),
                            "feedback_miscovered": int(err_ind),
                            "step_coverage": ms.coverage_rate,
                            "step_completion": ms.completion_rate,
                            "step_n_accepted": ms.n_accepted,
                            "step_n_accepted_error": ms.n_accepted_error,
                        })
                    alpha_t = float(np.clip(alpha_t + gamma * (0.10 - err_ind), -0.05, 1.0))
                    sc_comp.append(ms.completion_rate)
                    sc_cov.append(ms.coverage_rate)
                    sc_jerr.append(ms.joint_accepted_error_rate)
                    sc_acc_cnt += ms.n_accepted
                    sc_err_cnt += ms.n_accepted_error
                else:
                    cov_n_l, acc_n_l, err_n_l, rel_n_l = [], [], [], []
                    alpha_start_scen = alpha_t
                    qs_scen = []
                    for n_i, o in enumerate(out):
                        q_node = exact_split_conformal_quantile(src_sc, float(np.clip(alpha_t, 0.0, 1.0))) if alpha_t > 0.0 else float("inf")
                        qs_ep.append(q_node if np.isfinite(q_node) else np.nan)
                        if np.isfinite(q_node):
                            qs_scen.append(q_node)
                        cov_n = is_covered_extended(o.has_estimate, o.error_m, o.uncertainty_scale_m, q_node)
                        acc_n = bool(o.has_estimate and np.isfinite(q_node) and (q_node * o.uncertainty_scale_m <= 2.6) and (o.residual_score_m <= 1.65))
                        cov_n_l.append(cov_n)
                        acc_n_l.append(acc_n)
                        err_n_l.append(acc_n and (o.error_m > 2.6))
                        rel_n_l.append(acc_n and (o.error_m <= 2.6) and (not o.node_budget_violated) and (not o.anchor_budget_violated_on_node) and (not o.deadline_violated))
                        err_ind = 0.0 if cov_n else 1.0
                        alpha_t = float(np.clip(alpha_t + gamma * (0.10 - err_ind), -0.05, 1.0))

                    if gamma == 0.02:
                        # Archive scenario-step summary across ALL 20 episodes for complete auditability!
                        step_log_rows.append({
                            "mechanism": cfg_name, "gamma": gamma, "episode": ep, "scenario_step": t,
                            "node_step": -1, "alpha_t": alpha_start_scen,
                            "q_t": float(np.mean(qs_scen)) if qs_scen else float("inf"),
                            "feedback_miscovered": int(len(cov_n_l) - sum(cov_n_l)),
                            "step_coverage": float(np.mean(cov_n_l)),
                            "step_completion": float(np.mean(rel_n_l)),
                            "step_n_accepted": int(np.sum(acc_n_l)),
                            "step_n_accepted_error": int(np.sum(err_n_l)),
                        })
                    sc_comp.append(float(np.mean(rel_n_l)))
                    sc_cov.append(float(np.mean(cov_n_l)))
                    sc_jerr.append(float(np.mean(err_n_l)))
                    sc_acc_cnt += int(np.sum(acc_n_l))
                    sc_err_cnt += int(np.sum(err_n_l))

            fin_qs = [x for x in qs_ep if np.isfinite(x)]
            q_ep_m = float(np.mean(fin_qs)) if fin_qs else float("inf")
            cp_ep_m = float(np.mean(sc_comp))
            cv_ep_m = float(np.mean(sc_cov))
            ea_ep_m = float(np.mean(sc_cov[:5]))
            la_ep_m = float(np.mean(sc_cov[15:]))
            je_ep_m = float(np.mean(sc_jerr))

            ep_q.append(q_ep_m)
            ep_comp.append(cp_ep_m)
            ep_cov.append(cv_ep_m)
            ep_early.append(ea_ep_m)
            ep_late.append(la_ep_m)
            ep_jerr.append(je_ep_m)
            ep_acc.append(sc_acc_cnt)
            ep_err.append(sc_err_cnt)

            # ver1.9 M7 FIX: Archive EVERY episode row (`8 configs x 20 episodes = 160` rows)!
            per_episode_raw_rows.append({
                "mechanism": cfg_name,
                "mode": mode,
                "gamma": gamma,
                "episode": ep,
                "sc_seed_start": sc_seed_0,
                "run_seed_start": rn_seed_0,
                "audit_seed": aud_seed,
                "effective_q_mean": q_ep_m,
                "completion_rate": cp_ep_m,
                "coverage_rate": cv_ep_m,
                "early_scen0_4_coverage": ea_ep_m,
                "late_scen15_19_coverage": la_ep_m,
                "joint_accepted_error": je_ep_m,
                "n_total_nodes": 1200,
                "n_accepted": sc_acc_cnt,
                "n_accepted_error": sc_err_cnt,
                "episode_cond_risk": float(sc_err_cnt / sc_acc_cnt) if sc_acc_cnt > 0 else float("nan"),
            })

        c_m, c_lo, c_hi = _t_ci95(np.array(ep_comp))
        v_m, v_lo, v_hi = _t_ci95(np.array(ep_cov))
        ep_risks = np.array([e / a if a > 0 else np.nan for e, a in zip(ep_err, ep_acc)], dtype=float)
        fin_r = ep_risks[np.isfinite(ep_risks)]
        ep_r_mean, ep_r_lo, ep_r_hi = _t_ci95(fin_r)
        tot_a, tot_e = int(np.sum(ep_acc)), int(np.sum(ep_err))
        # Exact episode-clustered paired-count bootstrap CI for pooled ratio sum(ep_err)/sum(ep_acc)!
        pool_r_lo, pool_r_hi = _episode_bootstrap_ratio_ci(np.array(ep_err), np.array(ep_acc), seed=88926 + int(round(gamma * 1000)))
        fin_ep_q = [x for x in ep_q if np.isfinite(x)]

        stat_row = {
            "mechanism": cfg_name,
            "mode": mode,
            "gamma": gamma,
            "n_independent_episodes": m_seq,
            "effective_q_mean": float(np.mean(fin_ep_q)) if fin_ep_q else float("inf"),
            "completion_rate": c_m,
            "completion_ep_ci95_low": c_lo,
            "completion_ep_ci95_high": c_hi,
            "coverage_rate": v_m,
            "coverage_ep_ci95_low": v_lo,
            "coverage_ep_ci95_high": v_hi,
            "early_scen0_4_coverage": float(np.mean(ep_early)),
            "late_scen15_19_coverage": float(np.mean(ep_late)),
            "joint_accepted_error": float(np.mean(ep_jerr)),
            "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
            "pooled_risk_ep_boot_low": pool_r_lo,
            "pooled_risk_ep_boot_high": pool_r_hi,
            "episode_mean_cond_risk": ep_r_mean,
            "episode_mean_risk_tci_low": ep_r_lo,
            "episode_mean_risk_tci_high": ep_r_hi,
        }
        ep_summary_rows.append(stat_row)
        aci_ep_stats[cfg_name] = stat_row

    pd.DataFrame(per_episode_raw_rows).to_csv(os.path.join(data_dir, "exp3e_aci_per_episode_raw.csv"), index=False)
    pd.DataFrame(ep_summary_rows).to_csv(os.path.join(data_dir, "exp3e_aci_episodes_summary.csv"), index=False)
    pd.DataFrame(step_log_rows).to_csv(os.path.join(data_dir, "exp3e_aci_step_logs_raw.csv"), index=False)

    src5_scores = [
        df_p0_raw[(df_p0_raw["method"] == "RA-LOC-Gated") & (df_p0_raw["cal_split"] == s_i)]["nonconformity_score"].values
        for s_i in range(5)
    ]
    tgt5_scores = [
        df_3d_raw_cal[(df_3d_raw_cal["method"] == "RA-LOC-Gated") & (df_3d_raw_cal["cal_split"] == s_i)]["nonconformity_score"].values
        for s_i in range(5)
    ]

    # ver1.9 M7 FIX: Evaluate offline mechanisms on BOTH:
    #   (A) Canonical 20 shifted scenarios x 5 splits (`ep_trajs[0]`, matching Exp 3D exactly), AND
    #   (B) The EXACT SAME 20 independent shifted episodes (`ep_trajs[0..19]`, 400 scenarios) used by Online ACI!
    same20_rows = []
    for off_lbl, off_type in [
        ("Fixed Default DTM-CP (Source N=80, Same 20-Ep)", "src_dtm"),
        ("Matched Target DTM-CP (Recal. N=60, Same 20-Ep)", "tgt_dtm"),
        ("Matched Target CRC (Strict Selective-Loss, Same 20-Ep)", "tgt_crc"),
    ]:
        ep_c_l, ep_v_l, ep_ea_l, ep_la_l, ep_j_l, ep_a_l, ep_e_l = [], [], [], [], [], [], []
        q_used_l = []
        for ep in range(m_seq):
            if off_type == "src_dtm":
                qs_ep_off = [exact_split_conformal_quantile(src20_scores[ep], 0.10)]
            elif off_type == "tgt_dtm":
                qs_ep_off = [exact_split_conformal_quantile(tgt5_scores[s_i], 0.10) for s_i in range(5)]
            else:
                qs_ep_off = list(crc_lambdas)
            q_used_l.extend(qs_ep_off)
            sc_c, sc_v, sc_j = [], [], []
            acc_ep, err_ep = 0, 0
            for t in range(20):
                bm, out = ep_trajs[ep][t]
                c_sp, v_sp, j_sp = [], [], []
                for q_u in qs_ep_off:
                    if off_type == "tgt_crc":
                        cp_v, cv_v, je_v, na_v, ne_v = _evaluate_strict_crc_outcomes(bm, out, q_u)
                    else:
                        ms = evaluate_fn("RA-LOC-Gated", bm, out, q_u, is_verified=True)
                        cp_v, cv_v, je_v, na_v, ne_v = ms.completion_rate, ms.coverage_rate, ms.joint_accepted_error_rate, ms.n_accepted, ms.n_accepted_error
                    c_sp.append(cp_v)
                    v_sp.append(cv_v)
                    j_sp.append(je_v)
                    acc_ep += na_v
                    err_ep += ne_v
                sc_c.append(float(np.mean(c_sp)))
                sc_v.append(float(np.mean(v_sp)))
                sc_j.append(float(np.mean(j_sp)))
            ep_c_l.append(float(np.mean(sc_c)))
            ep_v_l.append(float(np.mean(sc_v)))
            ep_ea_l.append(float(np.mean(sc_v[:5])))
            ep_la_l.append(float(np.mean(sc_v[15:])))
            ep_j_l.append(float(np.mean(sc_j)))
            ep_a_l.append(acc_ep)
            ep_e_l.append(err_ep)

        cm, clo, chi = _t_ci95(np.array(ep_c_l))
        vm, vlo, vhi = _t_ci95(np.array(ep_v_l))
        rlo, rhi = _episode_bootstrap_ratio_ci(np.array(ep_e_l), np.array(ep_a_l), seed=89926)
        same20_rows.append({
            "mechanism": off_lbl,
            "eval_stream": "20-Episode Stream (400 Scen)",
            "effective_q_mean": float(np.mean([x for x in q_used_l if np.isfinite(x)])),
            "completion_rate": cm,
            "completion_ci_low": clo,
            "completion_ci_high": chi,
            "coverage_rate": vm,
            "coverage_ci_low": vlo,
            "coverage_ci_high": vhi,
            "early_scen0_4_coverage": float(np.mean(ep_ea_l)),
            "late_scen15_19_coverage": float(np.mean(ep_la_l)),
            "joint_accepted_error": float(np.mean(ep_j_l)),
            "pooled_cond_risk": float(np.sum(ep_e_l) / np.sum(ep_a_l)),
            "risk_ci_low": rlo,
            "risk_ci_high": rhi,
        })
    pd.DataFrame(same20_rows).to_csv(os.path.join(data_dir, "exp3e_same20ep_comparison.csv"), index=False)

    main_rows = []
    for off_name in [
        "Fixed Default DTM-CP (Source N=80)",
        "Matched Target CRC (Strict Selective-Loss)",
        "Matched Target DTM-CP (Recalibrated N=60)",
    ]:
        comp_m = np.zeros((20, 5), dtype=float)
        cov_m = np.zeros((20, 5), dtype=float)
        jerr_m = np.zeros((20, 5), dtype=float)
        acc_m = np.zeros((20, 5), dtype=int)
        err_m = np.zeros((20, 5), dtype=int)
        q_vals = []
        for s_i in range(5):
            if off_name == "Fixed Default DTM-CP (Source N=80)":
                q_u = exact_split_conformal_quantile(src5_scores[s_i], 0.10)
            elif off_name == "Matched Target DTM-CP (Recalibrated N=60)":
                q_u = exact_split_conformal_quantile(tgt5_scores[s_i], 0.10)
            else:
                q_u = crc_lambdas[s_i]
            q_vals.append(q_u)
            for t in range(20):
                bm, out = ep_trajs[0][t]
                if off_name == "Matched Target CRC (Strict Selective-Loss)":
                    cp_v, cv_v, je_v, na_v, ne_v = _evaluate_strict_crc_outcomes(bm, out, q_u)
                else:
                    ms = evaluate_fn("RA-LOC-Gated", bm, out, q_u, is_verified=True)
                    cp_v, cv_v, je_v, na_v, ne_v = ms.completion_rate, ms.coverage_rate, ms.joint_accepted_error_rate, ms.n_accepted, ms.n_accepted_error
                comp_m[t, s_i] = cp_v
                cov_m[t, s_i] = cv_v
                jerr_m[t, s_i] = je_v
                acc_m[t, s_i] = na_v
                err_m[t, s_i] = ne_v

        c_lo, c_hi = crossed_mean_fn(comp_m, n_boot=10000)
        v_lo, v_hi = crossed_mean_fn(cov_m, n_boot=10000)
        r_lo, r_hi = crossed_ratio_fn(err_m, acc_m, n_boot=10000)
        tot_a, tot_e = int(acc_m.sum()), int(err_m.sum())
        main_rows.append({
            "mechanism": off_name,
            "ci_method": "20x5 Crossed-Boot",
            "effective_q_mean": float(np.mean(q_vals)),
            "completion_rate": float(comp_m.mean()),
            "completion_ci_low": c_lo,
            "completion_ci_high": c_hi,
            "coverage_rate": float(cov_m.mean()),
            "coverage_ci_low": v_lo,
            "coverage_ci_high": v_hi,
            "early_scen0_4_coverage": float(cov_m[:5, :].mean()),
            "late_scen15_19_coverage": float(cov_m[15:, :].mean()),
            "joint_accepted_error": float(jerr_m.mean()),
            "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
            "risk_ci_low": r_lo,
            "risk_ci_high": r_hi,
        })

    for aci_key in [
        "Online ACI (1 Audit/Scen, gamma=0.05)",
        "Online ACI (Node-Stream, gamma=0.02)",
    ]:
        st = aci_ep_stats[aci_key]
        main_rows.append({
            "mechanism": aci_key,
            "ci_method": "20-Episode Seq-t / Ep-Boot",
            "effective_q_mean": st["effective_q_mean"],
            "completion_rate": st["completion_rate"],
            "completion_ci_low": st["completion_ep_ci95_low"],
            "completion_ci_high": st["completion_ep_ci95_high"],
            "coverage_rate": st["coverage_rate"],
            "coverage_ci_low": st["coverage_ep_ci95_low"],
            "coverage_ci_high": st["coverage_ep_ci95_high"],
            "early_scen0_4_coverage": st["early_scen0_4_coverage"],
            "late_scen15_19_coverage": st["late_scen15_19_coverage"],
            "joint_accepted_error": st["joint_accepted_error"],
            "pooled_cond_risk": st["pooled_cond_risk"],
            "risk_ci_low": st["pooled_risk_ep_boot_low"],
            "risk_ci_high": st["pooled_risk_ep_boot_high"],
        })

    order_idx = [0, 3, 4, 1, 2]
    df_out = pd.DataFrame([main_rows[i] for i in order_idx])
    df_out.to_csv(os.path.join(data_dir, "exp3e_aci_crc_shift.csv"), index=False)
    print("--- [Exp 3E / M7] Shifted-Regime Sequence-Preserving ACI & Exact Strict CRC Summary ---")
    print(df_out[["mechanism", "ci_method", "effective_q_mean", "completion_rate", "coverage_rate", "early_scen0_4_coverage", "late_scen15_19_coverage", "joint_accepted_error", "pooled_cond_risk"]].to_string(index=False))
    return df_out


# ==============================================================================
# Exp 5B: Corrupted-Context Deterministic Fallback & Factorial Attribution
# ==============================================================================
def _cal_m6_worker(args):
    lbl, m_run, prof_kw, s_i, cal_seed = args
    prof = PlannerProfile(**prof_kw) if prof_kw else PlannerProfile()
    v, sc_arr = calibrate_policy_dtm_cp(
        m_run, np.random.default_rng(cal_seed),
        n_cal_scenarios=80, n_targets=80, alpha=0.10, planner_profile=prof,
    )
    return lbl, s_i, cal_seed, float(v.q_hat), sc_arr


def _sim_m6_worker(args):
    eta, t, sc_seed, lbl, m_run, prof_kw, run_seed = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed),
        n_targets=70, n_anchors=16, nlos_severity=0.65, context_richness=eta,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0,
    )
    prof = PlannerProfile(**prof_kw) if prof_kw else PlannerProfile()
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    bm, out, _ = run_method_on_scenario(m_run, sc, v, np.random.default_rng(run_seed), planner_profile=prof, return_node_logs=True)
    return (eta, t, lbl), bm, out


def run_exp5b_corrupted_context_attribution(
    data_dir: str,
    evaluate_fn,
    seed: int = 8026,
) -> pd.DataFrame:
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    variants = [
        ("Context-Heuristic-RA (Fixed 0.72a+0.28c)", "Context-Heuristic-RA", None, 3, False),
        ("CIR-Gated-CtxHeur-RA (Fixed 0.72a+0.28c)", "CIR-Gated-CtxHeur-RA", None, 4, False),
        ("ProbMix-CtxHeur-RA (0 USP Calls, 28% CIR Mix)", "ProbMix-CtxHeur-RA", None, 19, True),
        ("Robust-CtxHeur-RA (0 USP Calls, Corr/Res Fallback)", "Robust-CtxHeur-RA", None, 20, True),
        ("RA-LOC-Gated (USP Nominal-Only: hit=1.0, fault=0)", "RA-LOC-Gated", dict(semantic_accuracy=1.0, hallucination_rate=0.0, schema_error_rate=0.0), 21, True),
        ("RA-LOC-Gated (USP Random-Mix-Only: hit=0.88, fault=0)", "RA-LOC-Gated", dict(semantic_accuracy=0.88, hallucination_rate=0.0, schema_error_rate=0.0), 22, True),
        ("RA-LOC-Gated (USP Fault->Simplex-Only: hit=1.0, fault=0.19)", "RA-LOC-Gated", dict(semantic_accuracy=1.0, hallucination_rate=0.16, schema_error_rate=0.03), 23, True),
        ("RA-LOC-Gated (Default Full USP: hit=0.88, fault=0.19)", "RA-LOC-Gated", None, 8, False),
    ]

    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    q_map: Dict[str, List[float]] = {}
    cal_tasks = []
    for lbl, m_run, prof_kw, off, need_cal in variants:
        if not need_cal:
            q_map[lbl] = df_p0[df_p0["method"] == m_run].sort_values("cal_split")["q_hat_090"].values.tolist()
        else:
            q_map[lbl] = [0.0] * 5
            for s_i, cs in enumerate(cal_seeds):
                cal_tasks.append((lbl, m_run, prof_kw, s_i, cs + 400000 + off * 1000))

    print("\n[Exp 5B] Calibrating & Evaluating Deterministic Context-Fallback vs. USP Attribution...")
    cal_sp_rows, cal_sc_rows = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for lbl, s_i, cseed, qv, sc_arr in ex.map(_cal_m6_worker, cal_tasks):
            q_map[lbl][s_i] = qv
            cal_sp_rows.append({"variant": lbl, "cal_split": s_i, "cal_seed": cseed, "q_hat_090": qv, "n_cal": len(sc_arr)})
            for idx_s, sv in enumerate(sc_arr):
                cal_sc_rows.append({"variant": lbl, "cal_split": s_i, "cal_seed": cseed, "cal_scenario_idx": idx_s, "nonconformity_score": float(sv)})
    pd.DataFrame(cal_sp_rows).to_csv(os.path.join(data_dir, "exp5b_cal_splits.csv"), index=False)
    pd.DataFrame(cal_sc_rows).to_csv(os.path.join(data_dir, "exp5b_cal_scores_raw.csv"), index=False)

    sim_tasks = [
        (eta, t, seed + 3000 + t, lbl, m_run, prof_kw, seed + 4000 + t * 29 + off)
        for eta in [0.85, 0.40, 0.00]
        for t in range(15)
        for lbl, m_run, prof_kw, off, _ in variants
    ]
    res_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for key, bm, out in ex.map(_sim_m6_worker, sim_tasks):
            res_map[key] = (bm, out)

    rows, raw_rows = [], []
    for eta in [0.85, 0.40, 0.00]:
        for lbl, m_run, _, _, _ in variants:
            qs = q_map[lbl]
            comp_m = np.zeros((15, 5), dtype=float)
            cov_m = np.zeros((15, 5), dtype=float)
            tot_a, tot_e = 0, 0
            lat_l, call_l, se_l = [], [], []
            for t in range(15):
                bm, out = res_map[(eta, t, lbl)]
                lat_l.append(bm.mean_latency_ms)
                call_l.append(bm.avg_planner_calls)
                se_l.append(bm.total_sensor_energy_mj)
                for s_i, qv in enumerate(qs):
                    ms = evaluate_fn(m_run, bm, out, qv, is_verified=True)
                    comp_m[t, s_i] = ms.completion_rate
                    cov_m[t, s_i] = ms.coverage_rate
                    tot_a += ms.n_accepted
                    tot_e += ms.n_accepted_error
                    raw_rows.append({
                        "eta_ctx": eta, "variant": lbl, "trial": t, "cal_split": s_i,
                        "completion_rate": ms.completion_rate, "coverage_rate": ms.coverage_rate,
                        "n_accepted": ms.n_accepted, "n_accepted_error": ms.n_accepted_error,
                    })
            rows.append({
                "eta_ctx": eta,
                "variant": lbl,
                "q_hat_mean": float(np.mean(qs)),
                "completion_rate": float(comp_m.mean()),
                "completion_cal_sd": float(comp_m.mean(axis=0).std(ddof=1)),
                "completion_scen_sd": float(comp_m.mean(axis=1).std(ddof=1)),
                "coverage_rate": float(cov_m.mean()),
                "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
                "avg_planner_calls": float(np.mean(call_l)),
                "mean_latency_ms": float(np.mean(lat_l)),
                "sensor_energy_mj": float(np.mean(se_l)),
            })

    pd.DataFrame(raw_rows).to_csv(os.path.join(data_dir, "exp5b_corrupted_context_raw.csv"), index=False)
    df_5b = pd.DataFrame(rows)
    df_5b.to_csv(os.path.join(data_dir, "exp5b_corrupted_context_attribution.csv"), index=False)
    return df_5b


# ==============================================================================
# M5 & M7: Exp 6A Scale, Density, Contention, Random-Order Matched Cal & Clustered CIs
# ==============================================================================
def _exp6a_cal_worker(args):
    cfg_tag, m_run, sc_kw, s_i, cal_seed, random_order = args
    cal_rng = np.random.default_rng(cal_seed)
    v_dummy = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    scores_ext = []
    for _ in range(80):
        sc = generate_scenario(cal_rng, **sc_kw)
        rr = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
        order = cal_rng.permutation(sc_kw["n_targets"]) if random_order else None
        _, out, _ = run_method_on_scenario(m_run, sc, v_dummy, rr, node_order=order, return_node_logs=True)
        o = out[int(cal_rng.integers(0, sc_kw["n_targets"]))]
        scores_ext.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
    arr_ext = np.array(scores_ext, dtype=float)
    q_ext = exact_split_conformal_quantile(arr_ext, 0.10)
    q_fin = conditional_finite_conformal_quantile(arr_ext, 0.10)
    return cfg_tag, m_run, random_order, s_i, cal_seed, q_ext, q_fin, arr_ext


def _exp6a_sim_worker(args):
    cfg_tag, m_run, t, sc_seed, sc_kw, run_seed, perm_seed = args
    sc = generate_scenario(np.random.default_rng(sc_seed), **sc_kw)
    order = np.random.default_rng(perm_seed).permutation(sc_kw["n_targets"]) if perm_seed is not None else None
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    bm, out, rlogs = run_method_on_scenario(
        m_run, sc, v, np.random.default_rng(run_seed),
        node_order=order, return_node_logs=True, return_round_logs=True,
    )
    rej_counts = {
        "ANCHOR_ENERGY_VIOLATION": 0,
        "COOP_NEIGHBOR_ENERGY_VIOLATION": 0,
        "NODE_ENERGY_VIOLATION": 0,
        "DEADLINE_VIOLATION": 0,
        "DEGENERATE_GEOMETRY": 0,
        "TOTAL_ROUNDS": len(rlogs),
    }
    for rl in rlogs:
        if rl.shield_reason in rej_counts:
            rej_counts[rl.shield_reason] += 1
    return (cfg_tag, m_run, t, perm_seed), bm, out, rej_counts, order


def run_exp6a_scale_density_contention(
    data_dir: str,
    evaluate_fn,
) -> pd.DataFrame:
    """
    ver1.9 M5 & M7 FIX:
      - Adds TRUE `Random-Order Matched-Recalibrated` (where every calibration scenario draws an
        i.i.d. random permutation) alongside `Canon-Cal -> Random-Order Transfer`!
      - Distinguishes `Single-Node Guard + Ext. DTM-CP` vs `Single-Node Guard + Cond-Finite-CP (D-Abstain)`
        under contention!
      - Computes scenario-clustered 95% t-CI across the `12` independent scenarios for the early-vs-late
        completion gap (averaging the 3 permutations within each scenario first!).
      - Exports full `exp6a_cal_splits.csv` and `exp6a_cal_scores_raw.csv`!
    """
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    df_p0 = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    q_src_gated = df_p0[df_p0["method"] == "RA-LOC-Gated"].sort_values("cal_split")["q_hat_090"].values.tolist()

    regimes = [
        ("Scale N=40, M=16", dict(n_targets=40, n_anchors=16, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0)),
        ("Default N=80, M=16", dict(n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0)),
        ("Scale N=160, M=16 (Scaled B_anc=280)", dict(n_targets=160, n_anchors=16, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, anchor_budget_mj=280.0, deadline_ms=480.0)),
        ("Sparse Anchors N=80, M=9 (B_anc=220)", dict(n_targets=80, n_anchors=9, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, anchor_budget_mj=220.0, deadline_ms=480.0)),
        ("Dense Anchors N=80, M=25", dict(n_targets=80, n_anchors=25, nlos_severity=0.65, context_richness=0.85, node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0)),
        ("High Shared Contention (N=80, B_anc=42, B_node=8.5)", dict(n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85, node_budget_mj=8.5, anchor_budget_mj=42.0, deadline_ms=480.0)),
    ]

    print("\n[Exp 6A / M5 & M7] Running Scale, Density, Contention & True Random-Order Matched Calibration...")
    cal_tasks = []
    for idx_r, (r_tag, sc_kw) in enumerate(regimes):
        if r_tag == "Default N=80, M=16":
            continue
        for s_i, cs in enumerate(cal_seeds):
            cal_tasks.append((r_tag, "RA-LOC-Gated", sc_kw, s_i, cs + 510000 + idx_r * 1000, False))
            if "Contention" in r_tag:
                cal_tasks.append((r_tag, "RA-LOC-Gated", sc_kw, s_i, cs + 515000 + idx_r * 1000, True))
                cal_tasks.append((r_tag, "Naive-RTA-CP", sc_kw, s_i, cs + 520000 + idx_r * 1000, False))

    q_ext_matched: Dict[Tuple[str, str, bool], List[float]] = {
        ("Default N=80, M=16", "RA-LOC-Gated", False): q_src_gated,
    }
    q_fin_matched: Dict[Tuple[str, str, bool], List[float]] = {}
    for r_tag, _ in regimes:
        if r_tag != "Default N=80, M=16":
            q_ext_matched[(r_tag, "RA-LOC-Gated", False)] = [0.0] * 5
            if "Contention" in r_tag:
                q_ext_matched[(r_tag, "RA-LOC-Gated", True)] = [0.0] * 5
                q_ext_matched[(r_tag, "Naive-RTA-CP", False)] = [0.0] * 5
                q_fin_matched[(r_tag, "Naive-RTA-CP", False)] = [0.0] * 5

    cal_sp_rows, cal_sc_rows = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for r_tag, m_r, rnd_ord, s_i, cseed, q_ext, q_fin, arr_ext in ex.map(_exp6a_cal_worker, cal_tasks):
            q_ext_matched[(r_tag, m_r, rnd_ord)][s_i] = float(q_ext)
            if (r_tag, m_r, rnd_ord) in q_fin_matched:
                q_fin_matched[(r_tag, m_r, rnd_ord)][s_i] = float(q_fin)
            m_arch = f"{m_r}{'-RandOrder' if rnd_ord else ''}"
            cal_sp_rows.append({
                "regime": r_tag, "method": m_arch, "cal_split": s_i, "cal_seed": cseed,
                "q_hat_ext_090": float(q_ext), "q_hat_cond_finite_090": float(q_fin),
                "n_cal_finite": int(np.sum(np.isfinite(arr_ext))),
            })
            for idx_s, sv in enumerate(arr_ext):
                cal_sc_rows.append({
                    "regime": r_tag, "method": m_arch, "cal_split": s_i, "cal_seed": cseed,
                    "cal_scenario_idx": idx_s, "nonconformity_score": float(sv),
                })

    pd.DataFrame(cal_sp_rows).to_csv(os.path.join(data_dir, "exp6a_cal_splits.csv"), index=False)
    pd.DataFrame(cal_sc_rows).to_csv(os.path.join(data_dir, "exp6a_cal_scores_raw.csv"), index=False)

    sim_tasks = []
    for idx_r, (r_tag, sc_kw) in enumerate(regimes):
        for t in range(12):
            sc_s = 610000 + idx_r * 100 + t
            rn_s = 620000 + idx_r * 100 + t
            sim_tasks.append((r_tag, "RA-LOC-Gated", t, sc_s, sc_kw, rn_s + 8, None))
            if "Contention" in r_tag:
                sim_tasks.append((r_tag, "Unverified-USP-3R-DualStop", t, sc_s, sc_kw, rn_s + 6, None))
                sim_tasks.append((r_tag, "Naive-RTA-CP", t, sc_s, sc_kw, rn_s + 6, None))
                for p_i in range(3):
                    sim_tasks.append((r_tag, "RA-LOC-Gated", t, sc_s, sc_kw, rn_s + 8, 690000 + t * 10 + p_i))

    sim_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for key, bm, out, rejs, order in ex.map(_exp6a_sim_worker, sim_tasks):
            sim_map[key] = (bm, out, rejs, order)

    rows, raw_rows = [], []
    for r_tag, sc_kw in regimes:
        eval_entries = [
            (r_tag, "RA-LOC-Gated", "Matched-Recalibrated", q_ext_matched[(r_tag, "RA-LOC-Gated", False)], "dtm_cp", False),
        ]
        if r_tag != "Default N=80, M=16":
            eval_entries.insert(0, (r_tag, "RA-LOC-Gated", "Fixed-Source-Transfer", q_src_gated, "dtm_cp", False))
        if "Contention" in r_tag:
            eval_entries.extend([
                (r_tag, "RA-LOC-Gated (Random Order)", "Canon-Order-Transfer", q_ext_matched[(r_tag, "RA-LOC-Gated", False)], "dtm_cp", True),
                (r_tag, "RA-LOC-Gated (Random Order)", "Random-Order-Matched", q_ext_matched[(r_tag, "RA-LOC-Gated", True)], "dtm_cp", True),
                (r_tag, "Single-Node Guard + Ext. DTM-CP", "Matched-Recalibrated", q_ext_matched[(r_tag, "Naive-RTA-CP", False)], "dtm_cp", False),
                (r_tag, "Single-Node Guard + Cond-Finite-CP (D-Abstain)", "Matched-Recalibrated", q_fin_matched[(r_tag, "Naive-RTA-CP", False)], "cond_finite_domain_abstain", False),
                (r_tag, "Unverified-USP-3R-DualStop", "Unverified", [np.nan] * 5, "unverified", False),
            ])

        for reg_lbl, m_disp, cal_mode, qs, sem, use_perm in eval_entries:
            is_ver = sem != "unverified"
            m_key = "RA-LOC-Gated" if "RA-LOC-Gated" in m_disp else ("Naive-RTA-CP" if "Single-Node Guard" in m_disp else m_disp)
            comp_l, cov_l, ent_v_l, node_v_l, dl_v_l, jain_e_l = [], [], [], [], [], []
            scen_gap_clusters = []
            anc_rej_tot, coop_rej_tot, node_rej_tot, rnd_tot = 0, 0, 0, 0
            tot_acc, tot_err, tot_nodes_eval = 0, 0, 0

            for t in range(12):
                perm_keys = [690000 + t * 10 + p_i for p_i in range(3)] if use_perm else [None]
                t_gaps = []
                for pk in perm_keys:
                    bm, out, rejs, order = sim_map[(r_tag, m_key, t, pk)]
                    ent_v_l.append(bm.entity_budget_viol_rate)
                    node_v_l.append(bm.node_budget_viol_rate)
                    dl_v_l.append(bm.deadline_violation_rate)
                    jain_e_l.append(_jains_fairness(np.array([o.total_node_energy_mj for o in out])))
                    anc_rej_tot += rejs["ANCHOR_ENERGY_VIOLATION"]
                    coop_rej_tot += rejs["COOP_NEIGHBOR_ENERGY_VIOLATION"]
                    node_rej_tot += rejs["NODE_ENERGY_VIOLATION"]
                    rnd_tot += max(1, rejs["TOTAL_ROUNDS"])

                    sched_seq = list(range(len(out))) if order is None else list(order)
                    half_n = len(sched_seq) // 2

                    for s_i, qv in enumerate(qs):
                        ev = evaluate_conformal_semantics(out, float(qv), semantics=sem, target_radius_m=2.6, max_res=1.65)
                        comp_l.append(ev["completion_rate"])
                        cov_l.append(ev["coverage_rate"])
                        tot_acc += ev["n_accepted"]
                        tot_err += ev["n_accepted_error"]
                        tot_nodes_eval += len(out)

                        rel_flags = [
                            (
                                (o.has_estimate if not is_ver else (o.has_estimate and np.isfinite(qv) and qv * o.uncertainty_scale_m <= 2.6 and o.residual_score_m <= 1.65))
                                and (o.error_m <= 2.6) and (not o.node_budget_violated)
                                and (not o.anchor_budget_violated_on_node) and (not o.deadline_violated)
                            )
                            for o in out
                        ]
                        early_c = float(np.mean([rel_flags[idx] for idx in sched_seq[:half_n]]))
                        late_c = float(np.mean([rel_flags[idx] for idx in sched_seq[half_n:]]))
                        t_gaps.append(early_c - late_c)
                        raw_rows.append({
                            "regime": reg_lbl, "method": m_disp, "cal_mode": cal_mode,
                            "trial": t, "perm_seed": -1 if pk is None else pk, "cal_split": s_i,
                            "completion_rate": ev["completion_rate"], "coverage_rate": ev["coverage_rate"],
                            "early_minus_late_gap": early_c - late_c,
                            "entity_budget_viol_rate": bm.entity_budget_viol_rate,
                        })
                scen_gap_clusters.append(float(np.mean(t_gaps)))

            gap_mean, gap_lo, gap_hi = _t_ci95(np.array(scen_gap_clusters))
            fin_qs = [x for x in qs if np.isfinite(x)]
            acc_rate_val = float(tot_acc / tot_nodes_eval) if tot_nodes_eval > 0 else float("nan")
            comp_rate_val = float(np.mean(comp_l))
            rows.append({
                "regime": reg_lbl,
                "method": m_disp,
                "cal_mode": cal_mode,
                "q_hat_mean": float(np.mean(fin_qs)) if (is_ver and fin_qs) else (float("inf") if is_ver else float("nan")),
                "completion_rate": comp_rate_val,
                "acceptance_rate": acc_rate_val,
                "abstention_rate": float(1.0 - acc_rate_val) if np.isfinite(acc_rate_val) else float("nan"),
                "non_completion_rate": float(1.0 - comp_rate_val),
                "coverage_rate": float(np.mean(cov_l)) if is_ver else float("nan"),
                "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
                "entity_budget_viol_rate": float(np.mean(ent_v_l)),
                "node_budget_viol_rate": float(np.mean(node_v_l)),
                "deadline_violation_rate": float(np.mean(dl_v_l)),
                "jains_energy_fairness": float(np.mean(jain_e_l)),
                "early_minus_late_comp_gap": gap_mean,
                "early_gap_scen_ci95_low": gap_lo,
                "early_gap_scen_ci95_high": gap_hi,
                "anchor_shield_rej_rate": float(anc_rej_tot / max(1, rnd_tot)),
                "coop_shield_rej_rate": float(coop_rej_tot / max(1, rnd_tot)),
                "node_shield_rej_rate": float(node_rej_tot / max(1, rnd_tot)),
            })

    pd.DataFrame(raw_rows).to_csv(os.path.join(data_dir, "exp6a_contention_raw.csv"), index=False)
    df_6a = pd.DataFrame(rows)
    df_6a.to_csv(os.path.join(data_dir, "exp6a_scale_density_contention.csv"), index=False)
    print("--- [Exp 6A / M5 & M7] Scale, Density & Shared-Ledger Contention Summary ---")
    print(df_6a[["regime", "method", "cal_mode", "completion_rate", "coverage_rate", "entity_budget_viol_rate", "jains_energy_fairness", "early_minus_late_comp_gap"]].to_string(index=False))
    return df_6a


# ==============================================================================
# M7 & Section 6.5: Exp 6B Cost, ARQ, Tail, R_req, Scale/FIM & Timing Perturbations
# ==============================================================================
def _exp6b_worker(args):
    p_name, mode_tag, s_i, cal_seed, e_scale, t_scale, ctrl_t_scale, arq_p, res_mult, prof_kw, v_kw, coop_r, coop_s, r_req, b_nom_mj = args
    mods = make_scaled_modalities(e_scale=e_scale, t_scale=t_scale)
    prof = PlannerProfile(**prof_kw) if prof_kw else PlannerProfile()
    with override_modalities(mods), override_control_timing(ctrl_t_scale):
        cal_rng = np.random.default_rng(cal_seed)
        v_cal = RuntimeVerifier(alpha=0.10, target_radius_m=r_req, **v_kw)
        scores = []
        for _ in range(80):
            sc = generate_scenario(
                cal_rng, n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
                node_budget_mj=b_nom_mj,
            )
            rr = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
            _, out_c, _ = run_method_on_scenario(
                "RA-LOC-Gated", sc, v_cal, rr, planner_profile=prof,
                coop_res_m=coop_r, coop_scale_m=coop_s,
                arq_retry_prob=arq_p, cost_reserve_mult=res_mult, return_node_logs=True,
            )
            o = out_c[int(cal_rng.integers(0, 80))]
            scores.append((o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
        arr_scores = np.array(scores, dtype=float)
        q_h = exact_split_conformal_quantile(arr_scores, 0.10)

        v_eval = RuntimeVerifier(alpha=0.10, target_radius_m=r_req, **v_kw)
        v_eval.q_hat = q_h
        trial_records = []
        for t in range(20):
            sc = generate_scenario(
                np.random.default_rng(2026 + 1000 + t), n_targets=80, n_anchors=16,
                nlos_severity=0.65, context_richness=0.85, node_budget_mj=b_nom_mj,
            )
            bm, _ = run_method_on_scenario(
                "RA-LOC-Gated", sc, v_eval, np.random.default_rng(2026 + 5000 + t * 43 + 8),
                planner_profile=prof, coop_res_m=coop_r, coop_scale_m=coop_s,
                arq_retry_prob=arq_p, cost_reserve_mult=res_mult, return_node_logs=False,
            )[:2]
            trial_records.append({
                "perturbation": p_name, "category": mode_tag, "trial": t, "cal_split": s_i,
                "q_hat": float(q_h), "completion_rate": bm.completion_rate, "coverage_rate": bm.coverage_rate,
                "n_accepted": bm.n_accepted, "n_accepted_error": bm.n_accepted_error,
                "entity_budget_viol_rate": bm.entity_budget_viol_rate,
                "deadline_violation_rate": bm.deadline_violation_rate,
                "mean_latency_ms": bm.mean_latency_ms,
                "sensor_energy_mj": bm.total_sensor_energy_mj,
            })
    return p_name, mode_tag, s_i, cal_seed, q_h, arr_scores, trial_records


def run_exp6b_cost_and_constant_perturbations(data_dir: str) -> pd.DataFrame:
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    specs = [
        ("Nominal Baseline (R_req=2.6m)", "Nominal", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
        ("Link Energy -25% (e_scale=0.75)", "Cost-Perturb", 0.75, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
        ("Link Energy +25% (e_scale=1.25)", "Cost-Perturb", 1.25, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
        ("Node Energy Allowance -20% (B_nom=9.2mJ)", "Budget-Sweep", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 9.2),
        ("Node Energy Allowance +20% (B_nom=13.8mJ)", "Budget-Sweep", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 13.8),
        ("Stochastic ARQ p=0.20 (Unreserved Nominal Shield)", "ARQ-Stress", 1.0, 1.0, 1.0, 0.20, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
        ("Stochastic ARQ p=0.20 (Worst-Case 2x MAC-Bounded Shield)", "ARQ-Stress", 1.0, 1.0, 1.0, 0.20, 2.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
        ("Heavy-Tailed LogNormal USP Latency (sigma=0.60)", "Latency-Tail", 1.0, 1.0, 1.0, 0.0, 1.0, dict(latency_dist="lognormal", latency_lognorm_sigma=0.60), {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
        ("Tighter Accuracy Tolerance (R_req=2.0m)", "Radius-Sweep", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.0, 11.5),
        ("Relaxed Accuracy Tolerance (R_req=3.2m)", "Radius-Sweep", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 3.2, 11.5),
        ("Scale/FIM/Coop Constants -20% Perturb", "Const-Perturb", 1.0, 1.0, 1.0, 0.0, 1.0, None, dict(residual_kappa=1.48, min_fim_eigval=0.032, fim_trace_cap=80.0, uncertainty_floor_sq=0.032), 0.76, 0.80, 2.6, 11.5),
        ("Scale/FIM/Coop Constants +20% Perturb", "Const-Perturb", 1.0, 1.0, 1.0, 0.0, 1.0, None, dict(residual_kappa=2.22, min_fim_eigval=0.048, fim_trace_cap=120.0, uncertainty_floor_sq=0.048), 1.14, 1.20, 2.6, 11.5),
        ("Control & Solver CPU Timing +25% Perturb", "Timing-Perturb", 1.0, 1.0, 1.25, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 11.5),
    ]

    print("\n[Exp 6B / M7 & 6.5] Running Cost, ARQ, Tail, R_req, Scale/FIM & Control-Timing Perturbations...")
    tasks = []
    for idx_p, sp in enumerate(specs):
        p_name, mode_tag, e_sc, t_sc, ctrl_t_sc, arq_p, res_m, prof_kw, v_kw, cr, cs, r_req = sp
        for s_i, cseed in enumerate(cal_seeds):
            tasks.append((p_name, mode_tag, s_i, cseed + 710000 + idx_p * 1000, e_sc, t_sc, ctrl_t_sc, arq_p, res_m, prof_kw, v_kw, cr, cs, r_req))

    by_p: Dict[str, List[Any]] = {sp[0]: [] for sp in specs}
    cal_sp_rows, cal_sc_rows, trial_raw_rows = [], [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for res in ex.map(_exp6b_worker, tasks):
            p_name, mode_tag, s_i, cseed, q_h, arr_sc, tr_recs = res
            by_p[p_name].append(res)
            cal_sp_rows.append({"perturbation": p_name, "cal_split": s_i, "cal_seed": cseed, "q_hat_090": float(q_h)})
            for idx_s, sv in enumerate(arr_sc):
                cal_sc_rows.append({"perturbation": p_name, "cal_split": s_i, "cal_seed": cseed, "cal_scenario_idx": idx_s, "nonconformity_score": float(sv)})
            trial_raw_rows.extend(tr_recs)

    pd.DataFrame(cal_sp_rows).to_csv(os.path.join(data_dir, "exp6b_cal_splits.csv"), index=False)
    pd.DataFrame(cal_sc_rows).to_csv(os.path.join(data_dir, "exp6b_cal_scores_raw.csv"), index=False)
    pd.DataFrame(trial_raw_rows).to_csv(os.path.join(data_dir, "exp6b_trials_raw.csv"), index=False)

    rows = []
    for sp in specs:
        p_name, mode_tag = sp[0], sp[1]
        items = sorted(by_p[p_name], key=lambda x: x[2])
        qs = [x[4] for x in items]
        all_tr = [r for it in items for r in it[6]]
        tot_a = sum(r["n_accepted"] for r in all_tr)
        tot_e = sum(r["n_accepted_error"] for r in all_tr)
        rows.append({
            "perturbation": p_name,
            "category": mode_tag,
            "r_req_m": sp[-1],
            "q_hat_mean": float(np.mean(qs)),
            "q_hat_std": float(np.std(qs, ddof=1)),
            "completion_rate": float(np.mean([r["completion_rate"] for r in all_tr])),
            "coverage_rate": float(np.mean([r["coverage_rate"] for r in all_tr])),
            "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
            "entity_budget_viol_rate": float(np.mean([r["entity_budget_viol_rate"] for r in all_tr])),
            "deadline_violation_rate": float(np.mean([r["deadline_violation_rate"] for r in all_tr])),
            "mean_latency_ms": float(np.mean([r["mean_latency_ms"] for r in all_tr])),
            "sensor_energy_mj": float(np.mean([r["sensor_energy_mj"] for r in all_tr])),
        })

    df_6b = pd.DataFrame(rows)
    df_6b.to_csv(os.path.join(data_dir, "exp6b_cost_and_constant_perturbations.csv"), index=False)
    return df_6b


# ==============================================================================
# M2: Exp 6C Second Synthetic UWB-Inspired Ranging-Level Proxy Benchmark
# ==============================================================================
def _uwb_proxy_cal_worker(args):
    m_run, s_i, cal_seed = args
    with override_modalities(UWB_RANGING_PROXY_MODALITIES):
        cal_rng = np.random.default_rng(cal_seed)
        v_dummy = RuntimeVerifier(alpha=0.10, target_radius_m=1.50, max_residual_score_m=1.20)
        scores_ext = []
        for _ in range(80):
            sc = generate_uwb_ranging_proxy_scenario(cal_rng)
            rr = np.random.default_rng(int(cal_rng.integers(0, 2**31 - 1)))
            _, out, _ = run_method_on_scenario(
                m_run, sc, v_dummy, rr,
                stop_res_m=0.55, stop_scale_m=0.55, coop_res_m=0.65, coop_scale_m=0.65,
                return_node_logs=True,
            )
            o = out[int(cal_rng.integers(0, 80))]
            scores_ext.append(float(o.error_m / max(o.uncertainty_scale_m, 1e-4)) if o.has_estimate else float("inf"))
        arr_ext = np.array(scores_ext, dtype=float)
        q_ext = exact_split_conformal_quantile(arr_ext, 0.10)
        q_fin = conditional_finite_conformal_quantile(arr_ext, 0.10)
    return m_run, s_i, cal_seed, q_ext, q_fin, arr_ext


def _uwb_proxy_sim_worker(args):
    t, sc_seed, m_run, run_seed = args
    with override_modalities(UWB_RANGING_PROXY_MODALITIES):
        sc = generate_uwb_ranging_proxy_scenario(np.random.default_rng(sc_seed))
        v = RuntimeVerifier(alpha=0.10, target_radius_m=1.50, max_residual_score_m=1.20)
        bm, out, _ = run_method_on_scenario(
            m_run, sc, v, np.random.default_rng(run_seed),
            stop_res_m=0.55, stop_scale_m=0.55, coop_res_m=0.65, coop_scale_m=0.65,
            return_node_logs=True,
        )
    return (t, m_run), bm, out


def run_exp6c_uwb_ranging_proxy_benchmark(
    data_dir: str,
    evaluate_fn,
    crossed_mean_fn,
    crossed_ratio_fn,
    save_cal_fn,
) -> pd.DataFrame:
    """
    ver1.9 M2 FIX: Evaluates the UWB-Inspired Ranging-Level Proxy Benchmark (`R_req = 1.50 m`,
    `B_node = 2.55 mJ`, `B_anc = 28.0 mJ`, `D_i = 280 ms`, stop `(0.55, 0.55) m`, coop `(0.65, 0.65) m`,
    residual gate `1.20 m`, `sigma_prior = 9.0 m`) with symmetric peer cooperative NLOS physics
    and genuine 3-generation CEM!
    """
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    cal_methods = [
        ("Naive-RTA-CP", 810000),
        ("CIR-Gated-CtxHeur-RA", 820000),
        ("Robust-CtxHeur-RA", 830000),
        ("RA-LOC-Gated", 840000),
        ("RA-LOC-Gated-CEM", 850000),
    ]
    cal_tasks = [(m_r, s_i, cs + off) for m_r, off in cal_methods for s_i, cs in enumerate(cal_seeds)]

    print("\n[Exp 6C / M2] Calibrating & Evaluating UWB-Inspired Ranging-Level Proxy Benchmark...")
    q_ext_dw: Dict[str, List[float]] = {m_r: [0.0] * 5 for m_r, _ in cal_methods}
    q_fin_dw: Dict[str, List[float]] = {m_r: [0.0] * 5 for m_r, _ in cal_methods}
    sp_rows, sc_rows = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for m_r, s_i, cseed, q_ext, q_fin, arr_ext in ex.map(_uwb_proxy_cal_worker, cal_tasks):
            q_ext_dw[m_r][s_i] = float(q_ext)
            q_fin_dw[m_r][s_i] = float(q_fin)
            sp_rows.append({
                "method": m_r, "cal_split": s_i, "cal_seed": cseed,
                "q_hat_ext_090": float(q_ext), "q_hat_cond_finite_090": float(q_fin),
                "n_cal_finite": int(np.sum(np.isfinite(arr_ext))),
            })
            for idx_s, sv in enumerate(arr_ext):
                sc_rows.append({
                    "method": m_r, "cal_split": s_i, "cal_seed": cseed,
                    "cal_scenario_idx": idx_s, "nonconformity_score": float(sv),
                })

    pd.DataFrame(sp_rows).to_csv(os.path.join(data_dir, "exp6c_uwb_proxy_cal_splits.csv"), index=False)
    pd.DataFrame(sc_rows).to_csv(os.path.join(data_dir, "exp6c_uwb_proxy_cal_scores_raw.csv"), index=False)

    sim_methods = [
        ("Static-WLS", 1),
        ("Unverified-USP-3R-DualStop", 6),
        ("Naive-RTA-CP", 6),
        ("CIR-Gated-CtxHeur-RA", 4),
        ("Robust-CtxHeur-RA", 20),
        ("RA-LOC-Gated", 8),
        ("RA-LOC-Gated-CEM", 16),
    ]
    sim_tasks = [
        (t, 880000 + t, m_r, 890000 + t * 43 + off)
        for t in range(20)
        for m_r, off in sim_methods
    ]

    traj_dw = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for key, bm, out in ex.map(_uwb_proxy_sim_worker, sim_tasks):
            traj_dw[key] = (bm, out)

    eval_list = [
        ("Static-WLS", "Static-WLS", "unverified", [np.nan] * 5),
        ("Unverified-USP-3R", "Unverified-USP-3R-DualStop", "unverified", [np.nan] * 5),
        ("Single-Node Guard + Empty-Abort CP", "Naive-RTA-CP", "empty_abort", q_fin_dw["Naive-RTA-CP"]),
        ("Single-Node Guard + Cond-Finite-CP (D-Abstain)", "Naive-RTA-CP", "cond_finite_domain_abstain", q_fin_dw["Naive-RTA-CP"]),
        ("CIR-Gated-CtxHeur-RA", "CIR-Gated-CtxHeur-RA", "dtm_cp", q_ext_dw["CIR-Gated-CtxHeur-RA"]),
        ("Robust-CtxHeur-RA", "Robust-CtxHeur-RA", "dtm_cp", q_ext_dw["Robust-CtxHeur-RA"]),
        ("RA-LOC-Gated (USP)", "RA-LOC-Gated", "dtm_cp", q_ext_dw["RA-LOC-Gated"]),
        ("RA-LOC-Gated (CEM)", "RA-LOC-Gated-CEM", "dtm_cp", q_ext_dw["RA-LOC-Gated-CEM"]),
    ]

    raw_rows, sum_rows = [], []
    for lbl, m_r, sem, qs in eval_list:
        is_ver = sem != "unverified"
        comp_m = np.zeros((20, 5), dtype=float)
        cov_m = np.zeros((20, 5), dtype=float)
        jerr_m = np.zeros((20, 5), dtype=float)
        acc_m = np.zeros((20, 5), dtype=int)
        err_m = np.zeros((20, 5), dtype=int)
        ent_v, dl_v, se_l, lat_l, p95_l, call_l, no_est_l = [], [], [], [], [], [], []
        for t in range(20):
            bm, out = traj_dw[(t, m_r)]
            ent_v.append(bm.entity_budget_viol_rate)
            dl_v.append(bm.deadline_violation_rate)
            se_l.append(bm.total_sensor_energy_mj)
            lat_l.append(bm.mean_latency_ms)
            call_l.append(bm.avg_planner_calls)
            no_est_l.append(float(np.mean([not o.has_estimate for o in out])))
            for s_i, qv in enumerate(qs):
                ev = evaluate_conformal_semantics(out, float(qv), semantics=sem, target_radius_m=1.50, max_res=1.20)
                comp_m[t, s_i] = ev["completion_rate"]
                cov_m[t, s_i] = ev["coverage_rate"]
                jerr_m[t, s_i] = ev["joint_accepted_error"]
                acc_m[t, s_i] = ev["n_accepted"]
                err_m[t, s_i] = ev["n_accepted_error"]
                if np.isfinite(ev["p95_accepted_m"]):
                    p95_l.append(ev["p95_accepted_m"])
                raw_rows.append({
                    "method": lbl, "conformal_semantics": sem, "trial": t, "cal_split": s_i, "q_hat": float(qv),
                    "completion_rate": ev["completion_rate"], "coverage_rate": ev["coverage_rate"],
                    "n_accepted": ev["n_accepted"], "n_accepted_error": ev["n_accepted_error"],
                    "entity_budget_viol_rate": bm.entity_budget_viol_rate,
                    "deadline_violation_rate": bm.deadline_violation_rate,
                })

        c_lo, c_hi = crossed_mean_fn(comp_m)
        v_lo, v_hi = crossed_mean_fn(cov_m) if is_ver else (float("nan"), float("nan"))
        tot_a, tot_e = int(acc_m.sum()), int(err_m.sum())
        r_lo, r_hi = crossed_ratio_fn(err_m, acc_m) if tot_a > 0 else (float("nan"), float("nan"))
        fin_qs = [x for x in qs if np.isfinite(x)]
        sum_rows.append({
            "method": lbl,
            "conformal_semantics": sem,
            "q_hat_mean": float(np.mean(fin_qs)) if (is_ver and fin_qs) else float("nan"),
            "completion_rate": float(comp_m.mean()),
            "completion_boot2_low": c_lo,
            "completion_boot2_high": c_hi,
            "coverage_rate": float(cov_m.mean()) if is_ver else float("nan"),
            "coverage_boot2_low": v_lo,
            "coverage_boot2_high": v_hi,
            "joint_accepted_error": float(jerr_m.mean()),
            "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
            "pooled_risk_boot2_low": r_lo,
            "pooled_risk_boot2_high": r_hi,
            "p95_accepted_m": float(np.mean(p95_l)) if p95_l else float("nan"),
            "no_estimate_abort_rate": float(np.mean(no_est_l)),
            "entity_budget_viol_rate": float(np.mean(ent_v)),
            "deadline_violation_rate": float(np.mean(dl_v)),
            "sensor_energy_mj": float(np.mean(se_l)),
            "avg_planner_calls": float(np.mean(call_l)),
            "mean_latency_ms": float(np.mean(lat_l)),
        })

    pd.DataFrame(raw_rows).to_csv(os.path.join(data_dir, "exp6c_uwb_proxy_raw.csv"), index=False)
    df_6c = pd.DataFrame(sum_rows)
    df_6c.to_csv(os.path.join(data_dir, "exp6c_uwb_proxy_benchmark.csv"), index=False)
    print("--- [Exp 6C / M2] UWB-Inspired Ranging-Level Proxy Benchmark (R_req = 1.50 m) ---")
    print(df_6c[["method", "q_hat_mean", "completion_rate", "coverage_rate", "pooled_cond_risk", "p95_accepted_m", "entity_budget_viol_rate", "deadline_violation_rate"]].to_string(index=False))
    return df_6c


# Backward-compatible alias
run_exp6c_ieee802154a_dw3000_benchmark = run_exp6c_uwb_ranging_proxy_benchmark


def _sanitize_json_strict(obj: Any) -> Any:
    """Recursively converts any NaN/Inf floats into strict RFC-8259 JSON strings/nulls."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_strict(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if np.isnan(fv):
            return None
        if np.isinf(fv):
            return "+infinity" if fv > 0 else "-infinity"
        return fv
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def export_parameter_provenance_manifest(data_dir: str) -> None:
    """
    ver1.9 M2, M8 & Section 6.5 FIX:
    Exports a strict RFC-8259 JSON (`allow_nan=False`) provenance manifest that:
      1) Includes `val10_calls_per_node` and the explicit tie-breaking rule on `Val-10`.
      2) Separates the UWB-inspired ranging proxy into literature-measured reference values,
         protocol-scaled assumptions, author-specified synthetic proxy parameters, and
         sub-1.5 m threshold overrides (`0.55/0.55`, `0.65/0.65`, `1.20 m`, `sigma_prior = 9.0 m`).
      3) Distinguishes the 6 scale/FIM/coop constants jointly perturbed by +/-20% from the
         control/solver CPU timing constants perturbed by +25% in `Exp 6B`.
    """
    df_2c = pd.read_csv(os.path.join(data_dir, "exp2c_threshold_sensitivity.csv"))
    cols_2c = [
        c for c in [
            "sweep_parameter", "parameter_value",
            "val10_completion", "val10_pooled_risk", "val10_calls_per_node",
            "bench20_completion", "bench20_pooled_risk", "bench20_calls_per_node",
        ]
        if c in df_2c.columns
    ]
    val_records = _sanitize_json_strict(df_2c[cols_2c].to_dict(orient="records"))

    manifest = {
        "schema_version": "ver1.15",
        "audit_note": (
            "Strict RFC-8259 JSON manifest classifying all simulation, channel, planner, parser, "
            "CSPRNG-nonce request-correlated IPC, multi-session OS-watchdog, and runtime-verifier constants "
            "by origin without non-standard Infinity/NaN tokens."
        ),
        "val10_selection_criterion": {
            "validation_seeds": "sc_seed = 40000..40009 (10 scenarios disjoint from calibration and benchmark seeds)",
            "constraints": "val10_pooled_risk <= 0.08 AND val10_calls_per_node <= 1.00",
            "tie_breaking_rule": (
                "Among candidates achieving maximal val10_completion (0.94125) and minimal val10_calls_per_node "
                "(0.71625), stop_res_m forms an identical 3-point plateau {0.65, 0.85, 1.35}; we select the unique "
                "interior plateau grid point stop_res_m=0.85 (maximizing two-sided safety margin between the "
                "under-stopped cliff 0.45 [0.9350 completion] and the loose residual screen 1.35), stop_scale_m=0.90 "
                "(unique maximizer on stop_scale_m), and finite outlier screen max_residual_score_m=1.65 (over 'inf')."
            ),
            "selected_defaults": {"stop_res_m": 0.85, "stop_scale_m": 0.90, "max_residual_score_m": 1.65},
            "sweep_audit_rows": val_records,
        },
        "parameters": {
            "bounded_json_interface_contract": {
                "category": "three_layer_transport_correlation_and_schema_guard (ver1.15)",
                "max_ipc_frame_utf8_bytes": 2048,
                "oversize_detection_buffer_cap_bytes": 2049,
                "wire_frame_byte_accounting": "2048-byte maximum permitted wire frame includes 17-byte <16-hex-nonce>\\t prefix, UTF-8 JSON body, and trailing \\n; frames exceeding 2048 bytes are aborted immediately upon reaching the 2049-byte detection cap.",
                "ipc_reply_queue_maxsize": 1,
                "req_id_csprng_nonce_bits": 64,
                "req_id_wire_format": "<16-lowercase-hex-csprng-nonce>\\t<utf8-json-body>\\n",
                "req_id_security_scope": "CSPRNG-nonce request-reply correlation preventing stale/delayed cross-request reply misattribution and stream desynchronization (not a cryptographic origin MAC or payload signature; content validity and safety enforced by JSON Schema + Stage-1 multi-party shield).",
                "idle_unsolicited_output_policy": "mark_worker_tainted_and_rotate_before_or_after_call",
                "warm_standby_pool_size": 3,
                "pool_empty_policy": "wait_up_to_250ms_for_in_progress_async_replenishment_then_inline_cold_spawn_counted_in_wall_ms",
                "min_fallback_reserve_ms": 34.0,
                "host_cpython_solver_margin_ms": 10.0,
                "microbench_paced_inter_call_gap_ms": 25.0,
                "microbench_burst_inter_call_gap_ms": 0.0,
                "hybrid_paced_inter_node_gap_ms": 10.0,
                "hybrid_burst_inter_node_gap_ms": 0.0,
                "hybrid_independent_os_sessions": 5,
                "scheduled_vs_effective_fault_mode_note": (
                    "exp6e_per_call_events.csv records scheduled_fault_mode (pre-generated identically across all "
                    "configurations per (scenario_idx, target_idx, round_idx) via rng_flt=default_rng(seed+77000+t)), "
                    "proposal_missing (True when scheduled_fault_mode=='normal' but planner proposal construction "
                    "returned None under remaining state/budget; 38/4738 calls = 0.802%), and effective_injected_mode "
                    "(equals scheduled_fault_mode except those 38 proposal_missing calls mapped to 'oversize_no_newline')."
                ),
                "overrun_cause_tag_note": (
                    "Rule-based stage-timer diagnostic classification (not standalone OS profiler causal identification): "
                    "verifies standby_misses==0 and flags host-side execution or desktop OS scheduling variation when "
                    "stage0_host_ms + stage1_shield_solver_ms > 18.0 ms or recovery tail exceeds empirical microbench pad."
                ),
                "canonical_hybrid_violation_column": "hybrid_deadline_viol_rate (host_gateway_wall_ms + sim_radio_airtime_ms > deadline_ms; 5-session brackets report observed min-max ranges across repeated OS sessions on the same 5 scenarios, not 95% CIs or deployment guarantees)",
                "max_json_payload_chars": MAX_JSON_PAYLOAD_CHARS,
                "max_json_nesting_depth": MAX_JSON_NESTING_DEPTH,
            },
            "primary_synthetic_obstacle_benchmark": {
                "category": "architectural_design_prior",
                "field_size_m": 100.0,
                "default_n_targets": 80,
                "default_n_anchors": 16,
                "obstacle_origin_box_m": "[10, 90 - w] x [10, 90 - h] (exact match to wsn_env.py:185-186)",
                "target_sampling": "rejection sampling on [6, 94]^2 outside 0.5 m obstacle buffer (unbounded while-loop)",
                "target_radius_r_req_m": {
                    "value": 2.6,
                    "rationale": "Warehouse pallet/aisle-zone tolerance (~2.5 m aisle); swept in {2.0, 2.6, 3.2} m in Exp 6B.",
                },
                "per_event_node_energy_allowance_b_nom_mj": {
                    "value": 11.5,
                    "rationale": (
                        "Per-localization-event energy allowance (NOT total lifetime battery capacity): "
                        "equals ~0.0005% of a 3V 220mAh CR2032 cell (~2376 J), supporting ~2e5 localization cycles; "
                        "swept +/-20% ({9.2, 11.5, 13.8} mJ) in Exp 6B."
                    ),
                },
                "default_modalities": {k: dataclasses.asdict(v) for k, v in DEFAULT_MODALITIES.items()},
            },
            "uwb_inspired_ranging_proxy_benchmark": {
                "category": "uwb_literature_inspired_synthetic_ranging_proxy (NOT waveform CM7/CM8 or hardware validation)",
                "literature_measured_reference": {
                    "citation": "Polonelli et al., Proc. IEEE SAS, pp. 1-6, 2022",
                    "dw3000_avg_active_power_mw": 55.0,
                    "dw3000_bare_dstwr_window_ms": 2.5,
                    "dw3000_bare_radio_energy_mj": 0.1375,
                },
                "protocol_scaled_assumptions": {
                    "toa_single_slot": "0.1375 mJ bare radio + SPI/MCU/turnaround guard -> 5.2 ms slot, 0.30 mJ tag, 0.24 mJ anchor",
                    "multi_frame_scaling": "RSSI (2 frames, 2.0 ms), ToA-MS (8-frame burst, 12.5 ms), Coop (4-frame peer DS-TWR, 7.5 ms)",
                    "modalities": {k: dataclasses.asdict(v) for k, v in UWB_RANGING_PROXY_MODALITIES.items()},
                },
                "author_specified_synthetic_proxies": {
                    "qualitative_inspiration": "Molisch et al., IEEE Trans. Antennas Propag., 2006 (distance-decaying LOS & heavy-tail excess delay)",
                    "field_size_m": 80.0,
                    "clutter_zones": "3 uniform centers in [15, 65]^2 m, boost 1.65 within 16 m, d_decay = 26.0 m",
                    "nlos_excess_bias_law": "Gamma(2.1, 1.05) + 0.35*(1 + 0.008*d)*LogNormal(0.25, 0.55^2) m on BOTH anchor AND peer cooperative links",
                    "feature_proxies": "Label-conditional Beta(4.2, 2.1) vs Beta(2.0, 4.4) (CIR proxy) and Beta(4.4, 1.9) vs Beta(1.9, 4.4) (advisory)",
                    "prior_std_m": 9.0,
                    "budgets_and_deadline": {
                    "node_budget_mj": 2.55,
                    "anchor_budget_mj": 28.0,
                    "deadline_ms": 280.0,
                    "target_radius_r_req_m": 1.50,
                    "scope_note": "Author-specified per-event stress-test allowances for sub-1.5m multi-round ranging, not hardware-calibrated battery limits.",
                },
                },
                "sub15m_threshold_overrides": {
                    "stop_res_m": 0.55,
                    "stop_scale_m": 0.55,
                    "coop_res_m": 0.65,
                    "coop_scale_m": 0.65,
                    "max_residual_score_m": 1.20,
                },
            },
            "verifier_scale_fim_coop_constants": {
                "category": "architectural_design_prior (all 6 constants jointly perturbed by -20% and +20% in Exp 6B)",
                "residual_kappa": 1.85,
                "fim_trace_cap": 100.0,
                "uncertainty_floor_sq": 0.04,
                "min_fim_eigval": 0.04,
                "coop_eligible_res_m": COOP_ELIGIBLE_RES_M,
                "coop_eligible_scale_m": COOP_ELIGIBLE_SCALE_M,
            },
            "control_and_solver_timing_constants_ms": {
                "category": "simulation_cpu_timing_proxies (jointly perturbed by +25% in Exp 6B; fixed proxies for M <= 25)",
                "rule_cpu_ms": RULE_CPU_MS,
                "bandit_cpu_ms": BANDIT_CPU_MS,
                "json_parse_cpu_ms": JSON_PARSE_CPU_MS,
                "shield_base_cpu_ms": SHIELD_BASE_CPU_MS,
                "shield_fallback_extra_cpu_ms": SHIELD_FALLBACK_EXTRA_CPU_MS,
                "certify_cpu_ms": CERTIFY_CPU_MS,
                "min_fallback_reserve_ms": MIN_FALLBACK_RESERVE_MS,
                "solver_cpu_ms": dict(SOLVER_CPU_MS),
            },
            "proposal_planners": {
                "usp_surrogate": dataclasses.asdict(PlannerProfile()),
                "multigen_cem_optimizer": dataclasses.asdict(CEMPlannerProfile()),
            },
        },
    }
    clean_manifest = _sanitize_json_strict(manifest)
    out_path = os.path.join(data_dir, "parameter_provenance_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(clean_manifest, f, indent=2, allow_nan=False)
    print(f"[Manifest] Exported strict RFC-8259 parameter provenance manifest -> {out_path}")
