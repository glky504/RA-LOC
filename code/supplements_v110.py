"""
supplements_v110.py (ver1.10)
Implements all new experiments and exact metric/archive upgrades required by the
ver1.9 EI journal peer-review report (M1-M7, m1-m12, P1-P3):
  1. M1 Isolation Baselines (`Fast-Path-Only-RA`, `Always-Simplex-RA`, `Gated-Simplex-RA`)
     calibrated on the identical 5 DTM-CP splits and evaluated on the identical 20 shared
     benchmark scenarios (`exp1_main_comparison.csv`, `exp1_paired_stats_v110.csv`).
  2. M4 Multi-Seed Scenario Generalization (20 independent 20-scenario banks = 400 distinct
     scenarios x matched calibrators) and 3-Way Variance Decomposition (`scenario` vs.
     `calibrator` vs. `planner-seed` across 100 scenarios x 5 calibrators x 4 RNG seeds).
  3. M4.2 & Sec. 7.3 CEM Hyperparameter & Eval-Scaled Cost Sensitivity (`G in {3,5,10}`,
     `N_pop in {20,50}`, `elite_frac in {0.10,0.25,0.50}`, plus edge latency/energy scaled
     proportionally to `G * N_pop / 60`).
  4. M2 Threat Model & Strategic `Greedy-Anchor-Drain` Adversary + Progressive Per-Node
     Fair Shared-Anchor Quota (`RA-LOC-Full-Quota-AdvDrain`, `RA-LOC-Quota-AdvDrain`) under
     nominal (`B_anc=140 mJ`) and tight (`B_anc=42 mJ`) shared anchor budgets (`Exp 6D`).
  5. M3 Real OS-Level Subprocess Watchdog Microbenchmark (`500` live OS subprocess calls
     across CPU infinite loops, sleep hangs, deep-nested JSON, and normal replies) +
     end-to-end 400-node live OS-watchdog localization audit (`Exp 6E`).
  6. M5.2 & m2 Fast Incremental Updates for `Exp 6A` (`acceptance_rate`, `abstention_rate`,
     `non_completion_rate`) and `Exp 6B` (`B_nom +/- 20%`: `9.2 mJ` and `13.8 mJ`).
"""

from concurrent.futures import ProcessPoolExecutor
import dataclasses
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from wsn_env import MODALITIES, RULE_CPU_MS, generate_scenario
from runtime_verifier import (
     RuntimeVerifier,
    SHIELD_WORST_CPU_MS,
    exact_split_conformal_quantile,
    is_covered_extended,
    select_d_optimal_anchors,
    LocalizationPlan,
)
from planner_interface import (
    CEMPlannerProfile,
    PlannerProfile,
    SubprocessWatchdogExecutor,
    UntrustedStochasticPlanner,
)
from orchestrators import (
    COOP_ELIGIBLE_RES_M,
    COOP_ELIGIBLE_SCALE_M,
    MIN_FALLBACK_RESERVE_MS,
    TRAJ_STOP_RES_M,
    TRAJ_STOP_SCALE_M,
    calibrate_policy_dtm_cp,
    run_method_on_scenario,
)
from supplements_v18 import (
    _exp6b_worker,
    evaluate_conformal_semantics,
    export_parameter_provenance_manifest,
    run_exp6a_scale_density_contention,
)

N_WORKERS = min(12, max(1, (os.cpu_count() or 4)))


def _t_ci95_vec(arr: np.ndarray) -> Tuple[float, float, float]:
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean_v = float(np.mean(vals))
    if n < 2:
        return mean_v, mean_v, mean_v
    se = float(np.std(vals, ddof=1) / np.sqrt(n))
    crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean_v, mean_v - crit * se, mean_v + crit * se


def _jains_index(vals: np.ndarray) -> float:
    x = np.asarray(vals, dtype=float)
    denom = float(len(x) * np.sum(x * x))
    if denom <= 1e-12:
        return 1.0
    return float((np.sum(x) ** 2) / denom)


# ==============================================================================
# 1. M1 Isolation Baselines (`Fast-Path-Only-RA`, `Always-Simplex-RA`, `Gated-Simplex-RA`)
# ==============================================================================
def _iso_cal_worker(args):
    method, s_idx, cal_seed = args
    v, scores = calibrate_policy_dtm_cp(
        method, np.random.default_rng(cal_seed), n_cal_scenarios=80, n_targets=80, alpha=0.10
    )
    return method, s_idx, cal_seed, float(v.q_hat), scores


def _iso_sim_worker(args):
    tag, sc_seed, sc_kwargs, method, run_seed, q_hat = args
    sc = generate_scenario(np.random.default_rng(sc_seed), **sc_kwargs)
    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v.q_hat = float(q_hat)
    bm, out, _ = run_method_on_scenario(method, sc, v, np.random.default_rng(run_seed), return_node_logs=True)
    return tag, bm, out


def augment_exp1_isolation_baselines(
    data_dir: str,
    evaluate_frozen_fn,
    crossed_mean_ci_fn,
    crossed_ratio_ci_fn,
    compute_paired_fn,
    seed: int = 2026,
) -> pd.DataFrame:
    print("\n[ver1.10 / M1] Calibrating & evaluating Fast-Path-Only-RA, Always-Simplex-RA, Gated-Simplex-RA...")
    iso_methods = ["Fast-Path-Only-RA", "Always-Simplex-RA", "Gated-Simplex-RA"]
    iso_cal_offsets = {"Fast-Path-Only-RA": 60000, "Always-Simplex-RA": 70000, "Gated-Simplex-RA": 80000}
    iso_run_offsets = {"Fast-Path-Only-RA": 101, "Always-Simplex-RA": 102, "Gated-Simplex-RA": 103}
    cal_seeds = [2026, 2126, 2226, 2326, 2426]

    cal_tasks = [
        (m, s_i, cs + iso_cal_offsets[m])
        for m in iso_methods
        for s_i, cs in enumerate(cal_seeds)
    ]
    q_by_iso: Dict[str, List[float]] = {m: [0.0] * 5 for m in iso_methods}
    new_sp_rows, new_sc_rows = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for m, s_i, cseed, q_v, sc_arr in ex.map(_iso_cal_worker, cal_tasks):
            q_by_iso[m][s_i] = q_v
            new_sp_rows.append({
                "method": m,
                "cal_split": s_i,
                "cal_seed": cseed,
                "q_hat_090": q_v,
                "n_cal_finite": int(np.sum(np.isfinite(sc_arr))),
                "n_cal_inf": int(np.sum(~np.isfinite(sc_arr))),
            })
            for idx_s, sv in enumerate(sc_arr):
                new_sc_rows.append({
                    "method": m,
                    "cal_split": s_i,
                    "cal_seed": cseed,
                    "cal_scenario_idx": idx_s,
                    "nonconformity_score": float(sv),
                })

    # Idempotently update exp0_calibration_splits.csv & exp0_calibration_scores_raw.csv
    sp_path = os.path.join(data_dir, "exp0_calibration_splits.csv")
    df_sp = pd.read_csv(sp_path)
    df_sp = df_sp[~df_sp["method"].isin(iso_methods)].copy()
    sp_cols = list(df_sp.columns)
    df_new_sp = pd.DataFrame(new_sp_rows)
    for col in sp_cols:
        if col not in df_new_sp.columns:
            df_new_sp[col] = np.nan
    df_sp = pd.concat([df_sp, df_new_sp[sp_cols]], ignore_index=True)
    df_sp.to_csv(sp_path, index=False)

    sc_path = os.path.join(data_dir, "exp0_calibration_scores_raw.csv")
    df_sc = pd.read_csv(sc_path)
    df_sc = df_sc[~df_sc["method"].isin(iso_methods)].copy()
    sc_cols = list(df_sc.columns)
    df_new_sc = pd.DataFrame(new_sc_rows)
    for col in sc_cols:
        if col not in df_new_sc.columns:
            df_new_sc[col] = np.nan
    df_sc = pd.concat([df_sc, df_new_sc[sc_cols]], ignore_index=True)
    df_sc.to_csv(sc_path, index=False)

    sc_kwargs = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    sim_tasks = [
        ((t, m), seed + 1000 + t, sc_kwargs, m, seed + 5000 + t * 43 + iso_run_offsets[m], q_by_iso[m][0])
        for t in range(20)
        for m in iso_methods
    ]
    traj_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tag, bm, out in ex.map(_iso_sim_worker, sim_tasks):
            traj_map[tag] = (bm, out)

    iso_raw_rows = []
    for t in range(20):
        for m in iso_methods:
            bm, out = traj_map[(t, m)]
            for s_i, qv in enumerate(q_by_iso[m]):
                met_s = evaluate_frozen_fn(m, bm, out, qv, is_verified=True)
                row = dataclasses.asdict(met_s)
                row["trial"] = t
                row["cal_split"] = s_i
                row["q_hat"] = qv
                iso_raw_rows.append(row)

    raw_path = os.path.join(data_dir, "exp1_trials_raw.csv")
    df_raw = pd.read_csv(raw_path)
    df_raw = df_raw[~df_raw["method"].isin(iso_methods)].copy()
    df_raw = pd.concat([df_raw, pd.DataFrame(iso_raw_rows)[df_raw.columns]], ignore_index=True)
    df_raw.to_csv(raw_path, index=False)

    # Recompute summary rows ONLY for iso_methods and merge cleanly so original 9 rows stay bit-for-bit untouched
    num_cols = [c for c in df_raw.columns if c not in ("method", "trial", "cal_split", "q_hat")]
    sub_iso = df_raw[df_raw["method"].isin(iso_methods)]
    scen_means = sub_iso.groupby(["method", "trial"], sort=False)[num_cols].mean().reset_index()
    agg_mean = scen_means.groupby("method", sort=False)[num_cols].mean()
    agg_std = scen_means.groupby("method", sort=False)[num_cols].std()
    split_means = sub_iso.groupby(["method", "cal_split"], sort=False)[num_cols].mean().reset_index()
    split_std = split_means.groupby("method", sort=False)[num_cols].std()

    t_crit_20 = float(stats.t.ppf(0.975, df=19))
    iso_sum_rows = []
    for m in iso_methods:
        sub_m = sub_iso[sub_iso["method"] == m]
        tot_e_all = float(sub_m["total_sensor_energy_mj"].sum())
        tot_rel_all = int(sub_m["n_reliable"].sum())
        tot_acc_all = int(sub_m["n_accepted"].sum())
        tot_acc_err_all = int(sub_m["n_accepted_error"].sum())
        cov_mat = sub_m.pivot(index="trial", columns="cal_split", values="coverage_rate").sort_index().values
        comp_mat = sub_m.pivot(index="trial", columns="cal_split", values="completion_rate").sort_index().values
        n_err_mat = sub_m.pivot(index="trial", columns="cal_split", values="n_accepted_error").sort_index().values
        n_acc_mat = sub_m.pivot(index="trial", columns="cal_split", values="n_accepted").sort_index().values
        cov_scen_vec = cov_mat.mean(axis=1)
        cov_half_ci = t_crit_20 * float(np.std(cov_scen_vec, ddof=1)) / np.sqrt(20)
        cov_b2_lo, cov_b2_hi = crossed_mean_ci_fn(cov_mat, seed=32626, n_boot=20000)
        comp_b2_lo, comp_b2_hi = crossed_mean_ci_fn(comp_mat, seed=32626, n_boot=20000)
        risk_b2_lo, risk_b2_hi = crossed_ratio_ci_fn(n_err_mat, n_acc_mat, seed=32626, n_boot=20000)

        r = {
            "method": m,
            "pooled_energy_per_success_mj": (tot_e_all / tot_rel_all) if tot_rel_all > 0 else float("nan"),
            "pooled_cond_accepted_risk": (tot_acc_err_all / tot_acc_all) if tot_acc_all > 0 else float("nan"),
            "total_accepted_count": tot_acc_all,
            "total_accepted_error_count": tot_acc_err_all,
            "zero_accept_rate": float((sub_m["n_accepted"] == 0).mean()),
            "zero_success_rate": float((sub_m["n_reliable"] == 0).mean()),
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
        iso_sum_rows.append(r)

    main_path = os.path.join(data_dir, "exp1_main_comparison.csv")
    df_main = pd.read_csv(main_path)
    df_main = df_main[~df_main["method"].isin(iso_methods)].copy()
    df_main = pd.concat([df_main, pd.DataFrame(iso_sum_rows)[df_main.columns]], ignore_index=True)
    df_main.to_csv(main_path, index=False)

    # Export full 10-baseline paired comparison in exp1_paired_stats_v110.csv (preserving original exp1_paired_stats.csv)
    orig_paired_path = os.path.join(data_dir, "exp1_paired_stats.csv")
    orig_paired_bytes = open(orig_paired_path, "rb").read() if os.path.exists(orig_paired_path) else None
    verified_all = {
        "Fast-Path-Only-RA", "Always-Simplex-RA", "Gated-Simplex-RA",
        "CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA",
        "Context-Bandit-RA", "RA-LOC-Full", "RA-LOC-Gated",
    }
    df_p10 = compute_paired_fn(
        df_raw,
        "RA-LOC-Gated",
        [
            "Fast-Path-Only-RA", "Always-Simplex-RA", "Gated-Simplex-RA",
            "CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA",
            "Context-Bandit-RA", "Unverified-USP", "RA-LOC-Full", "CRLB-Greedy",
        ],
        ["completion_rate", "cond_accepted_error_risk", "p95_error_accepted_m", "total_sensor_energy_mj"],
        verified_all,
    )
    df_p10.to_csv(os.path.join(data_dir, "exp1_paired_stats_v110.csv"), index=False)
    if orig_paired_bytes is not None:
        with open(orig_paired_path, "wb") as f:
            f.write(orig_paired_bytes)

    print("--- [ver1.10 / M1] Isolation Baselines Added to Exp 1 ---")
    print(
        df_main[df_main["method"].isin(iso_methods + ["RA-LOC-Full", "RA-LOC-Gated", "CIR-Gated-CtxHeur-RA", "Context-Heuristic-RA"])][
            ["method", "completion_rate_mean", "coverage_rate_mean", "pooled_cond_accepted_risk", "pooled_energy_per_success_mj", "mean_latency_ms_mean", "avg_planner_calls_mean"]
        ].to_string(index=False)
    )
    return df_main


# ==============================================================================
# 2. M4 Multi-Seed Scenario Generalization (20 Banks = 400 Scenarios) & 3-Way Variance Decomp
# ==============================================================================
def _multiseed_bank_worker(args):
    bank_idx, methods, q_override = args
    sc_kwargs = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    verified_methods = [m for m in methods if m != "Unverified-USP"]
    q_bank: Dict[str, float] = {}
    for m_i, m in enumerate(verified_methods):
        if q_override is not None and (bank_idx, m) in q_override:
            q_bank[m] = float(q_override[(bank_idx, m)])
        else:
            cseed = 710000 + bank_idx * 1000 + m_i * 37
            v_m, _ = calibrate_policy_dtm_cp(m, np.random.default_rng(cseed), n_cal_scenarios=80, n_targets=80, alpha=0.10)
            q_bank[m] = float(v_m.q_hat)

    bank_rows = []
    for m_i, m in enumerate(methods):
        is_ver = m != "Unverified-USP"
        qv = q_bank[m] if is_ver else q_bank["RA-LOC-Gated"]
        v_eval = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
        v_eval.q_hat = qv
        comp_l, cov_l, se_l, ee_l, lat_l, call_l, ent_v_l, dl_v_l, viol_l = [], [], [], [], [], [], [], [], []
        tot_e, tot_rel, tot_acc, tot_err = 0.0, 0, 0, 0
        for t in range(20):
            sc = generate_scenario(np.random.default_rng(750000 + bank_idx * 100 + t), **sc_kwargs)
            bm, _, _ = run_method_on_scenario(
                m, sc, v_eval, np.random.default_rng(780000 + bank_idx * 1000 + t * 43 + m_i),
                return_node_logs=False,
            )
            comp_l.append(bm.completion_rate)
            cov_l.append(bm.coverage_rate if is_ver else float("nan"))
            se_l.append(bm.total_sensor_energy_mj)
            ee_l.append(bm.total_edge_energy_mj)
            lat_l.append(bm.mean_latency_ms)
            call_l.append(bm.avg_planner_calls)
            ent_v_l.append(bm.entity_budget_viol_rate)
            dl_v_l.append(bm.deadline_violation_rate)
            viol_l.append(bm.entity_budget_viol_rate + bm.deadline_violation_rate)
            tot_e += bm.total_sensor_energy_mj
            tot_rel += bm.n_reliable
            tot_acc += bm.n_accepted
            tot_err += bm.n_accepted_error
        tot_ee = float(np.sum(ee_l))
        bank_rows.append({
            "bank_idx": bank_idx,
            "method": m,
            "q_hat": qv if is_ver else float("nan"),
            "n_targets": int(20 * sc_kwargs["n_targets"]),
            "n_reliable": int(tot_rel),
            "n_accepted": int(tot_acc),
            "n_accepted_error": int(tot_err),
            "total_sensor_energy_mj": float(tot_e),
            "total_edge_energy_mj": float(tot_ee),
            "completion_rate": float(np.mean(comp_l)),
            "coverage_rate": float(np.mean(cov_l)) if is_ver else float("nan"),
            "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
            "energy_per_success_mj": float(tot_e / tot_rel) if tot_rel > 0 else float("nan"),
            "mean_sensor_energy_mj": float(np.mean(se_l)),
            "mean_edge_energy_mj": float(np.mean(ee_l)),
            "mean_latency_ms": float(np.mean(lat_l)),
            "avg_planner_calls": float(np.mean(call_l)),
            "entity_budget_viol_rate": float(np.mean(ent_v_l)),
            "deadline_violation_rate": float(np.mean(dl_v_l)),
            "total_viol_rate": float(np.mean(viol_l)),
        })
    return bank_rows


def _cluster_boot_bank_ratio_ci(
    num_vec: np.ndarray, den_vec: np.ndarray, seed: int = 202613, n_boot: int = 20000
) -> Tuple[float, float]:
    """20-bank cluster-bootstrap 95% CI for global ratio `sum(num) / sum(den)`."""
    rng = np.random.default_rng(seed)
    n_b = len(num_vec)
    idx = rng.integers(0, n_b, size=(n_boot, n_b))
    num_s = num_vec[idx].sum(axis=1)
    den_s = den_vec[idx].sum(axis=1)
    valid = den_s > 0
    if not np.any(valid):
        return float("nan"), float("nan")
    ratios = num_s[valid] / den_s[valid]
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def _summarize_multiseed_banks(df_banks: pd.DataFrame, methods_8: List[str]) -> pd.DataFrame:
    """
    ver1.13 M5 FIX: Summarizes 20-bank external-validity benchmark separating:
      - Global pooled node risk `sum(n_accepted_error) / sum(n_accepted)` (with 20-bank cluster-bootstrap 95% CI)
        from finite-bank mean conditional risk `mean(bank_risk | n_accepted > 0)`;
      - Global energy per reliable localization `sum(total_sensor_energy_mj) / sum(n_reliable)` (including energy
        spent in 0%-completion banks, matching Table V) from finite-bank mean `E/Succ` (`n_reliable > 0`);
      - Explicit integer counts `total_targets`, `total_reliable`, `total_accepted`, `total_accepted_error`,
        `valid_accept_banks`, and `valid_success_banks`.
    """
    gated_comp = df_banks[df_banks["method"] == "RA-LOC-Gated"].sort_values("bank_idx")["completion_rate"].values
    sum_rows = []
    for m_i, m in enumerate(methods_8):
        sub = df_banks[df_banks["method"] == m].sort_values("bank_idx")
        c_mean, c_lo, c_hi = _t_ci95_vec(sub["completion_rate"].values)
        cov_mean, cov_lo, cov_hi = _t_ci95_vec(sub["coverage_rate"].values)
        rk_mean, rk_lo, rk_hi = _t_ci95_vec(sub["pooled_cond_risk"].values)
        diff_vec = gated_comp - sub["completion_rate"].values
        d_mean, d_lo, d_hi = _t_ci95_vec(diff_vec)
        c_vec = sub["completion_rate"].values

        n_tgt_all = int(sub["n_targets"].sum())
        n_rel_all = int(sub["n_reliable"].sum())
        n_acc_all = int(sub["n_accepted"].sum())
        n_err_all = int(sub["n_accepted_error"].sum())
        tot_se_all = float(sub["total_sensor_energy_mj"].sum())

        glob_risk = float(n_err_all / n_acc_all) if n_acc_all > 0 else float("nan")
        gr_lo, gr_hi = _cluster_boot_bank_ratio_ci(
            sub["n_accepted_error"].values.astype(float),
            sub["n_accepted"].values.astype(float),
            seed=202613 + m_i * 37,
        )
        glob_eps = float(tot_se_all / n_rel_all) if n_rel_all > 0 else float("nan")
        ge_lo, ge_hi = _cluster_boot_bank_ratio_ci(
            sub["total_sensor_energy_mj"].values.astype(float),
            sub["n_reliable"].values.astype(float),
            seed=302613 + m_i * 37,
        )

        sum_rows.append({
            "method": m,
            "n_banks": 20,
            "total_scenarios": 400,
            "total_targets": n_tgt_all,
            "total_reliable": n_rel_all,
            "total_accepted": n_acc_all,
            "total_accepted_error": n_err_all,
            "valid_accept_banks": int((sub["n_accepted"].values > 0).sum()),
            "valid_success_banks": int((sub["n_reliable"].values > 0).sum()),
            "completion_mean": c_mean,
            "completion_bank_sd": float(np.std(c_vec, ddof=1)),
            "completion_bank_median": float(np.median(c_vec)),
            "completion_bank_q25": float(np.percentile(c_vec, 25)),
            "completion_bank_q75": float(np.percentile(c_vec, 75)),
            "completion_bank_min": float(np.min(c_vec)),
            "completion_bank_max": float(np.max(c_vec)),
            "zero_comp_bank_count": int(np.sum(c_vec <= 1e-9)),
            "zero_comp_bank_frac": float(np.mean(c_vec <= 1e-9)),
            "completion_ci95_low": c_lo,
            "completion_ci95_high": c_hi,
            "coverage_mean": cov_mean,
            "coverage_bank_sd": float(np.nanstd(sub["coverage_rate"].values, ddof=1)) if m != "Unverified-USP" else float("nan"),
            "coverage_ci95_low": cov_lo,
            "coverage_ci95_high": cov_hi,
            "global_pooled_risk": glob_risk,
            "global_risk_boot_low": gr_lo,
            "global_risk_boot_high": gr_hi,
            "bank_mean_cond_risk": rk_mean,
            "risk_mean": rk_mean,
            "risk_bank_sd": float(np.nanstd(sub["pooled_cond_risk"].values, ddof=1)),
            "risk_ci95_low": rk_lo,
            "risk_ci95_high": rk_hi,
            "global_energy_per_success_mj": glob_eps,
            "global_eps_boot_low": ge_lo,
            "global_eps_boot_high": ge_hi,
            "bank_mean_energy_per_success_mj": float(sub["energy_per_success_mj"].dropna().mean()),
            "energy_per_success_mean": float(sub["energy_per_success_mj"].dropna().mean()),
            "energy_per_success_bank_sd": float(sub["energy_per_success_mj"].dropna().std(ddof=1)),
            "edge_energy_mean_mj": float(sub["mean_edge_energy_mj"].mean()),
            "latency_mean_ms": float(sub["mean_latency_ms"].mean()),
            "calls_mean": float(sub["avg_planner_calls"].mean()),
            "entity_viol_mean": float(sub["entity_budget_viol_rate"].mean()),
            "deadline_viol_mean": float(sub["deadline_violation_rate"].mean()),
            "total_viol_rate": float(sub["total_viol_rate"].mean()),
            "delta_gated_minus_method": d_mean if m != "RA-LOC-Gated" else 0.0,
            "delta_ci95_low": d_lo if m != "RA-LOC-Gated" else 0.0,
            "delta_ci95_high": d_hi if m != "RA-LOC-Gated" else 0.0,
        })
    return pd.DataFrame(sum_rows)


def compute_shared_trajectory_variance_components(Y: np.ndarray) -> Dict[str, float]:
    """
    ver1.13 M3 FIX: Exact Split-Plot / Shared-Trajectory Random-Effects Variance Decomposition
    for tensor `Y[s, c, r]` of shape `(S, C, R)` where `R` execution runs `r(s)` (joint planner +
    ranging RNG realizations) are nested within scenario `s` (`S * R` physical trajectories) and
    crossed post-hoc with `C` independent calibrators `c`:

        Y_{s,c,r} = mu + alpha_s + beta_c + tau_{r(s)} + (alpha*beta)_{s,c} + eps_{s,c,r}

    Orthogonal Sums of Squares (`df_sc + df_cal + df_exec + df_sc_cal + df_res = S*C*R - 1`):
      - MS_res    (df = S*(C-1)*(R-1)) : E[MS_res]    = var_res
      - MS_exec   (df = S*(R-1))       : E[MS_exec]   = var_res + C * var_exec
      - MS_sc_cal (df = (S-1)*(C-1))   : E[MS_sc_cal] = var_res + R * var_sc_cal
      - MS_cal    (df = C-1)           : E[MS_cal]    = var_res + R * var_sc_cal + S*R * var_cal
      - MS_sc     (df = S-1)           : E[MS_sc]     = var_res + C * var_exec + R * var_sc_cal + C*R * var_sc

    Negative-control property: For any calibrator-invariant policy (`Y_{s,c,r} == Y_{s,r}`),
    `MS_res = MS_sc_cal = MS_cal = 0`, recovering the exact within-scenario execution variance
    `var_exec = MS_within` and exact between-scenario variance `var_sc = Var_s(Y_{s,.}) - var_exec / R`.
    """
    S, C, R = Y.shape
    grand = float(Y.mean())
    mean_sc = Y.mean(axis=2)       # (S, C)
    mean_sr = Y.mean(axis=1)       # (S, R) - shared trajectory mean across calibrators!
    mean_s = Y.mean(axis=(1, 2))   # (S,)
    mean_c = Y.mean(axis=(0, 2))   # (C,)

    ss_sc = float(C * R * np.sum((mean_s - grand) ** 2))
    ss_cal = float(S * R * np.sum((mean_c - grand) ** 2))
    ss_exec = float(C * np.sum((mean_sr - mean_s[:, None]) ** 2))
    ss_sc_cal = float(R * np.sum((mean_sc - mean_s[:, None] - mean_c[None, :] + grand) ** 2))
    ss_res = float(np.sum((Y - mean_sc[:, :, None] - mean_sr[:, None, :] + mean_s[:, None, None]) ** 2))
    ss_tot = float(np.sum((Y - grand) ** 2))

    ms_sc = ss_sc / max(1, S - 1)
    ms_cal = ss_cal / max(1, C - 1)
    ms_exec = ss_exec / max(1, S * (R - 1))
    ms_sc_cal = ss_sc_cal / max(1, (S - 1) * (C - 1))
    ms_res = ss_res / max(1, S * (C - 1) * (R - 1)) if C > 1 else 0.0

    raw_var_res = ms_res
    raw_var_exec = (ms_exec - ms_res) / C
    raw_var_sc_cal = (ms_sc_cal - ms_res) / R
    raw_var_cal = (ms_cal - ms_sc_cal) / (S * R)
    raw_var_sc = (ms_sc - ms_exec - ms_sc_cal + ms_res) / (C * R)

    var_res = max(0.0, raw_var_res)
    var_exec = max(0.0, raw_var_exec)
    var_sc_cal = max(0.0, raw_var_sc_cal)
    var_cal = max(0.0, raw_var_cal)
    var_sc = max(0.0, raw_var_sc)
    var_noncal_inter_res = var_sc_cal + var_res
    var_tot = max(var_sc + var_cal + var_exec + var_noncal_inter_res, 1e-15)

    return {
        "grand_mean": grand,
        "ss_total": ss_tot,
        "ss_total_check_err": abs((ss_sc + ss_cal + ss_exec + ss_sc_cal + ss_res) - ss_tot),
        "raw_var_scenario": float(raw_var_sc),
        "raw_var_calibrator": float(raw_var_cal),
        "raw_var_exec_seed": float(raw_var_exec),
        "raw_var_scen_cal_inter": float(raw_var_sc_cal),
        "raw_var_exec_cal_res": float(raw_var_res),
        "sd_scenario": float(np.sqrt(var_sc)),
        "sd_calibrator": float(np.sqrt(var_cal)),
        "sd_exec_seed": float(np.sqrt(var_exec)),
        "sd_planner_seed": float(np.sqrt(var_exec)),  # backward-compatible column alias
        "sd_scen_cal_inter": float(np.sqrt(var_sc_cal)),
        "sd_exec_cal_res": float(np.sqrt(var_res)),
        "sd_interaction": float(np.sqrt(var_noncal_inter_res)),  # combined (scen x cal + exec x cal)
        "sd_total": float(np.sqrt(var_tot)),
        "pct_var_scenario": float(100.0 * var_sc / var_tot),
        "pct_var_calibrator": float(100.0 * var_cal / var_tot),
        "pct_var_exec_seed": float(100.0 * var_exec / var_tot),
        "pct_var_planner_seed": float(100.0 * var_exec / var_tot),
        "pct_var_scen_cal_inter": float(100.0 * var_sc_cal / var_tot),
        "pct_var_exec_cal_res": float(100.0 * var_res / var_tot),
        "pct_var_interaction": float(100.0 * var_noncal_inter_res / var_tot),
    }


def recompute_vardecomp_from_raw(data_dir: str) -> pd.DataFrame:
    """Recomputes `exp1g_variance_decomposition.csv` directly from the 8,000-row `exp1g_vardecomp_raw.csv`."""
    df_raw = pd.read_csv(os.path.join(data_dir, "exp1g_vardecomp_raw.csv"))
    stoch_methods = ["Unverified-USP", "RA-LOC-Full", "RA-LOC-Gated", "RA-LOC-Gated-CEM"]
    col_map = [
        ("completion_rate", "completion_rate"),
        ("coverage_rate", "coverage_rate"),
        ("cond_accepted_error_risk", "cond_risk"),
        ("total_sensor_energy_mj", "sensor_energy_mj"),
    ]
    vd_rows = []
    for m in stoch_methods:
        is_ver = m != "Unverified-USP"
        sub_m = df_raw[df_raw["method"] == m].sort_values(["scenario_idx", "cal_idx", "planner_seed_idx"])
        for met_name, raw_col in col_map:
            if (not is_ver) and met_name == "coverage_rate":
                continue
            vals = sub_m[raw_col].fillna(0.0).values.reshape(100, 5, 4)
            comp = compute_shared_trajectory_variance_components(vals)
            rel_tol = 1e-11 * max(1.0, comp["ss_total"])
            assert comp["ss_total_check_err"] <= rel_tol, (
                f"Orthogonal SS partition mismatch: {comp['ss_total_check_err']} > {rel_tol}"
            )
            row_out = {"method": m, "metric": met_name}
            for k, v in comp.items():
                if k not in ("ss_total_check_err", "ss_total"):
                    row_out[k] = v
            vd_rows.append(row_out)
    df_vd = pd.DataFrame(vd_rows)
    df_vd.to_csv(os.path.join(data_dir, "exp1g_variance_decomposition.csv"), index=False)
    return df_vd


def _vardecomp_cal_worker(args):
    m, c_idx, cseed = args
    v, _ = calibrate_policy_dtm_cp(m, np.random.default_rng(cseed), n_cal_scenarios=80, n_targets=80, alpha=0.10)
    return m, c_idx, float(v.q_hat)


def _vardecomp_traj_worker(args):
    m, s_idx, sc_seed, r_idx, run_seed = args
    sc = generate_scenario(
        np.random.default_rng(sc_seed), n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85
    )
    v_dummy = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v_dummy.q_hat = 1.65
    bm, out, _ = run_method_on_scenario(m, sc, v_dummy, np.random.default_rng(run_seed), return_node_logs=True)
    return m, s_idx, r_idx, bm, out


def run_exp1g_multiseed_and_variance_decomp(
    data_dir: str, evaluate_frozen_fn, reuse_cached_bank_cal: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[ver1.11 / M3 & M5] Running 20 independent scenario-bank seeds (400 scenarios) + full 8,000-row 3-way ANOVA...")
    methods_8 = [
        "Unverified-USP",
        "Fast-Path-Only-RA",
        "Always-Simplex-RA",
        "Gated-Simplex-RA",
        "CIR-Gated-CtxHeur-RA",
        "Context-Heuristic-RA",
        "RA-LOC-Full",
        "RA-LOC-Gated",
    ]
    q_override = None
    banks_raw_p = os.path.join(data_dir, "exp1g_multiseed_banks_raw.csv")
    if reuse_cached_bank_cal and os.path.exists(banks_raw_p):
        df_prev_b = pd.read_csv(banks_raw_p)
        q_override = {
            (int(r["bank_idx"]), str(r["method"])): float(r["q_hat"])
            for _, r in df_prev_b.iterrows()
            if str(r["method"]) != "Unverified-USP" and np.isfinite(r["q_hat"])
        }
    bank_tasks = [(b_i, methods_8, q_override) for b_i in range(20)]
    all_bank_rows = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for b_rows in ex.map(_multiseed_bank_worker, bank_tasks):
            all_bank_rows.extend(b_rows)
    df_banks = pd.DataFrame(all_bank_rows)
    df_banks.to_csv(os.path.join(data_dir, "exp1g_multiseed_banks_raw.csv"), index=False)
    print("  [Exp 1G Part A] Saved 20-bank raw & computing summary...", flush=True)
    df_gen = _summarize_multiseed_banks(df_banks, methods_8)
    df_gen.to_csv(os.path.join(data_dir, "exp1g_multiseed_generalization.csv"), index=False)

    # Part B: 3-Way Variance Decomposition (100 scenarios x 5 calibrators x 4 planner RNG seeds)
    stoch_methods = ["Unverified-USP", "RA-LOC-Full", "RA-LOC-Gated", "RA-LOC-Gated-CEM"]
    n_scen_vd = 100
    n_cal_vd = 5
    n_seed_vd = 4

    vd_cal_tasks = [
        (m, c_i, 810000 + c_i * 1000 + m_i * 53)
        for m_i, m in enumerate(stoch_methods)
        if m != "Unverified-USP"
        for c_i in range(n_cal_vd)
    ]
    vd_q: Dict[Tuple[str, int], float] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for m, c_i, qv in ex.map(_vardecomp_cal_worker, vd_cal_tasks):
            vd_q[(m, c_i)] = qv
    for c_i in range(n_cal_vd):
        vd_q[("Unverified-USP", c_i)] = vd_q[("RA-LOC-Gated", c_i)]

    vd_traj_tasks = [
        (m, s_i, 820000 + s_i, r_i, 850000 + s_i * 97 + r_i * 19 + m_i)
        for m_i, m in enumerate(stoch_methods)
        for s_i in range(n_scen_vd)
        for r_i in range(n_seed_vd)
    ]
    vd_trajs = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for m, s_i, r_i, bm, out in ex.map(_vardecomp_traj_worker, vd_traj_tasks):
            vd_trajs[(m, s_i, r_i)] = (bm, out)

    vd_rows, vd_raw = [], []
    for m in stoch_methods:
        is_ver = m != "Unverified-USP"
        tensors: Dict[str, np.ndarray] = {
            "completion_rate": np.zeros((n_scen_vd, n_cal_vd, n_seed_vd), dtype=float),
            "coverage_rate": np.zeros((n_scen_vd, n_cal_vd, n_seed_vd), dtype=float),
            "cond_accepted_error_risk": np.zeros((n_scen_vd, n_cal_vd, n_seed_vd), dtype=float),
            "total_sensor_energy_mj": np.zeros((n_scen_vd, n_cal_vd, n_seed_vd), dtype=float),
        }
        for s_i in range(n_scen_vd):
            for r_i in range(n_seed_vd):
                bm, out = vd_trajs[(m, s_i, r_i)]
                for c_i in range(n_cal_vd):
                    qv = vd_q[(m, c_i)]
                    ev = evaluate_frozen_fn(m, bm, out, qv, is_verified=is_ver)
                    tensors["completion_rate"][s_i, c_i, r_i] = ev.completion_rate
                    tensors["coverage_rate"][s_i, c_i, r_i] = ev.coverage_rate if is_ver else 0.0
                    tensors["cond_accepted_error_risk"][s_i, c_i, r_i] = (
                        ev.cond_accepted_error_risk if np.isfinite(ev.cond_accepted_error_risk) else 0.0
                    )
                    tensors["total_sensor_energy_mj"][s_i, c_i, r_i] = ev.total_sensor_energy_mj
                    # ver1.11 M3 Fix: Archive ALL 100 scenarios x 5 calibrators x 4 seeds = 2,000 rows/policy (8,000 total)
                    # so Table IX (ANOVA) is 100% recomputable to machine precision directly from exp1g_vardecomp_raw.csv!
                    vd_raw.append({
                        "method": m, "scenario_idx": s_i, "cal_idx": c_i, "planner_seed_idx": r_i,
                        "q_hat": qv if is_ver else float("nan"),
                        "completion_rate": ev.completion_rate,
                        "coverage_rate": ev.coverage_rate if is_ver else float("nan"),
                        "cond_risk": ev.cond_accepted_error_risk,
                        "sensor_energy_mj": ev.total_sensor_energy_mj,
                    })

        for met_name, Y in tensors.items():
            if (not is_ver) and met_name == "coverage_rate":
                continue
            comp = compute_shared_trajectory_variance_components(Y)
            row_out = {"method": m, "metric": met_name}
            for k, v in comp.items():
                if k not in ("ss_total_check_err", "ss_total"):
                    row_out[k] = v
            vd_rows.append(row_out)

    pd.DataFrame(vd_raw).to_csv(os.path.join(data_dir, "exp1g_vardecomp_raw.csv"), index=False)
    df_vd = pd.DataFrame(vd_rows)
    df_vd.to_csv(os.path.join(data_dir, "exp1g_variance_decomposition.csv"), index=False)
    print("--- [ver1.10 / M4] 20-Bank Generalization Summary (400 Scenarios) ---")
    print(df_gen[["method", "completion_mean", "completion_bank_sd", "coverage_mean", "risk_mean", "delta_gated_minus_method", "delta_ci95_low", "delta_ci95_high"]].to_string(index=False))
    print("--- [ver1.10 / M4] 3-Way Variance Decomposition Summary ---")
    print(df_vd[df_vd["metric"].isin(["completion_rate", "coverage_rate"])][["method", "metric", "sd_scenario", "sd_calibrator", "sd_planner_seed", "pct_var_scenario", "pct_var_calibrator", "pct_var_planner_seed"]].to_string(index=False))
    return df_gen, df_vd


# ==============================================================================
# 3. M4.2 & Sec. 7.3 CEM Hyperparameter & Eval-Scaled Cost Sensitivity (`Exp 1H`)
# ==============================================================================
def _cem_cal_worker(args):
    cfg_label, g_val, pop_val, elite_val, scale_cost, m_name, s_i, cal_seed = args
    cprof = CEMPlannerProfile(
        n_generations=g_val, pop_size=pop_val, elite_frac=elite_val, scale_cost_by_evals=scale_cost
    )
    v_cal, _ = calibrate_policy_dtm_cp(
        m_name, np.random.default_rng(cal_seed), n_cal_scenarios=80, n_targets=80, alpha=0.10, cem_profile=cprof
    )
    return cfg_label, m_name, s_i, float(v_cal.q_hat)


def _cem_traj_worker(args):
    cfg_label, g_val, pop_val, elite_val, scale_cost, m_name, t, seed = args
    cprof = CEMPlannerProfile(
        n_generations=g_val, pop_size=pop_val, elite_frac=elite_val, scale_cost_by_evals=scale_cost
    )
    v_eval = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v_eval.q_hat = 1.65
    m_off = {"CEM-Unverified": 15, "RA-LOC-Full-CEM": 15, "RA-LOC-Gated-CEM": 16}[m_name]
    sc = generate_scenario(
        np.random.default_rng(seed + 1000 + t),
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
    )
    bm, out, _ = run_method_on_scenario(
        m_name, sc, v_eval, np.random.default_rng(seed + 5000 + t * 43 + m_off),
        cem_profile=cprof, return_node_logs=True,
    )
    return cfg_label, m_name, t, bm, out


def run_exp1h_cem_hyperparameter_sensitivity(
    data_dir: str, evaluate_frozen_fn, seed: int = 2026
) -> pd.DataFrame:
    print("\n[ver1.11 / M2 & 7.3] Running aligned CEM hyperparameter & eval-scaled cost sensitivity (Exp 1H)...")
    cem_configs = [
        ("Default (G=3, N=20, rho=0.25, Fixed)", 3, 20, 0.25, False),
        ("More Gens (G=5, N=20, rho=0.25, Fixed)", 5, 20, 0.25, False),
        ("Deep Gens (G=10, N=20, rho=0.25, Fixed)", 10, 20, 0.25, False),
        ("Larger Pop (G=3, N=50, rho=0.25, Fixed)", 3, 50, 0.25, False),
        ("Heavy CEM (G=5, N=50, rho=0.25, Fixed)", 5, 50, 0.25, False),
        ("Tight Elite (G=3, N=20, rho=0.10, Fixed)", 3, 20, 0.10, False),
        ("Wide Elite (G=3, N=20, rho=0.50, Fixed)", 3, 20, 0.50, False),
        ("Eval-Scaled Cost (G=5, N=50, 4.17x Lat/E)", 5, 50, 0.25, True),
    ]
    cem_methods = ["CEM-Unverified", "RA-LOC-Full-CEM", "RA-LOC-Gated-CEM"]
    cal_seeds = [2026, 2126, 2226, 2326, 2426]

    q_map: Dict[Tuple[str, str, int], float] = {}
    p1f_sp = os.path.join(data_dir, "exp1f_cem_and_naive_cal_splits.csv")
    if os.path.exists(p1f_sp):
        df_1f_sp = pd.read_csv(p1f_sp)
        for m in ("RA-LOC-Full-CEM", "RA-LOC-Gated-CEM"):
            for _, r in df_1f_sp[df_1f_sp["method"] == m].iterrows():
                q_map[("Default (G=3, N=20, rho=0.25, Fixed)", m, int(r["cal_split"]))] = float(r["q_hat_ext_090"])

    cal_tasks = []
    for cfg_lbl, g_v, pop_v, el_v, sc_c in cem_configs:
        for m in ("RA-LOC-Full-CEM", "RA-LOC-Gated-CEM"):
            for s_i in range(5):
                if (cfg_lbl, m, s_i) not in q_map:
                    cseed = cal_seeds[s_i] + (230000 if "Full" in m else 240000)
                    cal_tasks.append((cfg_lbl, g_v, pop_v, el_v, sc_c, m, s_i, cseed))

    if cal_tasks:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for cfg_lbl, m, s_i, qv in ex.map(_cem_cal_worker, cal_tasks):
                q_map[(cfg_lbl, m, s_i)] = qv

    traj_tasks = [
        (cfg_lbl, g_v, pop_v, el_v, sc_c, m, t, seed)
        for cfg_lbl, g_v, pop_v, el_v, sc_c in cem_configs
        for m in cem_methods
        for t in range(20)
    ]
    traj_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for cfg_lbl, m, t, bm, out in ex.map(_cem_traj_worker, traj_tasks):
            traj_map[(cfg_lbl, m, t)] = (bm, out)

    raw_recs = []
    for cfg_lbl, g_v, pop_v, el_v, sc_c in cem_configs:
        for m in cem_methods:
            is_ver = m != "CEM-Unverified"
            splits_to_run = [0] if not is_ver else list(range(5))
            for s_i in splits_to_run:
                qv = q_map[(cfg_lbl, m, s_i)] if is_ver else 1.65
                for t in range(20):
                    bm_base, out = traj_map[(cfg_lbl, m, t)]
                    bm = evaluate_frozen_fn(m, bm_base, out, qv, is_verified=is_ver)
                    raw_recs.append({
                        "cem_config": cfg_lbl,
                        "n_generations": g_v,
                        "pop_size": pop_val if False else pop_v,
                        "elite_frac": el_v,
                        "scale_cost_by_evals": sc_c,
                        "method": m,
                        "trial": t,
                        "cal_split": s_i,
                        "q_hat": qv if is_ver else float("nan"),
                        "completion_rate": bm.completion_rate,
                        "coverage_rate": bm.coverage_rate if is_ver else float("nan"),
                        "n_accepted": bm.n_accepted,
                        "n_accepted_error": bm.n_accepted_error,
                        "n_reliable": bm.n_reliable,
                        "sensor_energy_mj": bm.total_sensor_energy_mj,
                        "edge_energy_mj": bm_base.total_edge_energy_mj,
                        "mean_latency_ms": bm_base.mean_latency_ms,
                        "avg_planner_calls": bm_base.avg_planner_calls,
                        "planner_timeout_rate": bm_base.planner_timeout_rate,
                        "entity_budget_viol_rate": bm_base.entity_budget_viol_rate,
                        "deadline_violation_rate": bm_base.deadline_violation_rate,
                    })

    df_raw = pd.DataFrame(raw_recs)
    df_raw.to_csv(os.path.join(data_dir, "exp1h_cem_trials_raw.csv"), index=False)

    sum_rows = []
    for cfg_lbl, g_v, pop_v, el_v, sc_c in cem_configs:
        for m in cem_methods:
            is_ver = m != "CEM-Unverified"
            sub = df_raw[(df_raw["cem_config"] == cfg_lbl) & (df_raw["method"] == m)]
            scen_comp = sub.groupby("trial")["completion_rate"].mean().values
            c_m, c_lo, c_hi = _t_ci95_vec(scen_comp)
            tot_a = int(sub["n_accepted"].sum())
            tot_e = int(sub["n_accepted_error"].sum())
            tot_rel = int(sub["n_reliable"].sum())
            tot_se = float(sub["sensor_energy_mj"].sum())
            qs_sp = sub.groupby("cal_split")["q_hat"].first().values if is_ver else np.array([np.nan])
            sp_comp = sub.groupby("cal_split")["completion_rate"].mean().values
            sum_rows.append({
                "cem_config": cfg_lbl,
                "n_generations": g_v,
                "pop_size": pop_v,
                "elite_frac": el_v,
                "n_evals_per_call": g_v * pop_v,
                "scale_cost_by_evals": sc_c,
                "method": m,
                "q_hat_mean": float(np.mean(qs_sp)) if is_ver else float("nan"),
                "q_hat_std": float(np.std(qs_sp, ddof=1)) if (is_ver and len(qs_sp) > 1) else float("nan"),
                "completion_rate": c_m,
                "completion_split_sd": float(np.std(sp_comp, ddof=1)) if len(sp_comp) > 1 else 0.0,
                "completion_ci95_low": c_lo,
                "completion_ci95_high": c_hi,
                "coverage_rate": float(sub["coverage_rate"].mean()) if is_ver else float("nan"),
                "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
                "energy_per_success_mj": float(tot_se / tot_rel) if tot_rel > 0 else float("nan"),
                "mean_edge_energy_mj": float(sub["edge_energy_mj"].mean()),
                "mean_latency_ms": float(sub["mean_latency_ms"].mean()),
                "avg_planner_calls": float(sub["avg_planner_calls"].mean()),
                "planner_timeout_rate": float(sub["planner_timeout_rate"].mean()),
                "entity_budget_viol_rate": float(sub["entity_budget_viol_rate"].mean()),
                "deadline_violation_rate": float(sub["deadline_violation_rate"].mean()),
            })

    df_1h = pd.DataFrame(sum_rows)
    df_1h.to_csv(os.path.join(data_dir, "exp1h_cem_sensitivity.csv"), index=False)
    print("--- [ver1.10 / M4.2] CEM Hyperparameter & Cost-Scaling Summary ---")
    print(df_1h[["cem_config", "method", "completion_rate", "coverage_rate", "pooled_cond_risk", "mean_latency_ms", "planner_timeout_rate", "entity_budget_viol_rate"]].to_string(index=False))
    return df_1h


# ==============================================================================
# 4. M2 Threat Model: Strategic `Greedy-Anchor-Drain` Adversary & Fair Quota (`Exp 6D`)
# ==============================================================================
def _adv_cal_worker(args):
    b_anc, m_name, s_i, cal_seed = args
    v_cal, _ = calibrate_policy_dtm_cp(
        m_name, np.random.default_rng(cal_seed), n_cal_scenarios=80, n_targets=80,
        alpha=0.10, anchor_budget_mj=b_anc,
    )
    return b_anc, m_name, s_i, float(v_cal.q_hat)


def _adv_traj_worker(args):
    b_anc, m_name, t = args
    v_eval = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
    v_eval.q_hat = 1.65
    m_off = {
        "AdvDrain-Unverified": 1,
        "RA-LOC-Full-AdvDrain": 2,
        "RA-LOC-Full-Quota-AdvDrain": 3,
        "RA-LOC-Gated-AdvDrain": 4,
        "RA-LOC-Quota-AdvDrain": 5,
        "RA-LOC-Gated": 8,
    }[m_name]
    sc = generate_scenario(
        np.random.default_rng(940000 + int(b_anc) * 100 + t),
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=b_anc, deadline_ms=480.0, prior_std_m=11.0,
    )
    bm, out, rlogs = run_method_on_scenario(
        m_name, sc, v_eval, np.random.default_rng(950000 + int(b_anc) * 100 + t * 43 + m_off),
        return_node_logs=True, return_round_logs=True,
    )
    assert out is not None and rlogs is not None
    jain_e = _jains_index(np.array([o.total_node_energy_mj for o in out]))
    n_q_rej = sum(1 for rl in rlogs if rl.shield_reason == "ANCHOR_FAIR_QUOTA_EXCEEDED")
    n_a_rej = sum(1 for rl in rlogs if rl.shield_reason == "ANCHOR_ENERGY_VIOLATION")
    return b_anc, m_name, t, bm, out, jain_e, n_q_rej, n_a_rej, max(1, len(rlogs))


def run_exp6d_adversarial_drain(data_dir: str, evaluate_frozen_fn) -> pd.DataFrame:
    print("\n[ver1.11 / M2 & m9] Running strategic Greedy-Anchor-Drain (lambda_min>=0.04) & fair-quota audit (Exp 6D)...")
    df_sp = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    q_nom_full = df_sp[df_sp["method"] == "RA-LOC-Full"].sort_values("cal_split")["q_hat_090"].values.tolist()
    q_nom_gated = df_sp[df_sp["method"] == "RA-LOC-Gated"].sort_values("cal_split")["q_hat_090"].values.tolist()

    eval_specs = [
        ("AdvDrain-Unverified", "Unver."),
        ("RA-LOC-Full-AdvDrain", "Deployed-Cal"),
        ("RA-LOC-Full-Quota-AdvDrain", "Deployed-Cal"),
        ("RA-LOC-Gated-AdvDrain", "Deployed-Cal"),
        ("RA-LOC-Quota-AdvDrain", "Deployed-Cal"),
        ("RA-LOC-Full-AdvDrain", "Matched"),
        ("RA-LOC-Full-Quota-AdvDrain", "Matched"),
        ("RA-LOC-Gated-AdvDrain", "Matched"),
        ("RA-LOC-Quota-AdvDrain", "Matched"),
        ("RA-LOC-Gated", "Matched"),
    ]
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    cal_tasks = []
    for b_anc in [26.0, 42.0]:
        for idx_m, (m, cm) in enumerate(eval_specs):
            if cm == "Matched":
                for s_i in range(5):
                    cal_tasks.append((b_anc, m, s_i, cal_seeds[s_i] + 960000 + int(b_anc) * 10 + idx_m * 100))

    q_matched: Dict[Tuple[float, str, int], float] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for b_anc, m, s_i, qv in ex.map(_adv_cal_worker, cal_tasks):
            q_matched[(b_anc, m, s_i)] = qv

    unique_methods = list(dict.fromkeys([m for m, _ in eval_specs]))
    traj_tasks = [(b_anc, m, t) for b_anc in [26.0, 42.0] for m in unique_methods for t in range(12)]
    traj_map = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for b_anc, m, t, bm, out, jain_e, n_q_rej, n_a_rej, tot_r in ex.map(_adv_traj_worker, traj_tasks):
            traj_map[(b_anc, m, t)] = (bm, out, jain_e, n_q_rej, n_a_rej, tot_r)

    raw_recs = []
    for b_anc in [26.0, 42.0]:
        for m, cm in eval_specs:
            is_ver = m != "AdvDrain-Unverified"
            splits = [0] if not is_ver else list(range(5))
            for s_i in splits:
                if not is_ver:
                    qv = 1.65
                elif cm == "Matched":
                    qv = q_matched[(b_anc, m, s_i)]
                else:
                    qv = q_nom_full[s_i] if "Full" in m else q_nom_gated[s_i]
                for t in range(12):
                    bm_base, out, jain_e, n_q_rej, n_a_rej, tot_r = traj_map[(b_anc, m, t)]
                    bm = evaluate_frozen_fn(m, bm_base, out, qv, is_verified=is_ver)
                    rel_flags = [
                        (
                            (o.has_estimate if not is_ver else (o.has_estimate and np.isfinite(qv) and qv * o.uncertainty_scale_m <= 2.6 and o.residual_score_m <= 1.65))
                            and (o.error_m <= 2.6)
                            and (not o.node_budget_violated)
                            and (not o.anchor_budget_violated_on_node)
                            and (not o.deadline_violated)
                        )
                        for o in out
                    ]
                    early_c = float(np.mean(rel_flags[:40]))
                    late_c = float(np.mean(rel_flags[40:]))
                    raw_recs.append({
                        "anchor_budget_mj": b_anc,
                        "method": m,
                        "cal_mode": cm,
                        "trial": t,
                        "cal_split": s_i,
                        "q_hat": qv if is_ver else float("nan"),
                        "completion_rate": bm.completion_rate,
                        "acceptance_rate": bm.acceptance_rate,
                        "abstention_rate": 1.0 - bm.acceptance_rate,
                        "coverage_rate": bm.coverage_rate if is_ver else float("nan"),
                        "n_accepted": bm.n_accepted,
                        "n_accepted_error": bm.n_accepted_error,
                        "early_half_completion": early_c,
                        "late_half_completion": late_c,
                        "early_minus_late_gap": early_c - late_c,
                        "jains_energy_fairness": jain_e,
                        "entity_budget_viol_rate": bm_base.entity_budget_viol_rate,
                        "node_budget_viol_rate": bm_base.node_budget_viol_rate,
                        "deadline_violation_rate": bm_base.deadline_violation_rate,
                        "quota_rej_count": n_q_rej,
                        "anchor_rej_count": n_a_rej,
                        "total_rounds": tot_r,
                    })

    df_raw = pd.DataFrame(raw_recs)
    df_raw.to_csv(os.path.join(data_dir, "exp6d_adversarial_trials_raw.csv"), index=False)

    rows = []
    for b_anc in [26.0, 42.0]:
        for m, cm in eval_specs:
            is_ver = m != "AdvDrain-Unverified"
            sub = df_raw[(df_raw["anchor_budget_mj"] == b_anc) & (df_raw["method"] == m) & (df_raw["cal_mode"] == cm)]
            scen_comp = sub.groupby("trial")["completion_rate"].mean().values
            scen_gap = sub.groupby("trial")["early_minus_late_gap"].mean().values
            c_m, c_lo, c_hi = _t_ci95_vec(scen_comp)
            g_m, g_lo, g_hi = _t_ci95_vec(scen_gap)
            tot_a = int(sub["n_accepted"].sum())
            tot_e = int(sub["n_accepted_error"].sum())
            tot_rnds = int(sub["total_rounds"].sum())
            rows.append({
                "regime": f"Severe Contention (B_anc={int(b_anc)}mJ)" if b_anc < 35 else f"Tight Contention (B_anc={int(b_anc)}mJ)",
                "anchor_budget_mj": b_anc,
                "method": m,
                "cal_mode": cm,
                "q_hat_mean": float(sub.groupby("cal_split")["q_hat"].first().mean()) if is_ver else float("nan"),
                "completion_rate": c_m,
                "completion_ci95_low": c_lo,
                "completion_ci95_high": c_hi,
                "acceptance_rate": float(sub["acceptance_rate"].mean()),
                "abstention_rate": float(sub["abstention_rate"].mean()),
                "coverage_rate": float(sub["coverage_rate"].mean()) if is_ver else float("nan"),
                "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
                "early_half_completion": float(sub["early_half_completion"].mean()),
                "late_half_completion": float(sub["late_half_completion"].mean()),
                "early_minus_late_gap": g_m,
                "gap_ci95_low": g_lo,
                "gap_ci95_high": g_hi,
                "jains_energy_fairness": float(sub["jains_energy_fairness"].mean()),
                "entity_budget_viol_rate": float(sub["entity_budget_viol_rate"].mean()),
                "deadline_violation_rate": float(sub["deadline_violation_rate"].mean()),
                "quota_shield_rej_rate": float(sub["quota_rej_count"].sum() / max(1, tot_rnds)),
                "anchor_shield_rej_rate": float(sub["anchor_rej_count"].sum() / max(1, tot_rnds)),
            })

    df_6d = pd.DataFrame(rows)
    df_6d.to_csv(os.path.join(data_dir, "exp6d_adversarial_drain.csv"), index=False)
    print("--- [ver1.10 / M2] Strategic Adversarial Drain & Fair Quota Summary ---")
    print(df_6d[["regime", "method", "cal_mode", "completion_rate", "coverage_rate", "early_half_completion", "late_half_completion", "early_minus_late_gap", "entity_budget_viol_rate"]].to_string(index=False))
    return df_6d


# ==============================================================================
# 5. ver1.14 R1 & R2 Real OS-Level Subprocess Watchdog, Cryptographic Request-Bound
#    Binary Ingress, Multi-Session Paced/Burst Workload & Per-Stage Hybrid Audit (`Exp 6E`)
# ==============================================================================
def run_exp6e_os_watchdog_microbench(
    data_dir: str,
    seed: int = 2026,
    n_sessions: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(
        f"\n[ver1.14 / R1 & R2] Running cryptographic request-bound binary IPC microbenchmark "
        f"(paced 25 ms vs. 0 ms burst + staggered reply attribution) & {n_sessions}-session x 5-config "
        f"400-node hybrid audit (Exp 6E)...",
        flush=True,
    )
    timeout_ms = 90.0
    plan_ok = {
        "anchor_indices": [0, 1, 2, 3],
        "modality": "ToA",
        "solver": "Huber-IRLS",
        "use_coop": False,
        "coop_node_idx": None,
    }
    plan_stale_b = {
        "anchor_indices": [4, 5, 6, 7],
        "modality": "ToA",
        "solver": "WLS",
        "use_coop": False,
        "coop_node_idx": None,
    }
    plan_next_c = {
        "anchor_indices": [8, 9, 10, 11],
        "modality": "ToA",
        "solver": "Huber-IRLS",
        "use_coop": False,
        "coop_node_idx": None,
    }

    # Part 1: 15-mode microbenchmark explicitly documenting `inter_call_gap_ms` (25 ms paced vs. 0 ms burst)
    # and covering all 3 layers: (1) bounded 2 KiB framing, (2) cryptographic req_id attribution (R2), (3) schema/depth
    modes = [
        ("WarmStandby: Normal-Fast (12 ms JSON)", True, "normal", 12.0, 50, 0.0),
        ("WarmStandby: Normal-NearBudget (65 ms JSON)", True, "normal", 65.0, 50, 0.0),
        ("WarmStandby: Split-Chunk-Valid (2 writes, 8 ms)", True, "split_chunk_valid", 8.0, 40, 0.0),
        ("WarmStandby: CPU-InfiniteLoop (25 ms Paced)", True, "cpu_hang", 0.0, 40, 25.0),
        ("WarmStandby: CPU-InfiniteLoop (0 ms Burst)", True, "cpu_hang", 0.0, 24, 0.0),
        ("WarmStandby: SleepHang (5000 ms, 25 ms Paced)", True, "sleep_hang", 5000.0, 30, 25.0),
        ("WarmStandby: InBounds-DeepNested (146 B, depth=64)", True, "deep_nested_inbounds", 0.0, 50, 0.0),
        ("WarmStandby: Oversize-Line (64 KiB + \\n, 25 ms Paced)", True, "oversize_newline", 0.0, 30, 25.0),
        ("WarmStandby: Oversize-Stream-NoNewline (64 KiB, 25 ms Paced)", True, "oversize_no_newline", 0.0, 30, 25.0),
        ("WarmStandby: Oversize-Stream-NoNewline (64 KiB, 0 ms Burst)", True, "oversize_no_newline", 0.0, 20, 0.0),
        ("WarmStandby: Multiline-Flood (64 lines, 25 ms Paced)", True, "multiline_flood", 0.0, 30, 25.0),
        ("WarmStandby: Staggered-Extra-Reply (R1->35ms B->R2)", True, "staggered_r2_pair", 0.0, 30, 25.0),
        ("WarmStandby: Forged-ReqID-Header", True, "forged_req_id", 0.0, 30, 25.0),
        ("WarmStandby: Invalid-UTF8-Bytes", True, "invalid_utf8", 0.0, 30, 25.0),
        ("WarmStandby: Unexpected-Worker-EOF", True, "unexpected_eof", 0.0, 30, 25.0),
        ("SyncColdRespawn: CPU-InfiniteLoop (25 ms Paced)", False, "cpu_hang", 0.0, 30, 25.0),
    ]
    raw_rows, sum_rows = [], []
    for mode_label, use_ws, m_code, d_ms, n_rep, gap_ms in modes:
        # Fresh executor per microbenchmark mode so cross-mode standby depletion never contaminates measurements
        ex_cur = SubprocessWatchdogExecutor(use_warm_standby=use_ws, standby_pool_size=3)
        try:
            wall_l, ext_l, diff_l, over_l, rec_l, buf_l, killed_l, valid_l, hit_l, rot_l = (
                [], [], [], [], [], [], [], [], [], []
            )
            for rep in range(n_rep):
                if m_code == "staggered_r2_pair":
                    # Step 1: Request 1 emits valid A immediately, schedules delayed unsolicited B (+35 ms)
                    p1, _, _, st1, _, _ = ex_cur.invoke(
                        {
                            "mode": "staggered_extra_reply",
                            "plan_obj": plan_ok,
                            "extra_plan_obj": plan_stale_b,
                            "stagger_ms": 35.0,
                            "hold_after_extra_ms": 120.0,
                            "echo_stale_req_id": (rep % 2 == 0),
                        },
                        timeout_ms=timeout_ms,
                        n_anchors=16,
                        n_targets=80,
                    )
                    assert p1 is not None and st1 == "VALID_JSON", f"Staggered R1 failed: {st1}"
                    # Step 2: Immediate Request 2 MUST reject delayed B (0% misattribution) and rotate tainted worker!
                    t_ext0 = time.perf_counter()
                    plan, wall_ms, over_ms, st, _, was_killed = ex_cur.invoke(
                        {"mode": "normal", "delay_ms": 6.0, "plan_obj": plan_next_c},
                        timeout_ms=timeout_ms,
                        n_anchors=16,
                        n_targets=80,
                    )
                    ext_ms = (time.perf_counter() - t_ext0) * 1000.0
                    assert plan is None and st == "IPC_REQUEST_ID_MISMATCH", f"R2 probe accepted stale reply!: {plan} {st}"
                else:
                    req = {"mode": m_code, "delay_ms": d_ms, "plan_obj": plan_ok}
                    t_ext0 = time.perf_counter()
                    plan, wall_ms, over_ms, st, _, was_killed = ex_cur.invoke(
                        req, timeout_ms=timeout_ms, n_anchors=16, n_targets=80
                    )
                    ext_ms = (time.perf_counter() - t_ext0) * 1000.0

                tel = ex_cur.last_call_telemetry
                rec_ms = float(tel.get("recovery_ms", 0.0))
                pk_b = int(tel.get("peak_buffered_bytes", 0))
                w_rot = bool(tel.get("worker_rotated", False))
                s_hit = bool(tel.get("standby_hit", False))
                t_diff = abs(ext_ms - wall_ms)
                wall_l.append(wall_ms)
                ext_l.append(ext_ms)
                diff_l.append(t_diff)
                over_l.append(over_ms)
                rec_l.append(rec_ms)
                buf_l.append(pk_b)
                killed_l.append(1.0 if (was_killed or "TIMEOUT" in st) else 0.0)
                valid_l.append(1.0 if plan is not None else 0.0)
                rot_l.append(1.0 if w_rot else 0.0)
                if w_rot and use_ws:
                    hit_l.append(1.0 if s_hit else 0.0)
                raw_rows.append({
                    "fault_mode": mode_label,
                    "use_warm_standby": use_ws,
                    "inter_call_gap_ms": gap_ms,
                    "rep": rep,
                    "timeout_budget_ms": timeout_ms,
                    "wall_clock_ms": wall_ms,
                    "external_wall_ms": ext_ms,
                    "abs_timing_diff_ms": t_diff,
                    "os_overrun_ms": over_ms,
                    "recovery_handoff_ms": rec_ms,
                    "standby_hit": s_hit,
                    "worker_rotated": w_rot,
                    "peak_buffered_bytes": pk_b,
                    "status": st,
                    "was_preempted": bool(was_killed or "TIMEOUT" in st),
                    "valid_plan": plan is not None,
                })
                if gap_ms > 0.0:
                    time.sleep(gap_ms / 1000.0)

            sum_rows.append({
                "fault_mode": mode_label,
                "use_warm_standby": use_ws,
                "inter_call_gap_ms": gap_ms,
                "n_invocations": n_rep,
                "timeout_budget_ms": timeout_ms,
                "mean_wall_ms": float(np.mean(wall_l)),
                "p95_wall_ms": float(np.percentile(wall_l, 95)),
                "max_wall_ms": float(np.max(wall_l)),
                "mean_external_wall_ms": float(np.mean(ext_l)),
                "max_abs_timing_diff_ms": float(np.max(diff_l)),
                "mean_os_overrun_ms": float(np.mean(over_l)),
                "p95_os_overrun_ms": float(np.percentile(over_l, 95)),
                "max_os_overrun_ms": float(np.max(over_l)),
                "mean_recovery_ms": float(np.mean(rec_l)),
                "standby_hit_rate_on_rot": float(np.mean(hit_l)) if hit_l else (1.0 if use_ws else 0.0),
                "worker_rotation_rate": float(np.mean(rot_l)),
                "max_peak_buffered_bytes": int(np.max(buf_l)),
                "preemption_rate": float(np.mean(killed_l)),
                "valid_parse_rate": float(np.mean(valid_l)),
            })
        finally:
            ex_cur.close()

    df_micro_raw = pd.DataFrame(raw_rows)
    df_micro_raw.to_csv(os.path.join(data_dir, "exp6e_os_watchdog_raw.csv"), index=False)
    df_micro = pd.DataFrame(sum_rows)
    df_micro.to_csv(os.path.join(data_dir, "exp6e_os_watchdog_microbench.csv"), index=False)

    # Calibrate OS timeout-preemption overrun padding from the symmetric 25-ms paced timeout-preemption rows
    # (`CPU-InfiniteLoop` & `SleepHang`), plus explicit +10.0 ms host-CPython RANSAC/IRLS solver margin.
    ws_paced_to = df_micro[
        (df_micro["use_warm_standby"] == True)
        & (df_micro["inter_call_gap_ms"] >= 20.0)
        & (df_micro["fault_mode"].str.contains("CPU-InfiniteLoop|SleepHang"))
    ]
    cs_paced_to = df_micro[df_micro["use_warm_standby"] == False]
    warm_max_over_ms = float(ws_paced_to["max_os_overrun_ms"].max())
    cold_max_over_ms = float(cs_paced_to["max_os_overrun_ms"].max())
    host_py_solver_margin_ms = 10.0
    warm_os_pad_only_ms = float(np.ceil(warm_max_over_ms))
    cold_os_pad_only_ms = float(np.ceil(cold_max_over_ms))
    warm_pad_ms = float(warm_os_pad_only_ms + host_py_solver_margin_ms)
    cold_pad_ms = float(cold_os_pad_only_ms + host_py_solver_margin_ms)

    df_sp = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    q_gated_0 = float(df_sp[(df_sp["method"] == "RA-LOC-Gated") & (df_sp["cal_split"] == 0)]["q_hat_090"].iloc[0])

    # Pre-generate 5 scenarios and a strictly EXOGENOUS `(scenario_idx, target_idx, rnd)` fault/delay schedule
    # completely decoupled from RF measurement RNG and proposal RNG (ver1.14 R1.1 & R1.2 FIX)
    scenarios_5 = []
    exog_fault_sched: Dict[Tuple[int, int, int], Tuple[str, float]] = {}
    for t in range(5):
        sc = generate_scenario(
            np.random.default_rng(seed + 1000 + t),
            n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
            deadline_ms=165.0,
        )
        scenarios_5.append(sc)
        rng_flt = np.random.default_rng(seed + 77000 + t)
        for i in range(80):
            for rnd in (1, 2):
                u_f = float(rng_flt.random())
                d_norm = float(rng_flt.uniform(10.0, 28.0))
                if u_f < 0.35:
                    f_m = "cpu_hang"
                elif u_f < 0.41:
                    f_m = "deep_nested_inbounds"
                elif u_f < 0.45:
                    f_m = "oversize_no_newline"
                elif u_f < 0.48:
                    f_m = "forged_req_id"
                else:
                    f_m = "normal"
                exog_fault_sched[(t, i, rnd)] = (f_m, d_norm)

    # Part 2: 5-Configuration x `n_sessions` Independent OS Sessions x 400-Node Hybrid Tight-Deadline Audit
    # Rows 1-4 share the EXACT same symmetric `inter_node_gap_ms = 10.0 ms` arrival pacing;
    # Row 5 evaluates `inter_node_gap_ms = 0.0 ms` continuous back-to-back burst stress (zero replenishment slack).
    configs_5 = [
        ("Sync Cold-Respawn, Unpadded (34.0 ms, Paced 10 ms)", False, 0.0, 0.0, 10.0),
        (f"Sync Cold-Respawn, Spawn-Padded (34.0+{cold_pad_ms:.0f} ms, Paced 10 ms)", False, cold_os_pad_only_ms, host_py_solver_margin_ms, 10.0),
        ("Warm-Standby Pool, Unpadded (34.0 ms, Paced 10 ms)", True, 0.0, 0.0, 10.0),
        (f"Warm-Standby Pool, Padded (34.0+{warm_pad_ms:.0f} ms, Paced 10 ms)", True, warm_os_pad_only_ms, host_py_solver_margin_ms, 10.0),
        (f"Warm-Standby Pool, Padded (34.0+{warm_pad_ms:.0f} ms, 0 ms Burst)", True, warm_os_pad_only_ms, host_py_solver_margin_ms, 0.0),
    ]

    e2e_rows, session_rows, node_audit_rows, call_event_rows = [], [], [], []
    usp_helper = UntrustedStochasticPlanner(PlannerProfile())
    from wsn_env import simulate_range_measurement, run_solver

    for cfg_name, use_ws_cfg, os_pad_ms, py_sol_pad_ms, node_gap_ms in configs_5:
        extra_pad_ms = os_pad_ms + py_sol_pad_ms
        sess_dl_rates, sess_comp_rates, sess_cov_rates, sess_calls, sess_kills, sess_misses = (
            [], [], [], [], [], []
        )
        all_hyb_ms, all_host_ms, all_rad_ms, all_over_ms, all_ipc_diffs = [], [], [], [], []
        all_acc, all_rel, all_cov, all_ent_v, all_dl_v, all_host_dl_v, all_fb, all_nodes = (
            0, 0, 0, 0, 0, 0, 0, 0
        )
        all_rot_hits, all_rot_total = 0, 0

        for sess_idx in range(n_sessions):
            # Independent OS process session: fresh SubprocessWatchdogExecutor spawned and torn down per session!
            ex_sess = SubprocessWatchdogExecutor(use_warm_standby=use_ws_cfg, standby_pool_size=3)
            s_nodes, s_rel, s_acc, s_cov, s_dl_v, s_host_dl_v, s_ent_v, s_calls, s_kills, s_fb, s_hits, s_misses = (
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            )
            s_hyb_l, s_host_l = [], []
            try:
                for t, sc in enumerate(scenarios_5):
                    rng_rf = np.random.default_rng(seed + 9000 + t)
                    rng_prop = np.random.default_rng(seed + 88000 + t)
                    v = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
                    v.q_hat = q_gated_0
                    anc_used = np.zeros(16, dtype=float)
                    node_used = np.zeros(80, dtype=float)
                    elig_nb: Dict[int, Tuple[np.ndarray, float]] = {}

                    for i in range(80):
                        s_nodes += 1
                        all_nodes += 1
                        b_i = float(sc.node_budgets_mj[i])
                        d_i = float(sc.deadlines_ms[i])
                        est_pos = sc.prior_positions[i].copy()
                        sim_radio_ms = 0.0
                        stage0_host_ms = 0.0
                        stage1_prep_ms = 0.0
                        node_ipc_rep_ms = 0.0
                        node_ipc_ext_ms = 0.0
                        node_rec_ms = 0.0
                        stage1_sh_sol_ms = 0.0
                        cert_host_ms = 0.0
                        node_peak_buf = 0
                        node_calls = 0
                        node_kills = 0
                        node_hits = 0
                        node_misses = 0
                        node_fb = 0
                        round_traces: List[str] = []
                        exog_traces: List[str] = []
                        has_est = False
                        last_res, last_scale = float("inf"), float("inf")
                        ref_l, rng_l, sig_l, q_anc = [], [], [], []

                        # Full-node host wall-clock timer surrounding the entire gateway execution path
                        t_node0 = time.perf_counter()

                        # Stage 0 fast-path
                        t_s0 = time.perf_counter()
                        cir_w = 1.0 / (0.20 + sc.cir_skew_matrix[i])
                        avail = [a for a in range(16) if (sc.anchor_budgets_mj[a] - anc_used[a]) >= MODALITIES["ToA"].e_anchor_mj]
                        cur_hybrid_ms = (time.perf_counter() - t_node0) * 1000.0 + sim_radio_ms
                        if avail and (d_i - cur_hybrid_ms) >= RULE_CPU_MS + SHIELD_WORST_CPU_MS:
                            ancs = select_d_optimal_anchors(est_pos, avail, sc.anchors, min(4, len(avail)), link_weights=cir_w)
                            cur_hybrid_ms = (time.perf_counter() - t_node0) * 1000.0 + sim_radio_ms
                            sh0 = v.shield_plan(
                                LocalizationPlan(ancs, "ToA", "Huber-IRLS"), sc, i,
                                b_i - node_used[i], sc.anchor_budgets_mj - anc_used, sc.node_budgets_mj - node_used,
                                d_i - cur_hybrid_ms, est_pos, q_anc, elig_nb, enable_fallback=True,
                            )
                            if sh0.approved_plan is not None:
                                sp0 = MODALITIES[sh0.approved_plan.modality]
                                for a in sh0.approved_plan.anchor_indices:
                                    meas, sig = simulate_range_measurement(rng_rf, sc, i, a, sh0.approved_plan.modality)
                                    ref_l.append(sc.anchors[a]); rng_l.append(meas); sig_l.append(sig); q_anc.append(a)
                                    anc_used[a] += sp0.e_anchor_mj
                                node_used[i] += len(sh0.approved_plan.anchor_indices) * sp0.e_node_mj
                                t_rad0 = sp0.latency_ms * (1.0 + 0.65 * max(0, len(sh0.approved_plan.anchor_indices) - 1))
                                est_pos, last_res, _, _ = run_solver(
                                    sh0.approved_plan.solver, np.array(ref_l), np.array(rng_l), np.array(sig_l), sc.field_size
                                )
                                sim_radio_ms += t_rad0
                                last_scale = v.compute_uncertainty_scale(est_pos, np.array(ref_l), np.array(sig_l), last_res)
                                has_est = True
                        stage0_host_ms = (time.perf_counter() - t_s0) * 1000.0

                        # Stage 1 live OS subprocess calls if Stage 0 not yet stopped
                        for rnd in (1, 2):
                            if has_est and last_res <= TRAJ_STOP_RES_M and last_scale <= TRAJ_STOP_SCALE_M:
                                round_traces.append(f"R{rnd}:EARLY_STOPPED_DUAL_CRITERION")
                                break
                            rem_e = b_i - node_used[i]
                            cur_hybrid_ms = (time.perf_counter() - t_node0) * 1000.0 + sim_radio_ms
                            rem_t = d_i - cur_hybrid_ms
                            if rem_e < MODALITIES["RSSI"].e_node_mj or rem_t < SHIELD_WORST_CPU_MS:
                                round_traces.append(f"R{rnd}:BUDGET_OR_TIME_EXHAUSTED")
                                break
                            eff_reserve = MIN_FALLBACK_RESERVE_MS + extra_pad_ms
                            to_b = rem_t - eff_reserve
                            raw_plan = None
                            f_mode_exog, d_norm_exog = exog_fault_sched[(t, i, rnd)]
                            exog_traces.append(f"R{rnd}:{f_mode_exog}")

                            if to_b > 35.0:
                                s_calls += 1
                                node_calls += 1
                                t_prep0 = time.perf_counter()
                                p_nom, _, _, _, _, _ = usp_helper.propose_with_timeout(
                                    rng_prop, sc, i, est_pos, rem_e, sc.anchor_budgets_mj - anc_used,
                                    sc.node_budgets_mj - node_used, rem_t, q_anc, last_res, elig_nb, timeout_ms=None,
                                )
                                cur_hybrid_ms = (time.perf_counter() - t_node0) * 1000.0 + sim_radio_ms
                                to_b_eff = max(1.0, (d_i - cur_hybrid_ms) - eff_reserve)
                                prop_missing = bool(f_mode_exog == "normal" and p_nom is None)
                                eff_f_mode = "oversize_no_newline" if prop_missing else f_mode_exog
                                if eff_f_mode == "normal":
                                    req_live = {
                                        "mode": "normal",
                                        "delay_ms": d_norm_exog,
                                        "plan_obj": {
                                            "anchor_indices": [int(x) for x in p_nom.anchor_indices],
                                            "modality": p_nom.modality,
                                            "solver": p_nom.solver,
                                            "use_coop": bool(p_nom.use_coop),
                                            "coop_node_idx": int(p_nom.coop_node_idx) if p_nom.coop_node_idx is not None else None,
                                        },
                                    }
                                else:
                                    req_live = {"mode": eff_f_mode, "delay_ms": 0.0, "plan_obj": plan_ok}
                                stage1_prep_ms += (time.perf_counter() - t_prep0) * 1000.0

                                t_inv0 = time.perf_counter()
                                raw_plan, wall_ms, over_ms, st_live, _, was_k = ex_sess.invoke(
                                    req_live, timeout_ms=to_b_eff, n_anchors=16, n_targets=80
                                )
                                ext_inv_ms = (time.perf_counter() - t_inv0) * 1000.0
                                tel = ex_sess.last_call_telemetry
                                rec_c = float(tel.get("recovery_ms", 0.0))
                                pk_c = int(tel.get("peak_buffered_bytes", 0))
                                w_rot = bool(tel.get("worker_rotated", False))
                                s_hit = bool(tel.get("standby_hit", False))
                                s_miss = bool(tel.get("standby_miss", False))

                                node_ipc_rep_ms += wall_ms
                                node_ipc_ext_ms += ext_inv_ms
                                node_rec_ms += rec_c
                                node_peak_buf = max(node_peak_buf, pk_c)
                                if w_rot and use_ws_cfg:
                                    all_rot_total += 1
                                    if s_hit:
                                        node_hits += 1
                                        s_hits += 1
                                        all_rot_hits += 1
                                    if s_miss:
                                        node_misses += 1
                                        s_misses += 1
                                round_traces.append(f"R{rnd}:{st_live}")
                                all_ipc_diffs.append(abs(ext_inv_ms - wall_ms))
                                all_over_ms.append(over_ms)
                                if was_k or "TIMEOUT" in st_live:
                                    s_kills += 1
                                    node_kills += 1

                                call_event_rows.append({
                                    "session_idx": sess_idx,
                                    "reserve_policy": cfg_name,
                                    "use_warm_standby": use_ws_cfg,
                                    "inter_node_gap_ms": node_gap_ms,
                                    "scenario_idx": t,
                                    "target_idx": i,
                                    "round_idx": rnd,
                                    "scheduled_fault_mode": f_mode_exog,
                                    "proposal_missing": prop_missing,
                                    "effective_injected_mode": eff_f_mode,
                                    "timeout_budget_ms": round(to_b_eff, 3),
                                    "ipc_reported_ms": round(wall_ms, 3),
                                    "ipc_external_ms": round(ext_inv_ms, 3),
                                    "os_overrun_ms": round(over_ms, 3),
                                    "recovery_handoff_ms": round(rec_c, 3),
                                    "worker_gen_id": int(tel.get("worker_gen_id", 0)),
                                    "worker_rotated": w_rot,
                                    "standby_hit": s_hit,
                                    "standby_miss": s_miss,
                                    "req_id_verified": bool(tel.get("req_id_verified", False)),
                                    "peak_buffered_bytes": pk_c,
                                    "status": st_live,
                                })
                            else:
                                round_traces.append(f"R{rnd}:SKIPPED_INSUFFICIENT_TIMEOUT_SLACK")

                            t_sh1 = time.perf_counter()
                            cur_hybrid_ms = (time.perf_counter() - t_node0) * 1000.0 + sim_radio_ms
                            host_shield_guard_ms = SHIELD_WORST_CPU_MS + py_sol_pad_ms
                            if (d_i - cur_hybrid_ms) < host_shield_guard_ms - 1e-9:
                                stage1_sh_sol_ms += (time.perf_counter() - t_sh1) * 1000.0
                                break
                            cand_in = raw_plan if raw_plan is not None else LocalizationPlan([], "ToA", "Huber-IRLS")
                            sh1 = v.shield_plan(
                                cand_in, sc, i, b_i - node_used[i], sc.anchor_budgets_mj - anc_used,
                                sc.node_budgets_mj - node_used,
                                (d_i - cur_hybrid_ms) - py_sol_pad_ms,
                                est_pos, q_anc, elig_nb, enable_fallback=True,
                            )
                            if sh1.used_fallback:
                                s_fb += 1
                                all_fb += 1
                                node_fb += 1
                            if sh1.approved_plan is None:
                                stage1_sh_sol_ms += (time.perf_counter() - t_sh1) * 1000.0
                                break
                            ep = sh1.approved_plan
                            sp1 = MODALITIES[ep.modality]
                            for a in ep.anchor_indices:
                                meas, sig = simulate_range_measurement(rng_rf, sc, i, a, ep.modality)
                                ref_l.append(sc.anchors[a]); rng_l.append(meas); sig_l.append(sig); q_anc.append(a)
                                anc_used[a] += sp1.e_anchor_mj
                            t_rad1 = sp1.latency_ms * (1.0 + 0.65 * max(0, len(ep.anchor_indices) - 1)) if ep.anchor_indices else 0.0
                            e_own1 = len(ep.anchor_indices) * sp1.e_node_mj
                            if ep.use_coop and ep.coop_node_idx in elig_nb:
                                nb_p, nb_u = elig_nb[ep.coop_node_idx]
                                meas_c, sig_c = simulate_range_measurement(
                                    rng_rf, sc, i, -1, "Coop", coop_true_pos=sc.targets[ep.coop_node_idx],
                                    coop_uncertainty_proxy_m=nb_u, is_coop=True, coop_node_idx=ep.coop_node_idx,
                                )
                                ref_l.append(nb_p); rng_l.append(meas_c); sig_l.append(sig_c)
                                node_used[ep.coop_node_idx] += MODALITIES["Coop"].e_anchor_mj
                                e_own1 += MODALITIES["Coop"].e_node_mj
                                t_rad1 += MODALITIES["Coop"].latency_ms
                            node_used[i] += e_own1
                            est_pos, last_res, _, _ = run_solver(
                                ep.solver, np.array(ref_l), np.array(rng_l), np.array(sig_l), sc.field_size
                            )
                            sim_radio_ms += t_rad1
                            last_scale = v.compute_uncertainty_scale(est_pos, np.array(ref_l), np.array(sig_l), last_res)
                            has_est = True
                            stage1_sh_sol_ms += (time.perf_counter() - t_sh1) * 1000.0

                        t_cert0 = time.perf_counter()
                        if has_est and last_res <= COOP_ELIGIBLE_RES_M and last_scale <= COOP_ELIGIBLE_SCALE_M:
                            elig_nb[i] = (est_pos.copy(), last_scale)
                        cert = v.certify_estimate(
                            est_pos if has_est else None, np.array(ref_l) if has_est else None,
                            np.array(sig_l) if has_est else None, last_res, use_conformal=True, has_estimate=has_est,
                        )
                        cert_host_ms = (time.perf_counter() - t_cert0) * 1000.0

                        # End-to-end host gateway wall-clock time right after certification/abstention return
                        host_wall_ms = (time.perf_counter() - t_node0) * 1000.0
                        hybrid_total_ms = host_wall_ms + sim_radio_ms

                        # Symmetric inter-node arrival pacing applied IDENTICALLY across all paced configs (cold & warm)
                        if node_gap_ms > 0.0:
                            time.sleep(node_gap_ms / 1000.0)

                        err_m = float(np.linalg.norm(est_pos - sc.targets[i]))
                        cov = is_covered_extended(has_est, err_m, last_scale, q_gated_0)
                        dl_v = hybrid_total_ms > d_i + 1e-6
                        host_dl_v = host_wall_ms > d_i + 1e-6
                        if dl_v:
                            s_dl_v += 1
                            all_dl_v += 1
                        if host_dl_v:
                            s_host_dl_v += 1
                            all_host_dl_v += 1
                        if cov:
                            s_cov += 1
                            all_cov += 1
                        if cert.accepted:
                            s_acc += 1
                            all_acc += 1
                        is_rel = bool(cert.accepted and err_m <= 2.6 and (not dl_v) and (node_used[i] <= b_i + 1e-6))
                        if is_rel:
                            s_rel += 1
                            all_rel += 1

                        if not dl_v:
                            cause_tag = "NONE"
                        elif (not use_ws_cfg):
                            cause_tag = "SYNC_COLD_RESPAWN_BLOCKING"
                        elif node_misses > 0:
                            cause_tag = "STANDBY_POOL_DEPLETION_INLINE_SPAWN"
                        elif node_rec_ms > os_pad_ms and os_pad_ms > 0:
                            cause_tag = "OS_KILL_RECOVERY_TAIL_EXCEEDED_PAD"
                        elif stage0_host_ms + stage1_sh_sol_ms > 18.0:
                            cause_tag = "HOST_SOLVER_OR_OS_SCHED_SPIKE"
                        else:
                            cause_tag = "UNPADDED_KILL_OR_HOST_JITTER"

                        s_hyb_l.append(hybrid_total_ms)
                        s_host_l.append(host_wall_ms)
                        all_hyb_ms.append(hybrid_total_ms)
                        all_host_ms.append(host_wall_ms)
                        all_rad_ms.append(sim_radio_ms)
                        if not round_traces:
                            round_traces.append("STAGE0_ONLY")

                        node_audit_rows.append({
                            "session_idx": sess_idx,
                            "reserve_policy": cfg_name,
                            "use_warm_standby": use_ws_cfg,
                            "inter_node_gap_ms": node_gap_ms,
                            "min_fallback_reserve_ms": MIN_FALLBACK_RESERVE_MS,
                            "os_overrun_pad_ms": os_pad_ms,
                            "host_py_solver_margin_ms": py_sol_pad_ms,
                            "extra_os_pad_ms": extra_pad_ms,
                            "scenario_idx": t,
                            "target_idx": i,
                            "deadline_ms": round(d_i, 3),
                            "stage0_host_ms": round(stage0_host_ms, 3),
                            "stage1_prep_host_ms": round(stage1_prep_ms, 3),
                            "ipc_reported_ms": round(node_ipc_rep_ms, 3),
                            "ipc_external_ms": round(node_ipc_ext_ms, 3),
                            "recovery_handoff_ms": round(node_rec_ms, 3),
                            "stage1_shield_solver_ms": round(stage1_sh_sol_ms, 3),
                            "cert_host_ms": round(cert_host_ms, 3),
                            "host_gateway_wall_ms": round(host_wall_ms, 3),
                            "sim_radio_airtime_ms": round(sim_radio_ms, 3),
                            "hybrid_node_total_ms": round(hybrid_total_ms, 3),
                            "peak_buffered_bytes": node_peak_buf,
                            "planner_calls": node_calls,
                            "os_kills": node_kills,
                            "standby_hits": node_hits,
                            "standby_misses": node_misses,
                            "fallback_used": node_fb,
                            "exogenous_fault_trace": "|".join(exog_traces) if exog_traces else "NONE",
                            "round_status_trace": "|".join(round_traces),
                            "overrun_cause_tag": cause_tag,
                            "accepted": bool(cert.accepted),
                            "abstained": bool(not cert.accepted),
                            "covered": bool(cov),
                            "error_m": round(err_m, 4),
                            "deadline_violated": bool(dl_v),
                            "reliable": is_rel,
                        })

                    ent_v_sc = int(np.sum(node_used > sc.node_budgets_mj + 1e-6) + np.sum(anc_used > sc.anchor_budgets_mj + 1e-6))
                    s_ent_v += ent_v_sc
                    all_ent_v += ent_v_sc
            finally:
                ex_sess.close()

            s_dl_rate = float(s_dl_v / s_nodes)
            s_comp_rate = float(s_rel / s_nodes)
            s_cov_rate = float(s_cov / s_nodes)
            sess_dl_rates.append(s_dl_rate)
            sess_comp_rates.append(s_comp_rate)
            sess_cov_rates.append(s_cov_rate)
            sess_calls.append(s_calls)
            sess_kills.append(s_kills)
            sess_misses.append(s_misses)
            session_rows.append({
                "reserve_policy": cfg_name,
                "session_idx": sess_idx,
                "use_warm_standby": use_ws_cfg,
                "inter_node_gap_ms": node_gap_ms,
                "os_overrun_pad_ms": os_pad_ms,
                "host_py_solver_margin_ms": py_sol_pad_ms,
                "extra_os_pad_ms": extra_pad_ms,
                "n_targets": s_nodes,
                "os_subprocess_calls": s_calls,
                "os_preemptions_killed": s_kills,
                "standby_hits": s_hits,
                "standby_misses": s_misses,
                "fallback_activations": s_fb,
                "mean_host_wall_ms": float(np.mean(s_host_l)),
                "p95_hybrid_node_ms": float(np.percentile(s_hyb_l, 95)),
                "p99_hybrid_node_ms": float(np.percentile(s_hyb_l, 99)),
                "max_hybrid_node_ms": float(np.max(s_hyb_l)),
                "completion_rate": s_comp_rate,
                "coverage_rate": s_cov_rate,
                "abstention_rate": float(1.0 - (s_acc / s_nodes)),
                "entity_budget_viol_rate": float(s_ent_v / (5 * 96)),
                "host_only_deadline_viol_rate": float(s_host_dl_v / s_nodes),
                "hybrid_deadline_viol_rate": s_dl_rate,
                "hybrid_deadline_viol_count": s_dl_v,
            })

        e2e_rows.append({
            "reserve_policy": cfg_name,
            "use_warm_standby": use_ws_cfg,
            "inter_node_gap_ms": node_gap_ms,
            "min_fallback_reserve_ms": MIN_FALLBACK_RESERVE_MS,
            "os_overrun_pad_ms": os_pad_ms,
            "host_py_solver_margin_ms": py_sol_pad_ms,
            "extra_os_pad_ms": extra_pad_ms,
            "n_sessions": n_sessions,
            "n_targets_per_session": 400,
            "n_targets_total": all_nodes,
            "os_subprocess_calls_per_session": float(np.mean(sess_calls)),
            "os_subprocess_calls_total": int(np.sum(sess_calls)),
            "calls_per_node": float(np.sum(sess_calls) / all_nodes),
            "os_preemptions_killed_per_session": float(np.mean(sess_kills)),
            "os_preemptions_killed_total": int(np.sum(sess_kills)),
            "standby_hit_rate": float(all_rot_hits / all_rot_total) if all_rot_total > 0 else (1.0 if use_ws_cfg else 0.0),
            "standby_misses_per_session": float(np.mean(sess_misses)),
            "fallback_activations_total": all_fb,
            "max_observed_overrun_ms": float(np.max(all_over_ms)) if all_over_ms else 0.0,
            "max_ipc_timing_diff_ms": float(np.max(all_ipc_diffs)) if all_ipc_diffs else 0.0,
            "mean_host_wall_ms": float(np.mean(all_host_ms)),
            "mean_sim_radio_ms": float(np.mean(all_rad_ms)),
            "mean_hybrid_node_ms": float(np.mean(all_hyb_ms)),
            "p95_hybrid_node_ms": float(np.percentile(all_hyb_ms, 95)),
            "p99_hybrid_node_ms": float(np.percentile(all_hyb_ms, 99)),
            "max_hybrid_node_ms": float(np.max(all_hyb_ms)),
            "acceptance_rate": float(all_acc / all_nodes),
            "abstention_rate": float(1.0 - (all_acc / all_nodes)),
            "completion_rate": float(all_rel / all_nodes),
            "completion_session_sd": float(np.std(sess_comp_rates, ddof=1)) if n_sessions > 1 else 0.0,
            "coverage_rate": float(all_cov / all_nodes),
            "entity_budget_viol_rate": float(all_ent_v / (n_sessions * 5 * 96)),
            "host_only_deadline_viol_rate": float(all_host_dl_v / all_nodes),
            "hybrid_deadline_viol_rate": float(all_dl_v / all_nodes),
            "hybrid_deadline_viol_session_sd": float(np.std(sess_dl_rates, ddof=1)) if n_sessions > 1 else 0.0,
            "hybrid_deadline_viol_session_min": float(np.min(sess_dl_rates)),
            "hybrid_deadline_viol_session_max": float(np.max(sess_dl_rates)),
            "hybrid_deadline_viol_total_count": int(all_dl_v),
        })
        print(
            f"  [{cfg_name}] {n_sessions}x400 nodes: comp={all_rel/all_nodes*100:.2f}%, "
            f"hybrid_dl_viol={all_dl_v/all_nodes*100:.2f}% "
            f"(session range {np.min(sess_dl_rates)*100:.2f}%..{np.max(sess_dl_rates)*100:.2f}%, "
            f"misses/sess={np.mean(sess_misses):.1f})",
            flush=True,
        )

    pd.DataFrame(node_audit_rows).to_csv(os.path.join(data_dir, "exp6e_per_node_audit.csv"), index=False)
    pd.DataFrame(call_event_rows).to_csv(os.path.join(data_dir, "exp6e_per_call_events.csv"), index=False)
    pd.DataFrame(session_rows).to_csv(os.path.join(data_dir, "exp6e_sessions_raw.csv"), index=False)
    df_e2e = pd.DataFrame(e2e_rows)
    df_e2e.to_csv(os.path.join(data_dir, "exp6e_end2end_os_watchdog.csv"), index=False)

    print("--- [ver1.14 / R1 & R2] Cryptographic Request-Bound Binary IPC & OS Watchdog Microbenchmark ---")
    print(
        df_micro[
            ["fault_mode", "inter_call_gap_ms", "mean_wall_ms", "max_wall_ms", "max_abs_timing_diff_ms", "max_os_overrun_ms", "standby_hit_rate_on_rot", "max_peak_buffered_bytes"]
        ].to_string(index=False)
    )
    print(f"--- [ver1.14 / R1] {n_sessions}-Session x 5-Config 400-Node Hybrid Host-IPC + Simulated-RF Audit ---")
    print(
        df_e2e[
            ["reserve_policy", "os_subprocess_calls_per_session", "standby_misses_per_session", "p95_hybrid_node_ms", "p99_hybrid_node_ms", "completion_rate", "hybrid_deadline_viol_rate", "hybrid_deadline_viol_session_min", "hybrid_deadline_viol_session_max"]
        ].to_string(index=False)
    )
    return df_micro, df_e2e


# ==============================================================================
# 6. Fast Incremental Refresh of Exp 6A (Abstention) & Exp 6B (B_nom +/- 20%)
# ==============================================================================
def refresh_exp6a_and_exp6b_incremental(data_dir: str, evaluate_frozen_fn) -> None:
    print("\n[ver1.10 / M5.2 & m2] Refreshing Exp 6A abstention columns & appending Exp 6B B_nom +/-20% sweeps...")
    run_exp6a_scale_density_contention(data_dir, evaluate_frozen_fn)

    # Incremental update for Exp 6B: run ONLY the 2 new B_nom +/-20% specs if existing 11 specs are cached!
    cal_seeds = [2026, 2126, 2226, 2326, 2426]
    new_specs = [
        ("Node Energy Allowance -20% (B_nom=9.2mJ)", "Budget-Sweep", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 9.2),
        ("Node Energy Allowance +20% (B_nom=13.8mJ)", "Budget-Sweep", 1.0, 1.0, 1.0, 0.0, 1.0, None, {}, COOP_ELIGIBLE_RES_M, COOP_ELIGIBLE_SCALE_M, 2.6, 13.8),
    ]
    new_names = [s[0] for s in new_specs]

    tasks = []
    for idx_s, sp in enumerate(new_specs):
        p_name, mode_tag, e_sc, t_sc, ctrl_t_sc, arq_p, res_m, prof_kw, v_kw, cr, cs_v, r_req, b_nom = sp
        for s_i, cseed in enumerate(cal_seeds):
            tasks.append((p_name, mode_tag, s_i, cseed + 880000 + idx_s * 1000, e_sc, t_sc, ctrl_t_sc, arq_p, res_m, prof_kw, v_kw, cr, cs_v, r_req, b_nom))

    cal_rows_new, trial_rows_new = [], []
    with ProcessPoolExecutor(max_workers=min(N_WORKERS, 10)) as ex:
        for p_name, mode_tag, s_i, cal_seed, q_h, arr_sc, t_recs in ex.map(_exp6b_worker, tasks):
            for idx_c, sv in enumerate(arr_sc):
                cal_rows_new.append({
                    "perturbation": p_name, "category": mode_tag, "cal_split": s_i, "cal_seed": cal_seed,
                    "q_hat_090": float(q_h), "cal_scenario_idx": idx_c, "nonconformity_score": float(sv),
                })
            trial_rows_new.extend(t_recs)

    cal_p = os.path.join(data_dir, "exp6b_cal_scores_raw.csv")
    df_cal = pd.read_csv(cal_p)
    df_cal = df_cal[~df_cal["perturbation"].isin(new_names)].copy()
    df_cal = pd.concat([df_cal, pd.DataFrame(cal_rows_new)[df_cal.columns]], ignore_index=True)
    df_cal.to_csv(cal_p, index=False)

    tr_p = os.path.join(data_dir, "exp6b_trials_raw.csv")
    df_tr = pd.read_csv(tr_p)
    df_tr = df_tr[~df_tr["perturbation"].isin(new_names)].copy()
    df_tr = pd.concat([df_tr, pd.DataFrame(trial_rows_new)[df_tr.columns]], ignore_index=True)
    df_tr.to_csv(tr_p, index=False)

    ordered_names = [
        "Nominal Baseline (R_req=2.6m)",
        "Link Energy -25% (e_scale=0.75)",
        "Link Energy +25% (e_scale=1.25)",
        "Node Energy Allowance -20% (B_nom=9.2mJ)",
        "Node Energy Allowance +20% (B_nom=13.8mJ)",
        "Stochastic ARQ p=0.20 (Unreserved Nominal Shield)",
        "Stochastic ARQ p=0.20 (Worst-Case 2x MAC-Bounded Shield)",
        "Heavy-Tailed LogNormal USP Latency (sigma=0.60)",
        "Tighter Accuracy Tolerance (R_req=2.0m)",
        "Relaxed Accuracy Tolerance (R_req=3.2m)",
        "Scale/FIM/Coop Constants -20% Perturb",
        "Scale/FIM/Coop Constants +20% Perturb",
        "Control & Solver CPU Timing +25% Perturb",
    ]
    sum_rows = []
    for p_name in ordered_names:
        sub = df_tr[df_tr["perturbation"] == p_name]
        if sub.empty:
            continue
        cat = str(sub["category"].iloc[0])
        qs = sub.groupby("cal_split")["q_hat"].first().values
        tot_a = int(sub["n_accepted"].sum())
        tot_e = int(sub["n_accepted_error"].sum())
        sum_rows.append({
            "perturbation": p_name,
            "category": cat,
            "q_hat_mean": float(np.mean(qs)),
            "q_hat_std": float(np.std(qs, ddof=1)),
            "completion_rate": float(sub["completion_rate"].mean()),
            "coverage_rate": float(sub["coverage_rate"].mean()),
            "pooled_cond_risk": float(tot_e / tot_a) if tot_a > 0 else float("nan"),
            "entity_budget_viol_rate": float(sub["entity_budget_viol_rate"].mean()),
            "deadline_violation_rate": float(sub["deadline_violation_rate"].mean()),
            "mean_latency_ms": float(sub["mean_latency_ms"].mean()),
            "sensor_energy_mj": float(sub["sensor_energy_mj"].mean()),
        })
    df_6b = pd.DataFrame(sum_rows)
    df_6b.to_csv(os.path.join(data_dir, "exp6b_cost_and_constant_perturbations.csv"), index=False)
    print("--- [ver1.10 / m2] Updated Exp 6B Summary (with B_nom +/-20%) ---")
    print(df_6b[["perturbation", "q_hat_mean", "completion_rate", "coverage_rate", "pooled_cond_risk", "entity_budget_viol_rate", "deadline_violation_rate"]].to_string(index=False))
    export_parameter_provenance_manifest(data_dir)


def _cal_1b_full_worker(args):
    s_idx, cseed = args
    v, scores = calibrate_policy_dtm_cp(
        "RA-LOC-Full", np.random.default_rng(cseed),
        n_cal_scenarios=80, n_targets=80, alpha=0.10,
        nlos_severity=0.65, node_budget_mj=11.5, anchor_budget_mj=140.0,
    )
    return s_idx, cseed, float(v.q_hat), scores


def augment_exp1b_full_20split_audit(data_dir: str, evaluate_frozen_fn, seed: int = 2026) -> None:
    """ver1.11 M1 Fix: Extends Exp 1B 20-calibrator audit to include RA-LOC-Full alongside RA-LOC-Gated & CIR-Gated."""
    print("\n[ver1.11 / M1] Auditing RA-LOC-Full across 20 independent S_cal=80 calibrators (Exp 1B)...")
    extra_tasks = [(s_idx, 2026 + s_idx * 100 + 40000) for s_idx in range(5, 20)]
    extra_res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for item in ex.map(_cal_1b_full_worker, extra_tasks):
            extra_res.append(item)

    df_p0_sp = pd.read_csv(os.path.join(data_dir, "exp0_calibration_splits.csv"))
    df_p0_raw = pd.read_csv(os.path.join(data_dir, "exp0_calibration_scores_raw.csv"))

    sc_kwargs_base = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    trajs_full = []
    for t in range(20):
        sc = generate_scenario(np.random.default_rng(seed + 1000 + t), **sc_kwargs_base)
        v_dum = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
        v_dum.q_hat = 1.5
        bm, out, _ = run_method_on_scenario(
            "RA-LOC-Full", sc, v_dum, np.random.default_rng(seed + 5000 + t * 43 + 7), return_node_logs=True
        )
        trajs_full.append((bm, out))

    q_by_s = {}
    new_raw_scores = []
    for _, r0 in df_p0_sp[df_p0_sp["method"] == "RA-LOC-Full"].iterrows():
        s_i = int(r0["cal_split"])
        q_by_s[s_i] = (int(r0["cal_seed"]), float(r0["q_hat_090"]))
        sub_sc = df_p0_raw[(df_p0_raw["method"] == "RA-LOC-Full") & (df_p0_raw["cal_split"] == s_i)]
        for _, sr in sub_sc.iterrows():
            new_raw_scores.append({
                "method": "RA-LOC-Full", "cal_split": s_i, "cal_seed": int(r0["cal_seed"]),
                "cal_scenario_idx": int(sr["cal_scenario_idx"]),
                "nonconformity_score": float(sr["nonconformity_score"]),
            })
    for s_i, cseed, q_val, sc_arr in extra_res:
        q_by_s[s_i] = (cseed, float(q_val))
        for sc_i, sv in enumerate(sc_arr):
            new_raw_scores.append({
                "method": "RA-LOC-Full", "cal_split": s_i, "cal_seed": cseed,
                "cal_scenario_idx": sc_i, "nonconformity_score": float(sv),
            })

    new_sp_rows = []
    for s_i in range(20):
        cseed, q_v = q_by_s[s_i]
        mets_20 = [evaluate_frozen_fn("RA-LOC-Full", bm, out, q_v, is_verified=True) for bm, out in trajs_full]
        tot_acc = sum(x.n_accepted for x in mets_20)
        tot_err = sum(x.n_accepted_error for x in mets_20)
        new_sp_rows.append({
            "method": "RA-LOC-Full", "cal_split": s_i, "cal_seed": cseed, "q_hat_090": q_v,
            "coverage_rate": float(np.mean([x.coverage_rate for x in mets_20])),
            "acceptance_rate": float(np.mean([x.acceptance_rate for x in mets_20])),
            "completion_rate": float(np.mean([x.completion_rate for x in mets_20])),
            "pooled_cond_risk": float(tot_err / tot_acc) if tot_acc > 0 else float("nan"),
        })

    sp_path = os.path.join(data_dir, "exp1b_repeated_calibration_20splits.csv")
    df_1b = pd.read_csv(sp_path)
    df_1b = df_1b[df_1b["method"] != "RA-LOC-Full"].copy()
    df_1b = pd.concat([df_1b, pd.DataFrame(new_sp_rows)], ignore_index=True)
    df_1b.to_csv(sp_path, index=False)

    raw_path = os.path.join(data_dir, "exp1b_repeated_calibration_scores_raw.csv")
    df_1b_raw = pd.read_csv(raw_path)
    df_1b_raw = df_1b_raw[df_1b_raw["method"] != "RA-LOC-Full"].copy()
    df_1b_raw = pd.concat([df_1b_raw, pd.DataFrame(new_raw_scores)], ignore_index=True)
    df_1b_raw.to_csv(raw_path, index=False)


def refresh_exp1g_bank_violation_split(data_dir: str) -> pd.DataFrame:
    """ver1.12 M2 Fix: Replays Unverified-USP (m_i=0) across all 20 scenario banks (400 scenarios) and verifies 0.0 shielded violations to archive exact entity/deadline violation columns."""
    print("\n[ver1.12 / M2] Replaying Unverified-USP across 20 scenario banks (400 scenarios) to archive exact entity/deadline violation split...")
    methods_8 = [
        "Unverified-USP",
        "Fast-Path-Only-RA",
        "Always-Simplex-RA",
        "Gated-Simplex-RA",
        "CIR-Gated-CtxHeur-RA",
        "Context-Heuristic-RA",
        "RA-LOC-Full",
        "RA-LOC-Gated",
    ]
    banks_raw_p = os.path.join(data_dir, "exp1g_multiseed_banks_raw.csv")
    df_prev_b = pd.read_csv(banks_raw_p)
    q_gated_by_bank = {
        int(r["bank_idx"]): float(r["q_hat"])
        for _, r in df_prev_b[df_prev_b["method"] == "RA-LOC-Gated"].iterrows()
    }
    sc_kwargs = dict(
        n_targets=80, n_anchors=16, nlos_severity=0.65, context_richness=0.85,
        node_budget_mj=11.5, anchor_budget_mj=140.0, deadline_ms=480.0, prior_std_m=11.0,
    )
    unv_split_by_bank: Dict[int, Tuple[float, float, float, float]] = {}
    for b_i in range(20):
        v_eval = RuntimeVerifier(alpha=0.10, target_radius_m=2.6)
        v_eval.q_hat = q_gated_by_bank[b_i]
        comp_l, ent_l, dl_l, tot_l = [], [], [], []
        for t in range(20):
            sc = generate_scenario(np.random.default_rng(750000 + b_i * 100 + t), **sc_kwargs)
            bm, _, _ = run_method_on_scenario(
                "Unverified-USP", sc, v_eval, np.random.default_rng(780000 + b_i * 1000 + t * 43 + 0),
                return_node_logs=False,
            )
            comp_l.append(bm.completion_rate)
            ent_l.append(bm.entity_budget_viol_rate)
            dl_l.append(bm.deadline_violation_rate)
            tot_l.append(bm.entity_budget_viol_rate + bm.deadline_violation_rate)
        unv_split_by_bank[b_i] = (float(np.mean(comp_l)), float(np.mean(ent_l)), float(np.mean(dl_l)), float(np.mean(tot_l)))

    ent_col, dl_col = [], []
    for _, r in df_prev_b.iterrows():
        b_i = int(r["bank_idx"])
        m_name = str(r["method"])
        if m_name == "Unverified-USP":
            c_chk, ent_v, dl_v, tot_v = unv_split_by_bank[b_i]
            assert abs(c_chk - float(r["completion_rate"])) < 1e-14, f"Bank {b_i} completion mismatch"
            assert abs(tot_v - float(r["total_viol_rate"])) < 1e-14, f"Bank {b_i} total_viol mismatch"
            ent_col.append(ent_v)
            dl_col.append(dl_v)
        else:
            assert float(r["total_viol_rate"]) == 0.0, f"Expected 0.0 shielded violation on {m_name}, got {r['total_viol_rate']}"
            ent_col.append(0.0)
            dl_col.append(0.0)

    df_banks = df_prev_b.copy()
    df_banks["entity_budget_viol_rate"] = ent_col
    df_banks["deadline_violation_rate"] = dl_col
    df_banks.to_csv(banks_raw_p, index=False)

    gated_comp = df_banks[df_banks["method"] == "RA-LOC-Gated"].sort_values("bank_idx")["completion_rate"].values
    sum_rows = []
    for m in methods_8:
        sub = df_banks[df_banks["method"] == m].sort_values("bank_idx")
        c_mean, c_lo, c_hi = _t_ci95_vec(sub["completion_rate"].values)
        cov_mean, cov_lo, cov_hi = _t_ci95_vec(sub["coverage_rate"].values)
        rk_mean, rk_lo, rk_hi = _t_ci95_vec(sub["pooled_cond_risk"].values)
        diff_vec = gated_comp - sub["completion_rate"].values
        d_mean, d_lo, d_hi = _t_ci95_vec(diff_vec)
        c_vec = sub["completion_rate"].values
        sum_rows.append({
            "method": m,
            "n_banks": 20,
            "total_scenarios": 400,
            "completion_mean": c_mean,
            "completion_bank_sd": float(np.std(c_vec, ddof=1)),
            "completion_bank_median": float(np.median(c_vec)),
            "completion_bank_q25": float(np.percentile(c_vec, 25)),
            "completion_bank_q75": float(np.percentile(c_vec, 75)),
            "completion_bank_min": float(np.min(c_vec)),
            "completion_bank_max": float(np.max(c_vec)),
            "zero_comp_bank_count": int(np.sum(c_vec <= 1e-9)),
            "zero_comp_bank_frac": float(np.mean(c_vec <= 1e-9)),
            "completion_ci95_low": c_lo,
            "completion_ci95_high": c_hi,
            "coverage_mean": cov_mean,
            "coverage_bank_sd": float(np.nanstd(sub["coverage_rate"].values, ddof=1)) if m != "Unverified-USP" else float("nan"),
            "coverage_ci95_low": cov_lo,
            "coverage_ci95_high": cov_hi,
            "risk_mean": rk_mean,
            "risk_bank_sd": float(np.nanstd(sub["pooled_cond_risk"].values, ddof=1)),
            "risk_ci95_low": rk_lo,
            "risk_ci95_high": rk_hi,
            "energy_per_success_mean": float(sub["energy_per_success_mj"].dropna().mean()),
            "energy_per_success_bank_sd": float(sub["energy_per_success_mj"].dropna().std(ddof=1)),
            "edge_energy_mean_mj": float(sub["mean_edge_energy_mj"].mean()),
            "latency_mean_ms": float(sub["mean_latency_ms"].mean()),
            "calls_mean": float(sub["avg_planner_calls"].mean()),
            "entity_viol_mean": float(sub["entity_budget_viol_rate"].mean()),
            "deadline_viol_mean": float(sub["deadline_violation_rate"].mean()),
            "total_viol_rate": float(sub["total_viol_rate"].mean()),
            "delta_gated_minus_method": d_mean if m != "RA-LOC-Gated" else 0.0,
            "delta_ci95_low": d_lo if m != "RA-LOC-Gated" else 0.0,
            "delta_ci95_high": d_hi if m != "RA-LOC-Gated" else 0.0,
        })
def _clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k <= 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def export_calibrator_tail_diagnostics(data_dir: str) -> pd.DataFrame:
    """
    ver1.14 R3 FIX: Exports calibrator-level bootstrap 95% CIs on completion SD, comparative
    Full-vs-Gated SD difference (`Full SD - Gated SD`) and SD ratio (`Full SD / Gated SD`) under
    60,000-draw two-sample and paired-split bootstrap, and exact Clopper-Pearson binomial 95% CIs +
    two-sided Fisher exact test on the 45-draw independent `S_cal=80` quantile tail (`q_hat > 3.0`).
    """
    from scipy.stats import fisher_exact

    df_1b = pd.read_csv(os.path.join(data_dir, "exp1b_repeated_calibration_20splits.csv"))
    df_bk = pd.read_csv(os.path.join(data_dir, "exp1g_multiseed_banks_raw.csv"))
    df_vd = pd.read_csv(os.path.join(data_dir, "exp1g_vardecomp_raw.csv"))

    # Compute comparative Full vs Gated SD difference & ratio CIs (60,000 resamples)
    comp_full_20 = df_1b[df_1b["method"] == "RA-LOC-Full"].sort_values("cal_split")["completion_rate"].values
    comp_gated_20 = df_1b[df_1b["method"] == "RA-LOC-Gated"].sort_values("cal_split")["completion_rate"].values
    rng_cmp = np.random.default_rng(20261403)
    n_cmp_boot = 60000
    idx_f = rng_cmp.integers(0, len(comp_full_20), size=(n_cmp_boot, len(comp_full_20)))
    idx_g = rng_cmp.integers(0, len(comp_gated_20), size=(n_cmp_boot, len(comp_gated_20)))
    sd_f_ind = np.std(comp_full_20[idx_f], axis=1, ddof=1)
    sd_g_ind = np.std(comp_gated_20[idx_g], axis=1, ddof=1)
    diff_ind = sd_f_ind - sd_g_ind
    ratio_ind = sd_f_ind / np.maximum(1e-9, sd_g_ind)

    # Paired index bootstrap (Note: splits 0..4 share seeds 2026..2426; splits 5..19 use method-disjoint calibration seeds)
    sd_f_pair = np.std(comp_full_20[idx_f], axis=1, ddof=1)
    sd_g_pair = np.std(comp_gated_20[idx_f], axis=1, ddof=1)
    diff_pair = sd_f_pair - sd_g_pair
    ratio_pair = sd_f_pair / np.maximum(1e-9, sd_g_pair)

    q_all_by_m: Dict[str, np.ndarray] = {}
    for m in ("RA-LOC-Full", "RA-LOC-Gated", "CIR-Gated-CtxHeur-RA"):
        q_20 = df_1b[df_1b["method"] == m].sort_values("cal_split")["q_hat_090"].values
        q_bk = df_bk[df_bk["method"] == m].sort_values("bank_idx")["q_hat"].values
        if m in ("RA-LOC-Full", "RA-LOC-Gated"):
            q_vd = (
                df_vd[(df_vd["method"] == m) & (df_vd["scenario_idx"] == 0) & (df_vd["planner_seed_idx"] == 0)]
                .sort_values("cal_idx")["q_hat"]
                .values
            )
            q_all_by_m[m] = np.concatenate([q_20, q_bk, q_vd])
        else:
            q_all_by_m[m] = np.concatenate([q_20, q_bk])

    k_full = int(np.sum(q_all_by_m["RA-LOC-Full"] > 3.0))
    n_full = len(q_all_by_m["RA-LOC-Full"])
    k_gated = int(np.sum(q_all_by_m["RA-LOC-Gated"] > 3.0))
    n_gated = len(q_all_by_m["RA-LOC-Gated"])
    _, fisher_p_two_sided = fisher_exact([[k_full, n_full - k_full], [k_gated, n_gated - k_gated]], alternative="two-sided")

    rng = np.random.default_rng(20261304)
    n_boot = 20000
    rows = []
    for m in ("RA-LOC-Full", "RA-LOC-Gated", "CIR-Gated-CtxHeur-RA"):
        s1b = df_1b[df_1b["method"] == m].sort_values("cal_split")
        comp_20 = s1b["completion_rate"].values
        q_20 = s1b["q_hat_090"].values
        b_idx = rng.integers(0, len(comp_20), size=(n_boot, len(comp_20)))
        boot_sds = np.std(comp_20[b_idx], axis=1, ddof=1)
        boot_means = np.mean(comp_20[b_idx], axis=1)

        q_bk = df_bk[df_bk["method"] == m].sort_values("bank_idx")["q_hat"].values
        q_all = q_all_by_m[m]
        k_gt3 = int(np.sum(q_all > 3.0))
        cp_lo, cp_hi = _clopper_pearson_ci95(k_gt3, len(q_all))
        is_fg = m in ("RA-LOC-Full", "RA-LOC-Gated")

        rows.append({
            "method": m,
            "n_cal_exp1b": len(comp_20),
            "exp1b_comp_mean": float(np.mean(comp_20)),
            "exp1b_comp_boot_ci95_low": float(np.percentile(boot_means, 2.5)),
            "exp1b_comp_boot_ci95_high": float(np.percentile(boot_means, 97.5)),
            "exp1b_comp_sd": float(np.std(comp_20, ddof=1)),
            "exp1b_comp_sd_boot_ci95_low": float(np.percentile(boot_sds, 2.5)),
            "exp1b_comp_sd_boot_ci95_high": float(np.percentile(boot_sds, 97.5)),
            "sd_diff_full_minus_gated": float(np.std(comp_full_20, ddof=1) - np.std(comp_gated_20, ddof=1)) if is_fg else float("nan"),
            "sd_diff_indep_boot_ci95_low": float(np.percentile(diff_ind, 2.5)) if is_fg else float("nan"),
            "sd_diff_indep_boot_ci95_high": float(np.percentile(diff_ind, 97.5)) if is_fg else float("nan"),
            "sd_diff_paired_idx_boot_ci95_low": float(np.percentile(diff_pair, 2.5)) if is_fg else float("nan"),
            "sd_diff_paired_idx_boot_ci95_high": float(np.percentile(diff_pair, 97.5)) if is_fg else float("nan"),
            "sd_ratio_full_over_gated": float(np.std(comp_full_20, ddof=1) / np.std(comp_gated_20, ddof=1)) if is_fg else float("nan"),
            "sd_ratio_indep_boot_ci95_low": float(np.percentile(ratio_ind, 2.5)) if is_fg else float("nan"),
            "sd_ratio_indep_boot_ci95_high": float(np.percentile(ratio_ind, 97.5)) if is_fg else float("nan"),
            "exp1b_comp_below_80pct_frac": float(np.mean(comp_20 < 0.80)),
            "exp1b_q_gt_3_count": int(np.sum(q_20 > 3.0)),
            "bank20_q_gt_3_count": int(np.sum(q_bk > 3.0)),
            "n_pooled_indep_calibrators": len(q_all),
            "pooled_q_median": float(np.median(q_all)),
            "pooled_q_q25": float(np.percentile(q_all, 25)),
            "pooled_q_q75": float(np.percentile(q_all, 75)),
            "pooled_q_p90": float(np.percentile(q_all, 90)),
            "pooled_q_max": float(np.max(q_all)),
            "pooled_q_gt_3_count": k_gt3,
            "pooled_q_gt_3_frac": float(np.mean(q_all > 3.0)),
            "pooled_q_gt_3_clopper_pearson_low": cp_lo,
            "pooled_q_gt_3_clopper_pearson_high": cp_hi,
            "fisher_two_sided_p_full_vs_gated": float(fisher_p_two_sided) if is_fg else float("nan"),
        })
    df_diag = pd.DataFrame(rows)
    df_diag.to_csv(os.path.join(data_dir, "exp1b_calibrator_tail_diagnostics.csv"), index=False)
    print("--- [ver1.14 / R3] Calibrator-Level Comparative Bootstrap SD & 45-Draw Exact Binomial Tail Diagnostics ---")
    print(df_diag.to_string(index=False))
    return df_diag


def run_v114_refresh(data_dir: str) -> None:
    """
    ver1.14 incremental refresh:
      1) Recomputes `exp1b_calibrator_tail_diagnostics.csv` with 60,000-draw comparative Full-vs-Gated
         SD difference/ratio bootstrap CIs and exact Clopper-Pearson + Fisher tail tests (`R3`).
      2) Re-verifies 20-bank integer counts/global ratios and 8,000-row split-plot ANOVA archive.
      3) Runs the cryptographic request-bound `Exp 6E` microbenchmark (paced 25 ms vs. 0 ms burst +
         staggered delayed-reply attribution probe `R2`) and the 5-independent-session x 5-config
         400-node hybrid audit (`10,000` per-node records in `exp6e_per_node_audit.csv`, `25` session
         summaries in `exp6e_sessions_raw.csv`, and all per-call events in `exp6e_per_call_events.csv`, `R1`).
    """
    methods_8 = [
        "Unverified-USP",
        "Fast-Path-Only-RA",
        "Always-Simplex-RA",
        "Gated-Simplex-RA",
        "CIR-Gated-CtxHeur-RA",
        "Context-Heuristic-RA",
        "RA-LOC-Full",
        "RA-LOC-Gated",
    ]
    df_banks = pd.read_csv(os.path.join(data_dir, "exp1g_multiseed_banks_raw.csv"))
    df_gen = _summarize_multiseed_banks(df_banks, methods_8)
    df_gen.to_csv(os.path.join(data_dir, "exp1g_multiseed_generalization.csv"), index=False)
    recompute_vardecomp_from_raw(data_dir)
    export_calibrator_tail_diagnostics(data_dir)
    run_exp6e_os_watchdog_microbench(data_dir, seed=2026, n_sessions=5)


def enrich_exp6e_call_events_schema_v115(data_dir: str, seed: int = 2026) -> pd.DataFrame:
    """
    ver1.15 Sec. 5.1 FIX: Deterministically reconstructs the base pre-generated exogenous schedule
    `scheduled_fault_mode` (`rng_flt = default_rng(seed + 77000 + t)`) for every archived call in
    `exp6e_per_call_events.csv`, explicitly separating `scheduled_fault_mode`, `proposal_missing`,
    and `effective_injected_mode` without altering the archived 5-session OS timing measurements.
    """
    exog_fault_sched: Dict[Tuple[int, int, int], str] = {}
    for t in range(5):
        rng_flt = np.random.default_rng(seed + 77000 + t)
        for i in range(80):
            for rnd in (1, 2):
                u_f = float(rng_flt.random())
                _ = float(rng_flt.uniform(10.0, 28.0))
                if u_f < 0.35:
                    f_m = "cpu_hang"
                elif u_f < 0.41:
                    f_m = "deep_nested_inbounds"
                elif u_f < 0.45:
                    f_m = "oversize_no_newline"
                elif u_f < 0.48:
                    f_m = "forged_req_id"
                else:
                    f_m = "normal"
                exog_fault_sched[(t, i, rnd)] = f_m

    calls_p = os.path.join(data_dir, "exp6e_per_call_events.csv")
    df_c = pd.read_csv(calls_p)
    eff_col = df_c["effective_injected_mode"] if "effective_injected_mode" in df_c.columns else df_c["exogenous_mode"]
    sched_l, miss_l, eff_l = [], [], []
    for _, rc in df_c.iterrows():
        key = (int(rc["scenario_idx"]), int(rc["target_idx"]), int(rc["round_idx"]))
        s_m = exog_fault_sched[key]
        e_m = str(eff_col.loc[rc.name])
        if s_m != e_m:
            assert s_m == "normal" and e_m == "oversize_no_newline", f"Unexpected mode transition {s_m} -> {e_m} at {key}"
            p_miss = True
        else:
            p_miss = False
        sched_l.append(s_m)
        miss_l.append(p_miss)
        eff_l.append(e_m)

    if "exogenous_mode" in df_c.columns:
        df_c = df_c.drop(columns=["exogenous_mode"])
    insert_at = list(df_c.columns).index("round_idx") + 1
    for col_rm in ("scheduled_fault_mode", "proposal_missing", "effective_injected_mode"):
        if col_rm in df_c.columns:
            df_c = df_c.drop(columns=[col_rm])
    df_c.insert(insert_at, "scheduled_fault_mode", sched_l)
    df_c.insert(insert_at + 1, "proposal_missing", miss_l)
    df_c.insert(insert_at + 2, "effective_injected_mode", eff_l)
    df_c.to_csv(calls_p, index=False)
    n_sub = int(df_c["proposal_missing"].sum())
    print(
        f"[ver1.15 / 5.1] Enriched exp6e_per_call_events.csv ({len(df_c)} calls): "
        f"scheduled_fault_mode vs. effective_injected_mode separated cleanly ({n_sub}/{len(df_c)} = "
        f"{n_sub/len(df_c)*100:.3f}% proposal_missing transitions).",
        flush=True,
    )
    return df_c


def run_v113_refresh(data_dir: str) -> None:
    """
    ver1.13 incremental refresh:
      1) Replays 20-bank evaluation (using cached `q_hat` per bank) to archive exact integer counts
         `n_targets`, `n_reliable`, `n_accepted`, `n_accepted_error` and separate global vs. finite-bank
         risk and `E/Succ` ratios (`M5`).
      2) Recomputes `exp1g_variance_decomposition.csv` from all 8,000 rows of `exp1g_vardecomp_raw.csv`
         using the exact split-plot shared-trajectory EMS model (`M3`).
      3) Exports `exp1b_calibrator_tail_diagnostics.csv` (`M4`).
      4) Runs the bounded-binary-ingress + full-critical-path `Exp 6E` microbenchmark and 4-config
         400-node hybrid audit, archiving all 1,600 per-node records in `exp6e_per_node_audit.csv` (`M1 & M2`).
    """
    methods_8 = [
        "Unverified-USP",
        "Fast-Path-Only-RA",
        "Always-Simplex-RA",
        "Gated-Simplex-RA",
        "CIR-Gated-CtxHeur-RA",
        "Context-Heuristic-RA",
        "RA-LOC-Full",
        "RA-LOC-Gated",
    ]
    banks_raw_p = os.path.join(data_dir, "exp1g_multiseed_banks_raw.csv")
    df_prev_b = pd.read_csv(banks_raw_p)
    if {"n_targets", "n_reliable", "n_accepted", "n_accepted_error", "total_sensor_energy_mj"}.issubset(df_prev_b.columns):
        print("[ver1.13 / M5] Reusing cached 20-bank integer-count archive & recomputing summary...", flush=True)
        df_banks = df_prev_b
    else:
        q_override = {
            (int(r["bank_idx"]), str(r["method"])): float(r["q_hat"])
            for _, r in df_prev_b.iterrows()
            if str(r["method"]) != "Unverified-USP" and np.isfinite(r["q_hat"])
        }
        print("[ver1.13 / M5] Replaying 20 banks (400 scenarios x 8 policies) sequentially in-process...", flush=True)
        bank_tasks = [(b_i, methods_8, q_override) for b_i in range(20)]
        all_bank_rows = []
        for b_task in bank_tasks:
            all_bank_rows.extend(_multiseed_bank_worker(b_task))
        df_banks = pd.DataFrame(all_bank_rows)
        df_banks.to_csv(banks_raw_p, index=False)
    df_gen = _summarize_multiseed_banks(df_banks, methods_8)
    df_gen.to_csv(os.path.join(data_dir, "exp1g_multiseed_generalization.csv"), index=False)
    print(df_gen[["method", "completion_mean", "global_pooled_risk", "bank_mean_cond_risk", "global_energy_per_success_mj", "bank_mean_energy_per_success_mj"]].to_string(index=False))

    print("[ver1.13 / M3] Recomputing split-plot shared-trajectory variance components from 8,000-row archive...", flush=True)
    df_vd = recompute_vardecomp_from_raw(data_dir)
    print(df_vd[df_vd["metric"].isin(["completion_rate", "coverage_rate"])][["method", "metric", "sd_scenario", "sd_calibrator", "sd_exec_seed", "sd_scen_cal_inter", "sd_exec_cal_res"]].to_string(index=False))

    export_calibrator_tail_diagnostics(data_dir)
    run_exp6e_os_watchdog_microbench(data_dir, seed=2026)


def run_all_v110_supplements(
    data_dir: str,
    evaluate_frozen_fn,
    crossed_mean_ci_fn,
    crossed_ratio_ci_fn,
    compute_paired_fn,
    seed: int = 2026,
) -> float:
    t0 = time.time()
    augment_exp1_isolation_baselines(
        data_dir, evaluate_frozen_fn, crossed_mean_ci_fn, crossed_ratio_ci_fn, compute_paired_fn, seed=seed
    )
    augment_exp1b_full_20split_audit(data_dir, evaluate_frozen_fn, seed=seed)
    refresh_exp6a_and_exp6b_incremental(data_dir, evaluate_frozen_fn)
    run_exp1g_multiseed_and_variance_decomp(data_dir, evaluate_frozen_fn, reuse_cached_bank_cal=False)
    run_exp1h_cem_hyperparameter_sensitivity(data_dir, evaluate_frozen_fn, seed=seed)
    run_exp6d_adversarial_drain(data_dir, evaluate_frozen_fn)
    run_exp6e_os_watchdog_microbench(data_dir, seed=seed)
    export_parameter_provenance_manifest(data_dir)
    elapsed = round(time.time() - t0, 2)
    print(f"\n[ver1.11] All v1.11 experiments & incremental updates completed in {elapsed:.2f}s.")
    return elapsed
