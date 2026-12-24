"""
generate_plots.py (ver1.15)
Generates all 6 publication figures in ver1.15/figures/ (.pdf and .png) using exact
ROUND_HALF_UP formatting synchronized with generate_latex_tables.py:
  - Fig. 1: 2-column horizontal system architecture covering external untrusted planners
    (USP surrogate, CEM optimizer, or adversarial anchor-drain) with 64-bit CSPRNG-nonce
    request-correlated bounded binary IPC across Stages 0, 1, and 2.
  - Fig. 2(b) (Section 6.2 & Section 7): Replaces the visually ambiguous horizontal
    `Joint alpha=10% Ref.` line on the Conditional Risk axis with per-policy implied
    conditional upper-bound markers `min(100, 100*alpha / Acc_hat)` for certified policies.
  - Fig. 3 (Section 7 bolded item & M4): Converts the cramped 3x1 vertical single-column
    stack into a spacious 2-column 1x3 horizontal layout (`figsize=(7.25, 2.50)`, `wspace=0.42`),
    eliminating ALL vertical axis-label/title crowding, and plots the intrinsic efficiency
    trade-off (USP Calls/Node vs. Accepted Tail P95 Error & Pooled Conditional Risk) without
    conflating 5-split finite-calibrator coverage differences with intrinsic gating loss (M4).
  - Fig. 4: Includes proper `Pilot-Frozen CP (40+40)` alongside ablations and `Coupled-Stop`.
  - Fig. 5: 2-column operating-regime surfaces.
  - Fig. 6 (Section 6.2): Explicitly labels `+-sqrt(sigma_sc^2 + sigma_cal^2)` as a
    `Descriptive Dispersion (Not a 95% CI)` in both title and y-axis label.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from generate_latex_tables import rfmt

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.4,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "Static-WLS": "#7f8c8d",
    "CRLB-Greedy": "#95a5a6",
    "Fast-Path-Only-RA": "#5dade2",
    "Always-Simplex-RA": "#48c9b0",
    "Gated-Simplex-RA": "#1abc9c",
    "CIR-Heuristic-RA": "#2980b9",
    "Context-Heuristic-RA": "#1f618d",
    "CIR-Gated-CtxHeur-RA": "#2e86c1",
    "Context-Bandit-RA": "#16a085",
    "Unverified-USP": "#c0392b",
    "RA-LOC-Full": "#8e44ad",
    "RA-LOC-Gated": "#d35400",
}

SHORT = {
    "Static-WLS": "Static-WLS",
    "CRLB-Greedy": "CRLB-Greedy",
    "Fast-Path-Only-RA": "Fast-Path-Only",
    "Always-Simplex-RA": "Always-Simplex",
    "Gated-Simplex-RA": "Gated-Simplex",
    "CIR-Heuristic-RA": "CIR-Heur-RA",
    "Context-Heuristic-RA": "Ctx-Heur-RA",
    "CIR-Gated-CtxHeur-RA": "CIR-Gated-Ctx",
    "Context-Bandit-RA": "Ctx-Bandit-RA",
    "Unverified-USP": "Unver.-USP",
    "RA-LOC-Full": "RA-LOC-Full",
    "RA-LOC-Gated": "RA-LOC-Gated",
}

PLOT_ORDER_12 = [
    "Static-WLS", "CRLB-Greedy",
    "Fast-Path-Only-RA", "Always-Simplex-RA", "Gated-Simplex-RA",
    "CIR-Heuristic-RA", "Context-Heuristic-RA", "CIR-Gated-CtxHeur-RA", "Context-Bandit-RA",
    "Unverified-USP", "RA-LOC-Full", "RA-LOC-Gated",
]


def save_fig(fig, name: str):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def plot_fig1_architecture():
    """2-column horizontal diagram covering general untrusted stochastic proposal planners."""
    fig, ax = plt.subplots(figsize=(7.2, 2.80))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, lw=1.1):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=7.4, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=6.35, color="#2c3e50", linespacing=1.26)

    def arrow(x1, y1, x2, y2, label="", color="#2c3e50", lx=0.0, ly=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.15)
        )
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                    fontsize=6.2, ha="center", va="center", color=color,
                    bbox=dict(boxstyle="round,pad=0.09", fc="white", ec="none", alpha=0.92))

    trust = patches.Rectangle((3.95, 0.10), 9.92, 3.56, linewidth=1.0,
                              edgecolor="#1f618d", facecolor="#f4f9fd", linestyle="--")
    ax.add_patch(trust)
    ax.text(8.91, 0.19, "Trusted Deterministic Runtime Assurance (RTA) & Post-Trajectory Certification Boundary",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1f618d")

    box(0.10, 2.14, 3.18, 1.34, "WSN Telemetry & Side Info",
        "Target / Anchor / Relay Ledgers\nDeadline Slack & CIR Proxy\nContextual Link Advisories", "#fef9e7", "#b7950b")
    box(0.10, 0.44, 3.18, 1.34, "External Black-Box Planner",
        "JSON Proposal Service (USP,\nCEM, or Adv. Drain) Under\nOS Watchdog Preemption", "#fdedec", "#c0392b")

    box(4.16, 2.14, 3.05, 1.34, "Stage 0: CIR Fast-Path",
        "4-Anchor ToA + Huber-IRLS\n(0 Planner Calls; q-Indep.)\nEscalate to Stage 1 if Needed", "#e8f8f5", "#148f77")
    box(4.16, 0.46, 3.05, 1.34, "Stage 1: Multi-Party Shield",
        "Nonce Req-ID IPC (<=2KiB)\nTarget+Anchor+Relay+Quota\nSimplex-Style Det. Fallback", "#d6eaf8", "#1f618d")
    box(7.80, 1.25, 2.68, 1.44, "Physical WSN & Solver",
        "RSSI / ToA / ToA-MS / Coop\nTrue-Pos Coop Physics\nWLS / IRLS / RANSAC", "#eaf2f8", "#2471a3")
    box(11.02, 1.25, 2.68, 1.44, "Stage 2: DTM-CP Gate",
        "Extended-Real Split Quantile\nPost-Trajectory R <= R_req\nAccept / Safe Abstain", "#e8daef", "#6c3483")

    arrow(3.32, 2.81, 4.11, 2.81, "Rnd 0", ly=0.22)
    arrow(1.69, 2.11, 1.69, 1.81, "Escalate", color="#c0392b", lx=-0.62)
    arrow(3.32, 1.11, 4.11, 1.11, "JSON", color="#c0392b", ly=0.22)
    arrow(5.68, 2.11, 5.68, 1.83, "Fast-Path", color="#148f77", lx=0.52)
    arrow(7.25, 1.22, 7.76, 1.76, "Approved", color="#1f618d", lx=-0.12, ly=0.30)
    arrow(10.52, 1.97, 10.98, 1.97, "Post-Traj.", color="#2471a3", ly=0.24)

    fx = [9.14, 9.14, 1.69, 1.69]
    fy = [2.73, 4.05, 4.05, 3.52]
    ax.plot(fx[:3], fy[:3], color="#6c3483", lw=1.15)
    ax.annotate("", xy=(1.69, 3.52), xytext=(1.69, 4.05),
                arrowprops=dict(arrowstyle="-|>", color="#6c3483", lw=1.15))
    ax.text(5.42, 4.26, "q-Independent Re-Measurement Loop (if res > 0.85 m or scale > 0.90 m, up to R_max = 3)",
            fontsize=6.6, ha="center", va="center", color="#6c3483", fontweight="bold")

    save_fig(fig, "fig1_architecture")


def plot_fig2_main_comparison():
    """
    Fig 2 (2-col): Fixes Section 6.2 / Section 7 ambiguity in Panel (b) by plotting per-policy
    implied conditional risk ceiling `min(100, 100 * alpha / Acc_hat)` for certified policies
    rather than a flat horizontal joint-alpha=10% line on a conditional-risk y-axis.
    """
    df_in = pd.read_csv(os.path.join(DATA_DIR, "exp1_main_comparison.csv")).set_index("method")
    df = df_in.loc[[m for m in PLOT_ORDER_12 if m in df_in.index]].reset_index()
    methods = df["method"].tolist()
    labels = [SHORT[m] for m in methods]
    colors = [PALETTE[m] for m in methods]
    x = np.arange(len(methods))

    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.10))
    fig.subplots_adjust(hspace=0.56, wspace=0.25)

    ax = axes[0, 0]
    vals = df["completion_rate_mean"].values * 100
    errs = df["completion_rate_scen_std"].values * 100
    bars = ax.bar(x, vals, yerr=errs, capsize=2.2, color=colors, edgecolor="black", linewidth=0.55)
    ax.set_ylabel("Reliable Completion (%)")
    ax.set_title("(a) Reliable Completion (Mean $\\pm$ Scen. SD)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0, rotation=26, ha="right")
    ax.set_ylim(0, 118)
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 2.0, rfmt(v, 1), ha="center", va="bottom", fontsize=6.4)

    ax = axes[0, 1]
    p_vals = df["pooled_cond_accepted_risk"].values * 100
    b_lo = df["pooled_risk_boot2_low"].values * 100
    b_hi = df["pooled_risk_boot2_high"].values * 100
    yerr_asym = np.vstack([np.maximum(0.0, p_vals - b_lo), np.maximum(0.0, b_hi - p_vals)])
    bars = ax.bar(x, p_vals, yerr=yerr_asym, capsize=2.2, color=colors, edgecolor="black", linewidth=0.55, label="Empirical Cond. Risk")

    # Per-policy implied conditional bound 100 * alpha / Acc_hat for DTM-CP certified policies
    cert_idx = [i for i, m in enumerate(methods) if m not in ("Static-WLS", "CRLB-Greedy", "Unverified-USP")]
    implied_cond_bound = [min(48.0, 10.0 / max(df.loc[i, "acceptance_rate_mean"], 0.05)) for i in cert_idx]
    bound_map = dict(zip(cert_idx, implied_cond_bound))
    ax.plot(cert_idx, implied_cond_bound, "d--", color="#1a252f", markersize=4.2, linewidth=1.0,
            label="Plug-In $\\alpha / \\widehat{\\mathrm{Acc}}$ Ref.")

    ax.set_ylabel("Pooled Cond. Risk (%)")
    ax.set_title("(b) Pooled Cond. Risk ($\\sum N_{\\mathrm{err}}/\\sum N_{\\mathrm{acc}}$, 2-Src Diag.)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0, rotation=26, ha="right")
    ax.set_ylim(0, max(b_hi) * 1.24)
    ax.legend(loc="upper right", frameon=True, fontsize=6.6)
    for idx_b, (b, v, hi) in enumerate(zip(bars, p_vals, b_hi)):
        y_lbl = hi + 1.3
        if idx_b in bound_map and abs(y_lbl - bound_map[idx_b]) < 3.6:
            y_lbl = bound_map[idx_b] + 1.8
        ax.text(
            b.get_x() + b.get_width() / 2, y_lbl, rfmt(v, 1),
            ha="center", va="bottom", fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.84),
        )

    ax = axes[1, 0]
    w = 0.36
    ax.bar(x - w / 2, df["rmse_accepted_m_mean"].values, w, label="Accepted RMSE", color="#34495e", edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, df["p95_error_accepted_m_mean"].values, w, label="Accepted P95", color="#e67e22", edgecolor="black", linewidth=0.5)
    ax.axhline(2.6, color="#c0392b", linestyle="--", linewidth=0.9, label="$R_{\\mathrm{req}}=2.6$ m")
    ax.set_ylabel("Localization Error (m)")
    ax.set_title("(c) Run-Averaged Accepted RMSE & P95")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0, rotation=26, ha="right")
    ax.legend(loc="upper right", frameon=True, fontsize=6.8)

    ax = axes[1, 1]
    ax.bar(x - w / 2, df["node_budget_viol_rate_mean"].values * 100, w, label="Node Budget Viol.", color="#c0392b", edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, df["deadline_violation_rate_mean"].values * 100, w, label="Deadline Viol.", color="#8e44ad", edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Violation Rate (%)")
    ax.set_title("(d) Hard Budget & Deadline Violations")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0, rotation=26, ha="right")
    ax.legend(loc="upper left", frameon=True, fontsize=6.8)

    save_fig(fig, "fig2_main_comparison")


def plot_fig3_energy_overhead():
    """
    Section 7 Bolded Fix & M4 Fix:
    2-column 1x3 horizontal layout (`figsize=(7.25, 2.52)`, `wspace=0.44`) eliminating ALL
    vertical axis-label/title collisions, with Panel (c) plotting the intrinsic operational
    efficiency trade-off (Planner Calls/Node vs. Accepted P95 Tail Error & Pooled Cond. Risk).
    """
    df_in = pd.read_csv(os.path.join(DATA_DIR, "exp1_main_comparison.csv")).set_index("method")
    df = df_in.loc[[m for m in PLOT_ORDER_12 if m in df_in.index]].reset_index()
    df_sens = pd.read_csv(os.path.join(DATA_DIR, "exp2c_threshold_sensitivity.csv"))
    df_rev = df.iloc[::-1].reset_index(drop=True)
    labels = [SHORT[m] for m in df_rev["method"]]
    colors = [PALETTE[m] for m in df_rev["method"]]
    y = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 3.02), gridspec_kw={"width_ratios": [1.06, 1.02, 1.10]})
    fig.subplots_adjust(wspace=0.26)

    # Panel (a): Pooled Sensor Energy Efficiency
    ax = axes[0]
    es = df_rev["pooled_energy_per_success_mj"].values
    bars = ax.barh(y, es, height=0.66, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel("Sensor Energy / Reliable Succ. (mJ)", fontsize=7.6)
    ax.set_title("(a) Sensor Energy Efficiency", fontsize=8.3)
    ax.set_xlim(0, max(es) * 1.25)
    for b, v in zip(bars, es):
        ax.text(v + 0.35, b.get_y() + b.get_height() / 2, rfmt(v, 1), va="center", ha="left", fontsize=6.3)

    # Panel (b): Simulated Latency & Planner Call Rate (shares y-order with Panel (a) cleanly!)
    ax = axes[1]
    h = 0.36
    m_lat = df_rev["mean_latency_ms_mean"].values
    p_lat = df_rev["p95_latency_ms_mean"].values
    calls = df_rev["avg_planner_calls_mean"].values
    ax.barh(y + h / 2, m_lat, height=h, label="Mean Lat.", color="#2980b9", edgecolor="black", linewidth=0.45)
    ax.barh(y - h / 2, p_lat, height=h, label="P95 Lat.", color="#d35400", edgecolor="black", linewidth=0.45)
    ax.axvline(480.0, color="#c0392b", linestyle="--", linewidth=0.9, label="Nom. $D_i$")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Simulated Latency (ms)", fontsize=7.6)
    ax.set_title("(b) Latency & Planner Calls", fontsize=8.3)
    ax.set_xlim(0, max(p_lat) * 1.24)
    ax.legend(loc="center right", fontsize=6.5, frameon=True)
    for yi, ml, cl in zip(y, m_lat, calls):
        if cl > 0.01:
            ax.text(ml + 5.0, yi + h / 2, f"{rfmt(cl, 2)}/node", va="center", ha="left", fontsize=5.9, color="#1a252f")

    # Panel (c) (M4 Fix): Fast-Path Call Efficiency vs. Conditional Risk & Completion
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.grid(False)

    sub_r = df_sens[df_sens["sweep_parameter"] == "stop_scale_m"].copy()
    sub_r["s_num"] = sub_r["parameter_value"].astype(float)
    sub_r = sub_r.sort_values("bench20_calls_per_node")

    full_row = df[df["method"] == "RA-LOC-Full"].iloc[0]
    x_calls = np.append(sub_r["bench20_calls_per_node"].values, full_row["avg_planner_calls_mean"])
    y_comp = np.append(sub_r["bench20_completion"].values * 100.0, full_row["completion_rate_mean"] * 100.0)
    y_risk = np.append(sub_r["bench20_pooled_risk"].values * 100.0, full_row["pooled_cond_accepted_risk"] * 100.0)
    pt_lbls = [f"$s\\leq{v:.2f}$" for v in sub_r["s_num"].values] + ["Full"]

    l1 = ax.plot(x_calls, y_comp, "o-", color="#148f77", lw=1.35, ms=4.4, label="Completion (%)")
    l2 = ax2.plot(x_calls, y_risk, "s--", color="#c0392b", lw=1.35, ms=4.2, label="Cond. Risk (%)")

    offsets_c = {
        "$s\\leq1.30$": (-0.01, -1.75),
        "$s\\leq1.10$": (0.04, -1.35),
        "$s\\leq0.90$": (0.04, 0.95),
        "$s\\leq0.75$": (-0.15, -0.35),
        "Full": (-0.03, 0.95),
    }
    for xc, yc, lbl in zip(x_calls, y_comp, pt_lbls):
        dx, dy = offsets_c.get(lbl, (0.0, 0.9))
        ax.annotate(lbl, (xc + dx, yc + dy), fontsize=5.8, ha="center", color="#1a252f",
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.80))

    ax.set_xlabel("USP Calls / Node (Fast-Path $\\to$ Full)", fontsize=7.5)
    ax.set_ylabel("Reliable Completion (%)", fontsize=7.3, color="#148f77")
    ax2.set_ylabel("Pooled Cond. Risk (%)", fontsize=7.3, color="#c0392b")
    ax.tick_params(axis="y", labelcolor="#148f77")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax.set_xlim(min(x_calls) - 0.12, max(x_calls) + 0.14)
    ax.set_ylim(84.5, 96.8)
    ax2.set_ylim(3.2, 8.8)
    ax.set_title("(c) Call Rate vs. Completion & Risk", fontsize=8.3)
    lines_leg = l1 + l2
    ax.legend(lines_leg, [l.get_label() for l in lines_leg], loc="lower left", fontsize=6.5, frameon=True)

    save_fig(fig, "fig3_energy_overhead")


def plot_fig4_ablation():
    """
    ver1.10 m6 Fix: Upgraded to spacious 2-column 1x2 figure (`figsize=(7.35, 2.95)`):
      - Panel (a): Component Ablations, Pilot-Frozen CP, and Coupled-Stop (`20x5`)
      - Panel (b): External Validity Across 20 Disjoint Scenario Banks (`400` Scenarios: Mean +- Bank SD)
    """
    df_ab = pd.read_csv(os.path.join(DATA_DIR, "exp2_ablation.csv"))
    df_cs = pd.read_csv(os.path.join(DATA_DIR, "exp2b_coupled_stopping.csv")).set_index("variant")
    df_gen = pd.read_csv(os.path.join(DATA_DIR, "exp1g_multiseed_generalization.csv")).set_index("method")

    pf_row = df_cs.loc["Pilot-Frozen Two-Stage CP (40+40)"]
    cs_row = df_cs.loc["Coupled-Stop (3R-Cal -> q-Stop)"]
    extra_df = pd.DataFrame([
        {
            "variant": "Pilot-Frozen CP (40+40)",
            "completion_rate_mean": pf_row["completion_rate"],
            "coverage_rate_mean": pf_row["coverage_rate"],
            "pooled_cond_accepted_risk": pf_row["pooled_cond_risk"],
            "node_budget_viol_rate_mean": 0.0,
        },
        {
            "variant": "Coupled-Stop (3R-Cal)",
            "completion_rate_mean": cs_row["completion_rate"],
            "coverage_rate_mean": cs_row["coverage_rate"],
            "pooled_cond_accepted_risk": cs_row["pooled_cond_risk"],
            "node_budget_viol_rate_mean": 0.0,
        },
    ])
    df = pd.concat([df_ab, extra_df], ignore_index=True).iloc[::-1].reset_index(drop=True)

    short_ab = {
        "RA-LOC-Gated (Full)": "RA-LOC-Gated (DTM-CP)",
        "w/o Shield & Fallback": "w/o Shield & Det. FB",
        "w/o Timeout Guard": "w/o Timeout Guard",
        "w/o Simplex Fallback": "w/o Det. Fallback",
        "w/o Conformal Gate": "w/o Conformal Gate",
        "w/o Event Gating (Recal.)": "w/o Gating (Recal.)",
        "w/o Sem. Context (Fixed-q)": "w/o Ctx. Info (Fixed-q)",
        "w/o Sem. Context (Recal.)": "w/o Ctx. Info (Recal.)",
        "Pilot-Frozen CP (40+40)": "Pilot-Frozen CP (40+40)",
        "Coupled-Stop (3R-Cal)": "Mismatched q-Stop",
    }
    labels_a = [short_ab[v] for v in df["variant"]]
    y_a = np.arange(len(labels_a))
    h = 0.27

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.05), gridspec_kw={"width_ratios": [1.08, 1.00]})
    fig.subplots_adjust(wspace=0.40)

    ax = axes[0]
    ax.barh(y_a + h, df["completion_rate_mean"].values * 100, height=h, label="Completion (%)", color="#27ae60", edgecolor="black", linewidth=0.45)
    ax.barh(y_a, df["pooled_cond_accepted_risk"].values * 100, height=h, label="Pooled Risk (%)", color="#e74c3c", edgecolor="black", linewidth=0.45)
    ax.barh(y_a - h, df["node_budget_viol_rate_mean"].values * 100, height=h, label="Budget Viol. (%)", color="#8e44ad", edgecolor="black", linewidth=0.45)
    ax.set_yticks(y_a)
    ax.set_yticklabels(labels_a, fontsize=7.6)
    ax.set_xlabel("Rate (%)", fontsize=8.0)
    ax.set_title("(a) Ablation, Pilot-Frozen & Coupled-Stop ($20\\times 5$)", fontsize=8.4)
    ax.set_xlim(0, 106)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True)

    ax = axes[1]
    gen_order = [
        "Fast-Path-Only-RA", "Unverified-USP", "Always-Simplex-RA", "Gated-Simplex-RA",
        "RA-LOC-Full", "RA-LOC-Gated", "CIR-Gated-CtxHeur-RA", "Context-Heuristic-RA",
    ]
    y_b = np.arange(len(gen_order))
    c_means = [df_gen.loc[m, "completion_mean"] * 100.0 for m in gen_order]
    c_sds = [df_gen.loc[m, "completion_bank_sd"] * 100.0 for m in gen_order]
    cols_b = [PALETTE[m] for m in gen_order]
    lbls_b = [SHORT[m] for m in gen_order]
    bars_b = ax.barh(y_b, c_means, xerr=c_sds, capsize=2.2, height=0.62, color=cols_b, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_b)
    ax.set_yticklabels(lbls_b, fontsize=7.6)
    ax.set_xlabel("Reliable Completion Across 20 Banks (%, Mean $\\pm$ Bank SD)", fontsize=7.8)
    ax.set_title("(b) Generalization Over 400 Disjoint Scenarios (20 Banks)", fontsize=8.4)
    ax.set_xlim(0, 128)
    for b, v, s in zip(bars_b, c_means, c_sds):
        ax.text(v + s + 1.4, b.get_y() + b.get_height() / 2, f"{rfmt(v, 1)}$\\pm${rfmt(s, 1)}", va="center", ha="left", fontsize=6.5)

    save_fig(fig, "fig4_ablation")


def plot_fig5_operating_regimes():
    """2-column operating regime figure."""
    df_a = pd.read_csv(os.path.join(DATA_DIR, "exp3_boundary_nlos_budget.csv"))
    df_b = pd.read_csv(os.path.join(DATA_DIR, "exp3_boundary_deadline_latency.csv"))
    df_c = pd.read_csv(os.path.join(DATA_DIR, "exp3_boundary_hallucination_semantic.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.65))
    fig.subplots_adjust(wspace=0.58)

    sub_a = df_a[df_a["node_budget_mj"] == 12.0].sort_values("nlos_severity")
    x_nlos = sub_a["nlos_severity"].values
    ax = axes[0]
    for prefix, m_key, mk, lbl in [
        ("cgate", "CIR-Gated-CtxHeur-RA", "v-", "CIR-Gated-Ctx"),
        ("ra", "RA-LOC-Gated", "o-", "RA-LOC-Gated"),
        ("cir", "CIR-Heuristic-RA", "s--", "CIR-Heur-RA"),
    ]:
        sp_mat = np.column_stack([sub_a[f"{prefix}_split{s}"].values * 100.0 for s in range(5)])
        col = PALETTE[m_key]
        ax.fill_between(x_nlos, sp_mat.min(axis=1), sp_mat.max(axis=1), color=col, alpha=0.14)
        for s in range(5):
            ax.plot(x_nlos, sp_mat[:, s], ".", color=col, markersize=3.2, alpha=0.55)
        ax.plot(x_nlos, sub_a[f"{prefix}_completion"].values * 100.0, mk, color=col, lw=1.4, ms=4.2, label=lbl)

    ax.set_xlabel("NLOS Severity ($B_i=12$ mJ)")
    ax.set_ylabel("Completion (%, Mean & 5 Splits)")
    ax.set_title("(a) Transfer Comp. (Mean + Min–Max)")
    ax.set_ylim(-3, 105)
    ax.legend(loc="lower left", fontsize=6.4, frameon=True)

    def _draw_heatmap(ax, df_in, row_col, col_col, val_col, sig_col, title, xlabel, ylabel, fmt_str="{:+.1f}"):
        piv = df_in.pivot(index=row_col, columns=col_col, values=val_col) * 100.0
        piv_sig = df_in.pivot(index=row_col, columns=col_col, values=sig_col)
        lim = max(6.0, float(np.max(np.abs(piv.values))))
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="RdYlGn", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" if v < 2.0 else f"{int(v)}" for v in piv.columns], fontsize=6.6, rotation=24)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{v:.2f}" if v <= 1.0 else f"{int(v)}" for v in piv.index], fontsize=6.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                is_sig = bool(piv_sig.values[i, j])
                txt = fmt_str.format(val) if is_sig else f"({fmt_str.format(val)})"
                ax.text(j, i, txt, ha="center", va="center", fontsize=5.5 if not is_sig else 6.0,
                        fontweight="bold" if is_sig else "normal",
                        color="black" if abs(val) < 0.62 * lim else "white")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6.4)

    _draw_heatmap(axes[1], df_b, "planner_latency_ms", "deadline_ms", "delta_vs_unv", "sig_vs_unv",
                  "(b) $\\Delta$ vs. Unver.-USP (pp)", "Nom. Deadline $D_i$ (ms)", "Planner Latency (ms)", fmt_str="{:+.0f}")
    _draw_heatmap(axes[2], df_c, "hallucination_rate", "semantic_accuracy", "delta_vs_cgate", "sig_vs_cgate",
                  "(c) $\\Delta$ vs. CIR-Gated-Ctx (pp)", "Heuristic-Hit Rate $p_{\\mathrm{hit}}$", "Hallucination $p_{\\mathrm{hall}}$")

    save_fig(fig, "fig5_operating_regimes")


def plot_fig6_conformal_calibration():
    """
    Native 1-column width (3.50 in): Prominent descriptive-dispersion labeling per Section 6.2
    (`Descriptive Spread +-sqrt(sigma_sc^2+sigma_cal^2), Not a 95% CI`).
    """
    df = pd.read_csv(os.path.join(DATA_DIR, "exp4_conformal_calibration.csv"))

    fig, axes = plt.subplots(2, 1, figsize=(3.50, 4.45))
    fig.subplots_adjust(hspace=0.44)

    plot_specs = [
        ("RA-LOC-Gated", "o-", PALETTE["RA-LOC-Gated"], "RA-LOC-Gated"),
        ("RA-LOC-Full", "P-", PALETTE["RA-LOC-Full"], "RA-LOC-Full"),
        ("Context-Heuristic-RA", "D-", PALETTE["Context-Heuristic-RA"], "Ctx-Heur-RA"),
        ("CIR-Gated-CtxHeur-RA", "v-", PALETTE["CIR-Gated-CtxHeur-RA"], "CIR-Gated-Ctx"),
        ("CIR-Heuristic-RA", "s-", PALETTE["CIR-Heuristic-RA"], "CIR-Heur-RA"),
        ("Unverified-USP", "^--", PALETTE["Unverified-USP"], "Unver. (Ref. $\\hat{q}$)"),
    ]

    ax = axes[0]
    nom = sorted(df["nominal_coverage"].unique())
    ax.plot(nom, nom, "k--", linewidth=1.1, label="Nominal $1-\\alpha$")
    y_min_obs = 0.75
    for m, mk, col, lbl in plot_specs:
        sub = df[df["method"] == m].sort_values("nominal_coverage")
        tot_sd = np.sqrt(sub["empirical_coverage_scen_std"]**2 + sub["empirical_coverage_cal_std"]**2)
        lows = sub["empirical_coverage"] - tot_sd
        y_min_obs = min(y_min_obs, float(lows.min()))
        ax.errorbar(
            sub["nominal_coverage"], sub["empirical_coverage"],
            yerr=tot_sd, fmt=mk, color=col,
            capsize=2.2, linewidth=1.2, markersize=4.0, label=lbl
        )
    ax.set_xlabel("Nominal Coverage $1-\\alpha$ (Same Frozen Trajectories)", fontsize=7.8)
    ax.set_ylabel("Emp. Cov. ($\\pm$ Descriptive SD)", fontsize=7.8)
    ax.set_title("(a) DTM-CP Coverage (Bars: Descriptive $\\sqrt{\\sigma_{\\mathrm{sc}}^2+\\sigma_{\\mathrm{cal}}^2}$, Not CI)", fontsize=7.8)
    ax.set_ylim(max(0.42, y_min_obs - 0.04), 1.03)
    ax.legend(loc="lower right", frameon=True, fontsize=6.1, ncol=2)

    ax = axes[1]
    for m, mk, col, lbl in plot_specs:
        sub = df[(df["method"] == m) & (df["pooled_cond_accepted_risk"].notna())].sort_values("alpha")
        ax.plot(
            sub["pooled_cond_accepted_risk"] * 100.0,
            sub["completion_rate"] * 100.0,
            mk, color=col, linewidth=1.3, markersize=4.2, label=lbl
        )
        for _, row in sub.iterrows():
            if m == "RA-LOC-Gated":
                rx = row["pooled_cond_accepted_risk"] * 100.0
                ry = row["completion_rate"] * 100.0
                if row["alpha"] == 0.05:
                    ax.annotate("$\\alpha$=0.05", (rx + 0.22, ry - 4.8), fontsize=6.3, color=col)
                elif row["alpha"] == 0.10:
                    ax.annotate("$\\alpha$=0.10", (rx, ry), xytext=(rx - 0.95, ry - 15.5),
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.65), fontsize=6.3, color=col)
                elif row["alpha"] == 0.25:
                    ax.annotate("$\\alpha$=0.25", (rx - 0.18, ry + 3.4), fontsize=6.3, color=col)
    ax.set_xlabel("Pooled Conditional Accepted Risk (%)", fontsize=8.0)
    ax.set_ylabel("Reliable Completion Rate (%)", fontsize=8.0)
    ax.set_ylim(0, 104)
    ax.set_title("(b) Post-Hoc $\\alpha$-Sweep: Risk vs. Completion", fontsize=8.3)
    ax.legend(loc="lower right", frameon=True, fontsize=6.1, ncol=2)

    save_fig(fig, "fig6_conformal_calibration")


def main():
    plot_fig1_architecture()
    plot_fig2_main_comparison()
    plot_fig3_energy_overhead()
    plot_fig4_ablation()
    plot_fig5_operating_regimes()
    plot_fig6_conformal_calibration()
    print("All ver1.15 figures generated successfully.")


if __name__ == "__main__":
    main()
