"""
runtime_verifier.py (ver1.3)
Independent Deterministic Runtime Assurance (RTA) Verifier:
- M3 FIX (Order-Statistic Rank & Infinite Endpoint):
  Exact split conformal rank k = ceil((n+1)*(1-alpha)):
    - If k > n (e.g., alpha < 1/(n+1)), q_hat = +inf.
    - Otherwise q_hat = sorted_scores[k - 1] (exact k-th order statistic:
      e.g., 73rd for n=80, alpha=0.10).
- M3 FIX (Consistent No-Estimate Set & Coverage Equivalence):
  Nonconformity score v_i = ||x_hat - x|| / s_i if has_estimate else +inf.
  Prediction region C_{1-alpha} = D (entire domain) if q_hat == +inf,
  empty set if (not has_estimate and q_hat < +inf), and ball B(x_hat, q_hat*s_i)
  otherwise. Thus x_i in C_{1-alpha} <=> v_i <= q_hat holds identically in ALL cases!
  Selective acceptance A_i = 1 requires has_estimate AND q_hat < +inf AND
  q_hat * s_i <= R_req AND r_i <= 1.65.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from wsn_env import MODALITIES, SOLVER_CPU_MS, WSNScenario, compute_fim_trace_and_eig

SHIELD_BASE_CPU_MS = 0.35
SHIELD_FALLBACK_EXTRA_CPU_MS = 0.30
SHIELD_WORST_CPU_MS = SHIELD_BASE_CPU_MS + SHIELD_FALLBACK_EXTRA_CPU_MS  # 0.65 ms
CERTIFY_CPU_MS = 0.25
D_MIN_ADMISSION_MS = SHIELD_WORST_CPU_MS


@dataclass
class LocalizationPlan:
    anchor_indices: List[int]
    modality: str
    solver: str
    use_coop: bool = False
    coop_node_idx: Optional[int] = None


@dataclass
class ShieldResult:
    approved_plan: Optional[LocalizationPlan]
    was_repaired: bool
    used_fallback: bool
    rejection_reason: str
    verifier_cpu_ms: float


@dataclass
class CertificationResult:
    accepted: bool
    conformal_radius_m: float
    uncertainty_scale_m: float
    residual_score_m: float
    reason: str
    verifier_cpu_ms: float


def estimate_plan_cost(
    plan: LocalizationPlan,
    include_verifier_overhead: bool = True,
    used_fallback: bool = False,
    cost_reserve_mult: float = 1.0,
) -> Tuple[float, float, float, float, int]:
    spec = MODALITIES[plan.modality]
    k_anc = len(plan.anchor_indices)
    e_node = k_anc * spec.e_node_mj * cost_reserve_mult
    e_anc_each = spec.e_anchor_mj * cost_reserve_mult
    t_radio = (spec.latency_ms * (1.0 + 0.65 * max(0, k_anc - 1)) * cost_reserve_mult) if k_anc > 0 else 0.0
    packets = k_anc * spec.packets

    e_coop_relay = 0.0
    if plan.use_coop and plan.coop_node_idx is not None:
        cspec = MODALITIES["Coop"]
        e_node += cspec.e_node_mj * cost_reserve_mult
        e_coop_relay = cspec.e_anchor_mj * cost_reserve_mult
        t_radio += cspec.latency_ms * cost_reserve_mult
        packets += cspec.packets

    solver_ms = SOLVER_CPU_MS.get(plan.solver, SOLVER_CPU_MS["RANSAC-NLOS"])
    verifier_ms = (
        (SHIELD_BASE_CPU_MS + (SHIELD_FALLBACK_EXTRA_CPU_MS if used_fallback else 0.0) + CERTIFY_CPU_MS)
        if include_verifier_overhead
        else 0.0
    )
    return e_node, e_anc_each, e_coop_relay, t_radio + solver_ms + verifier_ms, packets


def select_d_optimal_anchors(
    approx_pos: np.ndarray,
    candidate_anchors: List[int],
    anchors_xy: np.ndarray,
    k_select: int,
    link_weights: Optional[np.ndarray] = None,
) -> List[int]:
    if len(candidate_anchors) <= k_select:
        return list(candidate_anchors)

    selected: List[int] = []
    remaining = list(candidate_anchors)

    def _score_first(a_idx: int) -> float:
        d = float(np.linalg.norm(approx_pos - anchors_xy[a_idx]))
        w = 1.0 if link_weights is None else float(link_weights[a_idx])
        return w / (1.0 + 0.02 * d)

    first = max(remaining, key=_score_first)
    selected.append(first)
    remaining.remove(first)

    J = np.eye(2) * 1e-3
    diff0 = approx_pos - anchors_xy[first]
    u0 = diff0 / max(float(np.linalg.norm(diff0)), 1e-3)
    w0 = 1.0 if link_weights is None else float(link_weights[first])
    J += w0 * np.outer(u0, u0)

    while len(selected) < k_select and remaining:
        best_a = remaining[0]
        best_val = -1e18
        for a in remaining:
            diff = approx_pos - anchors_xy[a]
            dist = max(float(np.linalg.norm(diff)), 1e-3)
            u = diff / dist
            w = (1.0 if link_weights is None else float(link_weights[a])) / (1.0 + 0.004 * dist)
            J_cand = J + w * np.outer(u, u)
            sign, logdet = np.linalg.slogdet(J_cand)
            val = logdet if sign > 0 else -1e9
            if val > best_val:
                best_val = val
                best_a = a
        selected.append(best_a)
        remaining.remove(best_a)
        diff = approx_pos - anchors_xy[best_a]
        dist = max(float(np.linalg.norm(diff)), 1e-3)
        u = diff / dist
        w = (1.0 if link_weights is None else float(link_weights[best_a])) / (1.0 + 0.004 * dist)
        J += w * np.outer(u, u)

    return selected


def exact_split_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    M3 FIX: Exact order-statistic split conformal quantile.
    Rank k = ceil((n + 1) * (1 - alpha)) in {1, ..., n + 1}:
      - If k > n (i.e., alpha < 1 / (n + 1)), returns +inf.
      - If k <= 0, returns 0.0.
      - Otherwise returns exact k-th order statistic sorted_scores[k - 1].
    """
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    if k <= 0:
        return 0.0
    sorted_s = np.sort(np.asarray(scores, dtype=float))
    return float(sorted_s[k - 1])


def conditional_finite_conformal_quantile(scores_ext: np.ndarray, alpha: float) -> float:
    """
    ver1.9 M3 FIX: Valid conditional finite Split-CP quantile over estimated calibration runs.
    Given extended calibration scores `scores_ext` (finite on `has_estimate=True`, `+inf` on
    `has_estimate=False`), restricts to the `n_fin` finite scores and returns the exact order
    statistic `ceil((n_fin + 1) * (1 - alpha))` (`+inf` when `n_fin < ceil(1/alpha - 1)`).
    When paired with trivial full-domain abstention `C(i) = D` (and `accepted = False`) on
    `has_estimate = False` test runs (`is_covered_domain_abstain`), marginal coverage satisfies:
      P(miscover) = P(G=1) * P(miscover | G=1) <= alpha * P(G=1) <= alpha.
    """
    arr = np.asarray(scores_ext, dtype=float)
    fin = arr[np.isfinite(arr)]
    return exact_split_conformal_quantile(fin, alpha)


def is_covered_extended(has_estimate: bool, error_m: float, scale_m: float, q_hat: float) -> bool:
    """
    M3 FIX: Exact extended-real equivalence x_i in C_{1-alpha} <=> v_i <= q_hat.
      - If q_hat == +inf: C_{1-alpha} = D (entire domain) => covered = True.
      - Else if not has_estimate: v_i = +inf > q_hat, C_{1-alpha} = empty => covered = False.
      - Else: covered <=> error_m <= q_hat * scale_m.
    """
    if np.isinf(q_hat) and q_hat > 0:
        return True
    if not has_estimate:
        return False
    return bool(error_m <= q_hat * scale_m + 1e-12)


def is_covered_domain_abstain(has_estimate: bool, error_m: float, scale_m: float, q_hat: float) -> bool:
    """
    ver1.9 M3 FIX: Coverage indicator for Conditional Finite Split-CP + Domain Abstention:
      - If `not has_estimate`: returns trivial full-domain region `C_{1-alpha}(i) = D`
        (uninformative abstention, `accepted = False`, `covered = True` since `x_i in D`).
      - If `has_estimate`: returns `True` when `q_hat == +inf`, else `error_m <= q_hat * scale_m`.
    """
    if not has_estimate:
        return True
    if np.isinf(q_hat) and q_hat > 0:
        return True
    return bool(error_m <= q_hat * scale_m + 1e-12)


class RuntimeVerifier:
    def __init__(
        self,
        alpha: float = 0.10,
        target_radius_m: float = 2.6,
        residual_kappa: float = 1.85,
        max_residual_score_m: float = 1.65,
        min_fim_eigval: float = 0.04,
        fim_trace_cap: float = 100.0,
        uncertainty_floor_sq: float = 0.04,
    ):
        self.alpha = alpha
        self.target_radius_m = target_radius_m
        self.residual_kappa = residual_kappa
        self.max_residual_score_m = max_residual_score_m
        self.min_fim_eigval = min_fim_eigval
        self.fim_trace_cap = fim_trace_cap
        self.uncertainty_floor_sq = uncertainty_floor_sq
        self.q_hat: float = 2.00
        self.calibration_scores: Optional[np.ndarray] = None

    def compute_uncertainty_scale(
        self,
        est_pos: np.ndarray,
        ref_positions: np.ndarray,
        sigmas: np.ndarray,
        residual_score: float,
    ) -> float:
        fim_tr, _ = compute_fim_trace_and_eig(est_pos, ref_positions, sigmas)
        fim_tr = min(fim_tr, self.fim_trace_cap)
        return float(np.sqrt(fim_tr + self.residual_kappa * (residual_score**2) + self.uncertainty_floor_sq))

    def set_calibration_scores(self, scores: np.ndarray, alpha: Optional[float] = None) -> float:
        self.calibration_scores = np.asarray(scores, dtype=float)
        if alpha is not None:
            self.alpha = alpha
        return self.update_alpha(self.alpha)

    def update_alpha(self, alpha: float) -> float:
        self.alpha = alpha
        if self.calibration_scores is None or len(self.calibration_scores) == 0:
            return self.q_hat
        self.q_hat = exact_split_conformal_quantile(self.calibration_scores, self.alpha)
        return self.q_hat

    def clone_with_alpha(self, alpha: float) -> "RuntimeVerifier":
        v = RuntimeVerifier(
            alpha=alpha,
            target_radius_m=self.target_radius_m,
            residual_kappa=self.residual_kappa,
            max_residual_score_m=self.max_residual_score_m,
            min_fim_eigval=self.min_fim_eigval,
            fim_trace_cap=self.fim_trace_cap,
            uncertainty_floor_sq=self.uncertainty_floor_sq,
        )
        if self.calibration_scores is not None:
            v.set_calibration_scores(self.calibration_scores, alpha=alpha)
        else:
            v.q_hat = self.q_hat
        return v

    def shield_plan(
        self,
        plan: LocalizationPlan,
        scenario: WSNScenario,
        target_idx: int,
        node_energy_rem: float,
        anchor_energy_rem: np.ndarray,
        all_node_energy_rem: np.ndarray,
        deadline_rem_ms: float,
        approx_pos: np.ndarray,
        existing_anchors: Optional[List[int]] = None,
        certified_neighbors: Optional[Dict[int, Tuple[np.ndarray, float]]] = None,
        enable_fallback: bool = True,
        cost_reserve_mult: float = 1.0,
        max_anchor_draw_mj: Optional[float] = None,
    ) -> ShieldResult:
        if deadline_rem_ms < SHIELD_BASE_CPU_MS - 1e-9:
            return ShieldResult(None, False, False, "INSUFFICIENT_TIME_FOR_SHIELD", 0.0)

        existing = set(existing_anchors or [])
        valid_modality = plan.modality if (isinstance(plan.modality, str) and plan.modality in MODALITIES) else "ToA"
        valid_solver = plan.solver if (isinstance(plan.solver, str) and plan.solver in SOLVER_CPU_MS) else "Huber-IRLS"

        dedup_anchors = []
        for a in plan.anchor_indices:
            if isinstance(a, (int, np.integer)) and not isinstance(a, bool):
                ai = int(a)
                if 0 <= ai < len(scenario.anchors) and ai not in dedup_anchors and ai not in existing:
                    dedup_anchors.append(ai)

        use_coop = bool(plan.use_coop and plan.coop_node_idx is not None and not isinstance(plan.coop_node_idx, bool))
        coop_idx = int(plan.coop_node_idx) if use_coop else None
        if use_coop and (certified_neighbors is None or coop_idx not in certified_neighbors or coop_idx == target_idx):
            use_coop = False
            coop_idx = None

        candidate = LocalizationPlan(dedup_anchors, valid_modality, valid_solver, use_coop, coop_idx)

        reason = self._check_invariants(
            candidate, scenario, node_energy_rem, anchor_energy_rem,
            all_node_energy_rem, deadline_rem_ms, approx_pos, existing,
            certified_neighbors, used_fallback=False, cost_reserve_mult=cost_reserve_mult,
            max_anchor_draw_mj=max_anchor_draw_mj,
        )
        if reason == "OK":
            return ShieldResult(candidate, False, False, "OK", SHIELD_BASE_CPU_MS)

        if (not enable_fallback) or (deadline_rem_ms < SHIELD_WORST_CPU_MS - 1e-9):
            return ShieldResult(None, False, False, reason, SHIELD_BASE_CPU_MS)

        fallback_plan = self._simplex_fallback(
            scenario=scenario,
            node_energy_rem=node_energy_rem,
            anchor_energy_rem=anchor_energy_rem,
            all_node_energy_rem=all_node_energy_rem,
            deadline_rem_ms=deadline_rem_ms,
            approx_pos=approx_pos,
            existing=existing,
            preferred_modality=valid_modality,
            target_idx=target_idx,
            certified_neighbors=certified_neighbors,
            cost_reserve_mult=cost_reserve_mult,
            max_anchor_draw_mj=max_anchor_draw_mj,
        )
        return ShieldResult(
            approved_plan=fallback_plan,
            was_repaired=fallback_plan is not None,
            used_fallback=True,
            rejection_reason=reason,
            verifier_cpu_ms=SHIELD_WORST_CPU_MS,
        )

    def _check_invariants(
        self,
        plan: LocalizationPlan,
        scenario: WSNScenario,
        node_energy_rem: float,
        anchor_energy_rem: np.ndarray,
        all_node_energy_rem: np.ndarray,
        deadline_rem_ms: float,
        approx_pos: np.ndarray,
        existing: set,
        certified_neighbors: Optional[Dict[int, Tuple[np.ndarray, float]]],
        used_fallback: bool,
        cost_reserve_mult: float = 1.0,
        max_anchor_draw_mj: Optional[float] = None,
    ) -> str:
        has_coop = bool(plan.use_coop and plan.coop_node_idx is not None)
        total_links = len(existing) + len(plan.anchor_indices) + (1 if has_coop else 0)
        if len(plan.anchor_indices) == 0 and not has_coop:
            return "EMPTY_PLAN"
        if total_links < 3:
            return "INSUFFICIENT_LINKS"

        e_node, e_anc_each, e_coop_relay, t_total_ms, _ = estimate_plan_cost(
            plan, include_verifier_overhead=True, used_fallback=used_fallback, cost_reserve_mult=cost_reserve_mult
        )
        if e_node > node_energy_rem + 1e-9:
            return "NODE_ENERGY_VIOLATION"
        for a in plan.anchor_indices:
            if e_anc_each > anchor_energy_rem[a] + 1e-9:
                return "ANCHOR_ENERGY_VIOLATION"
        if max_anchor_draw_mj is not None:
            if len(plan.anchor_indices) * e_anc_each > max_anchor_draw_mj + 1e-9:
                return "ANCHOR_FAIR_QUOTA_EXCEEDED"
        if has_coop and plan.coop_node_idx is not None:
            if e_coop_relay > all_node_energy_rem[plan.coop_node_idx] + 1e-9:
                return "COOP_NEIGHBOR_ENERGY_VIOLATION"
        if t_total_ms > deadline_rem_ms + 1e-9:
            return "DEADLINE_VIOLATION"

        ref_pts = [scenario.anchors[a] for a in list(existing) + list(plan.anchor_indices)]
        sigs = [MODALITIES[plan.modality].los_sigma_m] * len(ref_pts)
        if has_coop and certified_neighbors is not None and plan.coop_node_idx in certified_neighbors:
            nb_pos, nb_unc = certified_neighbors[plan.coop_node_idx]
            ref_pts.append(nb_pos)
            sigs.append(float(np.sqrt(MODALITIES["Coop"].los_sigma_m**2 + nb_unc**2)))

        if len(ref_pts) >= 3:
            _, lam_min = compute_fim_trace_and_eig(approx_pos, np.array(ref_pts), np.array(sigs))
            if lam_min < self.min_fim_eigval:
                return "DEGENERATE_GEOMETRY"

        return "OK"

    def _simplex_fallback(
        self,
        scenario: WSNScenario,
        node_energy_rem: float,
        anchor_energy_rem: np.ndarray,
        all_node_energy_rem: np.ndarray,
        deadline_rem_ms: float,
        approx_pos: np.ndarray,
        existing: set,
        preferred_modality: str,
        target_idx: int,
        certified_neighbors: Optional[Dict[int, Tuple[np.ndarray, float]]],
        cost_reserve_mult: float = 1.0,
        max_anchor_draw_mj: Optional[float] = None,
    ) -> Optional[LocalizationPlan]:
        modality_order = (
            ["ToA", "RSSI", preferred_modality]
            if max_anchor_draw_mj is not None
            else [preferred_modality, "ToA", "RSSI"]
        )
        seen_m = set()
        for mod in modality_order:
            if mod in seen_m or mod not in MODALITIES:
                continue
            seen_m.add(mod)
            spec = MODALITIES[mod]
            avail = [
                a for a in range(len(scenario.anchors))
                if a not in existing and anchor_energy_rem[a] >= spec.e_anchor_mj * cost_reserve_mult + 1e-9
            ]
            if not avail:
                continue
            max_k_energy = int(np.floor(node_energy_rem / max(spec.e_node_mj * cost_reserve_mult, 1e-9)))
            if max_k_energy <= 0:
                continue

            min_needed = max(1, 3 - len(existing))
            cir_w = 1.0 / (0.25 + scenario.cir_skew_matrix[target_idx])
            if max_anchor_draw_mj is not None:
                rem_scale = np.maximum(anchor_energy_rem, 0.0) / max(float(np.max(anchor_energy_rem)), 1e-6)
                cir_w = cir_w * (0.35 + 0.65 * rem_scale)

            for k_use in range(min(max_k_energy, len(avail), 4 if len(existing) == 0 else 2), min_needed - 1, -1):
                chosen = select_d_optimal_anchors(approx_pos, avail, scenario.anchors, k_use, link_weights=cir_w)
                solver = "RANSAC-NLOS" if len(existing) + len(chosen) >= 5 else "Huber-IRLS"
                for s_try in ([solver, "Huber-IRLS"] if solver == "RANSAC-NLOS" else [solver]):
                    plan = LocalizationPlan(chosen, mod, s_try, use_coop=False)
                    if (
                        self._check_invariants(
                            plan, scenario, node_energy_rem, anchor_energy_rem,
                            all_node_energy_rem, deadline_rem_ms, approx_pos, existing,
                            certified_neighbors, used_fallback=True, cost_reserve_mult=cost_reserve_mult,
                            max_anchor_draw_mj=max_anchor_draw_mj,
                        )
                        == "OK"
                    ):
                        return plan
        return None

    def certify_estimate(
        self,
        est_pos: Optional[np.ndarray],
        ref_positions: Optional[np.ndarray],
        sigmas: Optional[np.ndarray],
        residual_score: float,
        use_conformal: bool = True,
        has_estimate: bool = True,
    ) -> CertificationResult:
        """
        Post-Trajectory DTM-CP Certification Gate (M3 FIX):
        Forces abstention whenever has_estimate=False or q_hat=+inf.
        """
        if not has_estimate or est_pos is None or ref_positions is None or sigmas is None:
            rad = float("inf") if (np.isinf(self.q_hat) and self.q_hat > 0) else 0.0
            return CertificationResult(False, rad, float("inf"), float("inf"), "NO_ESTIMATE_ABSTAIN", CERTIFY_CPU_MS)

        scale = self.compute_uncertainty_scale(est_pos, ref_positions, sigmas, residual_score)
        if use_conformal:
            if np.isinf(self.q_hat) and self.q_hat > 0:
                return CertificationResult(False, float("inf"), scale, residual_score, "INF_QUANTILE_ABSTAIN", CERTIFY_CPU_MS)
            radius = self.q_hat * scale
            if radius <= self.target_radius_m and residual_score <= self.max_residual_score_m:
                return CertificationResult(True, radius, scale, residual_score, "CERTIFIED", CERTIFY_CPU_MS)
            reason = "RADIUS_EXCEEDED" if radius > self.target_radius_m else "RESIDUAL_HIGH"
            return CertificationResult(False, radius, scale, residual_score, reason, CERTIFY_CPU_MS)
        else:
            radius = 2.0 * scale
            accepted = residual_score <= 1.80
            return CertificationResult(
                accepted, radius, scale, residual_score,
                "HEURISTIC_PASS" if accepted else "HEURISTIC_FAIL", CERTIFY_CPU_MS
            )
