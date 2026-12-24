"""
wsn_env.py (ver1.2)
Physically corrected Wireless Sensor Network (WSN) environment:
- M4 FIX: Decouples prior_positions RNG stream from topology/budgets/deadlines
  so changing prior_std_m NEVER alters budgets, deadlines, or obstacles.
- M2/M7: Cooperative physical distance uses neighbor's TRUE position while solver
  uses neighbor's ESTIMATED position with heuristic scalar uncertainty-proxy inflation.
- M6: Exact deterministic solver and rule/parse CPU time proxies exported cleanly.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class ModalitySpec:
    name: str
    e_node_mj: float
    e_anchor_mj: float
    latency_ms: float
    packets: int
    los_sigma_m: float
    nlos_sigma_m: float
    nlos_bias_scale: float


MODALITIES: Dict[str, ModalitySpec] = {
    "RSSI": ModalitySpec("RSSI", 0.35, 0.25, 4.0, 2, 2.60, 2.20, 1.15),
    "ToA": ModalitySpec("ToA", 1.15, 0.95, 9.0, 4, 0.45, 1.10, 1.00),
    "ToA-MS": ModalitySpec("ToA-MS", 2.35, 1.90, 17.0, 8, 0.28, 0.65, 0.42),
    "Coop": ModalitySpec("Coop", 1.55, 1.20, 13.0, 6, 0.58, 0.95, 0.70),
}

DEFAULT_MODALITIES: Dict[str, ModalitySpec] = dict(MODALITIES)


@contextmanager
def override_modalities(custom_mods: Dict[str, ModalitySpec]):
    """Context manager swapping in-place MODALITIES across all importing modules cleanly."""
    saved = dict(MODALITIES)
    try:
        MODALITIES.clear()
        MODALITIES.update(custom_mods)
        yield
    finally:
        MODALITIES.clear()
        MODALITIES.update(saved)


def make_scaled_modalities(
    e_scale: float = 1.0,
    t_scale: float = 1.0,
    base_mods: Optional[Dict[str, ModalitySpec]] = None,
) -> Dict[str, ModalitySpec]:
    src = DEFAULT_MODALITIES if base_mods is None else base_mods
    return {
        k: ModalitySpec(
            v.name,
            v.e_node_mj * e_scale,
            v.e_anchor_mj * e_scale,
            v.latency_ms * t_scale,
            v.packets,
            v.los_sigma_m,
            v.nlos_sigma_m,
            v.nlos_bias_scale,
        )
        for k, v in src.items()
    }

# Unified simulation CPU time proxies (ms)
SOLVER_CPU_MS: Dict[str, float] = {
    "WLS": 0.45,
    "Huber-IRLS": 0.85,
    "RANSAC-NLOS": 2.40,
}

RULE_CPU_MS = 0.20
BANDIT_CPU_MS = 0.45
JSON_PARSE_CPU_MS = 0.15


@dataclass
class Obstacle:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    bias_min: float = 2.5
    bias_max: float = 7.0
    label: str = "metal_rack"


@dataclass
class WSNScenario:
    field_size: float
    anchors: np.ndarray
    targets: np.ndarray
    obstacles: List[Obstacle]
    faulty_anchors: List[int]
    fault_bias_m: np.ndarray
    node_budgets_mj: np.ndarray
    anchor_budgets_mj: np.ndarray
    deadlines_ms: np.ndarray
    nlos_matrix: np.ndarray
    nlos_bias_matrix: np.ndarray
    cir_skew_matrix: np.ndarray
    context_advisory_scores: np.ndarray
    prior_positions: np.ndarray
    nlos_severity: float
    context_richness: float
    prior_std_m: float
    coop_nlos_matrix: Optional[np.ndarray] = None
    coop_nlos_bias_matrix: Optional[np.ndarray] = None


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def _segments_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    return (
        _ccw(p1[0], p1[1], p3[0], p3[1], p4[0], p4[1])
        != _ccw(p2[0], p2[1], p3[0], p3[1], p4[0], p4[1])
    ) and (
        _ccw(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        != _ccw(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
    )


def segment_intersects_box(p1: np.ndarray, p2: np.ndarray, obs: Obstacle) -> bool:
    if max(p1[0], p2[0]) < obs.x_min or min(p1[0], p2[0]) > obs.x_max:
        return False
    if max(p1[1], p2[1]) < obs.y_min or min(p1[1], p2[1]) > obs.y_max:
        return False
    for p in (p1, p2):
        if obs.x_min <= p[0] <= obs.x_max and obs.y_min <= p[1] <= obs.y_max:
            return True
    corners = [
        np.array([obs.x_min, obs.y_min]),
        np.array([obs.x_max, obs.y_min]),
        np.array([obs.x_max, obs.y_max]),
        np.array([obs.x_min, obs.y_max]),
    ]
    edges = [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ]
    return any(_segments_intersect(p1, p2, e1, e2) for e1, e2 in edges)


def generate_scenario(
    rng: np.random.Generator,
    n_targets: int = 80,
    n_anchors: int = 16,
    field_size: float = 100.0,
    nlos_severity: float = 0.65,
    context_richness: float = 0.85,
    node_budget_mj: float = 11.5,
    anchor_budget_mj: float = 140.0,
    deadline_ms: float = 480.0,
    prior_std_m: float = 11.0,
) -> WSNScenario:
    """
    Generate a mixed LOS/NLOS WSN deployment.
    M4 FIX: Budgets and deadlines are drawn BEFORE prior_positions (which uses
    an isolated derived seed), so changing prior_std_m NEVER perturbs resources!
    """
    grid_n = int(np.sqrt(n_anchors))
    coords = np.linspace(8.0, field_size - 8.0, grid_n)
    anchors = []
    for gx in coords:
        for gy in coords:
            jitter = rng.uniform(-3.0, 3.0, size=2)
            anchors.append(np.clip(np.array([gx, gy]) + jitter, 3.0, field_size - 3.0))
    anchors = np.array(anchors[:n_anchors], dtype=float)

    n_obs = int(round(1 + 6 * nlos_severity)) if nlos_severity > 0.05 else 0
    obstacles: List[Obstacle] = []
    for k in range(n_obs):
        w = rng.uniform(10.0, 14.0 + 10.0 * nlos_severity)
        h = rng.uniform(10.0, 14.0 + 10.0 * nlos_severity)
        x0 = rng.uniform(10.0, field_size - 10.0 - w)
        y0 = rng.uniform(10.0, field_size - 10.0 - h)
        obstacles.append(
            Obstacle(
                x_min=x0, y_min=y0, x_max=x0 + w, y_max=y0 + h,
                bias_min=2.0 + 1.5 * nlos_severity,
                bias_max=4.5 + 4.5 * nlos_severity,
                label=f"obstacle_{k}",
            )
        )

    targets = []
    while len(targets) < n_targets:
        pt = rng.uniform(6.0, field_size - 6.0, size=2)
        inside = any(
            o.x_min - 0.5 <= pt[0] <= o.x_max + 0.5 and o.y_min - 0.5 <= pt[1] <= o.y_max + 0.5
            for o in obstacles
        )
        if not inside:
            targets.append(pt)
    targets = np.array(targets, dtype=float)

    n_faulty = 2 if nlos_severity >= 0.55 else (1 if nlos_severity >= 0.25 else 0)
    faulty_anchors = list(rng.choice(n_anchors, size=n_faulty, replace=False)) if n_faulty > 0 else []
    fault_bias_m = np.zeros(n_anchors, dtype=float)
    for fa in faulty_anchors:
        fault_bias_m[fa] = rng.uniform(3.5, 6.5)

    nlos_matrix = np.zeros((n_targets, n_anchors), dtype=bool)
    nlos_bias_matrix = np.zeros((n_targets, n_anchors), dtype=float)
    for i in range(n_targets):
        for j in range(n_anchors):
            hit_biases = []
            for obs in obstacles:
                if segment_intersects_box(targets[i], anchors[j], obs):
                    hit_biases.append(rng.uniform(obs.bias_min, obs.bias_max))
            if hit_biases or j in faulty_anchors:
                nlos_matrix[i, j] = True
                nlos_bias_matrix[i, j] = (sum(hit_biases) if hit_biases else 0.0) + fault_bias_m[j]

    cir_skew_matrix = np.where(
        nlos_matrix,
        rng.normal(0.68, 0.22, size=(n_targets, n_anchors)),
        rng.normal(0.32, 0.22, size=(n_targets, n_anchors)),
    )
    cir_skew_matrix = np.clip(cir_skew_matrix, 0.0, 1.0)

    clean_signal = np.where(
        nlos_matrix,
        rng.beta(5.0, 1.6, size=(n_targets, n_anchors)),
        rng.beta(1.6, 5.0, size=(n_targets, n_anchors)),
    )
    noise_signal = rng.uniform(0.15, 0.85, size=(n_targets, n_anchors))
    context_advisory_scores = np.clip(
        context_richness * clean_signal + (1.0 - context_richness) * noise_signal,
        0.0, 1.0,
    )

    # M4 FIX: Draw budgets and deadlines BEFORE prior_positions!
    node_budgets = node_budget_mj * rng.uniform(0.85, 1.15, size=n_targets)
    anchor_budgets = anchor_budget_mj * rng.uniform(0.85, 1.15, size=n_anchors)
    deadlines = deadline_ms * rng.uniform(0.90, 1.10, size=n_targets)

    # Isolated RNG for prior_positions
    prior_seed = int(rng.integers(0, 2**31 - 1))
    prior_rng = np.random.default_rng(prior_seed)
    if prior_std_m <= 0.0:
        prior_positions = np.full((n_targets, 2), field_size * 0.5, dtype=float)
    else:
        prior_positions = np.clip(
            targets + prior_rng.normal(0.0, prior_std_m, size=(n_targets, 2)),
            2.0, field_size - 2.0,
        )

    return WSNScenario(
        field_size=field_size,
        anchors=anchors,
        targets=targets,
        obstacles=obstacles,
        faulty_anchors=faulty_anchors,
        fault_bias_m=fault_bias_m,
        node_budgets_mj=node_budgets,
        anchor_budgets_mj=anchor_budgets,
        deadlines_ms=deadlines,
        nlos_matrix=nlos_matrix,
        nlos_bias_matrix=nlos_bias_matrix,
        cir_skew_matrix=cir_skew_matrix,
        context_advisory_scores=context_advisory_scores,
        prior_positions=prior_positions,
        nlos_severity=nlos_severity,
        context_richness=context_richness,
        prior_std_m=prior_std_m,
    )


# M2 FIX: Second Synthetic UWB-Inspired Ranging-Level Proxy Profile
# Provenance split (documented explicitly in Table II, Table III, and `parameter_provenance_manifest.json`):
#   (1) Literature-measured reference: Polonelli et al. (IEEE SAS 2022) measure ~55 mW average active
#       power over a 2.5 ms Qorvo DW3000 DS-TWR radio exchange (~0.1375 mJ bare transceiver window).
#   (2) Protocol-scaled quantities: adding slot guard + SPI/MCU framing overhead yields 5.2 ms / 0.30 mJ
#       tag (0.24 mJ responder) per single-slot `ToA` exchange, scaled proportionally to 2-frame `RSSI`
#       (2.0 ms, 0.09/0.06 mJ), 8-frame multi-burst `ToA-MS` (12.5 ms, 0.88/0.70 mJ), and 4-frame peer
#       `Coop` (7.5 ms, 0.42/0.34 mJ).
#   (3) Author-specified synthetic proxy parameters: ranging noise sigmas (`los_sigma_m`, `nlos_sigma_m`)
#       and modality bias scales (`nlos_bias_scale`), evaluated as a second synthetic ranging-level
#       stress benchmark rather than waveform-level IEEE 802.15.4a CIR/detector or hardware validation.
UWB_RANGING_PROXY_MODALITIES: Dict[str, ModalitySpec] = {
    "RSSI": ModalitySpec("RSSI", 0.09, 0.06, 2.0, 2, 2.20, 1.90, 1.15),
    "ToA": ModalitySpec("ToA", 0.30, 0.24, 5.2, 3, 0.14, 0.72, 1.00),
    "ToA-MS": ModalitySpec("ToA-MS", 0.88, 0.70, 12.5, 8, 0.08, 0.42, 0.45),
    "Coop": ModalitySpec("Coop", 0.42, 0.34, 7.5, 4, 0.20, 0.65, 0.72),
}
# Backward-compatible alias
DW3000_MODALITIES = UWB_RANGING_PROXY_MODALITIES


def generate_uwb_ranging_proxy_scenario(
    rng: np.random.Generator,
    n_targets: int = 80,
    n_anchors: int = 16,
    field_size: float = 80.0,
    d_decay_los_m: float = 26.0,
    context_richness: float = 0.80,
    node_budget_mj: float = 2.55,
    anchor_budget_mj: float = 28.0,
    deadline_ms: float = 280.0,
    prior_std_m: float = 9.0,
) -> WSNScenario:
    """
    M2 FIX: Second Synthetic UWB-Inspired Ranging-Level Proxy Benchmark:
    Constructs a non-box-obstacle ranging-level stress environment qualitatively inspired by
    industrial UWB propagation (Molisch et al., IEEE TAP 2006) and low-power DS-TWR budgets
    (Polonelli et al., IEEE SAS 2022), WITHOUT claiming waveform-level Saleh-Valenzuela multipath
    synthesis or receiver first-path detection:
      - Distance- and clutter-zone-dependent Bernoulli LOS law `p_los(d) = exp(-d * gamma_clut / 26.0)`
        applied consistently to BOTH target-anchor links AND target-target cooperative links!
      - Heavy-tailed right-skewed Gamma + LogNormal excess-delay NLOS bias on both anchor & peer links.
      - Label-conditional Beta link-quality and map-advisory proxy features (`Beta(4.2,2.1)` vs `Beta(2.0,4.4)`).
    """
    grid_n = int(round(np.sqrt(n_anchors)))
    coords = np.linspace(6.0, field_size - 6.0, grid_n)
    anchors = []
    for gx in coords:
        for gy in coords:
            anchors.append(np.clip(np.array([gx, gy]) + rng.uniform(-2.5, 2.5, size=2), 2.0, field_size - 2.0))
    anchors = np.array(anchors[:n_anchors], dtype=float)
    targets = rng.uniform(5.0, field_size - 5.0, size=(n_targets, 2))

    # Spatially correlated clutter zones (author-specified synthetic blockage centers)
    clutter_centers = rng.uniform(15.0, field_size - 15.0, size=(3, 2))
    nlos_matrix = np.zeros((n_targets, n_anchors), dtype=bool)
    nlos_bias_matrix = np.zeros((n_targets, n_anchors), dtype=float)

    for i in range(n_targets):
        for j in range(n_anchors):
            d_ij = float(np.linalg.norm(targets[i] - anchors[j]))
            mid = 0.5 * (targets[i] + anchors[j])
            min_clut = float(np.min(np.linalg.norm(clutter_centers - mid[None, :], axis=1)))
            clutter_boost = 1.65 if min_clut < 16.0 else 1.0
            p_los = float(np.exp(-(d_ij * clutter_boost) / max(d_decay_los_m, 1.0)))
            is_nlos = bool(rng.random() > p_los)
            nlos_matrix[i, j] = is_nlos
            if is_nlos:
                gamma_b = float(rng.gamma(shape=2.1, scale=1.05))
                logn_b = float(0.35 * rng.lognormal(mean=0.25, sigma=0.55))
                nlos_bias_matrix[i, j] = gamma_b + logn_b * (1.0 + 0.008 * d_ij)

    # Label-conditional Beta proxy features (synthetic link-quality & advisory scores)
    cir_raw = np.where(
        nlos_matrix,
        rng.beta(4.2, 2.1, size=(n_targets, n_anchors)),
        rng.beta(2.0, 4.4, size=(n_targets, n_anchors)),
    )
    cir_skew_matrix = np.clip(cir_raw, 0.0, 1.0)

    clean_adv = np.where(
        nlos_matrix,
        rng.beta(4.4, 1.9, size=(n_targets, n_anchors)),
        rng.beta(1.9, 4.4, size=(n_targets, n_anchors)),
    )
    noise_adv = rng.uniform(0.15, 0.85, size=(n_targets, n_anchors))
    context_advisory_scores = np.clip(
        context_richness * clean_adv + (1.0 - context_richness) * noise_adv, 0.0, 1.0
    )

    node_budgets = node_budget_mj * rng.uniform(0.85, 1.15, size=n_targets)
    anchor_budgets = anchor_budget_mj * rng.uniform(0.80, 1.20, size=n_anchors)
    deadlines = deadline_ms * rng.uniform(0.90, 1.10, size=n_targets)

    prior_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    prior_positions = np.clip(
        targets + prior_rng.normal(0.0, prior_std_m, size=(n_targets, 2)), 2.0, field_size - 2.0
    )

    # M2 FIX: Symmetric peer-to-peer cooperative NLOS & excess-delay bias matrix governed by the
    # IDENTICAL clutter-boosted distance-decaying LOS and Gamma+LogNormal NLOS law as anchor links!
    coop_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    coop_nlos_mat = np.zeros((n_targets, n_targets), dtype=bool)
    coop_bias_mat = np.zeros((n_targets, n_targets), dtype=float)
    for i in range(n_targets):
        for k in range(i):
            d_ik = float(np.linalg.norm(targets[i] - targets[k]))
            mid_ik = 0.5 * (targets[i] + targets[k])
            min_clut_ik = float(np.min(np.linalg.norm(clutter_centers - mid_ik[None, :], axis=1)))
            c_boost_ik = 1.65 if min_clut_ik < 16.0 else 1.0
            p_los_ik = float(np.exp(-(d_ik * c_boost_ik) / max(d_decay_los_m, 1.0)))
            is_nlos_ik = bool(coop_rng.random() > p_los_ik)
            coop_nlos_mat[i, k] = coop_nlos_mat[k, i] = is_nlos_ik
            if is_nlos_ik:
                gb_ik = float(coop_rng.gamma(shape=2.1, scale=1.05))
                lb_ik = float(0.35 * coop_rng.lognormal(mean=0.25, sigma=0.55))
                b_val = gb_ik + lb_ik * (1.0 + 0.008 * d_ik)
                coop_bias_mat[i, k] = coop_bias_mat[k, i] = b_val

    return WSNScenario(
        field_size=field_size,
        anchors=anchors,
        targets=targets,
        obstacles=[],
        faulty_anchors=[],
        fault_bias_m=np.zeros(n_anchors, dtype=float),
        node_budgets_mj=node_budgets,
        anchor_budgets_mj=anchor_budgets,
        deadlines_ms=deadlines,
        nlos_matrix=nlos_matrix,
        nlos_bias_matrix=nlos_bias_matrix,
        cir_skew_matrix=cir_skew_matrix,
        context_advisory_scores=context_advisory_scores,
        prior_positions=prior_positions,
        nlos_severity=float(np.mean(nlos_matrix)),
        context_richness=context_richness,
        prior_std_m=prior_std_m,
        coop_nlos_matrix=coop_nlos_mat,
        coop_nlos_bias_matrix=coop_bias_mat,
    )


# Backward-compatible alias
generate_ieee802154a_scenario = generate_uwb_ranging_proxy_scenario


def simulate_range_measurement(
    rng: np.random.Generator,
    scenario: WSNScenario,
    target_idx: int,
    anchor_idx: int,
    modality: str,
    coop_true_pos: Optional[np.ndarray] = None,
    coop_uncertainty_proxy_m: float = 0.0,
    is_coop: bool = False,
    coop_node_idx: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Simulate range measurement. For cooperative links, physical distance uses the
    neighbor's TRUE position while returning a heuristic scalar uncertainty-proxy
    inflated sigma (sqrt(sigma_coop^2 + s_k^2)). When `scenario.coop_nlos_matrix` is
    present (UWB-inspired ranging proxy), peer links undergo the exact same NLOS
    occurrence and heavy-tail excess-delay law as anchor links.
    """
    spec = MODALITIES[modality]
    p_target = scenario.targets[target_idx]

    if is_coop and coop_true_pos is not None:
        true_d = float(np.linalg.norm(p_target - coop_true_pos))
        if scenario.coop_nlos_matrix is not None and coop_node_idx is not None:
            is_nlos = bool(scenario.coop_nlos_matrix[target_idx, int(coop_node_idx)])
            raw_b = float(scenario.coop_nlos_bias_matrix[target_idx, int(coop_node_idx)]) if is_nlos else 0.0
            dist_f = 1.0 + 0.0025 * true_d
            bias = raw_b * spec.nlos_bias_scale if is_nlos else 0.0
            meas_sigma = np.sqrt((spec.los_sigma_m * dist_f) ** 2 + (spec.nlos_sigma_m**2 if is_nlos else 0.0))
        else:
            is_nlos = any(segment_intersects_box(p_target, coop_true_pos, o) for o in scenario.obstacles)
            bias = rng.uniform(1.8, 4.2) * spec.nlos_bias_scale if is_nlos else 0.0
            meas_sigma = np.sqrt(spec.los_sigma_m**2 + (spec.nlos_sigma_m**2 if is_nlos else 0.0))
        meas = max(0.2, true_d + bias + rng.normal(0.0, meas_sigma))
        eff_sigma = float(np.sqrt(spec.los_sigma_m**2 + coop_uncertainty_proxy_m**2))
        return meas, eff_sigma

    p_anc = scenario.anchors[anchor_idx]
    true_d = float(np.linalg.norm(p_target - p_anc))
    is_nlos = bool(scenario.nlos_matrix[target_idx, anchor_idx])
    raw_bias = float(scenario.nlos_bias_matrix[target_idx, anchor_idx])
    dist_factor = 1.0 + 0.0025 * true_d
    if is_nlos:
        bias = raw_bias * spec.nlos_bias_scale
        sigma = np.sqrt((spec.los_sigma_m * dist_factor) ** 2 + spec.nlos_sigma_m**2)
    else:
        bias = 0.0
        sigma = spec.los_sigma_m * dist_factor

    meas = max(0.2, true_d + bias + rng.normal(0.0, sigma))
    return meas, spec.los_sigma_m * dist_factor


def compute_fim_proxy(pos: np.ndarray, ref_positions: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    J = np.zeros((2, 2), dtype=float)
    for p_ref, sig in zip(ref_positions, sigmas):
        diff = pos - p_ref
        dist = max(float(np.linalg.norm(diff)), 1e-3)
        u = diff / dist
        w = 1.0 / max(sig * sig, 1e-4)
        J += w * np.outer(u, u)
    return J


def compute_fim_trace_and_eig(pos: np.ndarray, ref_positions: np.ndarray, sigmas: np.ndarray) -> Tuple[float, float]:
    J = compute_fim_proxy(pos, ref_positions, sigmas)
    eigvals = np.linalg.eigvalsh(J)
    lam_min = float(max(eigvals[0], 0.0))
    if lam_min < 1e-6:
        return 1e4, lam_min
    inv_tr = float(np.sum(1.0 / np.maximum(eigvals, 1e-6)))
    return inv_tr, lam_min


def _linear_init(ref_positions: np.ndarray, ranges: np.ndarray, field_size: float) -> np.ndarray:
    k = len(ranges)
    if k < 3:
        return np.mean(ref_positions, axis=0)
    x0, y0 = ref_positions[0]
    r0 = ranges[0]
    A, b = [], []
    for i in range(1, k):
        xi, yi = ref_positions[i]
        ri = ranges[i]
        A.append([2.0 * (xi - x0), 2.0 * (yi - y0)])
        b.append(r0**2 - ri**2 + xi**2 - x0**2 + yi**2 - y0**2)
    try:
        sol, _, _, _ = np.linalg.lstsq(np.array(A, dtype=float), np.array(b, dtype=float), rcond=None)
        if np.all(np.isfinite(sol)):
            return np.clip(sol, 0.0, field_size)
    except np.linalg.LinAlgError:
        pass
    return np.clip(np.mean(ref_positions, axis=0), 0.0, field_size)


def solve_wls(
    ref_positions: np.ndarray,
    ranges: np.ndarray,
    sigmas: np.ndarray,
    field_size: float = 100.0,
    init_pos: Optional[np.ndarray] = None,
    max_iter: int = 18,
    huber_delta: Optional[float] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    x = _linear_init(ref_positions, ranges, field_size) if init_pos is None else init_pos.copy()
    base_w = 1.0 / np.maximum(sigmas**2, 1e-4)
    lam = 1e-2

    for _ in range(max_iter):
        diffs = x[None, :] - ref_positions
        dists = np.maximum(np.linalg.norm(diffs, axis=1), 1e-4)
        res = ranges - dists
        if huber_delta is not None:
            abs_r = np.abs(res)
            eff_delta = np.where(res > 0.0, huber_delta * 0.75, huber_delta)
            rob_w = np.where(abs_r <= eff_delta, 1.0, eff_delta / np.maximum(abs_r, 1e-6))
            w = base_w * rob_w
        else:
            w = base_w
        H = diffs / dists[:, None]
        Hw = H * w[:, None]
        JTJ = H.T @ Hw + lam * np.eye(2)
        g = Hw.T @ res
        try:
            dx = np.linalg.solve(JTJ, g)
        except np.linalg.LinAlgError:
            break
        step_norm = float(np.linalg.norm(dx))
        if step_norm > 15.0:
            dx = dx * (15.0 / step_norm)
        x_new = np.clip(x + dx, 0.0, field_size)
        if np.linalg.norm(x_new - x) < 1e-3:
            x = x_new
            break
        x = x_new

    diffs = x[None, :] - ref_positions
    dists = np.maximum(np.linalg.norm(diffs, axis=1), 1e-4)
    res = ranges - dists
    return x, float(np.sqrt(np.mean(res**2))), res


def solve_ransac_nlos(
    ref_positions: np.ndarray,
    ranges: np.ndarray,
    sigmas: np.ndarray,
    field_size: float = 100.0,
) -> Tuple[np.ndarray, float, np.ndarray]:
    k = len(ranges)
    if k <= 3:
        return solve_wls(ref_positions, ranges, sigmas, field_size, huber_delta=1.0)

    best_score = float("inf")
    best_x = None
    best_inliers = None
    inlier_thresh = 1.65

    all_subsets = list(combinations(range(k), 3))
    if len(all_subsets) > 56:
        idx_stride = np.linspace(0, len(all_subsets) - 1, 56, dtype=int)
        subset_indices = [all_subsets[j] for j in idx_stride]
    else:
        subset_indices = all_subsets

    for idx in subset_indices:
        idx_l = list(idx)
        sub_p = ref_positions[idx_l]
        sub_r = ranges[idx_l]
        sub_s = sigmas[idx_l]
        v1 = sub_p[1] - sub_p[0]
        v2 = sub_p[2] - sub_p[0]
        if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 25.0:
            continue
        x_cand, _, _ = solve_wls(sub_p, sub_r, sub_s, field_size, max_iter=10)
        dists = np.linalg.norm(x_cand[None, :] - ref_positions, axis=1)
        res = ranges - dists
        inliers = np.abs(res) <= inlier_thresh
        n_in = int(np.sum(inliers))
        neg_pen = float(np.sum(np.maximum(-res - 0.8, 0.0) ** 2)) * 6.0
        clipped_err = float(np.sum(np.minimum(res**2, inlier_thresh**2)))
        score = clipped_err + neg_pen - 0.6 * n_in
        if score < best_score:
            best_score = score
            best_x = x_cand
            best_inliers = inliers

    if best_x is None or best_inliers is None or np.sum(best_inliers) < 3:
        return solve_wls(ref_positions, ranges, sigmas, field_size, huber_delta=1.0)

    in_idx = np.where(best_inliers)[0]
    x_ref, _, _ = solve_wls(
        ref_positions[in_idx], ranges[in_idx], sigmas[in_idx],
        field_size, init_pos=best_x, huber_delta=1.1,
    )
    diffs = x_ref[None, :] - ref_positions
    dists = np.maximum(np.linalg.norm(diffs, axis=1), 1e-4)
    res_all = ranges - dists
    inlier_rms = float(np.sqrt(np.mean(res_all[in_idx] ** 2)))
    outlier_frac = 1.0 - len(in_idx) / float(k)
    return x_ref, inlier_rms + 0.45 * outlier_frac, res_all


def run_solver(
    solver_name: str,
    ref_positions: np.ndarray,
    ranges: np.ndarray,
    sigmas: np.ndarray,
    field_size: float = 100.0,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    if solver_name == "WLS":
        x, res_score, res = solve_wls(ref_positions, ranges, sigmas, field_size, huber_delta=None)
    elif solver_name == "Huber-IRLS":
        x, res_score, res = solve_wls(ref_positions, ranges, sigmas, field_size, huber_delta=1.15)
    elif solver_name == "RANSAC-NLOS":
        x, res_score, res = solve_ransac_nlos(ref_positions, ranges, sigmas, field_size)
    else:
        raise ValueError(f"Unknown solver: {solver_name}")
    return x, res_score, res, SOLVER_CPU_MS[solver_name]
