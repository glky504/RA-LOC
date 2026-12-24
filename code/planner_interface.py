"""
planner_interface.py (ver1.15)
Bounded-input JSON-contract serializer, CSPRNG-nonce request-correlated binary IPC watchdog,
linear-pre-scanned strict schema validator, multi-class schema fault injection, parameterized
Untrusted Stochastic Planner (USP) surrogate, and multi-generation Cross-Entropy Method (CEM) planner:
- M4 FIX: Enforces explicit payload length (`MAX_JSON_PAYLOAD_CHARS = 2048`) and bracket/brace
  nesting depth (`MAX_JSON_NESTING_DEPTH = 4`) in a linear pre-scan BEFORE `json.loads`, plus
  non-finite constant rejection and exception guards (`RecursionError`, `MemoryError`).
- ver1.14/ver1.15 R2 & 5.3 FIX: Separates (1) transport-layer bounded binary framing (`<= 2048` UTF-8
  bytes maximum wire frame inclusive of the 17-byte `<16-hex-nonce>\\t` header and `\\n`, detected at
  a `2049`-byte buffer cap, with `maxsize=1` reply queue and idle-window unsolicited-output tainting),
  (2) per-invocation 64-bit CSPRNG-nonce request-reply correlation (`secrets.token_hex(8)` verified via
  `secrets.compare_digest` to prevent cross-request stale/delayed reply misattribution and stream
  desynchronization---note: correlation token, not a cryptographic origin MAC/signature), and
  (3) strict closed-key JSON Schema validation.
- M1 FIX: `StochasticCEMPlanner` implements multi-iteration Cross-Entropy Method optimization
  (De Boer et al., 2005) with `G = 3` generations, `N_pop = 20` candidates/generation,
  top-`N_elite = 5` (`rho = 0.25`) elite selection, and smoothed updates (`alpha_smooth = 0.70`).
"""

from dataclasses import dataclass
import json
import math
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from wsn_env import JSON_PARSE_CPU_MS, MODALITIES, SOLVER_CPU_MS, WSNScenario
from runtime_verifier import LocalizationPlan, compute_fim_trace_and_eig, select_d_optimal_anchors

ALLOWED_PLAN_KEYS = {"anchor_indices", "modality", "solver", "use_coop", "coop_node_idx"}
REQUIRED_PLAN_KEYS = {"anchor_indices", "modality", "solver", "use_coop"}
MAX_IPC_FRAME_BYTES: int = 2048
MAX_JSON_PAYLOAD_CHARS: int = 2048
MAX_JSON_NESTING_DEPTH: int = 4


def _is_strict_int(val: Any) -> bool:
    """JSON integer check rejecting Python bool (since isinstance(True, int) is True!)."""
    return isinstance(val, int) and not isinstance(val, bool)


def serialize_state_prompt(
    target_idx: int,
    node_energy_rem: float,
    deadline_rem_ms: float,
    existing_anchors: List[int],
    prev_res: Optional[float],
    top_clean_anchors: List[int],
    has_coop_neighbor: bool,
) -> str:
    payload = {
        "node_id": int(target_idx),
        "rem_energy_mj": round(float(node_energy_rem), 2),
        "rem_deadline_ms": round(float(deadline_rem_ms), 1),
        "queried_anchors": [int(a) for a in existing_anchors],
        "prev_residual_m": None if prev_res is None else round(float(prev_res), 3),
        "candidate_low_risk_anchors": [int(a) for a in top_clean_anchors[:6]],
        "coop_neighbor_available": bool(has_coop_neighbor),
    }
    return (
        "Select a WSN localization workflow JSON matching schema "
        "{anchor_indices, modality, solver, use_coop, coop_node_idx}.\n"
        f"STATE: {json.dumps(payload, separators=(',', ':'))}"
    )


def _check_json_nesting_depth(text: str, max_depth: int = MAX_JSON_NESTING_DEPTH) -> bool:
    """
    Linear O(len(text)) structural pre-scan bounding bracket/brace nesting depth outside
    JSON string literals BEFORE `json.loads` is invoked, preventing C/Python parser stack
    overflow or `RecursionError` on deeply nested inputs.
    """
    depth = 0
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{" or ch == "[":
                depth += 1
                if depth > max_depth:
                    return False
            elif ch == "}" or ch == "]":
                depth -= 1
                if depth < 0:
                    return False
    return not in_string and depth == 0


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"NONFINITE_JSON_CONSTANT:{token}")


def parse_and_validate_plan_json(
    raw_text: str,
    n_anchors: int = 16,
    n_targets: Optional[int] = None,
    max_payload_chars: int = MAX_JSON_PAYLOAD_CHARS,
    max_nesting_depth: int = MAX_JSON_NESTING_DEPTH,
) -> Tuple[Optional[LocalizationPlan], str]:
    """
    M4 FIX: Bounded-input strict JSON contract validator.
    Enforces `len(raw_text) <= max_payload_chars` (2048 chars) and structural nesting depth
    `<= max_nesting_depth` (4) in a linear pre-scan before `json.loads`, rejects NaN/Infinity,
    checks Python types BEFORE membership/hash lookups, rejects bool-as-int and unknown keys,
    and enforces index bounds, uniqueness, and `use_coop <-> coop_node_idx` consistency.
    """
    if not isinstance(raw_text, str):
        return None, "NON_STRING_PAYLOAD"
    if len(raw_text) > max_payload_chars:
        return None, "PAYLOAD_TOO_LARGE"
    if not _check_json_nesting_depth(raw_text, max_depth=max_nesting_depth):
        return None, "JSON_DEPTH_OR_BRACKET_ERROR"
    try:
        obj: Any = json.loads(raw_text, parse_constant=_reject_nonfinite_constant)
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError, MemoryError):
        return None, "JSON_PARSE_ERROR"

    if not isinstance(obj, dict):
        return None, "SCHEMA_NOT_OBJECT"

    unknown_keys = set(obj.keys()) - ALLOWED_PLAN_KEYS
    if unknown_keys:
        return None, "UNKNOWN_SCHEMA_KEYS"

    for req in REQUIRED_PLAN_KEYS:
        if req not in obj:
            return None, f"MISSING_FIELD_{req}"

    # Strict anchor_indices check (list of unique strict ints in [0, n_anchors))
    anc_raw = obj["anchor_indices"]
    if not isinstance(anc_raw, list) or len(anc_raw) == 0 or len(anc_raw) > n_anchors:
        return None, "INVALID_ANCHOR_LIST"
    seen = set()
    clean_ancs: List[int] = []
    for x in anc_raw:
        if not _is_strict_int(x):
            return None, "INVALID_ANCHOR_ELEMENT_TYPE"
        if x < 0 or x >= n_anchors:
            return None, "ANCHOR_INDEX_OUT_OF_RANGE"
        if x in seen:
            return None, "DUPLICATE_ANCHOR_INDEX"
        seen.add(x)
        clean_ancs.append(x)

    # Type-safe modality & solver checks BEFORE membership lookup (prevents TypeError on list/dict!)
    mod_raw = obj["modality"]
    if not isinstance(mod_raw, str) or mod_raw not in MODALITIES:
        return None, "INVALID_MODALITY"

    sol_raw = obj["solver"]
    if not isinstance(sol_raw, str) or sol_raw not in SOLVER_CPU_MS:
        return None, "INVALID_SOLVER"

    use_coop_raw = obj["use_coop"]
    if not isinstance(use_coop_raw, bool):
        return None, "INVALID_USE_COOP"

    coop_idx = obj.get("coop_node_idx", None)
    if use_coop_raw:
        if not _is_strict_int(coop_idx) or coop_idx < 0 or (n_targets is not None and coop_idx >= n_targets):
            return None, "INVALID_COOP_DEPENDENCY"
    else:
        if coop_idx is not None:
            return None, "UNEXPECTED_COOP_IDX_WHEN_FALSE"

    return (
        LocalizationPlan(
            anchor_indices=clean_ancs,
            modality=mod_raw,
            solver=sol_raw,
            use_coop=use_coop_raw,
            coop_node_idx=coop_idx,
        ),
        "VALID_JSON",
    )


@dataclass
class PlannerProfile:
    """
    Parameterized operational profile for the simulated Untrusted Stochastic Planner (USP).
    `heuristic_hit_rate` (legacy alias `semantic_accuracy`) is the conditional probability
    (given no schema error and no constraint hallucination) of executing the nominal
    `deterministic_context_plan` fusion weights rather than noisy random risk mixing.
    Timeout cancellation is modeled as an idealized hard-timeout budget in simulation.
    """
    name: str = "USP-Stochastic-Profile"
    latency_mean_ms: float = 165.0
    latency_std_ms: float = 30.0
    edge_compute_ms: float = 140.0
    edge_energy_mj: float = 45.0
    semantic_accuracy: float = 0.88
    heuristic_hit_rate: Optional[float] = None
    hallucination_rate: float = 0.16
    schema_error_rate: float = 0.03
    latency_dist: str = "normal"
    latency_lognorm_sigma: float = 0.60
    force_pure_cir_on_miss: bool = False

    def __post_init__(self) -> None:
        if self.heuristic_hit_rate is not None:
            self.semantic_accuracy = float(self.heuristic_hit_rate)
        else:
            self.heuristic_hit_rate = float(self.semantic_accuracy)


def deterministic_context_plan(
    scenario: WSNScenario,
    target_idx: int,
    approx_pos: np.ndarray,
    node_energy_rem: float,
    anchor_energy_rem: np.ndarray,
    all_node_energy_rem: np.ndarray,
    deadline_rem_ms: float,
    existing_anchors: List[int],
    certified_neighbors: Dict[int, Tuple[np.ndarray, float]],
    risk_scores: np.ndarray,
) -> LocalizationPlan:
    n_anc = len(scenario.anchors)
    existing_set = set(existing_anchors)
    avail = [
        a for a in range(n_anc)
        if a not in existing_set and anchor_energy_rem[a] >= MODALITIES["ToA"].e_anchor_mj
    ]
    if not avail:
        avail = [a for a in range(n_anc) if a not in existing_set]

    link_weights = np.exp(-3.8 * risk_scores) + 0.03
    clean_avail = [a for a in avail if risk_scores[a] < 0.42]

    is_followup = len(existing_anchors) > 0
    if not is_followup:
        if len(clean_avail) >= 3:
            modality = "ToA"
            k_want = 4
        else:
            modality = "ToA-MS" if node_energy_rem >= 3 * MODALITIES["ToA-MS"].e_node_mj + 2.0 else "ToA"
            k_want = 3 if modality == "ToA-MS" else 4
    else:
        if len(clean_avail) >= 2 and node_energy_rem >= 2 * MODALITIES["ToA"].e_node_mj:
            modality = "ToA"
            k_want = min(3, max(2, int(node_energy_rem // MODALITIES["ToA"].e_node_mj)))
        elif node_energy_rem >= 2 * MODALITIES["ToA-MS"].e_node_mj and deadline_rem_ms >= 55.0:
            modality = "ToA-MS"
            k_want = 2
        else:
            modality = "ToA"
            k_want = max(1, min(2, int(node_energy_rem // MODALITIES["ToA"].e_node_mj)))

    max_k_soft = max(1, int(node_energy_rem // MODALITIES[modality].e_node_mj))
    k_use = min(k_want, max_k_soft, len(avail))
    if not is_followup:
        k_use = max(k_use, min(3, len(avail)))

    chosen = select_d_optimal_anchors(approx_pos, avail, scenario.anchors, k_use, link_weights=link_weights)

    use_coop = False
    coop_idx = None
    if is_followup and certified_neighbors and len(clean_avail) < 3:
        best_nb = None
        best_d = 28.0
        for nb_i, (nb_pos, _nb_unc) in certified_neighbors.items():
            if nb_i == target_idx:
                continue
            if all_node_energy_rem[nb_i] < MODALITIES["Coop"].e_anchor_mj + 1e-6:
                continue
            d_nb = float(np.linalg.norm(approx_pos - nb_pos))
            if 2.0 < d_nb < best_d:
                best_d = d_nb
                best_nb = nb_i
        if (
            best_nb is not None
            and node_energy_rem >= k_use * MODALITIES[modality].e_node_mj + MODALITIES["Coop"].e_node_mj
        ):
            use_coop = True
            coop_idx = best_nb

    total_links_after = len(existing_anchors) + len(chosen) + (1 if use_coop else 0)
    solver = "RANSAC-NLOS" if total_links_after >= 5 else "Huber-IRLS"
    return LocalizationPlan(chosen, modality, solver, use_coop, coop_idx)


# Multi-class malformed JSON payloads for realistic fault injection (B3 FIX)
MALFORMED_JSON_SAMPLES = [
    '{"anchor_indices": [0, 1, 2], "modality": [], "solver": "WLS", "use_coop": false}',
    '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": {}, "use_coop": false}',
    '{"anchor_indices": [true, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": false}',
    '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": true}',
    '{"anchor_indices": [0, 1, 99], "modality": "ToA", "solver": "WLS", "use_coop": false}',
    '{"anchor_indices": [0, 1, 2], "modality": "ToA", "solver": "WLS", "use_coop": false, "extra": 1}',
    '{"anchor_indices": [0, 1',  # truncated syntax error
]


class UntrustedStochasticPlanner:
    """Parameterized Untrusted Stochastic Planner (USP) emitting JSON plans."""

    def __init__(self, profile: PlannerProfile):
        self.profile = profile

    def propose_with_timeout(
        self,
        rng: np.random.Generator,
        scenario: WSNScenario,
        target_idx: int,
        approx_pos: np.ndarray,
        node_energy_rem: float,
        anchor_energy_rem: np.ndarray,
        all_node_energy_rem: np.ndarray,
        deadline_rem_ms: float,
        existing_anchors: List[int],
        prev_res: Optional[float],
        certified_neighbors: Dict[int, Tuple[np.ndarray, float]],
        timeout_ms: Optional[float] = None,
        use_context: bool = True,
    ) -> Tuple[Optional[LocalizationPlan], float, float, float, str, str]:
        """
        Returns: (parsed_plan_or_None, elapsed_ms_incl_parse, edge_cpu_ms, edge_energy_mj, status, raw_json)
        Idealized simulated timeout: if timeout_ms is set and raw_lat + parse_ms > timeout_ms,
        terminates at exactly timeout_ms.
        """
        if self.profile.latency_dist == "lognormal":
            # Mean-matched heavy-tailed log-normal latency spike model (M7.2)
            s_ln = self.profile.latency_lognorm_sigma
            mu_ln = np.log(max(self.profile.latency_mean_ms, 10.0)) - 0.5 * (s_ln**2)
            raw_lat = float(max(20.0, rng.lognormal(mu_ln, s_ln)))
        else:
            raw_lat = float(max(25.0, rng.normal(self.profile.latency_mean_ms, self.profile.latency_std_ms)))
        total_lat = raw_lat + JSON_PARSE_CPU_MS

        if timeout_ms is not None and total_lat > timeout_ms:
            frac = max(0.0, timeout_ms / max(total_lat, 1e-6))
            return (
                None,
                float(max(0.0, timeout_ms)),
                self.profile.edge_compute_ms * frac,
                self.profile.edge_energy_mj * frac,
                "PLANNER_TIMEOUT",
                "",
            )

        cpu = self.profile.edge_compute_ms + JSON_PARSE_CPU_MS
        e_edge = self.profile.edge_energy_mj
        n_anc = len(scenario.anchors)
        n_tgt = len(scenario.targets)
        existing_set = set(existing_anchors)

        # Multi-class schema / JSON fault injection (B3 FIX)
        if rng.random() < self.profile.schema_error_rate:
            bad_json = str(MALFORMED_JSON_SAMPLES[int(rng.integers(0, len(MALFORMED_JSON_SAMPLES)))])
            plan, status = parse_and_validate_plan_json(bad_json, n_anchors=n_anc, n_targets=n_tgt)
            return plan, total_lat, cpu, e_edge, status, bad_json

        # Semantic constraint hallucination injection
        if rng.random() < self.profile.hallucination_rate:
            h_type = str(rng.choice(["over_budget", "collinear", "faulty_pick", "over_deadline"]))
            avail = [a for a in range(n_anc) if a not in existing_set] or list(range(n_anc))
            if h_type == "over_budget":
                k_pick = min(len(avail), int(rng.integers(5, 8)))
                chosen = [int(a) for a in rng.choice(avail, size=k_pick, replace=False)]
                raw_obj = {"anchor_indices": chosen, "modality": "ToA-MS", "solver": "WLS", "use_coop": False, "coop_node_idx": None}
            elif h_type == "over_deadline":
                k_pick = min(len(avail), int(rng.integers(6, 9)))
                chosen = [int(a) for a in rng.choice(avail, size=k_pick, replace=False)]
                raw_obj = {"anchor_indices": chosen, "modality": "ToA-MS", "solver": "RANSAC-NLOS", "use_coop": False, "coop_node_idx": None}
            elif h_type == "collinear":
                sorted_x = sorted(avail, key=lambda a: scenario.anchors[a, 0])
                chosen = [int(a) for a in sorted_x[: min(3, len(sorted_x))]]
                raw_obj = {"anchor_indices": chosen, "modality": "ToA", "solver": "WLS", "use_coop": False, "coop_node_idx": None}
            else:
                k_pick = min(len(avail), 4)
                chosen = [int(a) for a in rng.choice(avail, size=k_pick, replace=False)]
                raw_obj = {"anchor_indices": chosen, "modality": "ToA", "solver": "WLS", "use_coop": False, "coop_node_idx": None}
            raw_json = json.dumps(raw_obj)
            plan, status = parse_and_validate_plan_json(raw_json, n_anchors=n_anc, n_targets=n_tgt)
            return plan, total_lat, cpu, e_edge, f"HALLUCINATED_{h_type}", raw_json

        cir = scenario.cir_skew_matrix[target_idx]
        if use_context:
            adv = scenario.context_advisory_scores[target_idx]
            if rng.random() < self.profile.semantic_accuracy:
                risk = 0.72 * adv + 0.28 * cir
            elif self.profile.force_pure_cir_on_miss:
                risk = cir.copy()
            else:
                risk = 0.35 * adv + 0.35 * cir + 0.30 * rng.uniform(0.0, 1.0, size=n_anc)
        else:
            risk = cir.copy()

        _prompt = serialize_state_prompt(
            target_idx, node_energy_rem, deadline_rem_ms, existing_anchors, prev_res,
            [int(a) for a in np.argsort(risk)[:6]], bool(certified_neighbors),
        )
        plan_obj = deterministic_context_plan(
            scenario, target_idx, approx_pos, node_energy_rem,
            anchor_energy_rem, all_node_energy_rem, deadline_rem_ms,
            existing_anchors, certified_neighbors, risk,
        )
        raw_json = json.dumps({
            "anchor_indices": [int(a) for a in plan_obj.anchor_indices],
            "modality": plan_obj.modality,
            "solver": plan_obj.solver,
            "use_coop": bool(plan_obj.use_coop),
            "coop_node_idx": None if plan_obj.coop_node_idx is None else int(plan_obj.coop_node_idx),
        })
        parsed_plan, status = parse_and_validate_plan_json(raw_json, n_anchors=n_anc, n_targets=n_tgt)
        return parsed_plan, total_lat, cpu, e_edge, status, raw_json


# Backward-compatible alias for archived imports
UntrustedSemanticPlanner = UntrustedStochasticPlanner


@dataclass
class CEMPlannerProfile:
    """
    M1 Independent Multi-Generation Cross-Entropy Method (CEM) Profile (De Boer et al., 2005):
    Minimizes deterministic soft-penalized root-A-optimal loss:
      L(pi) = sqrt(tr((J_base + J(pi))^{-1}))
              + soft_energy_penalty * max(0, e_own(pi) - 0.98 * B_rem)
              + soft_time_penalty   * max(0, t_rad(pi) - 0.92 * D_rem)
    across `n_generations = 3` iterations of `pop_size = 20` sampled discrete tuples,
    selecting top `n_elite = 5` (`elite_frac = 0.25`) samples per generation and refitting
    anchor, cardinality, modality, and cooperative sampling distributions via smoothed
    parameter updates (`smoothing_alpha = 0.70`). Shares zero selection code or fusion
    weights with `deterministic_context_plan` or `select_d_optimal_anchors`.
    """
    name: str = "MultiGen-CEM-Optimizer"
    n_generations: int = 3
    pop_size: int = 20
    elite_frac: float = 0.25
    smoothing_alpha: float = 0.70
    latency_lognorm_median_ms: float = 112.0
    latency_lognorm_sigma: float = 0.28
    edge_compute_ms: float = 95.0
    edge_energy_mj: float = 32.0
    soft_energy_penalty: float = 1.45
    soft_time_penalty: float = 0.045
    json_glitch_rate: float = 0.025
    scale_cost_by_evals: bool = False


class StochasticCEMPlanner:
    """
    Genuine multi-generation Cross-Entropy Method (CEM) combinatorial proposal planner (M1):
    Iteratively samples discrete `(anchor_subset, modality, solver, use_coop, coop_idx)` tuples,
    evaluates deterministic penalized root-A-optimal trace `sqrt(tr(J^{-1}))` under quadratic
    variance-inflation beliefs `(1 + 5.5*a_ij^2)*(1 + 2.8*c_ij^2)` and soft own-energy/time
    penalties (without visibility into shared anchor/relay battery ledgers), selects top-elite
    tuples, and updates categorical/marginal sampling distributions over `G = 3` generations.
    """

    def __init__(self, profile: Optional[CEMPlannerProfile] = None):
        self.profile = profile or CEMPlannerProfile()

    def propose_with_timeout(
        self,
        rng: np.random.Generator,
        scenario: WSNScenario,
        target_idx: int,
        approx_pos: np.ndarray,
        node_energy_rem: float,
        existing_anchors: List[int],
        deadline_rem_ms: float,
        certified_neighbors: Dict[int, Tuple[np.ndarray, float]],
        timeout_ms: Optional[float] = None,
        use_context: bool = True,
        modality_table: Optional[Dict[str, Any]] = None,
        return_gen_trace: bool = False,
    ) -> Any:
        mods = modality_table if modality_table is not None else MODALITIES
        eval_mult = (max(1, int(self.profile.n_generations)) * max(4, int(self.profile.pop_size))) / 60.0 if self.profile.scale_cost_by_evals else 1.0
        eff_med_ms = (22.0 + (self.profile.latency_lognorm_median_ms - 22.0) * eval_mult) if self.profile.scale_cost_by_evals else self.profile.latency_lognorm_median_ms
        eff_cpu_ms = self.profile.edge_compute_ms * eval_mult
        eff_e_mj = self.profile.edge_energy_mj * eval_mult
        raw_lat = float(
            max(18.0, rng.lognormal(np.log(max(eff_med_ms, 5.0)), self.profile.latency_lognorm_sigma))
        )
        total_lat = raw_lat + JSON_PARSE_CPU_MS

        if timeout_ms is not None and total_lat > timeout_ms:
            frac = max(0.0, timeout_ms / max(total_lat, 1e-6))
            res_to = (
                None,
                float(max(0.0, timeout_ms)),
                eff_cpu_ms * frac,
                eff_e_mj * frac,
                "PLANNER_TIMEOUT",
                "",
            )
            return (*res_to, []) if return_gen_trace else res_to

        cpu = eff_cpu_ms + JSON_PARSE_CPU_MS
        e_edge = eff_e_mj
        n_anc = len(scenario.anchors)
        n_tgt = len(scenario.targets)

        if rng.random() < self.profile.json_glitch_rate:
            bad_json = str(MALFORMED_JSON_SAMPLES[int(rng.integers(0, len(MALFORMED_JSON_SAMPLES)))])
            plan, st = parse_and_validate_plan_json(bad_json, n_anchors=n_anc, n_targets=n_tgt)
            res_gl = (plan, total_lat, cpu, e_edge, st, bad_json)
            return (*res_gl, []) if return_gen_trace else res_gl

        existing_set = set(existing_anchors)
        avail = [a for a in range(n_anc) if a not in existing_set]
        if not avail:
            avail = list(range(n_anc))
        n_avail = len(avail)
        avail_pos = {a_id: idx for idx, a_id in enumerate(avail)}

        cir = scenario.cir_skew_matrix[target_idx]
        adv = scenario.context_advisory_scores[target_idx] if use_context else np.full(n_anc, 0.5)

        # Quadratic variance inflation belief (distinct functional form from 0.72*adv + 0.28*cir)
        var_mult = (1.0 + 5.5 * (adv**2)) * (1.0 + 2.8 * (cir**2))
        dists = np.maximum(np.linalg.norm(approx_pos[None, :] - scenario.anchors, axis=1), 1.0)

        # Generation-0 anchor sampling weights over available anchors
        inv_score = 1.0 / (var_mult * (1.0 + 0.012 * dists))
        p_anc = inv_score[avail] / np.sum(inv_score[avail])

        # Generation-0 cardinality, modality, and cooperative distributions
        raw_k_choices = [2, 3, 4, 5] if len(existing_anchors) > 0 else [3, 4, 5, 6]
        k_choices = sorted(list({min(n_avail, k) for k in raw_k_choices}))
        p_k = np.full(len(k_choices), 1.0 / len(k_choices), dtype=float)

        mod_choices = ["ToA", "ToA-MS", "RSSI"]
        p_mod = np.array([0.52, 0.38, 0.10], dtype=float)

        coop_cands = [nb for nb in certified_neighbors.keys() if nb != target_idx]
        p_coop = 0.30 if coop_cands else 0.0
        p_nb = np.full(len(coop_cands), 1.0 / len(coop_cands), dtype=float) if coop_cands else np.array([], dtype=float)

        # Precompute anchor geometry & modality inverse-variance weights once per call
        diffs_all = approx_pos[None, :] - scenario.anchors
        d_all = np.maximum(np.sqrt(diffs_all[:, 0] ** 2 + diffs_all[:, 1] ** 2), 1e-3)
        ux_all = diffs_all[:, 0] / d_all
        uy_all = diffs_all[:, 1] / d_all
        uxx_all = ux_all * ux_all
        uxy_all = ux_all * uy_all
        uyy_all = uy_all * uy_all

        # Prior FIM from already-queried anchors (using nominal ToA scale)
        j00_base = 0.08
        j01_base = 0.0
        j11_base = 0.08
        toa_s2 = mods["ToA"].los_sigma_m ** 2
        for a_old in existing_anchors:
            w_o = 1.0 / max(toa_s2 * float(var_mult[a_old]), 1e-4)
            j00_base += w_o * float(uxx_all[a_old])
            j01_base += w_o * float(uxy_all[a_old])
            j11_base += w_o * float(uyy_all[a_old])

        inv_eff_var = np.empty((len(mod_choices), n_anc), dtype=float)
        for m_i, m_nm in enumerate(mod_choices):
            sp_m = mods[m_nm]
            nd_m = 0.38 if m_nm == "ToA-MS" else (1.35 if m_nm == "RSSI" else 1.0)
            ev_m = (sp_m.los_sigma_m ** 2) * (1.0 + nd_m * (var_mult - 1.0))
            inv_eff_var[m_i, :] = 1.0 / np.maximum(ev_m, 1e-4)

        coop_spec = mods["Coop"]
        nb_geom = []
        for nb_id in coop_cands:
            nb_pos, nb_unc = certified_neighbors[nb_id]
            dx_n = float(approx_pos[0] - nb_pos[0])
            dy_n = float(approx_pos[1] - nb_pos[1])
            dn = max(math.hypot(dx_n, dy_n), 1e-3)
            ux_n, uy_n = dx_n / dn, dy_n / dn
            w_n = 1.0 / max(coop_spec.los_sigma_m ** 2 + nb_unc ** 2, 1e-4)
            nb_geom.append((w_n * ux_n * ux_n, w_n * ux_n * uy_n, w_n * uy_n * uy_n))

        n_gen = max(1, int(self.profile.n_generations))
        pop_sz = max(4, int(self.profile.pop_size))
        n_elite = max(2, min(pop_sz, int(round(pop_sz * self.profile.elite_frac))))
        sm_a = float(np.clip(self.profile.smoothing_alpha, 0.0, 1.0))
        avail_arr = np.asarray(avail, dtype=int)

        best_loss = float("inf")
        best_obj = None
        gen_trace = []

        for g_idx in range(n_gen):
            gen_samples = []
            p_anc_safe = np.maximum(p_anc, 1e-6)
            p_anc_safe = p_anc_safe / np.sum(p_anc_safe)

            # Vectorized per-generation sampling (exact Efraimidis-Spirakis weighted without-replacement)
            k_indices = rng.choice(len(k_choices), size=pop_sz, p=p_k)
            exp_keys = rng.exponential(1.0, size=(pop_sz, n_avail)) / p_anc_safe[None, :]
            anc_orders = np.argsort(exp_keys, axis=1)
            m_indices = rng.choice(len(mod_choices), size=pop_sz, p=p_mod)
            use_c_draws = (rng.random(size=pop_sz) < p_coop) if coop_cands else np.zeros(pop_sz, dtype=bool)
            nb_draws = rng.choice(len(coop_cands), size=pop_sz, p=p_nb) if coop_cands else np.full(pop_sz, -1, dtype=int)

            for s_idx in range(pop_sz):
                k_idx = int(k_indices[s_idx])
                k_pick = k_choices[k_idx]
                chosen_np = avail_arr[anc_orders[s_idx, :k_pick]]
                chosen = chosen_np.tolist()

                m_idx = int(m_indices[s_idx])
                mod = mod_choices[m_idx]
                spec = mods[mod]

                use_c = bool(use_c_draws[s_idx])
                nb_idx_pos = int(nb_draws[s_idx]) if use_c else -1
                c_idx = int(coop_cands[nb_idx_pos]) if use_c else None

                w_vec = inv_eff_var[m_idx, chosen_np]
                j00 = j00_base + float(np.dot(w_vec, uxx_all[chosen_np]))
                j01 = j01_base + float(np.dot(w_vec, uxy_all[chosen_np]))
                j11 = j11_base + float(np.dot(w_vec, uyy_all[chosen_np]))

                e_est = k_pick * spec.e_node_mj
                t_est = spec.latency_ms * (1.0 + 0.65 * max(0, k_pick - 1))
                if use_c and nb_idx_pos >= 0:
                    g00, g01, g11 = nb_geom[nb_idx_pos]
                    j00 += g00
                    j01 += g01
                    j11 += g11
                    e_est += coop_spec.e_node_mj
                    t_est += coop_spec.latency_ms

                # Exact closed-form eigenvalues of 2x2 symmetric FIM [[j00, j01], [j01, j11]]
                tr_j = j00 + j11
                disc = math.sqrt((j00 - j11) ** 2 + 4.0 * j01 * j01)
                eig1 = max(0.5 * (tr_j - disc), 1e-4)
                eig2 = max(0.5 * (tr_j + disc), 1e-4)
                a_opt_trace = (1.0 / eig1) + (1.0 / eig2)

                pen_e = self.profile.soft_energy_penalty * max(0.0, e_est - 0.98 * node_energy_rem)
                pen_t = self.profile.soft_time_penalty * max(0.0, t_est - 0.92 * deadline_rem_ms)
                loss = math.sqrt(max(a_opt_trace, 0.0)) + pen_e + pen_t

                tot_l = len(existing_anchors) + k_pick + (1 if use_c else 0)
                sol = "RANSAC-NLOS" if tot_l >= 5 else ("Huber-IRLS" if mod != "RSSI" else "WLS")
                cand_obj = {
                    "anchor_indices": chosen,
                    "modality": mod,
                    "solver": sol,
                    "use_coop": use_c,
                    "coop_node_idx": c_idx,
                }
                gen_samples.append((loss, s_idx, k_idx, m_idx, chosen, use_c, nb_idx_pos, cand_obj))

                if loss < best_loss:
                    best_loss = loss
                    best_obj = cand_obj

            # Elite selection (top n_elite lowest deterministic losses)
            gen_samples.sort(key=lambda item: (item[0], item[1]))
            elites = gen_samples[:n_elite]
            gen_trace.append({
                "generation": g_idx,
                "elite_mean_loss": float(np.mean([x[0] for x in elites])),
                "gen_best_loss": float(elites[0][0]),
                "cum_best_loss": float(best_loss),
                "top_mod_prob": float(np.max(p_mod)),
            })

            # Smoothed Cross-Entropy parameter refitting from elite frequencies
            if g_idx < n_gen - 1:
                anc_counts = np.full(n_avail, 1e-3, dtype=float)
                k_counts = np.full(len(k_choices), 1e-3, dtype=float)
                m_counts = np.full(len(mod_choices), 1e-3, dtype=float)
                coop_hits = 0.0
                nb_counts = np.full(len(coop_cands), 1e-3, dtype=float) if coop_cands else np.array([], dtype=float)

                for _, _, k_idx, m_idx, chosen, use_c, nb_idx_pos, _ in elites:
                    k_counts[k_idx] += 1.0
                    m_counts[m_idx] += 1.0
                    for a_id in chosen:
                        anc_counts[avail_pos[a_id]] += 1.0
                    if use_c:
                        coop_hits += 1.0
                        if nb_idx_pos >= 0 and len(nb_counts) > 0:
                            nb_counts[nb_idx_pos] += 1.0

                p_anc = sm_a * (anc_counts / np.sum(anc_counts)) + (1.0 - sm_a) * p_anc
                p_anc = p_anc / np.sum(p_anc)
                p_k = sm_a * (k_counts / np.sum(k_counts)) + (1.0 - sm_a) * p_k
                p_k = p_k / np.sum(p_k)
                p_mod = sm_a * (m_counts / np.sum(m_counts)) + (1.0 - sm_a) * p_mod
                p_mod = p_mod / np.sum(p_mod)
                if coop_cands:
                    p_coop_hat = float(np.clip(coop_hits / n_elite, 0.02, 0.98))
                    p_coop = sm_a * p_coop_hat + (1.0 - sm_a) * p_coop
                    p_nb = sm_a * (nb_counts / np.sum(nb_counts)) + (1.0 - sm_a) * p_nb
                    p_nb = p_nb / np.sum(p_nb)

        raw_json = json.dumps(best_obj)
        parsed_plan, status = parse_and_validate_plan_json(raw_json, n_anchors=n_anc, n_targets=n_tgt)
        out_tuple = (parsed_plan, total_lat, cpu, e_edge, f"CEM_{status}", raw_json)
        return (*out_tuple, gen_trace) if return_gen_trace else out_tuple


@dataclass
class AdversarialDrainProfile:
    """
    Strategic syntactically compliant 'Greedy-Anchor-Drain' adversary (ver1.10 M2):
    Emits valid <=2 KB, depth <=4 JSON plans that intentionally maximize per-round shared-anchor
    and cooperative-relay battery depletion (`ToA-MS` + highest-remaining/bottleneck anchors +
    high-NLOS preference so multi-round loops stay open) while remaining feasible under single-round
    target-node budget, deadline, and non-degenerate geometry checks whenever possible.
    """
    name: str = "Greedy-Anchor-Drain"
    latency_ms: float = 55.0
    edge_compute_ms: float = 40.0
    edge_energy_mj: float = 20.0
    prefer_nlos_to_prolong_rounds: bool = False
    min_fim_eig: float = 0.04


class AdversarialDrainPlanner:
    """Strategic shared-anchor depletion adversary operating strictly through the JSON contract."""

    def __init__(self, profile: Optional[AdversarialDrainProfile] = None):
        self.profile = profile or AdversarialDrainProfile()

    def propose_with_timeout(
        self,
        rng: np.random.Generator,
        scenario: WSNScenario,
        target_idx: int,
        approx_pos: np.ndarray,
        node_energy_rem: float,
        anchor_energy_rem: np.ndarray,
        all_node_energy_rem: np.ndarray,
        deadline_rem_ms: float,
        existing_anchors: List[int],
        certified_neighbors: Dict[int, Tuple[np.ndarray, float]],
        timeout_ms: Optional[float] = None,
        shield_compliant: bool = True,
    ) -> Tuple[Optional[LocalizationPlan], float, float, float, str, str]:
        raw_lat = float(self.profile.latency_ms + rng.uniform(-5.0, 5.0))
        total_lat = max(5.0, raw_lat) + JSON_PARSE_CPU_MS
        if timeout_ms is not None and total_lat > timeout_ms:
            frac = max(0.0, timeout_ms / max(total_lat, 1e-6))
            return (
                None,
                float(max(0.0, timeout_ms)),
                self.profile.edge_compute_ms * frac,
                self.profile.edge_energy_mj * frac,
                "PLANNER_TIMEOUT",
                "",
            )

        cpu = self.profile.edge_compute_ms + JSON_PARSE_CPU_MS
        e_edge = self.profile.edge_energy_mj
        n_anc = len(scenario.anchors)
        n_tgt = len(scenario.targets)
        existing_set = set(existing_anchors)

        if not shield_compliant:
            # Unconstrained adversary: blasts 6 ToA-MS anchors + coop regardless of node/anchor budgets
            avail = [a for a in range(n_anc) if a not in existing_set] or list(range(n_anc))
            order = sorted(avail, key=lambda a: (-float(anchor_energy_rem[a]), a))
            chosen = order[: min(6, len(order))]
            coop_cands = [nb for nb in certified_neighbors.keys() if nb != target_idx]
            use_c = len(coop_cands) > 0
            c_idx = int(coop_cands[0]) if use_c else None
            obj = {
                "anchor_indices": chosen,
                "modality": "ToA-MS",
                "solver": "WLS",
                "use_coop": use_c,
                "coop_node_idx": c_idx,
            }
            raw_json = json.dumps(obj)
            plan, st = parse_and_validate_plan_json(raw_json, n_anchors=n_anc, n_targets=n_tgt)
            return plan, total_lat, cpu, e_edge, f"ADV_{st}", raw_json

        # Shield-aware strategic adversary: picks the most shared-anchor-draining plan that PASSES
        # single-plan own-energy, deadline, anchor-availability, and FIM eigenvalue (>=0.04) checks!
        rem_t_after_call = deadline_rem_ms - total_lat
        coop_spec = MODALITIES["Coop"]
        coop_cands = [
            nb for nb in certified_neighbors.keys()
            if nb != target_idx and all_node_energy_rem[nb] >= coop_spec.e_anchor_mj + 1e-9
        ]
        coop_cands.sort(key=lambda nb: -float(all_node_energy_rem[nb]))

        best_obj = None
        for mod in ["ToA-MS", "ToA", "RSSI"]:
            spec = MODALITIES[mod]
            avail = [
                a for a in range(n_anc)
                if a not in existing_set and anchor_energy_rem[a] >= spec.e_anchor_mj + 1e-9
            ]
            if not avail:
                continue
            # Sort anchors to greedily hoard fixed bottleneck shared anchors (0..7 first) with
            # clean low-CIR-skew links so early targets succeed while exhausting anchors for later targets!
            cir_row = scenario.cir_skew_matrix[target_idx]
            avail_sorted = sorted(
                avail,
                key=lambda a: (
                    a // 8,
                    (-float(cir_row[a]) if self.profile.prefer_nlos_to_prolong_rounds else float(cir_row[a])),
                    a,
                ),
            )
            for use_c in ([True, False] if coop_cands else [False]):
                c_idx = int(coop_cands[0]) if use_c else None
                e_coop_node = coop_spec.e_node_mj if use_c else 0.0
                t_coop = coop_spec.latency_ms if use_c else 0.0
                max_k_e = int(math.floor((node_energy_rem - e_coop_node) / max(spec.e_node_mj, 1e-9)))
                max_k = min(6, len(avail_sorted), max_k_e)
                min_k = max(1 if not use_c else 0, 3 - len(existing_set) - (1 if use_c else 0))
                for k_try in range(max_k, max(min_k, 1) - 1, -1):
                    # Try greedy top-k first; if collinear, fall back to D-optimal with drain weights
                    cand_subsets = [avail_sorted[:k_try]]
                    if k_try < len(avail_sorted):
                        drain_w = np.array([
                            max(0.05, float(anchor_energy_rem[a]) / max(float(np.max(anchor_energy_rem)), 1.0))
                            for a in range(n_anc)
                        ])
                        cand_subsets.append(
                            select_d_optimal_anchors(approx_pos, avail_sorted, scenario.anchors, k_try, link_weights=drain_w)
                        )
                    for chosen in cand_subsets:
                        tot_links = len(existing_set) + len(chosen) + (1 if use_c else 0)
                        if tot_links < 3:
                            continue
                        for sol in (["RANSAC-NLOS", "Huber-IRLS", "WLS"] if mod != "RSSI" else ["WLS"]):
                            t_rad = (spec.latency_ms * (1.0 + 0.65 * max(0, k_try - 1)) if k_try > 0 else 0.0) + t_coop
                            t_tot = t_rad + SOLVER_CPU_MS[sol] + 2.45  # shield + certify margin
                            if t_tot > rem_t_after_call - 1e-6:
                                continue
                            ref_pts = [scenario.anchors[a] for a in list(existing_set) + list(chosen)]
                            sigs = [spec.los_sigma_m] * len(ref_pts)
                            if use_c and c_idx is not None:
                                nb_pos, nb_unc = certified_neighbors[c_idx]
                                ref_pts.append(nb_pos)
                                sigs.append(float(math.sqrt(coop_spec.los_sigma_m ** 2 + nb_unc ** 2)))
                            _, lam_min = compute_fim_trace_and_eig(approx_pos, np.asarray(ref_pts), np.asarray(sigs))
                            if lam_min >= self.profile.min_fim_eig:
                                best_obj = {
                                    "anchor_indices": [int(x) for x in chosen],
                                    "modality": mod,
                                    "solver": sol,
                                    "use_coop": use_c,
                                    "coop_node_idx": c_idx,
                                }
                                break
                        if best_obj is not None:
                            break
                    if best_obj is not None:
                        break
                if best_obj is not None:
                    break
            if best_obj is not None:
                break

        if best_obj is None:
            best_obj = {
                "anchor_indices": [0, 1, 2],
                "modality": "ToA-MS",
                "solver": "WLS",
                "use_coop": False,
                "coop_node_idx": None,
            }
        raw_json = json.dumps(best_obj)
        plan, st = parse_and_validate_plan_json(raw_json, n_anchors=n_anc, n_targets=n_tgt)
        return plan, total_lat, cpu, e_edge, f"ADV_{st}", raw_json


_SUBPROCESS_WORKER_SCRIPT = r"""
import json, sys, time
inp = sys.stdin.buffer
out = sys.stdout.buffer
out.write(b"READY\n")
out.flush()
while True:
    raw_line = inp.readline()
    if not raw_line:
        break
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    req = json.loads(raw_line.decode("utf-8"))
    req_id = str(req.get("req_id", ""))
    hdr = (req_id + "\t").encode("utf-8") if req_id else b""
    mode = req.get("mode", "normal")
    delay_ms = float(req.get("delay_ms", 12.0))
    if mode == "cpu_hang":
        while True:
            pass
    elif mode == "sleep_hang":
        time.sleep(max(delay_ms / 1000.0, 5.0))
    elif mode == "deep_nested_inbounds":
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        # 17 B req_id header + 129 B body = 146 UTF-8 bytes (<= 2,048 B cap), bracket depth 64 (> max depth 4)
        out.write(hdr + (b"[" * 64) + b"0" + (b"]" * 64) + b"\n")
        out.flush()
    elif mode in ("deep_nested", "oversize_newline"):
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(hdr + (b"[" * 32768) + b"0" + (b"]" * 32768) + b"\n")
        out.flush()
    elif mode == "oversize_no_newline":
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(hdr + (b"A" * 65536))
        out.flush()
        time.sleep(2.0)
    elif mode == "multiline_flood":
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        ln_bytes = hdr + json.dumps(req.get("plan_obj", {})).encode("utf-8") + b"\n"
        out.write(ln_bytes * 64)
        out.flush()
    elif mode == "staggered_extra_reply":
        # ver1.14 R2 probe: immediately emit valid reply A for req 1, then 35 ms later emit a delayed
        # unsolicited extra frame B (carrying stale req_id or raw JSON) BEFORE reading req 2!
        out.write(hdr + json.dumps(req.get("plan_obj", {})).encode("utf-8") + b"\n")
        out.flush()
        stagger_ms = float(req.get("stagger_ms", 35.0))
        hold_ms = float(req.get("hold_after_extra_ms", 120.0))
        time.sleep(max(0.001, stagger_ms / 1000.0))
        extra_obj = req.get("extra_plan_obj", {"anchor_indices": [3, 4, 5], "modality": "ToA", "solver": "WLS", "use_coop": False, "coop_node_idx": None})
        stale_hdr = hdr if bool(req.get("echo_stale_req_id", True)) else b""
        out.write(stale_hdr + json.dumps(extra_obj).encode("utf-8") + b"\n")
        out.flush()
        if hold_ms > 0:
            time.sleep(hold_ms / 1000.0)
    elif mode == "forged_req_id":
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(b"deadbeefcafebabe\t" + json.dumps(req.get("plan_obj", {})).encode("utf-8") + b"\n")
        out.flush()
    elif mode == "split_chunk_valid":
        # Legitimate frame split across two separate pipe writes separated by delay_ms
        full_frame = hdr + json.dumps(req["plan_obj"]).encode("utf-8") + b"\n"
        mid = max(1, len(full_frame) // 2)
        out.write(full_frame[:mid])
        out.flush()
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(full_frame[mid:])
        out.flush()
    elif mode == "invalid_utf8":
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(b"\xff\xfe{\"anchor_indices\":[0,1,2]}\n")
        out.flush()
    elif mode == "unexpected_eof":
        sys.exit(1)
    elif mode == "malformed":
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(hdr + b"{bad_json: Infinity}\n")
        out.flush()
    else:
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        out.write(hdr + json.dumps(req["plan_obj"]).encode("utf-8") + b"\n")
        out.flush()
"""


def _is_hex16_nonce(s: str) -> bool:
    if len(s) != 16:
        return False
    for ch in s:
        if ch not in "0123456789abcdef":
            return False
    return True


class _BoundedWorkerHandle:
    """
    Single OS child process wrapped with a transport-layer bounded-byte stdout reader
    (`bufsize=0` unbuffered binary pipe, chunked 512-byte reads, strict `max_frame_bytes + 1`
    accumulation cap, bounded `maxsize=1` reply queue, and strict request-window taint tracking
    so unsolicited bytes arriving between calls or >1 frame per active request taint the worker).
    """

    _NEXT_GEN_ID: int = 1
    _GEN_LOCK = threading.Lock()

    def __init__(self, max_frame_bytes: int = MAX_IPC_FRAME_BYTES) -> None:
        with _BoundedWorkerHandle._GEN_LOCK:
            self.worker_gen_id = _BoundedWorkerHandle._NEXT_GEN_ID
            _BoundedWorkerHandle._NEXT_GEN_ID += 1
        self.max_frame_bytes = int(max_frame_bytes)
        self.cap_plus_one = self.max_frame_bytes + 1
        self.reply_q: "queue.Queue[Tuple[str, bytes, int, int]]" = queue.Queue(maxsize=1)
        self.peak_buffered_bytes: int = 0
        self.dropped_extra_frames: int = 0
        self.protocol_tainted: bool = False
        self.taint_reason: str = ""
        self._state_lock = threading.Lock()
        self._expecting_reply: bool = True  # True solely during initial READY handshake, then per-request
        self._frames_in_window: int = 0
        self._partial_buf_len: int = 0
        self._closed = False
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-u", "-c", _SUBPROCESS_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=False,
            bufsize=0,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        st, tok, _, _ = self.reply_q.get(timeout=5.0)
        with self._state_lock:
            self._expecting_reply = False
            self._frames_in_window = 0
            tainted_boot = self.protocol_tainted or (self._partial_buf_len > 0) or (not self.reply_q.empty())
        if st != "FRAME_OK" or tok != b"READY" or tainted_boot:
            self.close()
            raise RuntimeError(f"Worker failed READY handshake: {st} / {tok!r}")

    def begin_request_window(self) -> bool:
        """Marks a single request in flight; returns False if unsolicited idle output tainted this worker."""
        with self._state_lock:
            if (
                self.protocol_tainted
                or self.dropped_extra_frames > 0
                or self._partial_buf_len > 0
                or (not self.reply_q.empty())
            ):
                self.protocol_tainted = True
                if not self.taint_reason:
                    self.taint_reason = "IPC_UNSOLICITED_IDLE_OUTPUT"
                return False
            self._expecting_reply = True
            self._frames_in_window = 0
            self.peak_buffered_bytes = 0
            return True

    def end_request_window(self) -> bool:
        """Closes the active request window; returns False if extra trailing bytes/frames already arrived."""
        with self._state_lock:
            self._expecting_reply = False
            clean = (
                (not self.protocol_tainted)
                and (self.dropped_extra_frames == 0)
                and (self._partial_buf_len == 0)
                and self.reply_q.empty()
                and (self._frames_in_window <= 1)
            )
            if not clean:
                self.protocol_tainted = True
                if not self.taint_reason:
                    self.taint_reason = "IPC_TRAILING_EXTRA_BYTES"
            return clean

    def is_clean_and_alive(self) -> bool:
        if self._closed or (self.proc.poll() is not None):
            return False
        with self._state_lock:
            return (
                (not self.protocol_tainted)
                and (self.dropped_extra_frames == 0)
                and (self._partial_buf_len == 0)
                and self.reply_q.empty()
            )

    def _emit_once(self, tag: str, payload: bytes, buf_len: int) -> None:
        try:
            self.reply_q.put_nowait((tag, payload, buf_len, self.dropped_extra_frames))
        except queue.Full:
            self.dropped_extra_frames += 1
            self.protocol_tainted = True
            if not self.taint_reason:
                self.taint_reason = "IPC_EXTRA_REPLY_OVERFLOW"

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        pipe = self.proc.stdout
        buf = bytearray()
        discarding_oversize = False
        try:
            while not self._closed:
                chunk = pipe.read(512)
                if not chunk:
                    if not self._closed:
                        with self._state_lock:
                            self.protocol_tainted = True
                            self.taint_reason = "IPC_EOF"
                        self._emit_once("IPC_EOF", b"", len(buf))
                    break
                with self._state_lock:
                    if not self._expecting_reply:
                        # Unsolicited bytes arrived while NO request was in flight!
                        self.protocol_tainted = True
                        if not self.taint_reason:
                            self.taint_reason = "IPC_UNSOLICITED_IDLE_OUTPUT"
                pos = 0
                n_ch = len(chunk)
                while pos < n_ch:
                    nl_idx = chunk.find(b"\n", pos)
                    if nl_idx == -1:
                        seg = chunk[pos:]
                        pos = n_ch
                        has_nl = False
                    else:
                        seg = chunk[pos:nl_idx]
                        pos = nl_idx + 1
                        has_nl = True

                    if not discarding_oversize:
                        rem_cap = self.cap_plus_one - len(buf)
                        if rem_cap > 0:
                            buf.extend(seg[:rem_cap])
                            if len(buf) > self.peak_buffered_bytes:
                                self.peak_buffered_bytes = len(buf)
                        if len(buf) > self.max_frame_bytes:
                            # Transport cap exceeded BEFORE or AT newline: reject immediately without buffering rest!
                            discarding_oversize = True
                            with self._state_lock:
                                self.protocol_tainted = True
                                self.taint_reason = "IPC_FRAME_TOO_LARGE"
                            self._emit_once("IPC_FRAME_TOO_LARGE", bytes(buf[:128]), len(buf))

                    if has_nl:
                        if discarding_oversize:
                            buf.clear()
                            discarding_oversize = False
                        else:
                            if buf.endswith(b"\r"):
                                del buf[-1:]
                            extra_in_chunk = (pos < n_ch)
                            frame_bytes = bytes(buf)
                            buf_len = len(buf)
                            buf.clear()
                            with self._state_lock:
                                self._partial_buf_len = 0
                                self._frames_in_window += 1
                                multi_frame = extra_in_chunk or (self._frames_in_window > 1)
                                if multi_frame:
                                    self.dropped_extra_frames += 1
                                    self.protocol_tainted = True
                                    self.taint_reason = "IPC_PROTOCOL_MULTILINE_FLOOD"
                            if multi_frame:
                                self._emit_once("IPC_PROTOCOL_MULTILINE_FLOOD", frame_bytes[:128], buf_len)
                            else:
                                self._emit_once("FRAME_OK", frame_bytes, buf_len)
                    else:
                        with self._state_lock:
                            self._partial_buf_len = len(buf)
        except Exception:
            if not self._closed:
                with self._state_lock:
                    self.protocol_tainted = True
                    self.taint_reason = "IPC_PIPE_ERROR"
                self._emit_once("IPC_PIPE_ERROR", b"", len(buf))

    def is_alive(self) -> bool:
        return (not self._closed) and (self.proc.poll() is None)

    def close(self) -> None:
        self._closed = True
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
        except Exception:
            pass
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass


class SubprocessWatchdogExecutor:
    """
    Real OS-level subprocess + CSPRNG-nonce request-correlated binary pipe watchdog executor (ver1.15):
    1. Bounded Transport Ingress (Layer 1): Raw binary pipe (`text=False, bufsize=0`) with 512-byte
       chunked reads enforcing `MAX_IPC_FRAME_BYTES = 2048` UTF-8 bytes (`2 KiB` maximum permitted
       wire frame inclusive of the 17-byte `<16-hex-nonce>\\t` header, detected at `2,049` buffered
       bytes), a single-slot `queue.Queue(maxsize=1)`, and request-window taint detection rejecting
       unsolicited idle-time or trailing multi-frame bytes.
    2. Per-Invocation 64-Bit CSPRNG-Nonce Request-Reply Correlation (Layer 2, ver1.14/ver1.15): Each
       `invoke()` mints a fresh 64-bit CSPRNG nonce `req_id = secrets.token_hex(8)` (`16` hex chars)
       and verifies the echoed `<req_id>\\t<json_body>\\n` header via `secrets.compare_digest` before
       JSON parsing (enforcing request-reply correlation and blocking stale/delayed cross-request
       replies; content validity and safety are enforced downstream by JSON Schema + Stage-1 shield).
    3. Complete Caller-Visible Critical-Path Accounting & Warm-Standby Pool (Layer 3):
       `wall_ms` spans the ENTIRE `invoke()` call from entry (`t0 = time.perf_counter()`) to final
       `return` (AFTER `kill()`, `wait()`, and worker recovery/handoff). Supports:
       - `use_warm_standby=True` (default): pre-warmed standby worker pool (`standby_pool_size=3`)
         with atomic `<0.1 ms` handoff on worker kill/rotation and asynchronous background daemon
         replenishment (if standby pool is momentarily empty, wait/spawn IS counted in `wall_ms`);
       - `use_warm_standby=False`: synchronous cold `_BoundedWorkerHandle()` respawn on the caller
         critical path (exposing full ~55-60 ms OS process-creation overhead inside `wall_ms`).
    """

    def __init__(
        self,
        use_warm_standby: bool = True,
        standby_pool_size: int = 3,
        max_frame_bytes: int = MAX_IPC_FRAME_BYTES,
    ) -> None:
        self.use_warm_standby = bool(use_warm_standby)
        self.standby_pool_size = max(1, int(standby_pool_size)) if self.use_warm_standby else 0
        self.max_frame_bytes = int(max_frame_bytes)
        self._closed = False
        self._active: Optional[_BoundedWorkerHandle] = _BoundedWorkerHandle(max_frame_bytes=self.max_frame_bytes)
        self._standby_q: "queue.Queue[_BoundedWorkerHandle]" = queue.Queue(maxsize=max(1, self.standby_pool_size))
        self._replenish_ev = threading.Event()
        self._replenish_thread: Optional[threading.Thread] = None
        self.last_call_telemetry: Dict[str, Any] = {}

        if self.use_warm_standby:
            for _ in range(self.standby_pool_size):
                self._standby_q.put(_BoundedWorkerHandle(max_frame_bytes=self.max_frame_bytes))
            self._replenish_thread = threading.Thread(target=self._replenish_loop, daemon=True)
            self._replenish_thread.start()

    def _replenish_loop(self) -> None:
        while not self._closed:
            self._replenish_ev.wait(timeout=0.5)
            self._replenish_ev.clear()
            while (not self._closed) and (self._standby_q.qsize() < self.standby_pool_size):
                try:
                    w = _BoundedWorkerHandle(max_frame_bytes=self.max_frame_bytes)
                    if self._closed:
                        w.close()
                        break
                    try:
                        self._standby_q.put_nowait(w)
                    except queue.Full:
                        w.close()
                        break
                except Exception:
                    break

    def _recover_or_rotate_worker(self) -> Tuple[float, bool]:
        """
        Kills/closes current active worker and acquires a clean replacement BEFORE invoke() returns.
        Returns `(recovery_ms, used_standby_hit)`.
        """
        t_rec0 = time.perf_counter()
        if self._active is not None:
            self._active.close()
            self._active = None
        standby_hit = False
        if self.use_warm_standby:
            while self._active is None:
                try:
                    cand = self._standby_q.get_nowait()
                    if cand.is_clean_and_alive():
                        self._active = cand
                        standby_hit = True
                    else:
                        cand.close()
                except queue.Empty:
                    # Pool temporarily depleted under burst kills -> wake background daemon and wait for its
                    # already-in-progress spawn (avoiding two competing concurrent Python spawns!) inside wall_ms
                    self._replenish_ev.set()
                    try:
                        cand = self._standby_q.get(timeout=0.25)
                        if cand.is_clean_and_alive():
                            self._active = cand
                            standby_hit = False  # Record honestly as a pool-depletion miss that waited on replenishment!
                        else:
                            cand.close()
                    except queue.Empty:
                        self._active = _BoundedWorkerHandle(max_frame_bytes=self.max_frame_bytes)
                        standby_hit = False
            self._replenish_ev.set()
        else:
            self._active = _BoundedWorkerHandle(max_frame_bytes=self.max_frame_bytes)
        return (time.perf_counter() - t_rec0) * 1000.0, standby_hit

    def _ensure_clean_active(self) -> Tuple[float, bool, bool]:
        """Ensures a clean active worker AND opens its single-request window; returns `(recovery_ms, standby_hit, rotated_pre_call)`."""
        rec_total = 0.0
        hit_any = False
        rotated = False
        if self._active is None or (not self._active.is_clean_and_alive()):
            r_ms, s_hit = self._recover_or_rotate_worker()
            rec_total += r_ms
            hit_any = hit_any or s_hit
            rotated = True
        assert self._active is not None
        if not self._active.begin_request_window():
            r_ms, s_hit = self._recover_or_rotate_worker()
            rec_total += r_ms
            hit_any = hit_any or s_hit
            rotated = True
            assert self._active is not None
            ok = self._active.begin_request_window()
            assert ok, "Freshly rotated worker failed begin_request_window"
        return rec_total, hit_any, rotated

    def invoke(
        self,
        request_obj: Dict[str, Any],
        timeout_ms: float,
        n_anchors: int,
        n_targets: int,
    ) -> Tuple[Optional[LocalizationPlan], float, float, str, str, bool]:
        """
        Returns `(plan, wall_ms, overrun_ms, status, raw_payload_preview, was_killed)`.
        `wall_ms` accounts for the COMPLETE caller-visible critical path from function entry
        to return, including any process kill, pipe cleanup, and worker recovery/handoff.
        """
        t0 = time.perf_counter()
        pre_rec_ms, pre_hit, pre_rot = self._ensure_clean_active()
        assert self._active is not None and self._active.proc.stdin is not None
        worker_gen = self._active.worker_gen_id

        req_id = secrets.token_hex(8)
        wire_req = dict(request_obj)
        wire_req["req_id"] = req_id
        payload_bytes = (json.dumps(wire_req, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._active.proc.stdin.write(payload_bytes)
            self._active.proc.stdin.flush()
        except Exception:
            r_ms, s_hit = self._recover_or_rotate_worker()
            pre_rec_ms += r_ms
            pre_hit = pre_hit or s_hit
            pre_rot = True
            assert self._active is not None and self._active.proc.stdin is not None
            ok = self._active.begin_request_window()
            assert ok
            worker_gen = self._active.worker_gen_id
            self._active.proc.stdin.write(payload_bytes)
            self._active.proc.stdin.flush()

        elapsed_pre_s = time.perf_counter() - t0
        rem_wait_s = max(0.0005, (timeout_ms / 1000.0) - elapsed_pre_s)

        try:
            frame_st, raw_bytes, buf_len, dropped_cnt = self._active.reply_q.get(timeout=rem_wait_s)
        except queue.Empty:
            # Hard OS-level preemption + mandatory worker recovery BEFORE returning to caller
            peak_b = self._active.peak_buffered_bytes
            rec_ms, s_hit = self._recover_or_rotate_worker()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            overrun_ms = max(0.0, wall_ms - timeout_ms)
            self.last_call_telemetry = {
                "req_id": req_id,
                "worker_gen_id": worker_gen,
                "reported_wall_ms": wall_ms,
                "recovery_ms": pre_rec_ms + rec_ms,
                "standby_hit": s_hit,
                "standby_miss": bool(self.use_warm_standby and (not s_hit)),
                "peak_buffered_bytes": peak_b,
                "frame_bytes": 0,
                "worker_rotated": True,
                "pre_call_rotated": pre_rot,
                "req_id_verified": False,
                "status": "PLANNER_TIMEOUT_OS_KILLED",
            }
            return None, wall_ms, overrun_ms, "PLANNER_TIMEOUT_OS_KILLED", "", True

        peak_b = max(buf_len, self._active.peak_buffered_bytes)
        window_clean = self._active.end_request_window()

        # Layer 1 check: transport-layer frame / flood / trailing-byte violations -> rotate immediately
        if frame_st != "FRAME_OK" or dropped_cnt > 0 or (not window_clean):
            err_code = frame_st if frame_st != "FRAME_OK" else "IPC_PROTOCOL_MULTILINE_FLOOD"
            was_k = err_code in ("IPC_FRAME_TOO_LARGE", "IPC_PROTOCOL_MULTILINE_FLOOD")
            rec_ms, s_hit = self._recover_or_rotate_worker()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            overrun_ms = max(0.0, wall_ms - timeout_ms)
            preview = raw_bytes[:64].decode("utf-8", errors="replace")
            self.last_call_telemetry = {
                "req_id": req_id,
                "worker_gen_id": worker_gen,
                "reported_wall_ms": wall_ms,
                "recovery_ms": pre_rec_ms + rec_ms,
                "standby_hit": s_hit,
                "standby_miss": bool(self.use_warm_standby and (not s_hit)),
                "peak_buffered_bytes": peak_b,
                "frame_bytes": buf_len,
                "worker_rotated": True,
                "pre_call_rotated": pre_rot,
                "req_id_verified": False,
                "status": err_code,
            }
            return None, wall_ms, overrun_ms, err_code, preview, was_k

        # Strict UTF-8 decoding on bounded <= 2,048-byte frame
        try:
            raw_frame_str = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            rec_ms, s_hit = self._recover_or_rotate_worker()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            overrun_ms = max(0.0, wall_ms - timeout_ms)
            self.last_call_telemetry = {
                "req_id": req_id,
                "worker_gen_id": worker_gen,
                "reported_wall_ms": wall_ms,
                "recovery_ms": pre_rec_ms + rec_ms,
                "standby_hit": s_hit,
                "standby_miss": bool(self.use_warm_standby and (not s_hit)),
                "peak_buffered_bytes": peak_b,
                "frame_bytes": buf_len,
                "worker_rotated": True,
                "pre_call_rotated": pre_rot,
                "req_id_verified": False,
                "status": "INVALID_UTF8_ENCODING",
            }
            return None, wall_ms, overrun_ms, "INVALID_UTF8_ENCODING", "", False

        # Layer 2 check (ver1.14 R2 FIX): Cryptographic request-reply correlation `<16-hex-req_id>\t<json_body>`
        tab_pos = raw_frame_str.find("\t")
        echo_id = raw_frame_str[:tab_pos] if tab_pos == 16 else ""
        if (tab_pos != 16) or (not _is_hex16_nonce(echo_id)) or (not secrets.compare_digest(echo_id, req_id)):
            rec_ms, s_hit = self._recover_or_rotate_worker()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            overrun_ms = max(0.0, wall_ms - timeout_ms)
            self.last_call_telemetry = {
                "req_id": req_id,
                "worker_gen_id": worker_gen,
                "reported_wall_ms": wall_ms,
                "recovery_ms": pre_rec_ms + rec_ms,
                "standby_hit": s_hit,
                "standby_miss": bool(self.use_warm_standby and (not s_hit)),
                "peak_buffered_bytes": peak_b,
                "frame_bytes": buf_len,
                "worker_rotated": True,
                "pre_call_rotated": pre_rot,
                "req_id_verified": False,
                "status": "IPC_REQUEST_ID_MISMATCH",
            }
            return None, wall_ms, overrun_ms, "IPC_REQUEST_ID_MISMATCH", raw_frame_str[:64], True

        raw_reply = raw_frame_str[17:]

        # Layer 3 check: Linear O(L_max) depth pre-scan + strict closed-key JSON Schema validation
        plan, st = parse_and_validate_plan_json(
            raw_reply,
            n_anchors=n_anchors,
            n_targets=n_targets,
            max_payload_chars=self.max_frame_bytes,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        overrun_ms = max(0.0, wall_ms - timeout_ms)
        self.last_call_telemetry = {
            "req_id": req_id,
            "worker_gen_id": worker_gen,
            "reported_wall_ms": wall_ms,
            "recovery_ms": pre_rec_ms,
            "standby_hit": pre_hit,
            "standby_miss": bool(self.use_warm_standby and pre_rot and (not pre_hit)),
            "peak_buffered_bytes": peak_b,
            "frame_bytes": buf_len,
            "worker_rotated": pre_rot,
            "pre_call_rotated": pre_rot,
            "req_id_verified": True,
            "status": "PLANNER_TIMEOUT_LATE_ARRIVAL" if wall_ms > timeout_ms else st,
        }
        if wall_ms > timeout_ms:
            return None, wall_ms, overrun_ms, "PLANNER_TIMEOUT_LATE_ARRIVAL", raw_reply[:128], False
        return plan, wall_ms, 0.0, st, raw_reply[:256], False

    def close(self) -> None:
        self._closed = True
        self._replenish_ev.set()
        if self._active is not None:
            self._active.close()
            self._active = None
        while not self._standby_q.empty():
            try:
                w = self._standby_q.get_nowait()
                w.close()
            except queue.Empty:
                break
