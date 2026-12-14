"""Algorithm 1 (DualDelta-Cert) and incremental re-certification baselines (Section 4)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Set, Tuple

from dualdelta_cert.argumentation import (
    IntervalResult,
    SafetyNode,
    evaluate_logical_validity,
    propagate_intervals,
)
from dualdelta_cert.contracts import ComponentContract
from dualdelta_cert.provenance import CoupledDualGraph, complete_bind, valid_evidence

OracleOutput = Tuple[ComponentContract, Tuple[float, float], int, float]
# (updated_contract, updated_c_loc, env_incl, oracle_runtime_s)
OracleFn = Callable[[str, SafetyNode], OracleOutput]


@dataclass
class ClosureVerdict:
    """Output of Algorithm 1 or baseline re-certification."""

    status: str  # "CERTIFIED" or "DENIED"
    root_interval: Optional[Tuple[float, float]]
    p_sys_prime: Optional[float]
    impact_test: Set[str]
    impact_recompute: Set[str]
    impact_reuse: Set[str]
    v_aff: Set[str]
    v_breach: Set[str]
    oracle_calls: int
    oracle_runtime_s: float
    closure_overhead_ms: float
    water_filling_overhead_ms: float
    valid_map: Dict[str, int]


def dualdelta_cert(
    dual_graph: CoupledDualGraph,
    target_node_id: str,
    delta_v_evd: Iterable[str],
    baseline_contracts: Dict[str, ComponentContract],
    baseline_intervals: Dict[str, Tuple[float, float]],
    baseline_p_sys: float,
    p_target: float,
    t_now: float,
    h_dep_map: Dict[str, str],
    revocation_registry: Set[str],
    tool_whitelist: Set[str],
    public_key: bytes,
    oracle_fn: OracleFn,
    sys_oracle_fn: Callable[[], Tuple[float, float]],
) -> ClosureVerdict:
    """Execute Algorithm 1 (DualDelta-Cert) with Fail-Closed CompleteBind check."""
    t_closure_start = time.perf_counter()
    if complete_bind(dual_graph) == 0:
        closure_ms = (time.perf_counter() - t_closure_start) * 1e3
        return ClosureVerdict(
            status="DENIED",
            root_interval=None,
            p_sys_prime=None,
            impact_test=set(),
            impact_recompute=set(),
            impact_reuse=set(),
            v_aff=set(),
            v_breach=set(),
            oracle_calls=0,
            oracle_runtime_s=0.0,
            closure_overhead_ms=closure_ms,
            water_filling_overhead_ms=0.0,
            valid_map={},
        )

    i_evd = dual_graph.g_evd.reach_downstream(delta_v_evd)
    v_aff = {target_node_id} | dual_graph.claims_bound_to(i_evd)
    impact_all = v_aff | dual_graph.g_ac.ancestors(v_aff)
    all_nodes = set(dual_graph.g_ac.nodes.keys())
    impact_reuse = all_nodes - impact_all
    closure_ms = (time.perf_counter() - t_closure_start) * 1e3

    oracle_calls = 0
    oracle_runtime_s = 0.0
    v_breach: Set[str] = set()

    for uid in sorted(v_aff):
        node = dual_graph.g_ac.nodes[uid]
        c_new, c_loc_new, env_incl, dt_s = oracle_fn(uid, node)
        oracle_calls += 1
        oracle_runtime_s += dt_s

        node.contract = c_new
        node.c_loc = c_loc_new
        evd_ok, _ = valid_evidence(
            c_new.evidence,
            t_now=t_now,
            h_dep=h_dep_map[c_new.evidence.record_id],
            revocation_registry=revocation_registry,
            tool_whitelist=tool_whitelist,
            public_key=public_key,
        )
        c_old = baseline_contracts[uid]
        c_prev_lo = baseline_intervals[uid][0]
        if (evd_ok == 0) or (not c_new.refines(c_old)) or (c_loc_new[0] < c_prev_lo - 1e-12) or (env_incl == 0):
            v_breach.add(uid)

    anc_breach = dual_graph.g_ac.ancestors(v_breach) if v_breach else set()
    impact_test = v_aff | anc_breach
    impact_recompute = impact_all - impact_test

    if v_breach:
        for uid in sorted(impact_test - v_aff):
            node = dual_graph.g_ac.nodes[uid]
            c_new, c_loc_new, _, dt_s = oracle_fn(uid, node)
            oracle_calls += 1
            oracle_runtime_s += dt_s
            node.contract = c_new
            node.c_loc = c_loc_new
        p_sys_prime, sys_dt_s = sys_oracle_fn()
        oracle_runtime_s += sys_dt_s
    else:
        p_sys_prime = baseline_p_sys

    t_wf_start = time.perf_counter()
    valid_map = evaluate_logical_validity(
        dual_graph.g_ac,
        t_now=t_now,
        h_dep_map=h_dep_map,
        revocation_registry=revocation_registry,
        tool_whitelist=tool_whitelist,
        public_key=public_key,
    )
    if valid_map.get(dual_graph.g_ac.root_id, 0) == 0 or p_sys_prime > p_target:
        wf_ms = (time.perf_counter() - t_wf_start) * 1e3
        return ClosureVerdict(
            status="DENIED",
            root_interval=None,
            p_sys_prime=p_sys_prime,
            impact_test=impact_test,
            impact_recompute=impact_recompute,
            impact_reuse=impact_reuse,
            v_aff=v_aff,
            v_breach=v_breach,
            oracle_calls=oracle_calls,
            oracle_runtime_s=oracle_runtime_s,
            closure_overhead_ms=closure_ms,
            water_filling_overhead_ms=wf_ms,
            valid_map=valid_map,
        )

    iv_res: IntervalResult = propagate_intervals(dual_graph.g_ac, valid_map)
    wf_ms = (time.perf_counter() - t_wf_start) * 1e3
    return ClosureVerdict(
        status="CERTIFIED",
        root_interval=iv_res.root_interval,
        p_sys_prime=p_sys_prime,
        impact_test=impact_test,
        impact_recompute=impact_recompute,
        impact_reuse=impact_reuse,
        v_aff=v_aff,
        v_breach=v_breach,
        oracle_calls=oracle_calls,
        oracle_runtime_s=oracle_runtime_s,
        closure_overhead_ms=closure_ms,
        water_filling_overhead_ms=wf_ms,
        valid_map=valid_map,
    )


def single_graph_ancestor_cone(
    dual_graph: CoupledDualGraph,
    target_node_id: str,
    baseline_contracts: Dict[str, ComponentContract],
    baseline_intervals: Dict[str, Tuple[float, float]],
    baseline_p_sys: float,
    p_target: float,
    t_now: float,
    h_dep_map: Dict[str, str],
    revocation_registry: Set[str],
    tool_whitelist: Set[str],
    public_key: bytes,
    oracle_fn: OracleFn,
    sys_oracle_fn: Callable[[], Tuple[float, float]],
) -> ClosureVerdict:
    """Single-Graph baseline: ignores G_EVD/E_bind and checks only {v} U Anc_{G_AC}(v)."""
    t_start = time.perf_counter()
    v_aff = {target_node_id}
    impact_all = v_aff | dual_graph.g_ac.ancestors(v_aff)
    all_nodes = set(dual_graph.g_ac.nodes.keys())
    impact_reuse = all_nodes - impact_all
    closure_ms = (time.perf_counter() - t_start) * 1e3

    oracle_calls = 0
    oracle_runtime_s = 0.0
    v_breach: Set[str] = set()

    node = dual_graph.g_ac.nodes[target_node_id]
    c_new, c_loc_new, env_incl, dt_s = oracle_fn(target_node_id, node)
    oracle_calls += 1
    oracle_runtime_s += dt_s
    node.contract = c_new
    node.c_loc = c_loc_new

    evd_ok, _ = valid_evidence(
        c_new.evidence,
        t_now=t_now,
        h_dep=h_dep_map[c_new.evidence.record_id],
        revocation_registry=revocation_registry,
        tool_whitelist=tool_whitelist,
        public_key=public_key,
    )
    c_old = baseline_contracts[target_node_id]
    if (
        (evd_ok == 0)
        or (not c_new.refines(c_old))
        or (c_loc_new[0] < baseline_intervals[target_node_id][0] - 1e-12)
        or (env_incl == 0)
    ):
        v_breach.add(target_node_id)

    impact_test = set(impact_all) if v_breach else set(v_aff)
    impact_recompute = impact_all - impact_test

    if v_breach:
        for uid in sorted(impact_test - v_aff):
            anode = dual_graph.g_ac.nodes[uid]
            ac_new, ac_loc, _, adt = oracle_fn(uid, anode)
            oracle_calls += 1
            oracle_runtime_s += adt
            anode.contract = ac_new
            anode.c_loc = ac_loc
        p_sys_prime, sys_dt = sys_oracle_fn()
        oracle_runtime_s += sys_dt
    else:
        p_sys_prime = baseline_p_sys

    valid_map = evaluate_logical_validity(
        dual_graph.g_ac,
        t_now=t_now,
        h_dep_map=h_dep_map,
        revocation_registry=revocation_registry,
        tool_whitelist=tool_whitelist,
        public_key=public_key,
    )
    if valid_map.get(dual_graph.g_ac.root_id, 0) == 0 or p_sys_prime > p_target:
        return ClosureVerdict(
            status="DENIED",
            root_interval=None,
            p_sys_prime=p_sys_prime,
            impact_test=impact_test,
            impact_recompute=impact_recompute,
            impact_reuse=impact_reuse,
            v_aff=v_aff,
            v_breach=v_breach,
            oracle_calls=oracle_calls,
            oracle_runtime_s=oracle_runtime_s,
            closure_overhead_ms=closure_ms,
            water_filling_overhead_ms=0.0,
            valid_map=valid_map,
        )
    iv_res = propagate_intervals(dual_graph.g_ac, valid_map)
    return ClosureVerdict(
        status="CERTIFIED",
        root_interval=iv_res.root_interval,
        p_sys_prime=p_sys_prime,
        impact_test=impact_test,
        impact_recompute=impact_recompute,
        impact_reuse=impact_reuse,
        v_aff=v_aff,
        v_breach=v_breach,
        oracle_calls=oracle_calls,
        oracle_runtime_s=oracle_runtime_s,
        closure_overhead_ms=closure_ms,
        water_filling_overhead_ms=0.0,
        valid_map=valid_map,
    )


def full_recertification(
    dual_graph: CoupledDualGraph,
    p_target: float,
    t_now: float,
    h_dep_map: Dict[str, str],
    revocation_registry: Set[str],
    tool_whitelist: Set[str],
    public_key: bytes,
    oracle_fn: OracleFn,
    sys_oracle_fn: Callable[[], Tuple[float, float]],
) -> ClosureVerdict:
    """Ground-truth Full Re-Certification baseline across all V."""
    all_nodes = set(dual_graph.g_ac.nodes.keys())
    oracle_calls = 0
    oracle_runtime_s = 0.0

    for uid in sorted(all_nodes):
        node = dual_graph.g_ac.nodes[uid]
        c_new, c_loc_new, _, dt_s = oracle_fn(uid, node)
        oracle_calls += 1
        oracle_runtime_s += dt_s
        node.contract = c_new
        node.c_loc = c_loc_new

    p_sys_prime, sys_dt = sys_oracle_fn()
    oracle_runtime_s += sys_dt

    valid_map = evaluate_logical_validity(
        dual_graph.g_ac,
        t_now=t_now,
        h_dep_map=h_dep_map,
        revocation_registry=revocation_registry,
        tool_whitelist=tool_whitelist,
        public_key=public_key,
    )
    if valid_map.get(dual_graph.g_ac.root_id, 0) == 0 or p_sys_prime > p_target:
        return ClosureVerdict(
            status="DENIED",
            root_interval=None,
            p_sys_prime=p_sys_prime,
            impact_test=all_nodes,
            impact_recompute=set(),
            impact_reuse=set(),
            v_aff=all_nodes,
            v_breach=set(),
            oracle_calls=oracle_calls,
            oracle_runtime_s=oracle_runtime_s,
            closure_overhead_ms=0.0,
            water_filling_overhead_ms=0.0,
            valid_map=valid_map,
        )
    iv_res = propagate_intervals(dual_graph.g_ac, valid_map)
    return ClosureVerdict(
        status="CERTIFIED",
        root_interval=iv_res.root_interval,
        p_sys_prime=p_sys_prime,
        impact_test=all_nodes,
        impact_recompute=set(),
        impact_reuse=set(),
        v_aff=all_nodes,
        v_breach=set(),
        oracle_calls=oracle_calls,
        oracle_runtime_s=oracle_runtime_s,
        closure_overhead_ms=0.0,
        water_filling_overhead_ms=0.0,
        valid_map=valid_map,
    )
