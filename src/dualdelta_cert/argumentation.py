"""Two-layer logic-interval compositional safety argumentation (Section 3)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from dualdelta_cert.contracts import ComponentContract
from dualdelta_cert.provenance import valid_evidence


class GateType(str, Enum):
    LEAF = "LEAF"
    AND = "AND"
    OR = "OR"
    COND = "COND"


class AggType(str, Enum):
    LEAF = "LEAF"
    DIV = "DIV"
    PART = "PART"
    CONT = "CONT"
    CUM = "CUM"


@dataclass
class SafetyNode:
    """Node u in typed safety-argument DAG G_AC (Definition 6)."""

    node_id: str
    gate: GateType
    agg: AggType
    contract: ComponentContract
    children: List[str] = field(default_factory=list)
    c_loc: Tuple[float, float] = (1.0, 1.0)
    # PART polytope bounds: child_id -> (w_low, w_high)
    weight_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    # CUM conditional chain bounds: list of (c_low, c_high) aligned with children
    cond_chain_bounds: Optional[List[Tuple[float, float]]] = None
    has_direct_binding: bool = True


@dataclass
class IntervalResult:
    """Lexicographically gated output Psi(G_AC) (Eq. (15))."""

    status: str  # "CERTIFIED" or "DENIED"
    valid_map: Dict[str, int]
    intervals: Dict[str, Optional[Tuple[float, float]]]
    root_interval: Optional[Tuple[float, float]]


def water_filling_part(
    child_ids: List[str],
    child_intervals: Dict[str, Tuple[float, float]],
    weight_bounds: Dict[str, Tuple[float, float]],
) -> Tuple[float, float]:
    """Solve exact PART LP bounds in O(k log k) via greedy water-filling (Eq. (18)-(19))."""
    if not child_ids:
        raise ValueError("PART node requires at least one child.")

    w_lows = {cid: weight_bounds[cid][0] for cid in child_ids}
    w_highs = {cid: weight_bounds[cid][1] for cid in child_ids}
    sum_low = sum(w_lows.values())
    sum_high = sum(w_highs.values())
    if sum_low > 1.0 + 1e-9 or sum_high < 1.0 - 1e-9:
        raise ValueError(f"Infeasible weight polytope W_u: sum_low={sum_low}, sum_high={sum_high}")

    def _solve(is_min: bool) -> float:
        rem = max(0.0, 1.0 - sum_low)
        order = sorted(
            child_ids,
            key=lambda c: child_intervals[c][0] if is_min else -child_intervals[c][1],
        )
        total = 0.0
        for cid in order:
            w = w_lows[cid]
            cap = max(0.0, w_highs[cid] - w)
            alloc = min(rem, cap)
            w += alloc
            rem -= alloc
            val = child_intervals[cid][0] if is_min else child_intervals[cid][1]
            total += w * val
        return max(0.0, min(1.0, total))

    return (_solve(is_min=True), _solve(is_min=False))


class SafetyArgumentDAG:
    """Finite rooted DAG G_AC = (V, E, v_root)."""

    def __init__(self, root_id: str) -> None:
        self.root_id = root_id
        self.nodes: Dict[str, SafetyNode] = {}
        self.parents: Dict[str, List[str]] = {}

    def add_node(self, node: SafetyNode) -> None:
        self.nodes[node.node_id] = node
        self.parents.setdefault(node.node_id, [])
        for cid in node.children:
            self.parents.setdefault(cid, [])
            if node.node_id not in self.parents[cid]:
                self.parents[cid].append(node.node_id)

    def reverse_topological_order(self) -> List[str]:
        """Return nodes ordered children-before-parents in O(|V| + |E|)."""
        visited: Set[str] = set()
        order: List[str] = []

        def dfs(uid: str) -> None:
            if uid in visited:
                return
            visited.add(uid)
            for cid in self.nodes[uid].children:
                dfs(cid)
            order.append(uid)

        for nid in self.nodes:
            dfs(nid)
        return order

    def ancestors(self, node_ids: Iterable[str] if False else Set[str]) -> Set[str]:
        """Compute strict ancestors U_{u in S} Anc_{G_AC}(u) via reverse BFS."""
        anc: Set[str] = set()
        queue: deque[str] = deque(node_ids)
        while queue:
            curr = queue.popleft()
            for pid in self.parents.get(curr, []):
                if pid not in anc:
                    anc.add(pid)
                    queue.append(pid)
        return anc


def evaluate_logical_validity(
    dag: SafetyArgumentDAG,
    t_now: float,
    h_dep_map: Dict[str, str],
    revocation_registry: Set[str],
    tool_whitelist: Set[str],
    public_key: bytes,
) -> Dict[str, int]:
    """Evaluate Valid(u) bottom-up in O(|V|+|E|) (Definition 7, Lemma 1)."""
    valid_map: Dict[str, int] = {}
    for uid in dag.reverse_topological_order():
        node = dag.nodes[uid]
        defeaters_empty = len(node.contract.spec.defeaters) == 0
        if node.has_direct_binding:
            evd_ok, _ = valid_evidence(
                node.contract.evidence,
                t_now=t_now,
                h_dep=h_dep_map[node.contract.evidence.record_id],
                revocation_registry=revocation_registry,
                tool_whitelist=tool_whitelist,
                public_key=public_key,
            )
        else:
            evd_ok = 1
        valid_loc = 1 if (defeaters_empty and evd_ok == 1) else 0

        if node.gate == GateType.LEAF:
            valid_map[uid] = valid_loc
        elif node.gate == GateType.AND:
            if not node.children:
                valid_map[uid] = 0
            else:
                valid_map[uid] = 1 if (valid_loc == 1 and all(valid_map[c] == 1 for c in node.children)) else 0
        elif node.gate == GateType.OR:
            if not node.children:
                valid_map[uid] = 0
            else:
                valid_map[uid] = 1 if (valid_loc == 1 and any(valid_map[c] == 1 for c in node.children)) else 0
        elif node.gate == GateType.COND:
            if len(node.children) != 2:
                raise ValueError(f"COND node {uid} must have exactly 2 children.")
            va, vg = node.children
            valid_map[uid] = 1 if (valid_loc == 1 and valid_map[va] == 1 and valid_map[vg] == 1) else 0
    return valid_map


def propagate_intervals(
    dag: SafetyArgumentDAG,
    valid_map: Dict[str, int],
    force_assumption_free: bool = False,
) -> IntervalResult:
    """Propagate [C^-(u), C^+(u)] lexicographically behind Valid(v_root) (Eq. (15)-(21))."""
    if valid_map.get(dag.root_id, 0) == 0:
        return IntervalResult(
            status="DENIED",
            valid_map=valid_map,
            intervals={uid: None for uid in dag.nodes},
            root_interval=None,
        )

    intervals: Dict[str, Optional[Tuple[float, float]]] = {}
    for uid in dag.reverse_topological_order():
        if valid_map[uid] == 0:
            intervals[uid] = None
            continue

        node = dag.nodes[uid]
        ch_val = [c for c in node.children if valid_map[c] == 1]

        if node.agg == AggType.LEAF:
            intervals[uid] = node.c_loc
        elif node.agg == AggType.DIV:
            div_ind = 0 if force_assumption_free else node.contract.spec.div_ind
            if div_ind == 1:
                prod_lo = 1.0
                prod_hi = 1.0
                for cid in ch_val:
                    c_lo, c_hi = intervals[cid]  # type: ignore[misc]
                    prod_lo *= 1.0 - c_lo
                    prod_hi *= 1.0 - c_hi
                intervals[uid] = (1.0 - prod_lo, 1.0 - prod_hi)
            else:
                c_lo = max(intervals[cid][0] for cid in ch_val)  # type: ignore[index]
                c_hi = min(1.0, sum(intervals[cid][1] for cid in ch_val))  # type: ignore[index]
                intervals[uid] = (c_lo, c_hi)
        elif node.agg == AggType.PART:
            child_iv = {cid: intervals[cid] for cid in node.children}  # type: ignore[misc]
            intervals[uid] = water_filling_part(node.children, child_iv, node.weight_bounds)  # type: ignore[arg-type]
        elif node.agg == AggType.CONT:
            c_lo = max(intervals[cid][0] for cid in ch_val)  # type: ignore[index]
            intervals[uid] = (c_lo, 1.0)
        elif node.agg == AggType.CUM:
            if (not force_assumption_free) and (node.cond_chain_bounds is not None):
                c_lo = 1.0
                c_hi = 1.0
                for b_lo, b_hi in node.cond_chain_bounds:
                    c_lo *= b_lo
                    c_hi *= b_hi
                intervals[uid] = (c_lo, c_hi)
            else:
                sum_deficits = sum(1.0 - intervals[cid][0] for cid in node.children)  # type: ignore[index]
                c_lo = max(0.0, 1.0 - sum_deficits)
                c_hi = min(intervals[cid][1] for cid in node.children)  # type: ignore[index]
                intervals[uid] = (c_lo, c_hi)

    root_iv = intervals[dag.root_id]
    return IntervalResult(
        status="CERTIFIED",
        valid_map=valid_map,
        intervals=intervals,
        root_interval=root_iv,
    )
