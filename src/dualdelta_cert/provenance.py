"""Artifact-provenance DAG (G_EVD), executable evidence validity, and binding completeness."""

from __future__ import annotations

import hashlib
import hmac
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


def sha256_hex(payload: str) -> str:
    """Compute a deterministic SHA-256 hex digest for an artifact identifier."""
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sign_record(canonical_payload: str, secret_key: bytes) -> str:
    """Create an HMAC-SHA256 signature simulating accredited validator signing."""
    return hmac.new(secret_key, canonical_payload.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class EvidenceRecord:
    """11-tuple provenance record e in V_EVD (Definition 1, Eq. (1))."""

    record_id: str
    h_model: Optional[str]
    h_train: Optional[str]
    h_cal: Optional[str]
    h_code: Optional[str]
    h_cfg: Optional[str]
    n_h: int
    delta: float
    t_ts: float
    t_exp: float
    val_id: str
    sigma_sig: str
    # Auditable metadata used by NoLeak and ExchAudit predicates
    train_sample_ids: frozenset[int] = field(default_factory=frozenset)
    cal_sample_ids: frozenset[int] = field(default_factory=frozenset)
    t_cal_ts: float = 0.0
    t_model_ts: float = 0.0
    exch_audit_pass: bool = True

    def canonical_payload(self) -> str:
        """Return canonical serialization of the 10 unsigned fields."""
        return "|".join(
            [
                self.record_id,
                str(self.h_model),
                str(self.h_train),
                str(self.h_cal),
                str(self.h_code),
                str(self.h_cfg),
                str(self.n_h),
                f"{self.delta:.8f}",
                f"{self.t_ts:.6f}",
                f"{self.t_exp:.6f}",
                self.val_id,
            ]
        )

    def artifact_manifest_hash(self) -> str:
        """Compute Hash(h_model, h_code, h_cfg) for ArtifactBind (Eq. (4))."""
        return sha256_hex(f"{self.h_model}|{self.h_code}|{self.h_cfg}")

    @property
    def is_deterministic(self) -> bool:
        """True when no statistical training/calibration dataset is attached."""
        return self.h_train is None and self.h_cal is None


def valid_evidence(
    record: EvidenceRecord,
    t_now: float,
    h_dep: str,
    revocation_registry: Set[str],
    tool_whitelist: Set[str],
    public_key: bytes,
) -> Tuple[int, Dict[str, bool]]:
    """Evaluate executable 5-predicate ValidEvidence(e, t_now) (Definition 2, Eq. (2)-(7)).

    Note: In this reproducible benchmark, AuthFresh verifies an HMAC-SHA256
    digest using a deterministic simulation key as a functional stand-in for
    an accredited validator's asymmetric public-key signature.
    """
    if record.is_deterministic:
        no_leak = True
        exch_audit = True
    else:
        disjoint_ids = len(record.train_sample_ids & record.cal_sample_ids) == 0
        causal_ts = record.t_cal_ts > record.t_model_ts
        no_leak = disjoint_ids and causal_ts
        exch_audit = bool(record.exch_audit_pass)

    artifact_bind = record.artifact_manifest_hash() == h_dep
    tool_qual = record.val_id in tool_whitelist
    expected_sig = sign_record(record.canonical_payload(), public_key)
    sig_ok = hmac.compare_digest(record.sigma_sig, expected_sig)
    auth_fresh = sig_ok and (record.record_id not in revocation_registry) and (t_now <= record.t_exp)

    breakdown = {
        "NoLeak": no_leak,
        "ExchAudit": exch_audit,
        "ArtifactBind": artifact_bind,
        "ToolQual": tool_qual,
        "AuthFresh": auth_fresh,
    }
    return (1 if all(breakdown.values()) else 0), breakdown


class ProvenanceDAG:
    """Directed acyclic graph G_EVD = (V_EVD, E_EVD) tracking artifact lineage."""

    def __init__(self) -> None:
        self.records: Dict[str, EvidenceRecord] = {}
        self.adj: Dict[str, List[str]] = {}

    def add_record(self, record: EvidenceRecord) -> None:
        self.records[record.record_id] = record
        self.adj.setdefault(record.record_id, [])

    def add_dependency(self, upstream_id: str, downstream_id: str) -> None:
        """Add directed edge (e_a, e_b): e_b depends directly on e_a."""
        if upstream_id not in self.records or downstream_id not in self.records:
            raise KeyError(f"Unknown provenance record in edge ({upstream_id}, {downstream_id})")
        if downstream_id not in self.adj[upstream_id]:
            self.adj[upstream_id].append(downstream_id)

    def reach_downstream(self, delta_v_evd: Iterable[str]) -> Set[str]:
        """Compute I_evd = Reach_{G_EVD}(Delta V_EVD) via forward BFS (Eq. (12))."""
        visited: Set[str] = set()
        queue: deque[str] = deque()
        for rid in delta_v_evd:
            if rid in self.records and rid not in visited:
                visited.add(rid)
                queue.append(rid)
        while queue:
            curr = queue.popleft()
            for nxt in self.adj.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return visited


@dataclass
class CoupledDualGraph:
    """Coupled dual-graph hyperstructure G_dual = (G_EVD, G_AC, E_bind) (Definition 3)."""

    g_evd: ProvenanceDAG
    g_ac: "SafetyArgumentDAG"  # noqa: F821
    e_bind: Dict[str, Set[str]] = field(default_factory=dict)  # record_id -> set of claim_ids
    artifact_deps: Dict[str, Set[str]] = field(default_factory=dict)  # claim_id -> required record_ids

    def bind(self, record_id: str, claim_id: str) -> None:
        self.e_bind.setdefault(record_id, set()).add(claim_id)

    def claims_bound_to(self, record_ids: Iterable[str]) -> Set[str]:
        affected: Set[str] = set()
        for rid in record_ids:
            affected.update(self.e_bind.get(rid, set()))
        return affected

    def records_for_claim(self, claim_id: str) -> Set[str]:
        return {rid for rid, claims in self.e_bind.items() if claim_id in claims}


def complete_bind(dual_graph: CoupledDualGraph) -> int:
    """Evaluate build-time binding completeness predicate CompleteBind (Eq. (9))."""
    for u_id in dual_graph.g_ac.nodes:
        required = dual_graph.artifact_deps.get(u_id, set())
        for req_rec in required:
            if req_rec not in dual_graph.g_evd.records:
                return 0
            if u_id not in dual_graph.e_bind.get(req_rec, set()):
                return 0
    return 1
