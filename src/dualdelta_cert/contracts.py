"""Semantic contract 17-tuple and quotient partial order (Section 2.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet

from dualdelta_cert.provenance import EvidenceRecord


@dataclass(frozen=True)
class SemanticSpec:
    """17-tuple semantic specification S_i (Definition 4, Eq. (10))."""

    odd_domain: FrozenSet[str]
    input_domain: FrozenSet[str]
    delta_ood_max: float
    alpha_bar: float
    tau_wcet_ms: float
    sp_level: int
    ch_ind: int
    sys_ind: int
    div_ind: int
    beta_ccf_bar: float
    lambda_hw: float
    eps_shield_prob: float
    eta_shield_det: float
    n_h: int
    delta: float
    diversity_attrs: FrozenSet[str] = field(default_factory=frozenset)
    defeaters: FrozenSet[str] = field(default_factory=frozenset)

    def refines(self, other: "SemanticSpec") -> bool:
        """Check S' <=_sem S across all 17 coordinates simultaneously (Eq. (11))."""
        return (
            other.odd_domain.issubset(self.odd_domain)
            and other.input_domain.issubset(self.input_domain)
            and self.delta_ood_max <= other.delta_ood_max + 1e-12
            and self.alpha_bar <= other.alpha_bar + 1e-12
            and self.tau_wcet_ms <= other.tau_wcet_ms + 1e-12
            and self.sp_level >= other.sp_level
            and self.ch_ind >= other.ch_ind
            and self.sys_ind >= other.sys_ind
            and self.div_ind >= other.div_ind
            and self.beta_ccf_bar <= other.beta_ccf_bar + 1e-12
            and self.lambda_hw <= other.lambda_hw + 1e-12
            and self.eps_shield_prob <= other.eps_shield_prob + 1e-12
            and self.eta_shield_det >= other.eta_shield_det - 1e-12
            and self.n_h >= other.n_h
            and self.delta <= other.delta + 1e-12
            and other.diversity_attrs.issubset(self.diversity_attrs)
            and self.defeaters.issubset(other.defeaters)
        )


@dataclass(frozen=True)
class ComponentContract:
    """Contract pair C_i = (S_i, e_i) separating ordered semantics from provenance."""

    spec: SemanticSpec
    evidence: EvidenceRecord

    def refines(self, other: "ComponentContract") -> bool:
        """Preorder C' <= C iff S' <=_sem S (Definition 5, Proposition 1)."""
        return self.spec.refines(other.spec)

    def prov_equivalent(self, other: "ComponentContract") -> bool:
        """Provenance equivalence relation C_1 ~_prov C_2 iff S_1 == S_2."""
        return self.spec == other.spec
