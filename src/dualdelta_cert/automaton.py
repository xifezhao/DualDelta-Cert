"""Total deterministic 7-state switching automaton T_cert and unified runtime guard (Section 5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class AutomatonState(str, Enum):
    UNCERTIFIED = "UNCERTIFIED"
    CERTIFIED = "CERTIFIED"
    DEGRADED = "DEGRADED"
    OTA_STAGING = "OTA_STAGING"
    FALLBACK = "FALLBACK"
    REVALIDATION = "REVALIDATION"
    REVOKED = "REVOKED"


@dataclass
class ControllerSlot:
    """Versioned controller slot bound to its own manifest digest and acceptance gate."""

    version_id: str
    manifest_hash: str
    bound_evidence_hash: str
    complete_bind: int
    root_valid: int
    p_sys: float
    p_target: float
    tau_wcet_ms: float
    tau_switch_ms: float
    tau_mrm_ms: float
    tau_hazard_ms: float
    cal_valid: bool = True
    degraded_cert_valid: bool = True

    @property
    def rt_pass(self) -> int:
        return 1 if (self.tau_wcet_ms + self.tau_switch_ms + self.tau_mrm_ms <= self.tau_hazard_ms) else 0

    @property
    def artifact_bind_ok(self) -> bool:
        return self.bound_evidence_hash == self.manifest_hash

    def final_cert_gate(self) -> int:
        """Evaluate FinalCertGate(v) (Eq. (34))."""
        if (
            self.complete_bind == 1
            and self.root_valid == 1
            and self.p_sys <= self.p_target
            and self.rt_pass == 1
            and self.artifact_bind_ok
        ):
            return 1
        return 0


@dataclass
class TransitionResult:
    prev_state: AutomatonState
    next_state: AutomatonState
    event: str
    active_version: Optional[str]
    staged_version: Optional[str]
    runtime_status: str  # "VALID" or "BLOCKED"
    cross_version_bind: bool
    auto_recovery_violation: bool


class CertificationAutomaton:
    """Total deterministic switching automaton T_cert (Definition 9, Eq. (36)-(37))."""

    def __init__(self) -> None:
        self.state: AutomatonState = AutomatonState.UNCERTIFIED
        self.v_act: Optional[ControllerSlot] = None
        self.v_cand: Optional[ControllerSlot] = None

    def unified_runtime_guard(self, ood_breach: bool = False) -> str:
        """Evaluate Status in {VALID, BLOCKED} strictly on v_act (Eq. (37))."""
        allowed_states = {
            AutomatonState.CERTIFIED,
            AutomatonState.DEGRADED,
            AutomatonState.OTA_STAGING,
        }
        if self.state not in allowed_states or self.v_act is None:
            return "BLOCKED"
        if self.state == AutomatonState.DEGRADED and not self.v_act.degraded_cert_valid:
            return "BLOCKED"
        if not self.v_act.cal_valid or ood_breach:
            return "BLOCKED"
        if not self.v_act.artifact_bind_ok:
            return "BLOCKED"
        if self.v_act.p_sys > self.v_act.p_target:
            return "BLOCKED"
        return "VALID"

    def step(
        self,
        event: str,
        candidate: Optional[ControllerSlot] = None,
        mrm_safe: bool = True,
        ood_breach: bool = False,
    ) -> TransitionResult:
        """Execute one deterministic transition of T_cert."""
        prev_state = self.state
        prev_act_id = self.v_act.version_id if self.v_act else None

        if self.state == AutomatonState.UNCERTIFIED:
            if event == "pass_cert" and candidate is not None and candidate.final_cert_gate() == 1:
                self.v_act = candidate
                self.v_cand = None
                self.state = AutomatonState.CERTIFIED

        elif self.state == AutomatonState.CERTIFIED:
            if event == "minor_spi" and self.v_act is not None and self.v_act.degraded_cert_valid:
                self.state = AutomatonState.DEGRADED
            elif event == "ota_stage" and candidate is not None:
                self.v_cand = candidate
                self.state = AutomatonState.OTA_STAGING
            elif event == "ota_inplace":
                self.v_cand = candidate
                self.state = AutomatonState.FALLBACK
            elif event in {"deg_breach", "wd_trip", "evd_fail"}:
                self.v_cand = None
                self.state = AutomatonState.FALLBACK

        elif self.state == AutomatonState.DEGRADED:
            if event == "start_reval":
                self.state = AutomatonState.REVALIDATION
            elif event in {"deg_breach", "wd_trip", "evd_fail"}:
                self.v_cand = None
                self.state = AutomatonState.FALLBACK

        elif self.state == AutomatonState.OTA_STAGING:
            if event == "stage_ok" and self.v_cand is not None and self.v_cand.final_cert_gate() == 1:
                self.v_act = self.v_cand
                self.v_cand = None
                self.state = AutomatonState.CERTIFIED
            elif event == "stage_fail":
                self.v_cand = None
                self.state = AutomatonState.CERTIFIED
            elif event in {"deg_breach", "wd_trip", "evd_fail"}:
                self.v_cand = None
                self.state = AutomatonState.FALLBACK

        elif self.state == AutomatonState.FALLBACK:
            if event == "start_reval" and mrm_safe:
                if candidate is not None:
                    self.v_cand = candidate
                self.state = AutomatonState.REVALIDATION
            elif event == "crit_fault":
                self.v_cand = None
                self.state = AutomatonState.REVOKED

        elif self.state == AutomatonState.REVALIDATION:
            target = candidate if candidate is not None else self.v_cand
            if event == "reval_ok" and target is not None and target.final_cert_gate() == 1:
                self.v_act = target
                self.v_cand = None
                self.state = AutomatonState.CERTIFIED
            elif event in {"reval_fail", "crit_fault"}:
                self.v_cand = None
                self.state = AutomatonState.REVOKED

        elif self.state == AutomatonState.REVOKED:
            # Absorbing state: all events map to self-loop
            pass

        status = self.unified_runtime_guard(ood_breach=ood_breach)
        cross_bind = False
        if status == "VALID" and self.v_act is not None:
            cross_bind = not self.v_act.artifact_bind_ok
        auto_rec_violation = (
            prev_state in {AutomatonState.FALLBACK, AutomatonState.REVOKED}
            and self.state == AutomatonState.CERTIFIED
        )

        return TransitionResult(
            prev_state=prev_state,
            next_state=self.state,
            event=event,
            active_version=self.v_act.version_id if self.v_act else prev_act_id,
            staged_version=self.v_cand.version_id if self.v_cand else None,
            runtime_status=status,
            cross_version_bind=cross_bind,
            auto_recovery_violation=auto_rec_violation,
        )
