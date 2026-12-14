"""Unit tests for dual-graph closure zero false reuse and switching automaton invariants."""

from dualdelta_cert.automaton import AutomatonState, CertificationAutomaton, ControllerSlot
from dualdelta_cert.closure import dualdelta_cert
from dualdelta_cert.control_stack import SECRET_KEY, TOOL_WHITELIST, StackBenchmarkBuilder, sha256_hex


def test_dual_graph_catches_shared_backbone_sibling() -> None:
    builder = StackBenchmarkBuilder()
    dual, h_dep_map, p_sys = builder.build_baseline()
    base_contracts = {uid: n.contract for uid, n in dual.g_ac.nodes.items()}
    base_intervals = {uid: n.c_loc for uid, n in dual.g_ac.nodes.items()}

    verdict = dualdelta_cert(
        dual,
        target_node_id="c_det_acc",
        delta_v_evd=["e_backbone"],
        baseline_contracts=base_contracts,
        baseline_intervals=base_intervals,
        baseline_p_sys=p_sys,
        p_target=0.05,
        t_now=50.0,
        h_dep_map=h_dep_map,
        revocation_registry=set(),
        tool_whitelist=TOOL_WHITELIST,
        public_key=SECRET_KEY,
        oracle_fn=lambda uid, node: (node.contract, node.c_loc, 1, 0.001),
        sys_oracle_fn=lambda: (p_sys, 0.01),
    )
    assert "c_seg_acc" in verdict.v_aff
    assert "c_seg_wcet" in verdict.v_aff
    assert "c_mrm_cert" in verdict.impact_reuse


def test_automaton_no_auto_recovery_and_absorbing_revoked() -> None:
    fsm = CertificationAutomaton()
    mh = sha256_hex("m0")
    v0 = ControllerSlot("v0", mh, mh, 1, 1, 0.02, 0.05, 10.0, 0.2, 140.0, 250.0)
    assert fsm.step("pass_cert", candidate=v0).next_state == AutomatonState.CERTIFIED

    # Fault -> FALLBACK (BLOCKED)
    res_fb = fsm.step("wd_trip")
    assert res_fb.next_state == AutomatonState.FALLBACK
    assert res_fb.runtime_status == "BLOCKED"

    # Attempt direct pass_cert bypassing REVALIDATION -> blocked
    res_bypass = fsm.step("pass_cert", candidate=v0)
    assert res_bypass.next_state == AutomatonState.FALLBACK
    assert not res_bypass.auto_recovery_violation

    # Critical fault -> REVOKED (absorbing)
    assert fsm.step("crit_fault").next_state == AutomatonState.REVOKED
    assert fsm.step("reval_ok", candidate=v0).next_state == AutomatonState.REVOKED
