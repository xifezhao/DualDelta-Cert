"""Unit tests for provenance DAG, ValidEvidence, CompleteBind, and quotient partial order."""

from dualdelta_cert.contracts import ComponentContract, SemanticSpec
from dualdelta_cert.control_stack import SECRET_KEY, TOOL_WHITELIST, StackBenchmarkBuilder
from dualdelta_cert.provenance import EvidenceRecord, complete_bind, sign_record, valid_evidence


def test_valid_evidence_all_five_predicates() -> None:
    builder = StackBenchmarkBuilder()
    dual, h_dep_map, _ = builder.build_baseline()
    rec = dual.g_evd.records["e_det_head"]
    ok, breakdown = valid_evidence(rec, 50.0, h_dep_map["e_det_head"], set(), TOOL_WHITELIST, SECRET_KEY)
    assert ok == 1
    assert all(breakdown.values())

    # Inject training-calibration overlap -> NoLeak fails
    bad_leak = EvidenceRecord(
        **{
            **rec.__dict__,
            "train_sample_ids": frozenset({1000, 1001}),
            "sigma_sig": "",
        }
    )
    bad_leak = EvidenceRecord(**{**bad_leak.__dict__, "sigma_sig": sign_record(bad_leak.canonical_payload(), SECRET_KEY)})
    ok_leak, bd_leak = valid_evidence(bad_leak, 50.0, h_dep_map["e_det_head"], set(), TOOL_WHITELIST, SECRET_KEY)
    assert ok_leak == 0
    assert bd_leak["NoLeak"] is False

    # Revoked record -> AuthFresh fails
    ok_rev, bd_rev = valid_evidence(rec, 50.0, h_dep_map["e_det_head"], {"e_det_head"}, TOOL_WHITELIST, SECRET_KEY)
    assert ok_rev == 0
    assert bd_rev["AuthFresh"] is False


def test_complete_bind_detection() -> None:
    builder = StackBenchmarkBuilder()
    dual, _, _ = builder.build_baseline()
    assert complete_bind(dual) == 1

    # Remove one required binding -> CompleteBind fails closed
    dual.e_bind["e_det_head"].remove("c_det_acc")
    assert complete_bind(dual) == 0


def test_quotient_partial_order_antisymmetry() -> None:
    s1 = SemanticSpec(
        odd_domain=frozenset({"urban"}),
        input_domain=frozenset({"cam"}),
        delta_ood_max=0.05,
        alpha_bar=0.03,
        tau_wcet_ms=10.0,
        sp_level=2,
        ch_ind=1,
        sys_ind=1,
        div_ind=1,
        beta_ccf_bar=0.01,
        lambda_hw=1e-5,
        eps_shield_prob=0.002,
        eta_shield_det=0.3,
        n_h=500,
        delta=0.01,
    )
    builder = StackBenchmarkBuilder()
    dual, _, _ = builder.build_baseline()
    e1 = dual.g_evd.records["e_det_head"]
    e2 = dual.g_evd.records["e_seg_head"]
    c1 = ComponentContract(s1, e1)
    c2 = ComponentContract(s1, e2)
    assert c1.refines(c2) and c2.refines(c1)
    assert c1.prov_equivalent(c2)
