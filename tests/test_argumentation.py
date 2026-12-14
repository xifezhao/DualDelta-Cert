"""Unit tests for logical validity propagation, water-filling PART, and interval monotonicity."""

from dualdelta_cert.argumentation import (
    evaluate_logical_validity,
    propagate_intervals,
    water_filling_part,
)
from dualdelta_cert.control_stack import SECRET_KEY, TOOL_WHITELIST, StackBenchmarkBuilder


def test_water_filling_exact_lp() -> None:
    child_iv = {"c1": (0.80, 0.90), "c2": (0.95, 0.99)}
    bounds = {"c1": (0.40, 0.70), "c2": (0.30, 0.60)}
    lo, hi = water_filling_part(["c1", "c2"], child_iv, bounds)
    # Min allocates max weight (0.70) to lower c1 (0.80) and 0.30 to c2 (0.95)
    assert abs(lo - (0.70 * 0.80 + 0.30 * 0.95)) < 1e-9
    # Max allocates max weight (0.60) to higher c2 (0.99) and 0.40 to c1 (0.90)
    assert abs(hi - (0.40 * 0.90 + 0.60 * 0.99)) < 1e-9


def test_lexicographic_gate_and_or_redundancy() -> None:
    builder = StackBenchmarkBuilder()
    dual, h_dep_map, _ = builder.build_baseline()
    # Revoke one OR child (e_cam_chan): v_fus_div should remain valid via e_lid_chan
    valid_map = evaluate_logical_validity(dual.g_ac, 50.0, h_dep_map, {"e_cam_chan"}, TOOL_WHITELIST, SECRET_KEY)
    assert valid_map["c_cam_div"] == 0
    assert valid_map["c_lid_div"] == 1
    assert valid_map["v_fus_div"] == 1
    assert valid_map["v_root"] == 1

    # Revoke both OR children -> v_fus_div and v_root become 0 -> DENIED
    valid_both = evaluate_logical_validity(
        dual.g_ac, 50.0, h_dep_map, {"e_cam_chan", "e_lid_chan"}, TOOL_WHITELIST, SECRET_KEY
    )
    assert valid_both["v_fus_div"] == 0
    assert valid_both["v_root"] == 0
    res = propagate_intervals(dual.g_ac, valid_both)
    assert res.status == "DENIED"
    assert res.root_interval is None
