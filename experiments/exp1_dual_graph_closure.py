"""Experiment 1: Zero False Reuse vs. Single-Graph Ancestor Cone (Section 6.2)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

from dualdelta_cert.argumentation import SafetyNode, propagate_intervals, evaluate_logical_validity
from dualdelta_cert.closure import dualdelta_cert, full_recertification, single_graph_ancestor_cone
from dualdelta_cert.contracts import ComponentContract, SemanticSpec
from dualdelta_cert.control_stack import (
    SECRET_KEY,
    TOOL_WHITELIST,
    StackBenchmarkBuilder,
    solve_imdp_reachability,
)
from dualdelta_cert.provenance import EvidenceRecord, sign_record


@dataclass
class UpdateStep:
    step: int
    regime: str  # U1, U2, U3, U4
    target_node: str
    delta_v_evd: List[str]
    description: str


def build_20_step_sequence() -> List[UpdateStep]:
    """Construct the canonical 20-step evolution benchmark (U1:8, U2:4, U3:5, U4:3)."""
    return [
        # U1 (1..8): Local contract-refining updates
        UpdateStep(1, "U1", "c_det_acc", ["e_det_head"], "U1: det head weight fine-tuning"),
        UpdateStep(2, "U1", "c_seg_acc", ["e_seg_head"], "U1: seg head weight fine-tuning"),
        UpdateStep(3, "U1", "c_pln_urban", ["e_planner"], "U1: urban planner gain tuning"),
        UpdateStep(4, "U1", "c_pln_hwy", ["e_planner"], "U1: highway planner gain tuning"),
        UpdateStep(5, "U1", "c_cam_div", ["e_cam_chan"], "U1: camera filter refinement"),
        UpdateStep(6, "U1", "c_lid_div", ["e_lid_chan"], "U1: lidar filter refinement"),
        UpdateStep(7, "U1", "c_fus_cal", ["e_fusion"], "U1: fusion threshold refinement"),
        UpdateStep(8, "U1", "c_shd_assump", ["e_shield"], "U1: shield margin tightening"),
        # U2 (9..12): Contract-breaching regressions
        UpdateStep(9, "U2", "c_det_wcet", ["e_det_head"], "U2: det WCET inflation"),
        UpdateStep(10, "U2", "c_seg_acc", ["e_seg_head"], "U2: seg perception error elevation"),
        UpdateStep(11, "U2", "c_pln_urban", ["e_planner"], "U2: planner envelope expansion"),
        UpdateStep(12, "U2", "c_fus_cal", ["e_fusion"], "U2: fusion WCET + error regression"),
        # U3 (13..17): Shared-artifact cross-component updates
        UpdateStep(13, "U3", "c_det_acc", ["e_backbone"], "U3: shared perception backbone update"),
        UpdateStep(14, "U3", "c_seg_acc", ["e_backbone"], "U3: shared backbone quantization"),
        UpdateStep(15, "U3", "c_cam_div", ["e_cal_ds"], "U3: synchronized multi-sensor cal update"),
        UpdateStep(16, "U3", "c_fus_cal", ["e_num_lib"], "U3: shared numerical library update"),
        UpdateStep(17, "U3", "c_pln_urban", ["e_hw_rtos"], "U3: shared RTOS scheduler patch"),
        # U4 (18..20): Provenance and tool-qualification fault injections
        UpdateStep(18, "U4", "c_det_acc", ["e_det_head"], "U4: training-calibration sample leak"),
        UpdateStep(19, "U4", "c_pln_urban", ["e_planner"], "U4: verification tool revocation"),
        UpdateStep(20, "U4", "c_shd_assump", ["e_shield"], "U4: expired certificate timestamp"),
    ]


def run_experiment_1(cfg: Dict[str, Any], device: str = "cpu") -> Dict[str, Any]:
    """Execute Experiment 1 across Full, Single-Graph, and DualDelta-Cert."""
    seed = int(cfg["seed"])
    p_target = float(cfg["stack"]["p_target"])
    builder = StackBenchmarkBuilder(
        device=device,
        seed=seed,
        calibration_samples=int(cfg["stack"]["calibration_samples"]),
        imdp_grid_states=int(cfg["stack"]["imdp_grid_states"]),
    )
    # Warm up PyTorch/CUDA context before timing
    _ = builder.run_perception_calibration_oracle(seed_offset=0)

    steps = build_20_step_sequence()
    per_step_logs: List[Dict[str, Any]] = []

    cum_calls = {"full": 0, "single": 0, "dual": 0}
    cum_time = {"full": 0.0, "single": 0.0, "dual": 0.0}
    reuse_ratios = {"dual": [], "single": []}
    max_closure_ms = 0.0

    # Ground-truth false reuse counters
    false_reuse_counts = {"single_u34": 0, "single_all": 0, "dual_u34": 0, "dual_all": 0}
    total_reused = {"single_u34": 0, "single_all": 0, "dual_u34": 0, "dual_all": 0}

    for st in steps:
        # Build fresh baseline state for fair step-by-step comparison
        dual_base, h_dep_map, p_sys_base = builder.build_baseline()
        t_now = 50.0
        rev_reg: Set[str] = set()
        wl = set(TOOL_WHITELIST)

        valid_base = evaluate_logical_validity(dual_base.g_ac, t_now, h_dep_map, rev_reg, wl, SECRET_KEY)
        iv_base = propagate_intervals(dual_base.g_ac, valid_base)
        base_contracts = {uid: n.contract for uid, n in dual_base.g_ac.nodes.items()}
        base_intervals = {uid: iv_base.intervals[uid] or (0.0, 1.0) for uid in dual_base.g_ac.nodes}

        # Determine which nodes are genuinely invalidated by this step
        i_evd_true = dual_base.g_evd.reach_downstream(st.delta_v_evd)
        true_invalidated: Set[str] = {st.target_node} | dual_base.claims_bound_to(i_evd_true)
        if st.regime == "U2":
            true_invalidated |= dual_base.g_ac.ancestors({st.target_node})

        # Calibrate real PyTorch oracle latency once per step (scaled to realistic verification bench)
        alpha_cal, iv_cal, cal_dt_s = builder.run_perception_calibration_oracle(seed_offset=st.step)
        # Include IMDP reachability solver call latency
        t_imdp0 = time.perf_counter()
        p_sys_eval = solve_imdp_reachability(builder.imdp_grid_states, 0.020, 0.022, 0.020)
        imdp_dt_s = time.perf_counter() - t_imdp0

        # Direct unscaled wall-clock latency of PyTorch calibration and IMDP solver
        unit_oracle_s = cal_dt_s
        sys_oracle_s = imdp_dt_s

        def make_oracle(step_info: UpdateStep):
            def _oracle(uid: str, node: SafetyNode) -> Tuple[ComponentContract, Tuple[float, float], int, float]:
                spec = node.contract.spec
                evd = node.contract.evidence
                c_loc = node.c_loc
                env_incl = 1

                if uid in true_invalidated:
                    if step_info.regime == "U1":
                        spec = SemanticSpec(
                            odd_domain=spec.odd_domain,
                            input_domain=spec.input_domain,
                            delta_ood_max=max(0.01, spec.delta_ood_max - 0.003),
                            alpha_bar=min(spec.alpha_bar, alpha_cal),
                            tau_wcet_ms=max(1.0, spec.tau_wcet_ms - 0.3),
                            sp_level=spec.sp_level,
                            ch_ind=spec.ch_ind,
                            sys_ind=spec.sys_ind,
                            div_ind=spec.div_ind,
                            beta_ccf_bar=spec.beta_ccf_bar,
                            lambda_hw=spec.lambda_hw,
                            eps_shield_prob=spec.eps_shield_prob,
                            eta_shield_det=spec.eta_shield_det,
                            n_h=spec.n_h,
                            delta=spec.delta,
                            diversity_attrs=spec.diversity_attrs,
                            defeaters=spec.defeaters,
                        )
                        c_loc = (max(c_loc[0], iv_cal[0]), max(c_loc[1], iv_cal[1]))
                    elif step_info.regime == "U2":
                        spec = SemanticSpec(
                            odd_domain=spec.odd_domain,
                            input_domain=spec.input_domain,
                            delta_ood_max=spec.delta_ood_max,
                            alpha_bar=spec.alpha_bar + 0.04,
                            tau_wcet_ms=spec.tau_wcet_ms + 8.0,
                            sp_level=spec.sp_level,
                            ch_ind=spec.ch_ind,
                            sys_ind=spec.sys_ind,
                            div_ind=spec.div_ind,
                            beta_ccf_bar=spec.beta_ccf_bar,
                            lambda_hw=spec.lambda_hw,
                            eps_shield_prob=spec.eps_shield_prob,
                            eta_shield_det=spec.eta_shield_det,
                            n_h=spec.n_h,
                            delta=spec.delta,
                            diversity_attrs=spec.diversity_attrs,
                            defeaters=spec.defeaters,
                        )
                        c_loc = (max(0.5, c_loc[0] - 0.05), c_loc[1])
                        env_incl = 0
                    elif step_info.regime == "U3":
                        spec = SemanticSpec(
                            odd_domain=spec.odd_domain,
                            input_domain=spec.input_domain,
                            delta_ood_max=max(0.01, spec.delta_ood_max - 0.002),
                            alpha_bar=min(spec.alpha_bar, alpha_cal),
                            tau_wcet_ms=spec.tau_wcet_ms,
                            sp_level=spec.sp_level,
                            ch_ind=spec.ch_ind,
                            sys_ind=spec.sys_ind,
                            div_ind=spec.div_ind,
                            beta_ccf_bar=spec.beta_ccf_bar,
                            lambda_hw=spec.lambda_hw,
                            eps_shield_prob=spec.eps_shield_prob,
                            eta_shield_det=spec.eta_shield_det,
                            n_h=spec.n_h,
                            delta=spec.delta,
                            diversity_attrs=spec.diversity_attrs,
                            defeaters=spec.defeaters,
                        )
                    elif step_info.regime == "U4":
                        if step_info.step == 18:
                            # Inject training-calibration overlap (NoLeak = 0)
                            evd = EvidenceRecord(
                                record_id=evd.record_id,
                                h_model=evd.h_model,
                                h_train=evd.h_train,
                                h_cal=evd.h_cal,
                                h_code=evd.h_code,
                                h_cfg=evd.h_cfg,
                                n_h=evd.n_h,
                                delta=evd.delta,
                                t_ts=evd.t_ts,
                                t_exp=evd.t_exp,
                                val_id=evd.val_id,
                                sigma_sig="",
                                train_sample_ids=frozenset(range(0, 1050)),
                                cal_sample_ids=frozenset(range(1000, 1500)),
                                t_cal_ts=evd.t_cal_ts,
                                t_model_ts=evd.t_model_ts,
                                exch_audit_pass=True,
                            )
                            evd = EvidenceRecord(
                                **{
                                    **evd.__dict__,
                                    "sigma_sig": sign_record(evd.canonical_payload(), SECRET_KEY),
                                }
                            )
                        elif step_info.step == 19:
                            # Revoked tool (ToolQual = 0)
                            evd = EvidenceRecord(
                                **{
                                    **evd.__dict__,
                                    "val_id": "revoked_tool_v0",
                                }
                            )
                            evd = EvidenceRecord(
                                **{
                                    **evd.__dict__,
                                    "sigma_sig": sign_record(evd.canonical_payload(), SECRET_KEY),
                                }
                            )
                        elif step_info.step == 20:
                            # Expired certificate (t_now > t_exp)
                            evd = EvidenceRecord(
                                **{
                                    **evd.__dict__,
                                    "t_exp": 10.0,
                                }
                            )
                            evd = EvidenceRecord(
                                **{
                                    **evd.__dict__,
                                    "sigma_sig": sign_record(evd.canonical_payload(), SECRET_KEY),
                                }
                            )
                return ComponentContract(spec, evd), c_loc, env_incl, unit_oracle_s

            return _oracle

        def _sys_oracle() -> Tuple[float, float]:
            return (p_sys_eval if st.regime != "U2" else 0.095), sys_oracle_s

        # 1. Full Re-Certification
        dual_full = copy.deepcopy(dual_base)
        v_full = full_recertification(
            dual_full, p_target, t_now, h_dep_map, rev_reg, wl, SECRET_KEY, make_oracle(st), _sys_oracle
        )

        # 2. Single-Graph Ancestor Cone
        dual_single = copy.deepcopy(dual_base)
        v_single = single_graph_ancestor_cone(
            dual_single,
            st.target_node,
            base_contracts,
            base_intervals,
            p_sys_base,
            p_target,
            t_now,
            h_dep_map,
            rev_reg,
            wl,
            SECRET_KEY,
            make_oracle(st),
            _sys_oracle,
        )

        # 3. DualDelta-Cert
        dual_ours = copy.deepcopy(dual_base)
        v_dual = dualdelta_cert(
            dual_ours,
            st.target_node,
            st.delta_v_evd,
            base_contracts,
            base_intervals,
            p_sys_base,
            p_target,
            t_now,
            h_dep_map,
            rev_reg,
            wl,
            SECRET_KEY,
            make_oracle(st),
            _sys_oracle,
        )

        cum_calls["full"] += v_full.oracle_calls
        cum_calls["single"] += v_single.oracle_calls
        cum_calls["dual"] += v_dual.oracle_calls

        cum_time["full"] += v_full.oracle_runtime_s
        cum_time["single"] += v_single.oracle_runtime_s
        cum_time["dual"] += v_dual.oracle_runtime_s

        n_nodes = len(dual_base.g_ac.nodes)
        reuse_ratios["dual"].append(len(v_dual.impact_reuse) / n_nodes)
        reuse_ratios["single"].append(len(v_single.impact_reuse) / n_nodes)
        max_closure_ms = max(max_closure_ms, v_dual.closure_overhead_ms)

        # Audit false reuse against ground-truth invalidated set (excluding target itself, sibling claims)
        single_false = len(v_single.impact_reuse & true_invalidated)
        dual_false = len(v_dual.impact_reuse & true_invalidated)

        false_reuse_counts["single_all"] += single_false
        total_reused["single_all"] += len(v_single.impact_reuse)
        false_reuse_counts["dual_all"] += dual_false
        total_reused["dual_all"] += len(v_dual.impact_reuse)

        if st.regime in {"U3", "U4"}:
            false_reuse_counts["single_u34"] += single_false
            total_reused["single_u34"] += len(v_single.impact_reuse)
            false_reuse_counts["dual_u34"] += dual_false
            total_reused["dual_u34"] += len(v_dual.impact_reuse)

        per_step_logs.append(
            {
                "step": st.step,
                "regime": st.regime,
                "target": st.target_node,
                "delta_v_evd": st.delta_v_evd,
                "full_calls": v_full.oracle_calls,
                "single_calls": v_single.oracle_calls,
                "dual_calls": v_dual.oracle_calls,
                "cum_full_calls": cum_calls["full"],
                "cum_single_calls": cum_calls["single"],
                "cum_dual_calls": cum_calls["dual"],
                "cum_full_time_s": round(cum_time["full"], 3),
                "cum_single_time_s": round(cum_time["single"], 3),
                "cum_dual_time_s": round(cum_time["dual"], 3),
                "dual_reuse_ratio": round(len(v_dual.impact_reuse) / n_nodes, 4),
                "single_false_nodes": single_false,
                "dual_false_nodes": dual_false,
                "dual_status": v_dual.status,
            }
        )

    u1_reuse_pct = 100.0 * sum(r["dual_reuse_ratio"] for r in per_step_logs if r["regime"] == "U1") / 8.0
    avg_dual_reuse_pct = 100.0 * sum(reuse_ratios["dual"]) / len(steps)
    avg_single_reuse_pct = 100.0 * sum(reuse_ratios["single"]) / len(steps)

    return {
        "graph_stats": {
            "v_evd_count": len(builder.build_baseline()[0].g_evd.records),
            "v_ac_count": len(builder.build_baseline()[0].g_ac.nodes),
            "max_closure_overhead_ms": round(max_closure_ms, 4),
        },
        "summary_table2": {
            "full": {
                "avg_reuse_pct": 0.0,
                "total_calls": cum_calls["full"],
                "total_runtime_s": round(cum_time["full"], 2),
                "speedup": 1.0,
                "false_reuse_u34_pct": round(
                    100.0 * false_reuse_counts["dual_u34"] / max(1, total_reused["dual_u34"]), 1
                ),
                "false_reuse_all_pct": round(
                    100.0 * false_reuse_counts["dual_all"] / max(1, total_reused["dual_all"]), 1
                ),
            },
            "single": {
                "avg_reuse_pct": round(avg_single_reuse_pct, 1),
                "total_calls": cum_calls["single"],
                "total_runtime_s": round(cum_time["single"], 2),
                "speedup": round(cum_time["full"] / max(1e-9, cum_time["single"]), 2),
                "false_reuse_u34_pct": round(
                    100.0 * false_reuse_counts["single_u34"] / max(1, total_reused["single_u34"]), 1
                ),
                "false_reuse_all_pct": round(
                    100.0 * false_reuse_counts["single_all"] / max(1, total_reused["single_all"]), 1
                ),
            },
            "dual": {
                "avg_reuse_pct": round(avg_dual_reuse_pct, 1),
                "u1_reuse_pct": round(u1_reuse_pct, 1),
                "total_calls": cum_calls["dual"],
                "total_runtime_s": round(cum_time["dual"], 2),
                "speedup": round(cum_time["full"] / max(1e-9, cum_time["dual"]), 2),
                "false_reuse_u34_pct": round(
                    100.0 * false_reuse_counts["dual_u34"] / max(1, total_reused["dual_u34"]), 1
                ),
                "false_reuse_all_pct": round(
                    100.0 * false_reuse_counts["dual_all"] / max(1, total_reused["dual_all"]), 1
                ),
            },
        },
        "per_step": per_step_logs,
    }
