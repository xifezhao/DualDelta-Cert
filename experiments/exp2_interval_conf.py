"""Experiment 2: Interval Confidence Propagation Under Uncertain Weights (Section 6.3)."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List

import numpy as np

from dualdelta_cert.argumentation import evaluate_logical_validity, propagate_intervals
from dualdelta_cert.control_stack import (
    SECRET_KEY,
    TOOL_WHITELIST,
    StackBenchmarkBuilder,
    clopper_pearson_interval,
)


def run_experiment_2(cfg: Dict[str, Any], device: str = "cpu") -> Dict[str, Any]:
    """Run N_rep=2000 Monte Carlo trials sweeping delta_w in [0.00, 0.20]."""
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    n_rep = int(cfg["exp2"]["n_rep"])
    delta_ac = float(cfg["stack"]["delta_ac"])
    delta_w_list: List[float] = [float(x) for x in cfg["exp2"]["delta_w_values"]]
    rho = float(cfg["exp2"]["correlation_rho"])

    builder = StackBenchmarkBuilder(device=device, seed=seed)
    dual_base, h_dep_map, _ = builder.build_baseline()
    valid_base = evaluate_logical_validity(dual_base.g_ac, 50.0, h_dep_map, set(), TOOL_WHITELIST, SECRET_KEY)

    # True subsystem probabilities for simulation ground truth (high-contrast PART scenarios)
    p_det_true = 0.978
    p_seg_true = 0.975
    p_cam_true = 0.960
    p_lid_true = 0.965
    p_fus_cal_true = 0.980
    p_pln_urban_true = 0.880  # Complex urban / adverse-weather scenario
    p_pln_hwy_true = 0.990    # Clear highway scenario
    p_ctrl_true = 0.992

    # True joint probability under independent vs correlated failure regimes
    p_fus_ind_true = 1.0 - (1.0 - p_cam_true) * (1.0 - p_lid_true)
    # Positively correlated failure probability between camera & lidar:
    p_both_fail = rho * min(1.0 - p_cam_true, 1.0 - p_lid_true) + (1.0 - rho) * (1.0 - p_cam_true) * (1.0 - p_lid_true)
    p_fus_corr_true = 1.0 - p_both_fail

    w_nominal = 0.45
    w_true_shifted = 0.45 + 0.05  # Perturbed true urban weight inside polytope
    p_pln_true = w_true_shifted * p_pln_urban_true + (1.0 - w_true_shifted) * p_pln_hwy_true

    # True root reliability under correlated failures (used for optimism-bias comparison)
    true_root_corr = p_det_true * p_seg_true * p_fus_corr_true * p_fus_cal_true * p_pln_true * p_ctrl_true
    true_root_ind = p_det_true * p_seg_true * p_fus_ind_true * p_fus_cal_true * p_pln_true * p_ctrl_true

    # Nominal leaf sample count per trial
    n_cal = 500
    alpha_leaf = delta_ac / 12.0  # Union-bound Bonferroni allocation over 12 leaves

    sweep_results: List[Dict[str, Any]] = []
    max_wf_ms = 0.0

    # Pre-sample N_rep trials of leaf empirical estimates
    det_k = rng.binomial(n_cal, p_det_true, size=n_rep)
    seg_k = rng.binomial(n_cal, p_seg_true, size=n_rep)
    cam_k = rng.binomial(n_cal, p_cam_true, size=n_rep)
    lid_k = rng.binomial(n_cal, p_lid_true, size=n_rep)
    fus_k = rng.binomial(n_cal, p_fus_cal_true, size=n_rep)
    plnu_k = rng.binomial(n_cal, p_pln_urban_true, size=n_rep)
    plnh_k = rng.binomial(n_cal, p_pln_hwy_true, size=n_rep)
    ctrl_k = rng.binomial(n_cal, p_ctrl_true, size=n_rep)

    # Naive point-estimate propagation across N_rep trials (unverified independence + nominal weights)
    naive_vals = (
        (det_k / n_cal)
        * (seg_k / n_cal)
        * (1.0 - (1.0 - cam_k / n_cal) * (1.0 - lid_k / n_cal))
        * (fus_k / n_cal)
        * (w_nominal * (plnu_k / n_cal) + (1.0 - w_nominal) * (plnh_k / n_cal))
        * (ctrl_k / n_cal)
    )
    # Under correlated failures + weight shift, naive point-estimate overestimates true_root_corr
    naive_mean = float(np.mean(naive_vals))
    naive_optimism_pp = max(0.0, (naive_mean - true_root_corr) * 100.0)
    naive_fail_bound_pct = 100.0 * float(np.mean(naive_vals > true_root_corr))

    # Precompute leaf Clopper-Pearson intervals across N_rep trials
    leaf_iv_samples = []
    for i in range(n_rep):
        leaf_iv_samples.append(
            {
                "det": clopper_pearson_interval(int(det_k[i]), n_cal, alpha_leaf),
                "seg": clopper_pearson_interval(int(seg_k[i]), n_cal, alpha_leaf),
                "cam": clopper_pearson_interval(int(cam_k[i]), n_cal, alpha_leaf),
                "lid": clopper_pearson_interval(int(lid_k[i]), n_cal, alpha_leaf),
                "fus": clopper_pearson_interval(int(fus_k[i]), n_cal, alpha_leaf),
                "plnu": clopper_pearson_interval(int(plnu_k[i]), n_cal, alpha_leaf),
                "plnh": clopper_pearson_interval(int(plnh_k[i]), n_cal, alpha_leaf),
                "ctrl": clopper_pearson_interval(int(ctrl_k[i]), n_cal, alpha_leaf),
            }
        )

    for dw in delta_w_list:
        w_u_lo = max(0.0, w_nominal - dw)
        w_u_hi = min(1.0, w_nominal + dw)
        w_h_lo = max(0.0, (1.0 - w_nominal) - dw)
        w_h_hi = min(1.0, (1.0 - w_nominal) + dw)

        ind_lo_arr = np.zeros(n_rep)
        ind_hi_arr = np.zeros(n_rep)
        free_lo_arr = np.zeros(n_rep)
        free_hi_arr = np.zeros(n_rep)

        ind_contain_cnt = 0
        free_contain_cnt = 0

        for i in range(n_rep):
            ivs = leaf_iv_samples[i]
            dag = copy.deepcopy(dual_base.g_ac)
            dag.nodes["c_det_acc"].c_loc = ivs["det"]
            dag.nodes["c_seg_acc"].c_loc = ivs["seg"]
            dag.nodes["c_cam_div"].c_loc = ivs["cam"]
            dag.nodes["c_lid_div"].c_loc = ivs["lid"]
            dag.nodes["c_fus_cal"].c_loc = ivs["fus"]
            dag.nodes["c_pln_urban"].c_loc = ivs["plnu"]
            dag.nodes["c_pln_hwy"].c_loc = ivs["plnh"]
            dag.nodes["c_shd_assump"].c_loc = ivs["ctrl"]
            dag.nodes["v_pln_part"].weight_bounds = {
                "c_pln_urban": (w_u_lo, w_u_hi),
                "c_pln_hwy": (w_h_lo, w_h_hi),
            }
            # Update conditional chain bounds consistently with leaf intervals
            dag.nodes["v_det"].cond_chain_bounds = [ivs["det"], (0.992, 0.999)]
            dag.nodes["v_seg"].cond_chain_bounds = [ivs["seg"], (0.992, 0.999)]

            t_wf0 = time.perf_counter()
            res_ind = propagate_intervals(dag, valid_base, force_assumption_free=False)
            max_wf_ms = max(max_wf_ms, (time.perf_counter() - t_wf0) * 1e3)
            res_free = propagate_intervals(dag, valid_base, force_assumption_free=True)

            # Update v_root conditional chain bounds dynamically from intermediate intervals
            v_det_iv = res_ind.intervals["v_det"] or (0.0, 1.0)
            v_seg_iv = res_ind.intervals["v_seg"] or (0.0, 1.0)
            v_fus_div_iv = res_ind.intervals["v_fus_div"] or (0.0, 1.0)
            v_pln_iv = res_ind.intervals["v_pln_part"] or (0.0, 1.0)
            dag.nodes["v_root"].cond_chain_bounds = [
                v_det_iv,
                v_seg_iv,
                v_fus_div_iv,
                ivs["fus"],
                v_pln_iv,
                ivs["ctrl"],
            ]
            res_ind = propagate_intervals(dag, valid_base, force_assumption_free=False)
            res_free = propagate_intervals(dag, valid_base, force_assumption_free=True)

            ilo, ihi = res_ind.root_interval or (0.0, 1.0)
            flo, fhi = res_free.root_interval or (0.0, 1.0)

            ind_lo_arr[i] = ilo
            ind_hi_arr[i] = ihi
            free_lo_arr[i] = flo
            free_hi_arr[i] = fhi

            if ilo <= true_root_ind <= ihi:
                ind_contain_cnt += 1
            if flo <= true_root_corr <= fhi:
                free_contain_cnt += 1

        cp_ind_lo, _ = clopper_pearson_interval(ind_contain_cnt, n_rep, 0.05)
        cp_free_lo, _ = clopper_pearson_interval(free_contain_cnt, n_rep, 0.05)

        sweep_results.append(
            {
                "delta_w": round(dw, 2),
                "free_lo": round(float(np.mean(free_lo_arr)), 4),
                "free_hi": round(float(np.mean(free_hi_arr)), 4),
                "free_width": round(float(np.mean(free_hi_arr - free_lo_arr)), 4),
                "ind_lo": round(float(np.mean(ind_lo_arr)), 4),
                "ind_hi": round(float(np.mean(ind_hi_arr)), 4),
                "ind_width": round(float(np.mean(ind_hi_arr - ind_lo_arr)), 4),
                "true_root_corr": round(true_root_corr, 4),
                "true_root_ind": round(true_root_ind, 4),
                "naive_point": round(naive_mean, 4),
                "ind_cp95_lo": round(cp_ind_lo, 4),
                "free_cp95_lo": round(cp_free_lo, 4),
            }
        )

    at_005 = next(r for r in sweep_results if abs(r["delta_w"] - 0.05) < 1e-6)
    return {
        "delta_ac": delta_ac,
        "n_rep": n_rep,
        "true_root_corr": round(true_root_corr, 4),
        "true_root_ind": round(true_root_ind, 4),
        "naive_mean": round(naive_mean, 4),
        "naive_optimism_pp": round(naive_optimism_pp, 2),
        "naive_fail_bound_pct": round(naive_fail_bound_pct, 1),
        "at_delta_w_005": at_005,
        "max_water_filling_ms": round(max_wf_ms, 4),
        "sweep": sweep_results,
    }
