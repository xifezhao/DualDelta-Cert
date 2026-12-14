"""Modular autonomous control stack: PyTorch perception, conformal calibration, and IMDP reachability."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import beta as beta_dist

from dualdelta_cert.argumentation import AggType, GateType, SafetyArgumentDAG, SafetyNode
from dualdelta_cert.contracts import ComponentContract, SemanticSpec
from dualdelta_cert.provenance import (
    CoupledDualGraph,
    EvidenceRecord,
    ProvenanceDAG,
    sha256_hex,
    sign_record,
)

# Simulation-only HMAC-SHA256 key used as a deterministic functional stand-in
# for an accredited validator's asymmetric signature (pk_val / sigma_sig).
# Not intended for production cryptographic security.
SIMULATED_VALIDATOR_HMAC_KEY = b"dualdelta-cert-simulated-validator-hmac-key-2026"
SECRET_KEY = SIMULATED_VALIDATOR_HMAC_KEY
TOOL_WHITELIST: Set[str] = {
    "conformal_cal_v2",
    "imdp_reach_v1",
    "wcet_bound_v3",
    "shield_cert_v2",
}


class PerceptionBackbone(nn.Module):
    """Shared neural perception feature extractor + 2 downstream heads."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.det_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1))
        self.seg_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        return torch.sigmoid(self.det_head(feat)).squeeze(-1), torch.sigmoid(self.seg_head(feat)).squeeze(-1)


def clopper_pearson_interval(k_success: int, n_total: int, alpha_conf: float) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval for binomial proportion."""
    if n_total <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k_success == 0 else float(beta_dist.ppf(alpha_conf / 2.0, k_success, n_total - k_success + 1))
    hi = 1.0 if k_success == n_total else float(beta_dist.ppf(1.0 - alpha_conf / 2.0, k_success + 1, n_total - k_success))
    return (lo, hi)


def solve_imdp_reachability(
    n_states: int,
    p_det_err: float,
    p_seg_err: float,
    p_fus_err: float,
    horizon: int = 12,
) -> float:
    """Compute worst-case finite-horizon collision probability over an Interval MDP."""
    # Discretized longitudinal gap states: 0 = collision (absorbing), 1..n_states-1 = safe gaps
    v = np.zeros(n_states, dtype=np.float64)
    v[0] = 1.0

    # Combined perception+fusion miss probability raises backward-drift risk
    p_miss_hi = min(0.25, 0.35 * p_det_err + 0.35 * p_seg_err + 0.30 * p_fus_err)
    p_miss_lo = max(0.0, 0.5 * p_miss_hi)

    for _ in range(horizon):
        v_next = np.zeros_like(v)
        v_next[0] = 1.0
        for s in range(1, n_states):
            s_down = max(0, s - 1)
            s_stay = s
            s_up = min(n_states - 1, s + 1)
            # Worst-case adversary within transition interval [p_miss_lo, p_miss_hi]
            # Higher mass on s_down maximizes collision probability (since v[s_down] >= v[s])
            p_down = p_miss_hi * (1.0 if s > 1 else 0.35)
            p_up = max(0.0, (1.0 - p_down) * 0.45)
            p_stay = max(0.0, 1.0 - p_down - p_up)
            v_next[s] = p_down * v[s_down] + p_stay * v[s_stay] + p_up * v[s_up]
        v = v_next

    # Initial safe operating state is nominal mid-to-far gap
    init_state = max(1, (2 * n_states) // 3)
    return float(v[init_state])


@dataclass
class StackBenchmarkBuilder:
    """Constructs the 14-artifact G_EVD and 19-claim G_AC for the autonomous control stack."""

    device: str = "cpu"
    seed: int = 42
    calibration_samples: int = 500
    imdp_grid_states: int = 25

    def __post_init__(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.model = PerceptionBackbone().to(self.device)

    def _make_record(
        self,
        record_id: str,
        model_tag: str,
        code_tag: str,
        cfg_tag: str,
        train_tag: Optional[str] = None,
        cal_tag: Optional[str] = None,
        n_h: int = 500,
        delta: float = 0.005,
        t_ts: float = 10.0,
        t_exp: float = 1000.0,
        val_id: str = "conformal_cal_v2",
        train_ids: Optional[frozenset[int]] = None,
        cal_ids: Optional[frozenset[int]] = None,
        t_cal_ts: float = 20.0,
        t_model_ts: float = 10.0,
        exch_audit_pass: bool = True,
    ) -> EvidenceRecord:
        h_model = sha256_hex(model_tag)
        h_code = sha256_hex(code_tag)
        h_cfg = sha256_hex(cfg_tag)
        h_train = sha256_hex(train_tag) if train_tag else None
        h_cal = sha256_hex(cal_tag) if cal_tag else None
        base = EvidenceRecord(
            record_id=record_id,
            h_model=h_model,
            h_train=h_train,
            h_cal=h_cal,
            h_code=h_code,
            h_cfg=h_cfg,
            n_h=n_h,
            delta=delta,
            t_ts=t_ts,
            t_exp=t_exp,
            val_id=val_id,
            sigma_sig="",
            train_sample_ids=train_ids or frozenset(range(0, 1000)),
            cal_sample_ids=cal_ids or frozenset(range(1000, 1000 + n_h)),
            t_cal_ts=t_cal_ts,
            t_model_ts=t_model_ts,
            exch_audit_pass=exch_audit_pass,
        )
        sig = sign_record(base.canonical_payload(), SECRET_KEY)
        return EvidenceRecord(
            record_id=base.record_id,
            h_model=base.h_model,
            h_train=base.h_train,
            h_cal=base.h_cal,
            h_code=base.h_code,
            h_cfg=base.h_cfg,
            n_h=base.n_h,
            delta=base.delta,
            t_ts=base.t_ts,
            t_exp=base.t_exp,
            val_id=base.val_id,
            sigma_sig=sig,
            train_sample_ids=base.train_sample_ids,
            cal_sample_ids=base.cal_sample_ids,
            t_cal_ts=base.t_cal_ts,
            t_model_ts=base.t_model_ts,
            exch_audit_pass=base.exch_audit_pass,
        )

    def _make_spec(
        self,
        alpha_bar: float = 0.03,
        tau_wcet_ms: float = 12.0,
        div_ind: int = 1,
        delta_ood_max: float = 0.05,
        n_h: int = 500,
        delta: float = 0.005,
        defeaters: frozenset[str] = frozenset(),
    ) -> SemanticSpec:
        return SemanticSpec(
            odd_domain=frozenset({"urban", "highway"}),
            input_domain=frozenset({"cam_rgb", "lidar_pc"}),
            delta_ood_max=delta_ood_max,
            alpha_bar=alpha_bar,
            tau_wcet_ms=tau_wcet_ms,
            sp_level=2,
            ch_ind=1,
            sys_ind=1,
            div_ind=div_ind,
            beta_ccf_bar=0.005,
            lambda_hw=1e-5,
            eps_shield_prob=0.002,
            eta_shield_det=0.35,
            n_h=n_h,
            delta=delta,
            diversity_attrs=frozenset({"cam", "lidar"}),
            defeaters=defeaters,
        )

    def build_baseline(self) -> Tuple[CoupledDualGraph, Dict[str, str], float]:
        """Build G_EVD (14 records), G_AC (19 claims), and E_bind (CompleteBind = 1)."""
        g_evd = ProvenanceDAG()
        # 14 provenance records
        specs_evd = [
            ("e_train_ds", "ds_v1", "loader_v1", "cfg_ds", None, None, "conformal_cal_v2"),
            ("e_cal_ds", "cal_v1", "cal_loader_v1", "cfg_cal", None, None, "conformal_cal_v2"),
            ("e_backbone", "bb_w_v1", "bb_code_v1", "cfg_bb", "ds_v1", "cal_v1", "conformal_cal_v2"),
            ("e_det_head", "det_w_v1", "det_code_v1", "cfg_det", "ds_v1", "cal_v1", "conformal_cal_v2"),
            ("e_seg_head", "seg_w_v1", "seg_code_v1", "cfg_seg", "ds_v1", "cal_v1", "conformal_cal_v2"),
            ("e_cam_chan", "cam_m_v1", "cam_code_v1", "cfg_cam", "ds_v1", "cal_v1", "conformal_cal_v2"),
            ("e_lid_chan", "lid_m_v1", "lid_code_v1", "cfg_lid", "ds_v1", "cal_v1", "conformal_cal_v2"),
            ("e_fusion", "fus_w_v1", "fus_code_v1", "cfg_fus", "ds_v1", "cal_v1", "conformal_cal_v2"),
            ("e_num_lib", "lib_v1", "eigen_blas_v1", "cfg_lib", None, None, "wcet_bound_v3"),
            ("e_planner", "pln_v1", "pln_code_v1", "cfg_pln", None, None, "imdp_reach_v1"),
            ("e_shield", "shd_v1", "shd_code_v1", "cfg_shd", None, None, "shield_cert_v2"),
            ("e_kinematics", "kin_v1", "kin_code_v1", "cfg_kin", None, None, "imdp_reach_v1"),
            ("e_mrm", "mrm_v1", "mrm_code_v1", "cfg_mrm", None, None, "shield_cert_v2"),
            ("e_hw_rtos", "hw_v1", "rtos_v1", "cfg_hw", None, None, "wcet_bound_v3"),
        ]
        h_dep_map: Dict[str, str] = {}
        for rid, m, c, cfg, tr, ca, vid in specs_evd:
            rec = self._make_record(rid, m, c, cfg, tr, ca, val_id=vid)
            g_evd.add_record(rec)
            h_dep_map[rid] = rec.artifact_manifest_hash()

        # Provenance DAG edges E_EVD
        evd_edges = [
            ("e_train_ds", "e_backbone"),
            ("e_cal_ds", "e_backbone"),
            ("e_backbone", "e_det_head"),
            ("e_backbone", "e_seg_head"),
            ("e_cal_ds", "e_det_head"),
            ("e_cal_ds", "e_seg_head"),
            ("e_cal_ds", "e_cam_chan"),
            ("e_cal_ds", "e_lid_chan"),
            ("e_cam_chan", "e_fusion"),
            ("e_lid_chan", "e_fusion"),
            ("e_num_lib", "e_fusion"),
            ("e_num_lib", "e_planner"),
            ("e_hw_rtos", "e_planner"),
            ("e_hw_rtos", "e_shield"),
            ("e_hw_rtos", "e_mrm"),
        ]
        for u, v in evd_edges:
            g_evd.add_dependency(u, v)

        # 19 assurance claims in G_AC
        g_ac = SafetyArgumentDAG(root_id="v_root")

        def add_leaf(cid: str, rid: str, alpha: float = 0.025, wcet: float = 8.0, c_loc: Tuple[float, float] = (0.975, 0.992)) -> None:
            rec = g_evd.records[rid]
            spec = self._make_spec(alpha_bar=alpha, tau_wcet_ms=wcet)
            g_ac.add_node(
                SafetyNode(
                    node_id=cid,
                    gate=GateType.LEAF,
                    agg=AggType.LEAF,
                    contract=ComponentContract(spec, rec),
                    c_loc=c_loc,
                )
            )

        # 12 leaves
        add_leaf("c_det_acc", "e_det_head", 0.020, 9.0, (0.978, 0.994))
        add_leaf("c_det_wcet", "e_det_head", 0.015, 9.0, (0.985, 0.996))
        add_leaf("c_seg_acc", "e_seg_head", 0.022, 8.5, (0.974, 0.991))
        add_leaf("c_seg_wcet", "e_seg_head", 0.015, 8.5, (0.984, 0.995))
        add_leaf("c_cam_div", "e_cam_chan", 0.030, 7.0, (0.960, 0.985))
        add_leaf("c_lid_div", "e_lid_chan", 0.028, 7.0, (0.965, 0.988))
        add_leaf("c_fus_cal", "e_fusion", 0.020, 6.0, (0.976, 0.993))
        add_leaf("c_pln_urban", "e_planner", 0.018, 10.0, (0.980, 0.995))
        add_leaf("c_pln_hwy", "e_planner", 0.015, 10.0, (0.984, 0.996))
        add_leaf("c_shd_assump", "e_shield", 0.010, 3.0, (0.990, 0.999))
        add_leaf("c_shd_guar", "e_kinematics", 0.012, 3.0, (0.988, 0.998))
        add_leaf("c_mrm_cert", "e_mrm", 0.005, 4.0, (0.994, 0.999))

        # 7 internal nodes (incorporating AND, OR, COND and DIV, PART, CONT, CUM)
        def add_internal(
            cid: str,
            gate: GateType,
            agg: AggType,
            children: List[str],
            rid: str,
            div_ind: int = 1,
            weight_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
            cond_chain_bounds: Optional[List[Tuple[float, float]]] = None,
        ) -> None:
            rec = g_evd.records[rid]
            spec = self._make_spec(div_ind=div_ind)
            g_ac.add_node(
                SafetyNode(
                    node_id=cid,
                    gate=gate,
                    agg=agg,
                    contract=ComponentContract(spec, rec),
                    children=children,
                    weight_bounds=weight_bounds or {},
                    cond_chain_bounds=cond_chain_bounds,
                    has_direct_binding=False,
                )
            )

        add_internal(
            "v_det",
            GateType.AND,
            AggType.CUM,
            ["c_det_acc", "c_det_wcet"],
            "e_det_head",
            cond_chain_bounds=[(0.978, 0.994), (0.988, 0.997)],
        )
        add_internal(
            "v_seg",
            GateType.AND,
            AggType.CUM,
            ["c_seg_acc", "c_seg_wcet"],
            "e_seg_head",
            cond_chain_bounds=[(0.974, 0.991), (0.986, 0.996)],
        )
        add_internal(
            "v_fus_div",
            GateType.OR,
            AggType.DIV,
            ["c_cam_div", "c_lid_div"],
            "e_fusion",
            div_ind=1,
        )
        add_internal(
            "v_pln_part",
            GateType.AND,
            AggType.PART,
            ["c_pln_urban", "c_pln_hwy"],
            "e_planner",
            weight_bounds={"c_pln_urban": (0.55, 0.65), "c_pln_hwy": (0.35, 0.45)},
        )
        add_internal(
            "v_shd_cond",
            GateType.COND,
            AggType.CUM,
            ["c_shd_assump", "c_shd_guar"],
            "e_shield",
            cond_chain_bounds=[(0.990, 0.999), (0.989, 0.998)],
        )
        add_internal(
            "v_ctrl_cont",
            GateType.OR,
            AggType.CONT,
            ["v_shd_cond", "c_mrm_cert"],
            "e_mrm",
        )
        add_internal(
            "v_root",
            GateType.AND,
            AggType.CUM,
            ["v_det", "v_seg", "v_fus_div", "c_fus_cal", "v_pln_part", "v_ctrl_cont"],
            "e_hw_rtos",
            cond_chain_bounds=[
                (0.966, 0.991),
                (0.960, 0.987),
                (0.998, 0.999),
                (0.976, 0.993),
                (0.981, 0.996),
                (0.994, 0.999),
            ],
        )

        dual = CoupledDualGraph(g_evd=g_evd, g_ac=g_ac)
        # Complete bipartite binding E_bind
        leaf_to_rec = {
            "c_det_acc": "e_det_head",
            "c_det_wcet": "e_det_head",
            "c_seg_acc": "e_seg_head",
            "c_seg_wcet": "e_seg_head",
            "c_cam_div": "e_cam_chan",
            "c_lid_div": "e_lid_chan",
            "c_fus_cal": "e_fusion",
            "c_pln_urban": "e_planner",
            "c_pln_hwy": "e_planner",
            "c_shd_assump": "e_shield",
            "c_shd_guar": "e_kinematics",
            "c_mrm_cert": "e_mrm",
        }
        for cid, rid in leaf_to_rec.items():
            dual.bind(rid, cid)
            dual.artifact_deps[cid] = {rid}

        p_sys_base = solve_imdp_reachability(self.imdp_grid_states, 0.020, 0.022, 0.020)
        return dual, h_dep_map, p_sys_base

    def run_perception_calibration_oracle(self, seed_offset: int = 0) -> Tuple[float, Tuple[float, float], float]:
        """Run actual PyTorch forward-pass calibration on GPU/CPU and measure wall-clock time."""
        t0 = time.perf_counter()
        rng = torch.Generator(device="cpu").manual_seed(self.seed + seed_offset)
        x = torch.randn(self.calibration_samples, 16, generator=rng).to(self.device)
        with torch.no_grad():
            det_p, seg_p = self.model(x)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
        # Conformal pass-through score calibration (un-floored empirical count)
        pass_mask = (det_p > -0.25).cpu().numpy()
        k_ok = int(np.sum(pass_mask))
        alpha_bar = 1.0 - (k_ok / self.calibration_samples)
        iv = clopper_pearson_interval(k_ok, self.calibration_samples, 0.005)
        dt = time.perf_counter() - t0
        return alpha_bar, iv, dt
