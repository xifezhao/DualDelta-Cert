"""End-to-end smoke test of the full experimental runner."""

from pathlib import Path
import yaml

from experiments.exp1_dual_graph_closure import run_experiment_1
from experiments.exp2_interval_conf import run_experiment_2
from experiments.exp3_shadow_switching import run_experiment_3


def test_smoke_all_experiments() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "benchmark.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # Fast smoke scale
    cfg_fast = {**cfg, "exp2": {**cfg["exp2"], "n_rep": 50}, "exp3": {"n_cycles_per_scenario": 20}}
    e1 = run_experiment_1(cfg_fast, device="cpu")
    e2 = run_experiment_2(cfg_fast, device="cpu")
    e3 = run_experiment_3(cfg_fast, device="cpu")

    assert e1["summary_table2"]["dual"]["false_reuse_all_pct"] == 0.0
    assert e2["at_delta_w_005"]["ind_cp95_lo"] >= 0.85
    assert e3["max_takeover_tot_ms"] <= cfg["stack"]["hazard_post_alarm_ms"]
