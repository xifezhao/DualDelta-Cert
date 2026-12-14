"""Master experiment runner exporting JSON summary and PGFPlots .dat tables."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from experiments.exp1_dual_graph_closure import run_experiment_1
from experiments.exp2_interval_conf import run_experiment_2
from experiments.exp3_shadow_switching import run_experiment_3


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def write_dat_files(out_dir: Path, exp1: Dict[str, Any], exp2: Dict[str, Any]) -> None:
    """Export PGFPlots-compatible .dat tables for Fig. 2 and Fig. 3."""
    with open(out_dir / "exp1_workload.dat", "w") as f:
        f.write("step cum_full_calls cum_single_calls cum_dual_calls cum_full_time cum_single_time cum_dual_time\n")
        for row in exp1["per_step"]:
            f.write(
                f"{row['step']} {row['cum_full_calls']} {row['cum_single_calls']} {row['cum_dual_calls']} "
                f"{row['cum_full_time_s']} {row['cum_single_time_s']} {row['cum_dual_time_s']}\n"
            )

    with open(out_dir / "exp2_intervals.dat", "w") as f:
        f.write("delta_w free_lo free_hi ind_lo ind_hi true_corr naive_point\n")
        for row in exp2["sweep"]:
            f.write(
                f"{row['delta_w']:.2f} {row['free_lo']:.4f} {row['free_hi']:.4f} "
                f"{row['ind_lo']:.4f} {row['ind_hi']:.4f} {row['true_root_corr']:.4f} {row['naive_point']:.4f}\n"
            )


def write_csv_files(
    out_dir: Path, exp1: Dict[str, Any], exp2: Dict[str, Any], exp3: Dict[str, Any]
) -> None:
    """Export tabular CSV summaries for Exp 1, Exp 2, and Exp 3."""
    with open(out_dir / "exp1_workload.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exp1["per_step"][0].keys()))
        writer.writeheader()
        writer.writerows(exp1["per_step"])

    with open(out_dir / "exp2_intervals.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exp2["sweep"][0].keys()))
        writer.writeheader()
        writer.writerows(exp2["sweep"])

    with open(out_dir / "exp3_switching.csv", "w", newline="") as f:
        exp3_fields = list(dict.fromkeys(k for row in exp3["scenarios"] for k in row.keys()))
        writer = csv.DictWriter(f, fieldnames=exp3_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(exp3["scenarios"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all DualDelta-Cert experiments.")
    parser.add_argument("--config", type=str, default="configs/benchmark.yaml")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(str(cfg.get("device", "auto")))
    hw_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor() or "CPU"
    print(f"[DualDelta-Cert] Running on device={device} ({hw_name})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp1 = run_experiment_1(cfg, device=device)
    exp2 = run_experiment_2(cfg, device=device)
    exp3 = run_experiment_3(cfg, device=device)

    summary = {
        "environment": {
            "device": device,
            "hardware_name": hw_name,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        },
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
    }

    with open(out_dir / "summary_report.json", "w") as f:
        json.dump(summary, f, indent=2)

    write_dat_files(out_dir, exp1, exp2)
    write_csv_files(out_dir, exp1, exp2, exp3)
    print(f"[DualDelta-Cert] Saved summary_report.json, .csv, and .dat tables to {out_dir}")


if __name__ == "__main__":
    main()
