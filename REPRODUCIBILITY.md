# Reproducibility Guide

This document describes how to verify the functionality and reproduce the benchmark results for *DualDelta-Cert*.

## 1. Environment Requirements
- **OS**: Linux / macOS (tested on macOS CPU and Ubuntu Linux CUDA)
- **Python**: `>= 3.10` (`Dockerfile` uses `python:3.11-slim` with `requirements.lock`)
- **Hardware**: NVIDIA GPU optional (automatically falls back to CPU if CUDA is unavailable). Note that absolute wall-clock milliseconds depend on host CPU/GPU hardware, whereas discrete call counts, reuse ratios, false-reuse counts, and Monte Carlo interval bounds are deterministic under seed `42` (`configs/benchmark.yaml`).
- **Random Seed**: Fixed global seed `42` (`configs/benchmark.yaml`)

## 2. Automated Verification
Run `make test` to execute all unit and end-to-end integration tests (`pytest -v tests/`) covering:
- `ValidEvidence` 5-predicate conjunction (`NoLeak`, `ExchAudit`, `ArtifactBind`, `ToolQual`, `AuthFresh`) and `CompleteBind` (using `SIMULATED_VALIDATOR_HMAC_KEY` as a test-only stand-in for asymmetric `pk_val` signatures)
- 17-tuple `SemanticSpec` quotient partial order (`Proposition 1`)
- `AND`/`OR`/`COND` logical validity (`Lemma 1`) and exact water-filling `PART` / `DIV` / `CONT` / `CUM` interval propagation (`Theorem 1`)
- Dual-graph dependency closure, false-reuse audit, and 3-tier partition (`Theorem 2`, `Algorithm 1`)
- 7-state total deterministic switching automaton invariants (`Theorem 3`)

Run `make lint` to verify syntax and bytecode compilation across `src/`, `experiments/`, and `tests/`.

## 3. Full Benchmark Reproduction
Run `bash run_all.sh` (or `python3 -m experiments.run_all --config configs/benchmark.yaml --output-dir results`).
This executes:
1. **Experiment 1** (`exp1_dual_graph_closure.py`): 20-step update evolution (U1–U4) on the PyTorch perception + IMDP reachability stack, comparing Full Re-Certification, Single-Graph ($G_{\mathrm{AC}}$ only), and `DualDelta-Cert` with direct unscaled wall-clock timing and dynamic false-reuse auditing.
2. **Experiment 2** (`exp2_interval_conf.py`): $N_{\mathrm{rep}} = 2{,}000$ Monte Carlo trials sweeping $\Delta w \in [0.00, 0.20]$ under independent and positively correlated child failures.
3. **Experiment 3** (`exp3_shadow_switching.py`): Dual-partition shadow staging (`ota_stage`), in-place upgrade (`ota_inplace`), and fault-injection latency measurement (`deg_breach`, `wd_trip`, `evd_fail`) using direct unscaled wall-clock measurements.

All summary JSON (`summary_report.json`), CSV tables (`exp1_workload.csv`, `exp2_intervals.csv`, `exp3_switching.csv`), and PGFPlots `.dat` files (`exp1_workload.dat`, `exp2_intervals.dat`) are saved under `results/` along with the exact runtime `environment` metadata.
