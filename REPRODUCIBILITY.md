# Reproducibility Guide (ACM / IEEE Artifact Evaluation)

This document details how to verify all four ACM/IEEE artifact badges (**Available**, **Functional**, **Reusable**, **Results Reproduced**) for *DualDelta-Cert*.

## 1. Environment Requirements
- **OS**: Linux / macOS (tested on Ubuntu 22.04 Colab L4 GPU runtime and macOS)
- **Python**: `>= 3.10`
- **Hardware**: NVIDIA L4 GPU (optional; automatically falls back to CPU if CUDA is unavailable)
- **Random Seed**: Fixed global seed `42` (`configs/benchmark.yaml`)

## 2. Automated Verification
Run `make test` to execute all unit, property, and integration tests covering:
- `ValidEvidence` 5-predicate conjunction (`NoLeak`, `ExchAudit`, `ArtifactBind`, `ToolQual`, `AuthFresh`) and `CompleteBind`
- 17-tuple `SemanticSpec` quotient partial order (`Proposition 1`)
- `AND`/`OR`/`COND` logical validity (`Lemma 1`) and exact water-filling `PART` / `DIV` / `CONT` / `CUM` interval propagation (`Theorem 1`)
- Dual-graph dependency closure, zero false reuse, and 3-tier partition (`Theorem 2`, `Algorithm 1`)
- 7-state total deterministic switching automaton invariants (`Theorem 3`)

## 3. Full Benchmark Reproduction
Run `bash run_all.sh` (or `python3 -m experiments.run_all --config configs/benchmark.yaml --output-dir results`).
This executes:
1. **Experiment 1** (`exp1_dual_graph_closure.py`): 20-step update evolution (U1–U4) on the PyTorch perception + IMDP reachability stack, comparing Full Re-Certification, Single-Graph ($G_{\mathrm{AC}}$ only), and `DualDelta-Cert`.
2. **Experiment 2** (`exp2_interval_conf.py`): $N_{\mathrm{rep}} = 2{,}000$ Monte Carlo trials sweeping $\Delta w \in [0.00, 0.20]$ under independent and positively correlated child failures.
3. **Experiment 3** (`exp3_shadow_switching.py`): Dual-partition shadow staging (`ota_stage`), in-place upgrade (`ota_inplace`), and fault-injection latency measurement (`deg_breach`, `wd_trip`, `evd_fail`).

All numerical tables and PGFPlots `.dat` files are saved under `results/`.
