# DualDelta-Cert Artifact Repository

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Repository](https://img.shields.io/badge/GitHub-xifezhao%2FDualDelta--Cert-black)](https://github.com/xifezhao/DualDelta-Cert)

Companion reproducible research artifact for the manuscript *(preprint / under review)*:
> **Incremental Safety Re-Certification of Learning-Enabled Control Systems via Dual-Graph Dependency Closure**  
> Haiying Dong, Xiaofei Zhao (2026)

*(Note: This repository is a self-contained reproducibility artifact prepared for peer review; it has not yet undergone external ACM/IEEE Artifact Evaluation badging.)*

## Repository Structure

```text
DualDelta-Cert/
├── LICENSE                         # MIT License
├── CITATION.cff                    # Machine-readable CFF 1.2.0 citation metadata
├── README.md                       # Overview, architecture, academic statements, and quickstart
├── REPRODUCIBILITY.md              # Step-by-step reproduction and verification guide
├── Dockerfile                      # Containerized Python 3.11 environment
├── Makefile                        # One-command install, test, lint, and reproduction
├── pyproject.toml                  # PEP 621 package metadata
├── requirements.txt                # Compatible dependency bounds
├── requirements.lock               # Exact pinned dependency versions for verified runs
├── run_all.sh                      # End-to-end reproduction script (Exp 1, 2, 3)
├── configs/
│   └── benchmark.yaml              # Canonical 20-step benchmark & sweep parameters
├── src/
│   └── dualdelta_cert/
│       ├── __init__.py
│       ├── provenance.py           # G_EVD, 11-tuple EvidenceRecord, ValidEvidence, CompleteBind
│       ├── contracts.py            # 17-tuple SemanticSpec & quotient partial order
│       ├── argumentation.py        # Typed G_AC, AND/OR/COND validity, water-filling PART, intervals
│       ├── closure.py              # Algorithm 1 (DualDelta-Cert) & Single-Graph/Full baselines
│       ├── automaton.py            # 7-state Total Deterministic Switching Automaton T_cert
│       └── control_stack.py        # PyTorch perception stack, conformal calibrator, IMDP reachability
├── experiments/
│   ├── __init__.py
│   ├── exp1_dual_graph_closure.py  # Exp 1: 20-step U1-U4 workload & false-reuse audit
│   ├── exp2_interval_conf.py       # Exp 2: N_rep=2000 Monte Carlo interval containment & delta_w sweep
│   ├── exp3_shadow_switching.py    # Exp 3: Dual-partition shadow staging & fault-injection latencies
│   └── run_all.py                  # Master runner exporting JSON, CSV, and PGFPlots .dat tables
├── tests/
│   ├── test_provenance_contracts.py
│   ├── test_argumentation.py
│   ├── test_closure_and_automaton.py
│   └── test_end_to_end.py
└── results/                        # Generated experimental outputs (.json, .csv, .dat)
```

## Quickstart

```bash
# 1. Install package & compatible dependencies (or use requirements.lock for exact versions)
pip install -e ".[dev]"

# 2. Run unit and end-to-end integration tests
make test

# 3. Run bytecode/syntax check
make lint

# 4. Reproduce all experiments (Exp 1, Exp 2, Exp 3)
bash run_all.sh
```

## Simulation & Measurement Transparency
- **Direct unscaled timing**: All oracle and switching runtimes in `exp1_dual_graph_closure.py` and `exp3_shadow_switching.py` report direct unscaled wall-clock measurements (`time.perf_counter()`) without synthetic multipliers.
- **Un-floored calibration**: `StackBenchmarkBuilder.run_perception_calibration_oracle` computes the empirical pass-through count `k_ok` directly from model outputs without any artificial lower-bound floor.
- **Dynamic false-reuse audit**: Both `Single-Graph` and `DualDelta-Cert` compute `false_reuse_u34_pct` and `false_reuse_all_pct` dynamically against the ground-truth invalidated set.
- **Simulated signature primitive**: `provenance.py` / `control_stack.py` use HMAC-SHA256 with a test-only simulation key (`SIMULATED_VALIDATOR_HMAC_KEY`) as a functional stand-in for an accredited validator's asymmetric public-key signature (`pk_val` / `sigma_sig`); this key is not intended for production cryptographic security.

## Academic & Governance Statements
- **Data & Code Availability**: All synthetic benchmark generators, unit/integration tests, and generated outputs (`.json`, `.csv`, `.dat`) are included in this repository under the MIT License (`LICENSE`). No external proprietary or human-subject datasets are used.
- **Ethics & Dual-Use**: This work studies formal safety verification and fail-closed runtime assurance for autonomous control systems using synthetic benchmarks and poses no foreseeable ethical or human-subject risks.
- **Funding & Conflict of Interest**: This research received no specific grant from funding agencies in the public, commercial, or not-for-profit sectors. The authors declare no competing financial or non-financial interests.
- **Author Contributions (CRediT) & Maintainer Attribution**: Haiying Dong (Conceptualization, Methodology, Formal analysis, Writing – review & editing); Xiaofei Zhao (`xifezhao`, Methodology, Software, Validation, Investigation, Writing – original draft, Repository Maintainer).
