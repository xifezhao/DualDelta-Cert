# DualDelta-Cert Artifact Repository

[![Artifacts Available](https://img.shields.io/badge/ACM%20Artifact-Available-blue)]()
[![Artifacts Evaluated: Functional](https://img.shields.io/badge/ACM%20Artifact-Functional-brightgreen)]()
[![Artifacts Evaluated: Reusable](https://img.shields.io/badge/ACM%20Artifact-Reusable-brightgreen)]()
[![Results Reproduced](https://img.shields.io/badge/ACM%20Artifact-Results%20Reproduced-orange)]()

Official reproducible artifact for:
> **Incremental Safety Re-Certification of Learning-Enabled Control Systems via Dual-Graph Dependency Closure**  
> Haiying Dong, Xiaofei Zhao (*Automatica*, 2026)

## Repository Tree List

```text
artifact/
├── LICENSE                         # MIT License (Artifacts Available)
├── CITATION.cff                    # Machine-readable citation metadata
├── README.md                       # Overview, architecture, and quickstart
├── REPRODUCIBILITY.md              # Step-by-step ACM/IEEE 4-badge reproduction guide
├── Dockerfile                      # Deterministic container environment
├── Makefile                        # One-command test, lint, and full reproduction
├── pyproject.toml                  # PEP 621 package metadata & pinned dependencies
├── requirements.txt                # Exact runtime dependencies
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
│   ├── exp1_dual_graph_closure.py  # Exp 1: 20-step U1-U4 workload & zero false reuse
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
# 1. Install package & dependencies
pip install -e ".[dev]"

# 2. Run unit & property tests
pytest -v

# 3. Reproduce all experiments (Exp 1, Exp 2, Exp 3)
bash run_all.sh
```
