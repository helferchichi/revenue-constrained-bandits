# Contextual Bandits with Minimum Aggregated Revenue Constraints (MAB-ARC)

Reference implementation and empirical validation of **Contextual Multi-Armed Bandits with Minimum Aggregated Revenue Constraints (MAB-ARC)**, published at **ICLR 2026** (*Contextual Multi-Armed Bandits with Minimum Aggregated Revenue Constraints*, Ahmed Ben Yahmed, Hafedh El Ferchichi, Marc Abeille, and Vianney Perchet; preprint: *Multi-Armed Bandits with Minimum Aggregated Revenue Constraints*, [arXiv:2510.12523](https://arxiv.org/abs/2510.12523)) and featured as Chapter 4 of Hafedh El Ferchichi's PhD thesis (*Learning Structured Rankings and Matchings in Stochastic Bandit Models*, ENSAE Paris, Institut Polytechnique de Paris, 2025).

## Overview

In contextual multi-armed bandits with global minimum revenue guarantees, a learner observes a context $c_t \sim p$ at each round $t \in [T]$, selects an arm distribution $w(t) \in \Delta_K^{|C|}$, samples $k_t \sim w_{c_t}(t)$, and observes noisy reward $r_t = \mu_{k_t, c_t} + \varepsilon_t$. The objective is to maximize expected cumulative reward while ensuring each arm earns at least a predefined aggregated revenue threshold $\lambda_k$ across all contexts:

$$
\text{LP}(\mu_{\text{obj}}, \mu_{\text{cons}}): \quad \max_{w \in \Delta_K^{|C|}} \sum_{c \in C} p_c \mu_{\text{obj}, c}^\top w_c \quad \text{s.t.} \quad \sum_{c \in C} p_c \mu_{\text{cons}, k, c} w_{k, c} \ge \lambda_k \;\; \forall k \in [K].
$$

Because constraints couple decisions globally across contexts, naive context-free policies and greedy plug-in rules fail. The `mab_arc` package implements:

- **Offline Planning LP & KKT Diagnostics (`mab_arc.lp_oracle`)**: Exact SciPy HiGHS and CVXPY solvers, dual shadow-price extraction ($\alpha_k, \nu_c$), Slater feasibility margin ($\gamma^\star$), and full KKT / Lemma 4.7.2 optimality verification.
- **Online Learning Policies (`mab_arc.policies`)**:
  - `OLPPolicy` (Algorithm 24 — Optimistic LP): solves $\text{LP}(\text{UCB}_t, \text{UCB}_t)$ for $O(\log^2 T)$ cumulative regret and $O(\sqrt{|K \cap I^\star| T \log T})$ constraint violation.
  - `OPLPPolicy` (Algorithm 25 — Optimistic-Pessimistic LP): solves $\text{LP}(\text{UCB}_t, \text{LCB}_t)$ with optimistic fallback, achieving $O(\sqrt{T \log T})$ regret and $O(\lambda / {\gamma^\star}^2 \log^2 T)$ constraint violation.
  - `GreedyLPPolicy` & `ContextFreeOLPPolicy`: baselines illustrating linear-regret failure under non-forced exploration (Thesis Table 4.12) and suboptimality/infeasibility when ignoring context structure.

## Repository Structure

```text
revenue-constrained-bandits/
├── notebooks/
│   ├── 01_lp_planning_and_kkt_duality.ipynb   # LP geometry, SciPy/CVXPY duals, KKT & Pareto frontier
│   └── 02_olp_oplp_online_benchmarks.ipynb     # OLP vs OPLP, non-saturating regime, Greedy & gamma* sweeps
├── src/mab_arc/
│   ├── instance.py      # MABARCInstance and Thesis / Colab benchmark instances
│   ├── lp_oracle.py     # LP solvers (HiGHS & CVXPY), Slater margin gamma*, KKT checker
│   ├── policies.py      # OLP, OPLP, GreedyLP, and ContextFreeOLP policies
│   └── simulation.py    # Multi-seed simulation engine
├── tests/
│   └── test_mab_arc.py  # KKT verification, active sets, margins, and policy trade-off tests
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
pytest -v
```

```python
from mab_arc import OLPPolicy, OPLPPolicy, run_benchmark, thesis_saturated_instance

inst = thesis_saturated_instance()
results = run_benchmark(
    inst,
    {"OLP": lambda i, s: OLPPolicy(i, seed=s), "OPLP": lambda i, s: OPLPPolicy(i, seed=s)},
    horizon=5000,
    n_runs=5,
)
print("OLP final regret:", results["OLP"].regret_mean[-1])
print("OPLP final violation:", results["OPLP"].violation_mean[-1])
```

## Notebooks

1. [**LP Planning & KKT Duality** (`01_lp_planning_and_kkt_duality.ipynb`)](notebooks/01_lp_planning_and_kkt_duality.ipynb) — Verifies strong duality and KKT shadow-price propagation across coupled arm-context supports, cross-validates SciPy HiGHS vs CVXPY, and traces the optimal revenue-vs-constraint Pareto curve.
2. [**Online OLP vs OPLP Benchmarks** (`02_olp_oplp_online_benchmarks.ipynb`)](notebooks/02_olp_oplp_online_benchmarks.ipynb) — Evaluates the regret/violation Pareto trade-off on Thesis Tables 4.8, 4.10, and 4.12 (`OLP`, `OPLP`, `Context-Free OLP`, `Greedy`) and characterizes OPLP's $1 / {\gamma^\star}^2$ sensitivity to the Slater feasibility margin $\gamma^\star$.
