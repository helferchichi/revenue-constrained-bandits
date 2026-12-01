# Contextual Bandits with Minimum Aggregated Revenue Constraints (MAB-ARC)

How should a learner trade off reward and constraint violations when each arm must earn a minimum expected revenue across contexts? An optimistic LP prioritizes reward. An optimistic-pessimistic LP allocates more conservatively when it can certify feasibility using lower confidence bounds.

This repository contains Python implementations and synthetic benchmarks for the work in Chapter 4 of Hafedh El Ferchichi's PhD thesis, *Learning Structured Rankings and Matchings in Stochastic Bandit Models* (ENSAE Paris, Institut Polytechnique de Paris, 2025). The related paper, by Ahmed Ben Yahmed, Hafedh El Ferchichi, Marc Abeille and Vianney Perchet, appeared at ICLR 2026. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f835e09c1c31020a55e6c26ee60086b9-Abstract-Conference.html) · [Preprint](https://arxiv.org/abs/2510.12523)

## Reward versus constraint violations

In the synthetic benchmark with two binding revenue constraints, switching from OLP to OPLP reduced mean cumulative constraint violation from **516 to 108** and increased mean cumulative regret from **40 to 572**. The experiment uses 6,000 rounds, three arms, three equally likely contexts, Gaussian reward noise with unit variance, and five seeds. The shaded bands show one standard deviation across seeds.

![Regret, constraint violations, and expected reward by round in the saturated benchmark](figures/saturated-benchmark.png)

Reproduce the figure and the Greedy counterexample by running the [executed benchmark notebook](notebooks/02_olp_oplp_online_benchmarks.ipynb). After installing the dependencies below:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 notebooks/02_olp_oplp_online_benchmarks.ipynb
```

## Overview

In contextual multi-armed bandits with global minimum revenue guarantees, a learner observes a context $c_t \sim p$ at each round $t \in [T]$, selects an arm distribution $w(t) \in \Delta_K^{|C|}$, samples $k_t \sim w_{c_t}(t)$, and observes noisy reward $r_t = \mu_{k_t, c_t} + \varepsilon_t$. The objective is to maximize expected cumulative reward while ensuring each arm earns at least a predefined aggregated revenue threshold $\lambda_k$ across all contexts:

$$
\text{LP}(\mu_{\text{obj}}, \mu_{\text{cons}}): \quad \max_{w \in \Delta_K^{|C|}} \sum_{c \in C} p_c \mu_{\text{obj}, c}^\top w_c \quad \text{s.t.} \quad \sum_{c \in C} p_c \mu_{\text{cons}, k, c} w_{k, c} \ge \lambda_k \;\; \forall k \in [K].
$$

Because constraints couple decisions globally across contexts, naive context-free policies and greedy plug-in rules fail. The `mab_arc` package implements:

- **Offline Planning LP & KKT Diagnostics (`mab_arc.lp_oracle`)**: SciPy HiGHS and CVXPY solutions, dual shadow prices ($\alpha_k, \nu_c$), the Slater feasibility margin ($\gamma^\star$), and numerical KKT diagnostics.
- **Online Learning Policies (`mab_arc.policies`)**:
  - `OLPPolicy` (Algorithm 24 in the thesis) solves $\text{LP}(\text{UCB}_t, \text{UCB}_t)$ to prioritize reward.
  - `OPLPPolicy` (Algorithm 25) solves $\text{LP}(\text{UCB}_t, \text{LCB}_t)$ with an optimistic fallback when the pessimistic LP is infeasible.
  - `GreedyLPPolicy` and `ContextFreeOLPPolicy` compare the value of continued exploration and observing the current context. Greedy samples each arm once in each context and uses empirical means thereafter. Its full allocation matrix represents the actual choice rule for each possible context, including warm-up.

### Assumptions and implementation

The paper's regret and violation bounds assume known i.i.d. context probabilities, conditionally sub-Gaussian reward noise and a feasible, nondegenerate planning LP. OPLP also requires strict feasibility. The code uses an optional soft-slack LP if the optimistic LP fails. The reported curves use the per-round positive parts of the oracle reward gap and arm-level expected revenue shortfalls, accumulated over rounds.

Bundled examples declare a known interval for the **reward means**. OLP and OPLP initialize unseen arm-context estimates from its endpoints. For custom simulations, pass `mean_reward_bounds=(lower, upper)` to `MABARCInstance` or supply prior bounds with `init_ucb` and `init_lcb`. With no applicable bounds, OLP and OPLP sample missing pairs before using the LP. Context-Free OLP needs observations only at the arm level. The simulator holds the true means to generate data and score policies. Policy initialization uses the declared bounds or observations.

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
